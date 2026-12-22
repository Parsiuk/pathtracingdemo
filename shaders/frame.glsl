// Per-frame data and images shared by the raygen and denoiser shaders.
// Mirrors have no kind of their own: the surface seen in them is used instead.
#define KIND_MATTE    0 // long history, full blur
#define KIND_ROUGH    1 // rough metal: view dependent, so shorter history
#define KIND_SPECULAR 2 // glass or mirrors behind the first one: very short history, small blur
#define KIND_DIRECT   3 // lamps and sky: noise free, passed through
#define KIND_NONE     4 // layer not used by this pixel

// A glass pixel mixes images that move differently, so each has a layer of its own.
// Other pixels use only layer 0.
#define LAYER_MAIN    0 // the surface itself, or what is seen through the glass
#define LAYER_REFLECT 1 // reflection on the outside of the glass
#define LAYER_REST    2 // light bouncing around inside the glass
#define LAYERS        3 // must match LAYERS in src/main.c

// Postprocessing effects, in the order of post_names in src/main.c.
#define POST_BLOOM      1u
#define POST_SHARPEN    2u
#define POST_ABERRATION 4u
#define POST_VIGNETTE   8u
#define POST_GRAIN      16u
#define BLOOM_LEVELS    6 // must match src/main.c

layout(set = 0, binding = 4, std140) uniform Frame { // must match struct Frame in src/main.c
    vec4 camPos;     // w: exposure
    vec4 camRight;   // scaled by tan(fov/2) * aspect
    vec4 camUp;      // scaled by tan(fov/2)
    vec4 camForward;
    vec4 prevPos, prevRight, prevUp, prevForward; // camera of the last denoised frame
    uint accumulated;  // samples already in accumImage
    uint spp;          // samples to add now; 0 only re-applies the tonemap
    uint seed;         // unique per frame
    uint lightCount;   // lights are the first prims
    uint denoise;      // run the denoiser this frame
    uint sameView;     // camera equals the prev* camera
    uint historyValid;
    uint taa;          // antialias the denoised image over time
    vec2 jitter;       // subpixel camera offset of this frame, in pixels
    vec2 prevJitter;   // the same for the last denoised frame
    uint taaValid;     // prevTaaImage holds the last denoised frame
    uint post;         // POST_* effects to apply
    uint tileStamp;    // marks the tiles listed this frame; never 0
} fr;

// The 8x8 pixel tiles that contain glass. Layers other than the first are only
// filtered there, by an indirect dispatch in rows of TILE_ROW workgroups.
#define TILE     8
#define TILE_ROW 128u // must match src/main.c
struct Tile {
    uint pos;   // entry of the list: x | y << 16
    uint stamp; // for the tile with this index: tileStamp of the last frame it was listed
};
layout(set = 0, binding = 20, std430) buffer Tiles {
    uvec3 tileGroups; // VkDispatchIndirectCommand
    uint tileCount;
    Tile tiles[];
};

layout(set = 0, binding = 1, rgba32f) uniform image2D accumImage;  // running average, linear
layout(set = 0, binding = 2, rgba8) uniform writeonly image2D outImage;
// "Light" below is radiance divided by surface colour, so blurring it keeps textures sharp.
layout(set = 0, binding = 5, rgba16f) uniform image2DArray noisyImage;  // light of this frame, a: valid
layout(set = 0, binding = 6, rgba16f) uniform image2DArray albedoImage; // surface colour, a: kind
layout(set = 0, binding = 7, rg32ui) uniform uimage2DArray gbufImage;  // packed normal, surface id
layout(set = 0, binding = 8, rg32ui) uniform readonly uimage2DArray prevGbufImage;
layout(set = 0, binding = 9, rgba16f) uniform image2DArray histImage;   // accumulated light, a: frame count
layout(set = 0, binding = 10, rgba16f) uniform readonly image2DArray prevHistImage;
layout(set = 0, binding = 11, rgba16f) uniform image2DArray momentImage; // luminance, luminance^2
layout(set = 0, binding = 12, rgba16f) uniform readonly image2DArray prevMomentImage;
layout(set = 0, binding = 13, rgba16f) uniform image2DArray filterA;    // light, a: variance
layout(set = 0, binding = 14, rgba16f) uniform image2DArray filterB;
layout(set = 0, binding = 15, rgba32f) uniform image2DArray motionImage; // xy: position in the previous frame, in pixels; z: distance
layout(set = 0, binding = 16, rgba16f) uniform image2D taaImage;    // compressed colour, a: frame count
layout(set = 0, binding = 17, rgba16f) uniform readonly image2D prevTaaImage;
layout(set = 0, binding = 18, rgba16f) uniform image2D hdrImage;    // finished picture before postprocessing
layout(set = 0, binding = 19, rgba16f) uniform image2D bloomImage[BLOOM_LEVELS]; // each half the size of the one before

vec3 tonemap(vec3 x) { // ACES fit, then the sRGB curve
    vec3 c = clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
    return mix(12.92 * c, 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055, greaterThan(c, vec3(0.0031308)));
}

vec3 compress(vec3 c) { return c / (1.0 + max(c.r, max(c.g, c.b))); }
vec3 expand(vec3 c) { return c / max(1.0 - max(c.r, max(c.g, c.b)), 1e-3); }

float luminance(vec3 c) { return dot(c, vec3(0.2126, 0.7152, 0.0722)); }

vec3 cameraRay(vec2 pixel, vec2 size) {
    vec2 ndc = pixel / size * 2.0 - 1.0;
    return normalize(fr.camForward.xyz + ndc.x * fr.camRight.xyz - ndc.y * fr.camUp.xyz);
}

vec2 signNonZero(vec2 v) { return mix(vec2(-1), vec2(1), greaterThanEqual(v, vec2(0))); }

uint encodeNormal(vec3 n) { // octahedral
    n /= abs(n.x) + abs(n.y) + abs(n.z);
    return packSnorm2x16(n.z >= 0.0 ? n.xy : (1.0 - abs(n.yx)) * signNonZero(n.xy));
}

vec3 decodeNormal(uint bits) {
    vec2 e = unpackSnorm2x16(bits);
    vec3 n = vec3(e, 1.0 - abs(e.x) - abs(e.y));
    if (n.z < 0.0) n.xy = (1.0 - abs(n.yx)) * signNonZero(n.xy);
    return normalize(n);
}

// Pixel to work on in a filter pass, or -1. Needs 8x8 workgroups.
ivec2 filterPixel(int layer, uvec3 group, uvec3 local, uvec3 global) {
    if (layer == LAYER_MAIN) return ivec2(global.xy);
    uint i = group.y * TILE_ROW + group.x;
    if (i >= tileCount) return ivec2(-1);
    return ivec2(tiles[i].pos & 0xffffu, tiles[i].pos >> 16) * TILE + ivec2(local.xy);
}

vec3 denoisedColor(ivec2 p) {
    vec3 c = imageLoad(filterB, ivec3(p, LAYER_MAIN)).rgb * imageLoad(albedoImage, ivec3(p, LAYER_MAIN)).rgb;
    for (int l = 1; l < LAYERS; l++) {
        vec4 a = imageLoad(albedoImage, ivec3(p, l));
        if (int(a.a) != KIND_NONE) c += imageLoad(filterB, ivec3(p, l)).rgb * a.rgb;
    }
    return c;
}
