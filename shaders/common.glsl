// Shared by all shader stages. Prim must match struct Prim in src/main.c.
#extension GL_EXT_ray_tracing : require

#define SHAPE_SPHERE   0
#define SHAPE_BOX      1
#define SHAPE_CYLINDER 2

#define MAT_MATTE   0
#define MAT_METAL   1
#define MAT_GLASS   2
#define MAT_LIGHT   3
#define MAT_CHECKER 4

struct Prim {
    vec4 center;   // xyz centre,  w shape
    vec4 size;     // sphere: x radius | box: xyz half extents | cylinder: x radius, y half height; w yaw
    vec4 color;    // rgb albedo/tint, w material
    vec4 emission; // rgb emission,    w roughness
};

struct Hit {
    vec3 normal; // outward surface normal, or sky colour on a miss
    float t;
    int prim;    // -1 on a miss
};

layout(set = 0, binding = 3, std430) readonly buffer Prims { Prim prims[]; };
