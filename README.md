# pathtracingdemo

A small real-time path tracer in C and GLSL, built on the Vulkan hardware ray tracing
pipeline (`VK_KHR_ray_tracing_pipeline`). You fly a camera around a fixed scene of
spheres, boxes and cylinders lit by four coloured lamps. It stays clean while you move,
thanks to a denoiser, and sharpens to a converged image when you stop.

![The demo scene: mirror, glass, metal and matte shapes on a checkerboard floor](docs/screenshot.jpg)

## Features

- **Path tracing** with up to 8 bounces, soft shadows, coloured indirect light and caustics
- **Materials:** matte, mirror, rough metal, clear and tinted glass
- **Denoiser** that also tracks what is seen in mirrors and through glass
- **Temporal antialiasing**
- **Postprocessing:** bloom, sharpening, chromatic aberration, vignette, film grain
- **No dependencies** beyond Vulkan and GLFW; the shapes are ray traced directly, without meshes

## Requirements

Linux and a GPU whose Vulkan driver supports hardware ray tracing. The demo picks a
discrete GPU if there is one; `--gpu N` selects another.

It was developed and tested only on a Radeon RX 6750 XT with Mesa 25.0 (RADV) on
Debian 13. There it runs at about 89 FPS at 1920x1080 with 2 samples per pixel per
frame, without vsync. Other GPUs should work but have not been tried.

## Build and run

On Debian:

    sudo apt install gcc make pkg-config glslc libvulkan-dev libglfw3-dev vulkan-validationlayers
    make run

`make debug` runs with the Vulkan validation layer. `./build/raytracer --help`
lists all options. To render an image without opening a window:

    ./build/raytracer --screenshot image.ppm --spp 1024

## Controls

| Input | Action |
|---|---|
| W A S D | Move |
| Q / E | Down / up |
| Hold right mouse button | Look around |
| Left Shift | Move faster |
| + / - | Double / halve samples per frame |
| [ / ] | Exposure down / up |
| N | Denoiser on / off |
| T | Temporal antialiasing on / off (needs the denoiser) |
| P | All postprocessing on / off |
| 1 2 3 4 5 | Bloom, sharpening, chromatic aberration, vignette, film grain on / off |
| R | Restart accumulation |
| F12 | Save a screenshot (PPM, current directory) |
| Esc | Quit |

## Denoiser

![The same moving frame without and with the denoiser](docs/denoiser.jpg)

*The last frame of a camera move at 2 samples per pixel, without and with the denoiser.*

While the camera moves there are only a few samples per pixel, so the picture is
cleaned up in four compute passes (a simplified SVGF):

1. `temporal.comp` finds each surface point in the previous frame and reuses its light.
2. `atrous.comp` blurs what noise is left, stopping at shape, normal and brightness edges.
3. `taa.comp` smooths edges: the camera shifts by a fraction of a pixel each frame, and
   the frames are averaged along the motion.
4. `compose.comp` puts surface colours back and tonemaps. It fades to the unfiltered
   average between 64 and 512 samples, so the still image is not blurred.

Mirrors are handled in `trace.rgen`: the denoiser works on the surface *seen in* the
mirror, and `reflectionPoint` finds where that reflection was in the previous frame.

Glass shows several images that move differently, so its pixels are split into three
layers that are denoised separately: the view through the glass (`refractedPixel` finds
its previous position with Newton's method), the reflection on the outside, and what
bounces around inside. Only the first mirror or glass object on a path is tracked;
glass seen in a mirror or through other glass stays soft in motion.

To compare the last frame of a camera move:

    ./build/raytracer --motion 60 --screenshot on.ppm
    ./build/raytracer --motion 60 --screenshot off.ppm --no-denoise

## Postprocessing

`bloom.comp` makes bright areas glow; `post.comp` applies sharpening, chromatic
aberration, vignette and film grain. The strengths are constants at the top of
`post.comp`. Screenshots include the effects; use `--no-post` or, for example,
`--post bloom,vignette` to choose.

## Changing the scene

Edit the `scene` table at the top of `src/main.c` and run `make`. Lights must be
spheres, must come first, and `LIGHT_COUNT` must match. Materials are implemented
in `shaders/trace.rgen`, shapes in `shaders/shapes.glsl`.

Very bright indirect light is clamped (`INDIRECT_CLAMP` in `trace.rgen`) to
suppress speckles, which slightly dims some caustics.

## Source files

| File | Purpose |
|---|---|
| `src/main.c` | Window, Vulkan setup, scene, camera and frame loop |
| `shaders/trace.rgen` | Path tracing, and finding surfaces for the denoiser |
| `shaders/trace.rint`, `shapes.glsl` | Ray-shape intersection |
| `shaders/trace.rchit`, `trace.rmiss`, `shadow.rmiss` | Hit data, sky, shadow rays |
| `shaders/temporal.comp`, `atrous.comp`, `taa.comp`, `compose.comp` | Denoiser and antialiasing |
| `shaders/bloom.comp`, `post.comp` | Postprocessing |
| `shaders/common.glsl`, `frame.glsl` | Data shared between shaders and with `main.c` |

Most of the code was written with [Claude Code](https://claude.com/claude-code).
