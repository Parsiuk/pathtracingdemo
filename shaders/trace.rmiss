#version 460
#extension GL_GOOGLE_include_directive : require
#include "common.glsl"

layout(location = 0) rayPayloadInEXT Hit hit;

void main() {
    float h = 0.5 * gl_WorldRayDirectionEXT.y + 0.5;
    hit.normal = mix(vec3(0.03, 0.03, 0.05), vec3(0.10, 0.13, 0.24), h);
    hit.t = -1.0;
    hit.prim = -1;
}
