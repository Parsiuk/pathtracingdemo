#version 460
#extension GL_GOOGLE_include_directive : require
#include "common.glsl"

layout(location = 0) rayPayloadInEXT Hit hit;
hitAttributeEXT vec3 hitNormal;

void main() {
    hit.normal = normalize(hitNormal);
    hit.t = gl_HitTEXT;
    hit.prim = gl_PrimitiveID;
}
