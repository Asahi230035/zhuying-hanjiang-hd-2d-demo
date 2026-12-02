#version 410 core
uniform mat4 u_view;
uniform vec3 u_shift;
#include "wind.glsl"
in vec3 in_pos;
in vec3 in_normal;
in vec2 in_uv;
in vec3 in_tint;
in float in_material;
out vec3 world;
out vec3 normal;
out vec2 st;
out vec3 tint;
flat out float material;
void main() {
    world = bend(in_pos+u_shift,in_uv,in_material);
    normal = in_normal;
    st = in_uv;
    tint = in_tint;
    material = in_material;
    gl_Position = u_view * vec4(world, 1.0);
}
