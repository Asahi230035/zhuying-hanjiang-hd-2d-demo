#version 410 core
uniform mat4 u_view;
uniform vec3 u_shift;
#include "wind.glsl"
in vec3 in_pos;
in vec2 in_uv;
in float in_material;
void main() { gl_Position = u_view * vec4(bend(in_pos+u_shift,in_uv,in_material), 1.0); }
