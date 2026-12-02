#version 410 core
uniform mat4 u_view;
in vec3 in_pos;
in vec2 in_uv;
in vec4 in_ink;
in float in_style;
out vec2 st;
out vec4 ink;
flat out float style;
void main() {
    st = in_uv;
    ink = in_ink;
    style = in_style;
    gl_Position = u_view*vec4(in_pos,1.);
}
