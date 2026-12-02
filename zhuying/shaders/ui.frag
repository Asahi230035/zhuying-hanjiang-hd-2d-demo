#version 410 core
uniform sampler2D u_ui;
uniform bool u_bgra;
in vec2 uv;
out vec4 color;
void main() { color = u_bgra?texture(u_ui,vec2(uv.x,1.-uv.y)).bgra:texture(u_ui,uv); }
