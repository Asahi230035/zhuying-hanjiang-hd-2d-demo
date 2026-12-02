#version 410 core
in float intensity;
out vec4 color;
void main() { color = vec4(.47,.64,.66,intensity); }
