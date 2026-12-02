#version 410 core
uniform sampler2DArray u_atlas;
in vec2 st;
in vec4 tint;
void main() {
    if (texture(u_atlas,vec3(fract(st.x),st.y,floor(st.x))).a < .56 || tint.a < .45) discard;
}
