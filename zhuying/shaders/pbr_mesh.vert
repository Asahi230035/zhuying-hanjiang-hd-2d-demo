#version 410 core
uniform mat4 u_view;
uniform vec3 u_shift;
in vec3 in_pos;
in vec3 in_normal;
in vec2 in_uv;
in vec4 in_tangent;
in vec3 in_color;
out vec3 v_world;
out vec3 v_normal;
out vec2 v_uv;
out vec4 v_tangent;
out vec3 v_color;

void main() {
    vec3 p = in_pos + u_shift;
    v_world = p;
    v_normal = normalize(in_normal);
    v_uv = in_uv;
    v_tangent = in_tangent;
    v_color = in_color;
    gl_Position = u_view * vec4(p, 1.0);
}
