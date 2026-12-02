#version 410 core
uniform mat4 u_view;
uniform float u_time,u_wind_strength;
uniform vec2 u_wind_dir;
in vec3 in_pos;
in vec2 in_uv;
in vec4 in_tint;
in vec2 in_wind;
out vec3 world;
out vec2 st;
out vec4 tint;
void main() {
    vec3 p = in_pos;
    float gust=sin(dot(p.xz,u_wind_dir)*.35-u_time*1.6);
    float bend=in_wind.x*u_wind_strength;
    p.xz+=u_wind_dir*bend*(gust+.31*sin(u_time*3.2+in_wind.y));
    p.y+=bend*.13*sin(in_wind.y*.8+u_time*4.1);
    world = p;
    st = in_uv;
    tint = in_tint;
    gl_Position = u_view * vec4(p, 1.0);
}
