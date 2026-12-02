#version 410 core
uniform sampler2D u_depth,u_normal,u_shadow;
uniform mat4 u_inverse_view,u_light_matrix;
uniform vec3 u_sun_dir;
in vec2 uv;
out vec2 visibility;
#include "sun_pcss.glsl"
void main(){
    float d=texture(u_depth,uv).r;
    vec4 p=u_inverse_view*vec4(uv*2.-1.,d*2.-1.,1.);
    vec3 n=texture(u_normal,uv).rgb*2.-1.;
    visibility=vec2(d>=.99999?1.:shadow_at(p.xyz/p.w,n),d);
}
