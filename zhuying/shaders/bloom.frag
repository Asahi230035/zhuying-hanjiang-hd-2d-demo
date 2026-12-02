#version 410 core
uniform sampler2D u_img;
uniform bool u_extract,u_up;
uniform float u_weight;
in vec2 uv;
out vec4 color;
vec3 sampleAt(vec2 p){
    vec3 c=texture(u_img,p).rgb;
    if(!u_extract)return c;
    float l=max(max(c.r,c.g),c.b);
    float knee=clamp(l-1.05+.45,0.,.90);
    return c*max(l-1.05,knee*knee/1.8)/max(.001,l)*min(1.,9./max(.001,l));
}
void main(){
    vec2 t=.85/vec2(textureSize(u_img,0));
    vec3 c=sampleAt(uv)*4.;
    c+=sampleAt(uv+t)+sampleAt(uv-t)+sampleAt(uv+vec2(t.x,-t.y))+sampleAt(uv+vec2(-t.x,t.y));
    if(u_up){
        c+=2.*(sampleAt(uv+vec2(2.*t.x,0))+sampleAt(uv-vec2(2.*t.x,0))
              +sampleAt(uv+vec2(0,2.*t.y))+sampleAt(uv-vec2(0,2.*t.y)));
        c/=16.;
    }else c/=8.;
    color=vec4(c*u_weight,1.);
}
