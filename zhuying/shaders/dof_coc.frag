#version 410 core
uniform sampler2D u_depth;
uniform mat4 u_inverse_view;
uniform vec3 u_eye,u_focus;
in vec2 uv;
layout(location=0) out vec2 coc;
float circle(float depth,float radial,float focal,float tilt){
    const float nearPlane=.4,farPlane=135.;
    float dist=radial*(nearPlane*farPlane)/(farPlane+depth*(nearPlane-farPlane));
    float delta=dist-focal;
    return sign(delta)*smoothstep(2.6,13.,abs(delta))*tilt;
}
void main(){
    float d=texture(u_depth,uv).r,nearest=d;
    vec2 px=2./vec2(textureSize(u_depth,0));
    for(int y=-1;y<=1;y++)for(int x=-1;x<=1;x++)
        nearest=min(nearest,texture(u_depth,uv+vec2(x,y)*px).r);
    vec4 farWorld=u_inverse_view*vec4(uv*2.-1.,1.,1.);
    float radial=distance(farWorld.xyz/farWorld.w,u_eye)/135.;
    float focal=distance(u_eye,u_focus);
    float tilt=.72+.28*smoothstep(.23,.52,abs(uv.y-.50));
    coc=vec2(circle(d,radial,focal,tilt),min(0.,circle(nearest,radial,focal,tilt)));
}
