#version 410 core
uniform sampler2D u_scene,u_coc;
uniform int u_taps;
in vec2 uv;
layout(location=0) out vec4 farLayer;
layout(location=1) out vec4 nearLayer;
void main(){
    vec2 coc=texture(u_coc,uv).rg;
    vec3 base=texture(u_scene,uv).rgb;
    vec2 pixel=1./vec2(textureSize(u_scene,0));
    vec3 farSum=base,nearSum=vec3(0);
    float fw=1.,nw=0.;
    float rotation=6.283185*fract(52.9829189*fract(dot(floor(gl_FragCoord.xy),vec2(.06711056,.00583715))));
    float radius=max(abs(coc.x),-coc.y)*9.;
    if(radius>.35)for(int i=0;i<u_taps;i++){
        float a=rotation+float(i)*2.399963;
        vec2 p=uv+pixel*radius*sqrt((float(i)+.5)/float(u_taps))*vec2(cos(a),sin(a));
        float c=texture(u_coc,p).r;
        vec3 rgb=texture(u_scene,p).rgb;
        float f=smoothstep(0.,.11,c)*smoothstep(-.10,.02,c-coc.x);
        float n=smoothstep(.02,.28,-c);
        farSum+=rgb*f;fw+=f;nearSum+=rgb*n;nw+=n;
    }
    farLayer=vec4(farSum/fw,1.);
    nearLayer=vec4(nw>.001?nearSum/nw:base,nw/float(u_taps));
}
