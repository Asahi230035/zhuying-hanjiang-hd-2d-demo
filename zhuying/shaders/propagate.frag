#version 410 core
uniform sampler2D u_emission, u_previous;
uniform sampler3D u_surface,u_normals;
uniform bool u_gather;
out vec4 bounced;
const ivec3 steps[6]=ivec3[6](ivec3(1,0,0),ivec3(-1,0,0),ivec3(0,1,0),ivec3(0,-1,0),ivec3(0,0,1),ivec3(0,0,-1));
void main(){
    ivec3 d=textureSize(u_surface,0);
    ivec2 px=ivec2(gl_FragCoord.xy);
    ivec3 c=ivec3(px.x%d.x,px.x/d.x,px.y);
    vec3 sum=vec3(0.);
    for(int i=0;i<6;i++){
        ivec3 q=c+steps[i];
        if(any(lessThan(q,ivec3(0))) || any(greaterThanEqual(q,d))) continue;
        float occupied=texelFetch(u_surface,q,0).a;
        vec3 outNormal=texelFetch(u_normals,q,0).rgb*2.-1.;
        float hemisphere=.18+1.80*max(0.,dot(outNormal,-vec3(steps[i])));
        sum+=texelFetch(u_previous,ivec2(q.x+q.y*d.x,q.z),0).rgb*mix(1.,hemisphere,occupied);
    }
    vec4 surface=texelFetch(u_surface,c,0);
    vec3 scattering=mix(vec3(.93),.30*surface.rgb,surface.a);
    if(u_gather){bounced=vec4(sum/6.,1.);return;}
    bounced=vec4(texelFetch(u_emission,px,0).rgb+sum*scattering/6.,1.);
}
