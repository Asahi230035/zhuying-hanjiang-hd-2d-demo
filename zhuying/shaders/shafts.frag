#version 410 core
uniform sampler2D u_depth, u_shadow;
uniform mat4 u_inverse_view, u_light_matrix;
uniform vec3 u_eye, u_sun_dir;
uniform float u_time,u_day;
#include "daylight.glsl"
in vec2 uv;
out float scattering;

float visibility(vec3 coords,vec2 offset){
    return step(coords.z-.00045,texture(u_shadow,coords.xy+offset).r);
}
void main(){
    float d=texture(u_depth,uv).r;
    vec4 h=u_inverse_view*vec4(uv*2.-1.,d*2.-1.,1.);
    vec3 path=h.xyz/h.w-u_eye;
    float dist=min(length(path),42.);
    vec3 ray=normalize(path);
    float stepSize=dist/24.;
    vec3 p=u_eye+ray*(stepSize*.5);
    vec3 q=(u_light_matrix*vec4(p,1.)).xyz*.5+.5;
    vec3 dq=(u_light_matrix*vec4(ray*stepSize,0.)).xyz*.5;
    float transmission=daylightAt(h.xyz/h.w,u_sun_dir,u_time,u_day);
    float energy=0.;
    for(int i=0;i<24;i++,q+=dq,p+=ray*stepSize){
        if(any(lessThan(q,vec3(.002))) || any(greaterThan(q,vec3(.998)))) continue;
        float lit=visibility(q,vec2(0.));
        if(lit==0.) continue;
        // Nearby blockers mark breaks in the canopy. Open sky has only thin haze.
        float enclosure=1.-.25*(visibility(q,vec2(.038,0))+visibility(q,vec2(-.043,0))+
                                  visibility(q,vec2(0,.032))+visibility(q,vec2(0,-.046)));
        float veil=.77+.23*sin(p.z*.48+p.x*.36+u_time*.13);
        float mist=exp(-max(.0,p.y-.7)*.40)*veil;
        energy+=lit*(.00030+.034*enclosure)*mist*stepSize;
    }
    float facing=.66+.34*max(0.,dot(ray,normalize(u_sun_dir)));
    scattering=min(.27,energy*facing*transmission);
}
