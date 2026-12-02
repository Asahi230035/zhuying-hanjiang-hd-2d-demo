#version 410 core
uniform sampler3D u_surface;
uniform sampler3D u_normals;
uniform vec3 u_origin, u_sun_dir, u_sun, u_ambient;
uniform vec4 u_points[64], u_energy[64];
uniform int u_count;
uniform float u_time,u_day;
#include "daylight.glsl"
out vec4 bounce;
void main() {
    ivec3 dim = textureSize(u_surface,0);
    ivec2 pixel = ivec2(gl_FragCoord.xy);
    ivec3 cell = ivec3(pixel.x%dim.x,pixel.x/dim.x,pixel.y);
    vec4 surface = texelFetch(u_surface,cell,0);
    if(surface.a<.5){ bounce=vec4(0.); return; }
    vec3 n = texelFetch(u_normals,cell,0).xyz*2.-1.;
    n /= max(.001,length(n));
    vec3 direction = normalize(u_sun_dir);
    vec3 p = vec3(cell)+.5;
    float visibility = 1.;
    for(int j=1;j<=9;j++) {
        vec3 q = (p+n*.56+direction*float(j)*1.2)/vec3(dim);
        if(any(lessThan(q,vec3(0.))) || any(greaterThanEqual(q,vec3(1.)))) break;
        visibility *= 1.-.83*texture(u_surface,q).a;
    }
    float sky=1.;
    for(int j=1;j<=5;j++){
        vec3 q=(p+n*.60+vec3(.25,1.,.16)*float(j))/vec3(dim);
        if(q.y>=1.) break;
        sky*=1.-.56*texture(u_surface,q).a;
    }
    vec3 irradiance = u_ambient*(.08+.22*sky) + u_sun*max(0.,dot(n,direction))*visibility*daylightAt(p+u_origin,direction,u_time,u_day);
    for(int i=0;i<u_count;i++){
        vec3 delta = u_points[i].xyz-(p+u_origin);
        float r = length(delta), reach = max(0.,1.-r/u_points[i].w);
        if(reach<=0.) continue;
        float openPath=1.;
        for(float t=1.;t<r-.75;t+=.68){
            vec3 q=(p+n*.46+delta*t/max(.001,r))/vec3(dim);
            if(all(greaterThanEqual(q,vec3(0.))) && all(lessThan(q,vec3(1.))))
                openPath*=1.-.72*texture(u_surface,q).a;
        }
        irradiance += openPath*u_energy[i].rgb*u_energy[i].a*reach*reach*
                      (.16+.84*max(0.,dot(delta/max(.001,r),n)));
    }
    bounce=vec4(pow(surface.rgb,vec3(1.7))*irradiance,1.);
}
