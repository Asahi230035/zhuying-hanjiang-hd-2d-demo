#version 410 core
uniform sampler2D u_scene;
uniform sampler2D u_depth;
uniform sampler2D u_mirror;
uniform sampler2D u_shadow;
uniform sampler2D u_bed;
uniform sampler2D u_hills;
uniform mat4 u_light_matrix;
uniform mat4 u_inverse_view;
uniform vec3 u_eye,u_sun_vector;
uniform bool u_regional;
uniform vec3 u_fog;
uniform vec2 u_pool;
uniform float u_water_y;
uniform float u_time, u_day;
uniform float u_night;
uniform float u_dusk;
uniform float u_drizzle;
uniform vec4 u_wake,u_ripples[8];
uniform int u_ripple_count;
uniform bool u_cliff_pool;
uniform vec2 u_course;
uniform bool u_water_on,u_cast_shadows;
uniform sampler2D u_point_shadow;
uniform sampler3D u_surface;
uniform ivec3 u_local_ids0,u_local_ids1;
uniform vec3 u_volume_origin,u_volume_dim;
uniform usampler2D u_light_tiles;
uniform sampler2D u_static_shadow;
uniform vec4 u_points[24],u_radiance[24];
#include "point_visibility.glsl"
#include "daylight.glsl"
in vec2 uv;
out vec4 hdr;

float hash(vec2 p) {
    return fract(52.9829189*fract(dot(p,vec2(.06711056,.00583715))));
}
float waves(vec2 p) {
    return sin(p.x*2.8+p.y*3.7+u_time*1.24)
          + .47*sin(p.x*7.7-p.y*2.3-u_time*1.67)
          + .20*sin(p.x*17.2+p.y*5.1+u_time*2.64);
}
float terrain_noise(vec2 p) {
    vec2 i = floor(p),f = fract(p); f=f*f*(3.-2.*f);
    return mix(mix(hash(i),hash(i+vec2(1,0)),f.x),mix(hash(i+vec2(0,1)),hash(i+1.),f.x),f.y);
}
vec3 position(float d) {
    vec4 r = u_inverse_view*vec4(uv*2.-1.,d*2.-1.,1.);
    return r.xyz/r.w;
}
void main() {
    vec3 scene = texture(u_scene,uv).rgb;
    if (!u_water_on) { hdr = vec4(scene,1.); return; }
    float depth = texture(u_depth,uv).r;
    vec3 far = position(1.);
    vec3 v = normalize(far-u_eye);
    if(v.y > -.001) { hdr=vec4(scene,1.); return; }
    float water_dist = (u_water_y-u_eye.y)/v.y;
    vec3 w = u_eye + v*water_dist;
    vec3 world = position(depth);
    float land_dist = length(world-u_eye);
    bool contains = !u_cliff_pool ?
        (w.z > -12. && w.z < u_pool.y+4. && w.x > -7. && w.x < u_pool.x+9.) :
        (dot((w.xz-vec2(35.25,21.2))/vec2(6.33,4.79),
             (w.xz-vec2(35.25,21.2))/vec2(6.33,4.79)) < 1.17);
    if(u_regional) contains=true;
    if ((!contains || water_dist > land_dist-.024) && u_night>.5) {
        float low = ( -3.0 - u_eye.y )/v.y;
        if (low > 0. && low+1.4 < land_dist) {
            vec2 drift = (u_eye+v*low).xz;
            float fog = terrain_noise(drift*.092+vec2(u_time*.045,0.))
                       + .31*terrain_noise(drift*.187+vec2(-u_time*.035,u_time*.013));
            float swirls = smoothstep(.17,1.10,fog);
            float a = clamp((land_dist-low)*.12,0.,.84)*(.37+swirls*.54);
            hdr = vec4(mix(scene,u_fog*mix(.64,1.85,swirls),a),1.);
            return;
        }
    }
    if (!contains || water_dist > land_dist-.02 || water_dist < 0.) {
        hdr=vec4(scene,1.);
        return;
    }
    vec2 tile=floor(w.xz*36.)/36.;
    vec2 drift=vec2(u_time*.115,-u_time*.063);
    float broad=terrain_noise(tile*.49+drift);
    vec2 flow=tile+vec2(broad*.74,terrain_noise(tile*.57-drift)*.81);
    float phase=waves(flow);
    vec2 distortion=vec2(phase,waves(flow+vec2(2.14,4.13)))*.0018;
    vec2 patchUV = w.xz*1.4;
    vec2 cell = floor(patchUV);
    vec2 offset = fract(patchUV)-(.28+.44*vec2(hash(cell),hash(cell+13.)));
    float age = fract(u_time*.86+hash(cell+41.));
    float rim = length(offset)-age*.38;
    float ripple = exp(-rim*rim*3500.)*(1.-age)*smoothstep(0.,.15,age)*u_drizzle;
    vec2 course=normalize(u_course)*u_wake.w;
    vec2 relative=w.xz-u_wake.xy;
    vec2 aft=vec2(dot(relative,course),dot(relative,vec2(-course.y,course.x)));
    float trail = max(0.,-aft.x);
    float edge = abs(aft.y)-(.42+trail*.22);
    float wake = u_wake.z*(1.-smoothstep(2.,7.,trail))*smoothstep(.0,.6,trail)
                 *exp(-edge*edge*18.)*(.55+.45*cos(trail*12.-u_time*3.));
    ripple += wake;
    distortion += offset*ripple*.012;
    for(int i=0;i<u_ripple_count;i++){
        vec2 d=w.xz-u_ripples[i].xz;
        float age=u_ripples[i].w;
        float ring=length(d)-age*1.85;
        float amplitude=exp(-ring*ring*150.)*(1.-age)*sin(ring*30.);
        distortion+=d/max(.04,length(d))*.0065*amplitude;
        ripple+=abs(amplitude)*.70;
    }
    vec4 mirror=texture(u_mirror,clamp(uv+distortion,.002,.998));
    float pathLength = min(8., max(0.,land_dist-water_dist));
    vec3 transmitted = texture(u_scene,clamp(uv+distortion*.71,.002,.998)).rgb;
    vec3 pebbles = pow(texture(u_bed,tile*.33+distortion*2.).rgb,vec3(2.0));
    vec4 lightSpace=u_light_matrix*vec4(w,1.);
    vec3 sc=lightSpace.xyz/lightSpace.w*.5+.5;
    float sunlit=1.;
    if(u_cast_shadows && all(greaterThan(sc,vec3(0.))) && all(lessThan(sc,vec3(1.))))
        sunlit=mix(.32,1.,step(sc.z-.0015,texture(u_shadow,sc.xy).r));
    float daylight=(1.-u_night)*mix(1.,.48,u_dusk)*daylightAt(w,u_sun_vector,u_time,u_day);
    vec3 floorColor=mix(transmitted,pebbles*(.38+.97*daylight*sunlit),.68);
    vec2 bed=w.xz*4.2;
    float web=abs(sin(bed.x+.73*sin(bed.y+u_time*.80)+u_time*.33)
                +sin(bed.y*1.27+.82*sin(bed.x*.86-u_time*.60)));
    float caustic=exp(-10.*web)*(1.-smoothstep(.15,1.2,pathLength))*daylight*sunlit;
    floorColor+=vec3(.38,.51,.38)*caustic;
    vec3 transmission=exp(-pathLength*vec3(1.18,.57,.54));
    vec3 deep=mix(vec3(.010,.090,.086),vec3(.008,.039,.074),u_night);
    if(u_regional){
        deep=vec3(.013,.070,.064);
        transmission*=.46;
    }
    vec3 color=mix(deep*(.76+.45*broad)*mix(.69,1.,sunlit),floorColor,transmission);
    float thin=pow(clamp(1.-abs(phase-.28)*1.6,0.,1.),5.);
    color+=vec3(.11,.18,.135)*thin*transmission.g*sunlit*daylight;
    vec3 sky=pow(textureLod(u_hills,vec2(.49+v.x*.42,.77-.10*v.y),5.).rgb,vec3(2.2));
    sky*=mix(vec3(.85,.96,1.),vec3(.075,.16,.30),u_night);
    float grazing=pow(1.-abs(v.y),2.);
    color=mix(color,mix(sky,mirror.rgb,mirror.a),(u_regional?.065:.15)+.34*grazing+.18*mirror.a);
    float crest=smoothstep(.58,.88,terrain_noise(flow*vec2(2.,6.)+drift));
    color+=vec3(.24,.32,.31)*thin*crest*sunlit*daylight;
    color+=vec3(.11,.21,.20)*(ripple+exp(-pathLength*8.)*(.3+.6*broad));
    vec3 normal=normalize(vec3(distortion.x*33.,1.,distortion.y*26.));
    vec3 sunHalf=normalize(normalize(u_sun_vector)-v);
    color+=vec3(.98,.78,.41)*daylight*sunlit*pow(max(0.,dot(normal,sunHalf)),56.);
    uint lights=texelFetch(u_light_tiles,clamp(ivec2(uv*vec2(24,14)),ivec2(0),ivec2(23,13)),0).r;
    while(lights!=0u){
        int i=findLSB(lights);
        lights &= lights-1u;
        vec3 delta=u_points[i].xyz-w;
        float r=length(delta);
        if(r>=u_points[i].w || delta.y<=0.) continue;
        float reach=1.-r/u_points[i].w;
        vec3 L=delta/max(r,.001);
        float highlight=pow(max(0.,dot(normal,normalize(L-v))),24.);
        float visible=pointVisibility(i,w,normal,delta,r);
        color+=u_radiance[i].rgb*u_radiance[i].a*visible*reach*reach*(.025+.70*highlight);
    }
    hdr=vec4(mix(color,u_fog,1.-exp(-max(water_dist-18.,0.)*.012)),1.);
}
