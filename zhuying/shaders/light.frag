#version 410 core
uniform sampler2D u_color;
uniform sampler2D u_normal;
uniform sampler2D u_depth;
uniform sampler2D u_shadow, u_point_shadow;
uniform sampler3D u_surface;
uniform ivec3 u_local_ids0, u_local_ids1;
uniform bool u_indoor;
uniform sampler2D u_board;
uniform sampler2D u_occlusion,u_shafts,u_sun_mask;
uniform sampler2D u_volume;
uniform sampler2D u_hills;
uniform vec3 u_volume_dim, u_volume_origin;
uniform bool u_indirect, u_cast_shadows;
uniform float u_focus_distance;
uniform mat4 u_inverse_view;
uniform mat4 u_light_matrix;
uniform vec3 u_eye;
uniform vec3 u_sun_dir;
uniform vec3 u_sun;
uniform vec3 u_ambient;
uniform vec3 u_fog;
uniform vec2 u_board_origin;
uniform float u_dusk;
uniform float u_night;
uniform float u_time, u_day;
uniform int u_mode;
uniform usampler2D u_light_tiles;
uniform sampler2D u_static_shadow;
uniform vec4 u_points[24];
uniform vec4 u_radiance[24];
uniform int u_contact_count;
uniform vec4 u_contacts[24];

#include "daylight.glsl"
in vec2 uv;
out vec4 hdr;

float hash(vec2 p) {
    vec3 k = fract(vec3(p.xyx) * .1031);
    k += dot(k, k.yzx + 33.33);
    return fract((k.x + k.y)*k.z);
}
float terrain_noise(vec2 p) {
    vec2 i = floor(p), f = fract(p);
    f = f*f*(3.-2.*f);
    return mix(mix(hash(i),hash(i+vec2(1,0)),f.x),mix(hash(i+vec2(0,1)),hash(i+1.),f.x),f.y);
}
vec3 reconstruct(vec2 st, float d) {
    vec4 p = u_inverse_view * vec4(st*2.-1.,d*2.-1.,1.);
    return p.xyz / p.w;
}
vec3 indirectLight(vec3 world,vec3 n) {
    vec3 q=world+n*.48-u_volume_origin-.5;
    if(any(lessThan(q,vec3(0))) || any(greaterThan(q,u_volume_dim-1.))) return vec3(0);
    vec2 size=vec2(textureSize(u_volume,0));
    vec2 at=(q.xz+.5+vec2(floor(q.y)*u_volume_dim.x,0.))/size;
    vec2 next=at+vec2(u_volume_dim.x/size.x,0);
    return 2.4*mix(texture(u_volume,at).rgb,texture(u_volume,next).rgb,fract(q.y));
}
vec3 sky(vec3 v) {
    float height = max(0.,v.y);
    vec3 color = mix(u_fog * .97, mix(vec3(.13,.24,.23),vec3(.021,.050,.109),u_night),
                     smoothstep(-.03,.41,height));
    vec3 body = normalize(mix(vec3(-.32,.16,-.94),vec3(.26,-.246,-.94),u_night));
    float a = length(v-body);
    float moon = 1.0-smoothstep(.035,.037,a);
    float shadow_side = length(v-normalize(body+vec3(-.021,.008,0.)));
    moon *= smoothstep(.030,.033,shadow_side);
    float amber = 1.-smoothstep(.041,.048,a);
    float crater = .86 + .14*terrain_noise(v.xz*170.);
    color += mix(vec3(.50,.19,.041),vec3(.10,.28,.51),u_night)*exp(-a*a*12.);
    color += mix(vec3(2.0,.91,.30)*amber,vec3(.64,1.30,1.91)*moon*crater,u_night);
    vec2 stars = floor(v.xz/(v.y+.47)*188.);
    float sparkle = step(.995, hash(stars))*smoothstep(.02,.20,height);
    vec2 landscapeUV=vec2(.49+.44*v.x+(u_eye.x-25.)*.006,
                          clamp(.22+(v.y+.36)*1.56,.01,.99));
    vec3 hills=pow(texture(u_hills,landscapeUV).rgb,vec3(2.1));
    hills*=mix(vec3(.95,.85,.68),vec3(.12,.19,.32),u_night);
    color=mix(color,hills,.84*(1.-smoothstep(.10,.38,v.y)));
    return color + u_night*sparkle*vec3(.43,.65,.8);
}
#include "sun_pcss.glsl"
#include "point_visibility.glsl"
float grille(vec2 fracp) {
    vec2 e = min(fracp, 1.-fracp);
    vec2 aa = max(fwidth(fracp)*.66,vec2(.014));
    return 1.-min(smoothstep(0.,.035+aa.x,e.x),smoothstep(0.,.035+aa.y,e.y));
}
vec3 board_color(vec3 color, vec3 p) {
    vec2 grid = floor(p.xz) - u_board_origin;
    if (any(lessThan(grid,vec2(0.))) || any(greaterThanEqual(grid,vec2(9.,7.)))) return color;
    vec4 tile = texelFetch(u_board, ivec2(grid), 0);
    if (tile.a < .03 || abs(p.y - (tile.a*4.-1.)) > .085) return color;
    vec2 local = fract(p.xz);
    float line = grille(local);
    vec3 ink = vec3(.27,.44,.43);
    color = mix(color, ink, line*.34);
    if (tile.r > .1)
        color = mix(color, vec3(.14,.49,.48), .20+line*.18);
    if (tile.r > .85) {
        float diamond = abs(local.x-.5)+abs(local.y-.5);
        color = mix(color,vec3(.61,.84,.60),(1.-smoothstep(.08,.14,diamond))*.83);
    }
    if (tile.g > .1)
        color = mix(color, mix(vec3(.63,.28,.095),vec3(.61,.22,.11),step(.54,tile.g)),
                    .19 + .2*step(.5,tile.g) + line*.21);
    if (tile.b > .1 && tile.b < .68) {
        float stripes = step(.77,fract((p.x+p.z)*4.));
        float pulse = .75+.25*sin(u_time*7.);
        color = mix(color,vec3(.92,.22,.097),(.24+.24*line+.1*stripes)*pulse);
    }
    if (tile.b >= .68 && tile.b < .88) {
        color += (.13+.14*line)*vec3(1.35,.27,.07)*(1.+.22*sin(u_time*13.+grid.x));
    }
    if (tile.b >= .88) {
        vec2 e = min(local,1.-local);
        float corner = line*max(step(e.x,.24)*step(e.y,.24),.30);
        color += corner*vec3(.75,.90,.56);
    }
    return color;
}
void main() {
    float d = texture(u_depth, uv).r;
    vec3 p = reconstruct(uv, d);
    vec3 ray = normalize(p-u_eye);
    if (d >= .99999) {
        vec3 bg = u_indoor ? vec3(.018,.014,.012) : sky(ray);
        hdr = vec4(u_mode == 0 ? bg : vec3(.02,.05,.07), 1.);
        return;
    }
    vec4 info = texture(u_normal, uv);
    vec3 n = normalize(info.rgb * 2. - 1.);
    vec4 base = texture(u_color, uv);
    float dist = length(p-u_eye);
    float sprite = step(.51,info.a);
    float actor=step(.80,info.a);
    float sh=1.;
    if(u_cast_shadows){
        vec2 cached=texture(u_sun_mask,uv).rg;
        sh=cached.r;
        if(actor>.5 || (sh>.002 && sh<.998) || abs(cached.g-d)>.0008)
            sh=shadow_at(p,n);
    }
    if (u_mode == 1) { hdr = vec4(base.rgb*1.22, 1.); return; }
    if (u_mode == 2) { hdr = vec4(info.rgb*.73,1.); return; }
    if (u_mode == 3) { hdr = vec4(vec3(exp(-dist*.06)),1.); return; }
    if (u_mode == 4) { hdr = vec4(vec3(sh*.74),1.); return; }
    vec3 bounce = indirectLight(p,n);
    if (u_mode == 5) { hdr = vec4(bounce,1.); return; }
    float sunlight=daylightAt(p,u_sun_dir,u_time,u_day);
    float ndl = clamp(dot(n,u_sun_dir),0.,1.);
    float hemi = mix(.60,1.10,clamp(n.y*.5+.5,0.,1.));
    float contact = 0.,core=0.;
    if (n.y > .67 && sprite < .5)
        for (int i=0;i<u_contact_count;++i) {
            vec4 c = u_contacts[i];
            if(any(greaterThan(abs(p.xz-c.xz),vec2(c.w*1.8))))continue;
            vec2 a = (p.xz-c.xz) / vec2(c.w,c.w*.64);
            core+=exp(-dot(a,a)*7.)*exp(-abs(p.y-c.y)*8.);
            contact += exp(-dot(a,a)*2.) * exp(-abs(p.y-c.y)*6.)*.67;
        }
    vec3 albedo = base.rgb;
    float ao=texture(u_occlusion,uv).r;
    // Dramatic chiaroscuro: deep sheltered shade under awnings/eaves, warm sunlit treads vs cool risers.
    float skyFill=mix(.10,1.,sh);
    vec3 planeTint=u_indoor ? vec3(1.) : mix(vec3(.78,.86,1.08),vec3(1.10,1.02,.90),smoothstep(.35,.82,n.y));
    float nightDrop=u_indoor ? 1. : mix(1.,.58,u_night);
    vec3 shaded = albedo * (u_ambient*hemi*skyFill*nightDrop*ao*(1.-min(.84,contact)) +
                            u_sun*planeTint*sh*sunlight*(1.-min(.44,core))*mix(.68,1.,ao)*mix(ndl,.72,sprite*(.31-.17*actor)));
    if(u_indirect) shaded += albedo*bounce*ao*(1.-min(.80,contact))*(u_indoor ? 2.40 : mix(.62, .48, u_night)*mix(.30, 1., sh));
    if(info.a>.09 && info.a<.19) shaded+=albedo*(.16+1.35*clamp((info.a-.102)/.078,0.,1.)*max(u_dusk,float(u_indoor)));
    if(info.a>.2 && info.a<.5) shaded+=albedo*(.35+3.20*max(u_dusk,float(u_indoor)));
    if(sprite>.5 && actor<.5) shaded+=albedo*clamp((info.a-.545)/.165,0.,1.)*(.28+1.95*max(u_dusk,float(u_indoor)));
    // A grazing rim keeps stone ledges and pixel silhouettes readable even in deep shadow.
    float edge=pow(1.-clamp(dot(n,-ray),0.,1.),2.);
    shaded += mix(sprite,edge,actor)*albedo*(.045+.11*sh)*(.55+.45*actor)*mix(vec3(.96,.79,.55),vec3(.45,.78,.94),u_night);
    // Sun through thin foliage warms leaf tips, while the cast shadow remains cool.
    float leaves=sprite*(1.-actor)*smoothstep(.012,.10,albedo.g-albedo.r*.77);
    shaded+=leaves*albedo*u_sun*sh*sunlight*(.12+.22*max(0.,dot(-n,normalize(u_sun_dir))));
    float rim=pow(1.-clamp(dot(n,-ray),0.,1.),2.3)*actor;
    shaded+=rim*(.022*vec3(.42,.74,.92)+.16*u_sun*sh*sunlight*smoothstep(-.2,.7,dot(ray,normalize(u_sun_dir))));
    float stone = 1.-smoothstep(.01,.05,abs(base.a-.25));
    float puddle = smoothstep(.28,.78,terrain_noise(p.xz*.86+vec2(1.7,3.1)));
    float wet = stone*clamp(info.a/.027,0.,1.)*smoothstep(.7,.97,n.y)*puddle;
    float glaze=1.-smoothstep(.006,.014,abs(info.a-.055));
    vec3 sunHalf=normalize(normalize(u_sun_dir)-ray);
    shaded+=(glaze*.38+wet*.20)*u_sun*sh*sunlight*pow(max(dot(n,sunHalf),0.),34.);
    shaded *= 1.-.22*wet;
    uint lights=texelFetch(u_light_tiles,clamp(ivec2(uv*vec2(24,14)),ivec2(0),ivec2(23,13)),0).r;
    while(lights!=0u){
        int i=findLSB(lights);
        lights &= lights-1u;
        vec3 delta = u_points[i].xyz-p;
        float r = length(delta);
        float reach = clamp(1.-pow(r/u_points[i].w,2.),0.,1.);
        if(reach<=0.) continue;
        float visibility=pointVisibility(i,p,n,delta,r);
        float lambert = mix(max(dot(n,delta/max(r,.001)),0.),.76,.26+sprite*.18-actor*.30);
        float pool_gain = u_indoor ? 3.20 : mix(1.20, 2.85, u_night);
        shaded += albedo*u_radiance[i].rgb*u_radiance[i].a*reach*reach*lambert*visibility*pool_gain/(.45+r*.58);
        shaded+=rim*u_radiance[i].rgb*u_radiance[i].a*reach*reach*visibility*
                (.20+.28*max(dot(n,delta/max(r,.001)),0.))/(1.+r);
        if (wet+glaze>.02) {
            vec3 halfDir = normalize(delta/max(r,.001)-ray);
            shaded += (wet*1.65+glaze*1.85)*u_radiance[i].rgb*u_radiance[i].a*reach*visibility*pow(max(dot(n,halfDir),0.),24.)*.42;
        }
    }
    if (n.y>.76 && sprite<.5) shaded = board_color(shaded,p);
    if (!u_indoor) {
        float height = 1. - smoothstep(-2.0,2.6,p.y);
        float aerial = 1.-exp(-max(dist-u_focus_distance+5.,0.)*(.016+.018*u_night+.013*height));
        float wisps = terrain_noise(p.xz*.135+vec2(u_time*.08,0.))*.53+.47;
        float lowfog = clamp((height-.35)*.38,0.,.27)*wisps * smoothstep(4.,38.,dist);
        float veil = min(.93,aerial*.82 + lowfog);
        shaded = mix(shaded,u_fog*(.79+height*.29),veil);
        shaded+=aerial*(1.-u_night)*u_sun*.09*pow(max(0.,dot(ray,normalize(u_sun_dir))),6.);
        shaded+=u_sun*texture(u_shafts,uv).r*(1.-u_dusk);
    }
    hdr = vec4(shaded,1.);
}
