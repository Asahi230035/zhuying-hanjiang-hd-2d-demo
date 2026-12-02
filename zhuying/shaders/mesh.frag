#version 410 core
uniform sampler2DArray u_materials;
uniform sampler2D u_ground;
uniform sampler2D u_altar;
uniform vec4 u_clearance;
uniform sampler2DArray u_craft, u_painted, u_garden;
uniform sampler2D u_plots;
uniform bool u_reflect;
uniform float u_water_y;
uniform vec3 u_sun_dir;
uniform vec3 u_sun;
uniform vec3 u_ambient;
in vec3 world;
in vec3 normal;
in vec2 st;
in vec3 tint;
flat in float material;
layout(location = 0) out vec4 g_color;
layout(location = 1) out vec4 g_normal;
void main() {
    if (u_reflect && world.y < u_water_y - 0.015) discard;
    if(u_clearance.w>0. && material>=14. && world.z>u_clearance.z+.45) {
        float d=length((gl_FragCoord.xy-u_clearance.xy)*vec2(1.,.80))/u_clearance.w;
        float fade=(1.-smoothstep(.32,1.12,d))*.91;
        if(fract(dot(floor(gl_FragCoord.xy*.52),vec2(.61803,.38197)))<fade) discard;
    }
    vec3 n = normalize(normal);
    vec3 a = material > 6.5 ? tint : texture(u_materials, vec3(st, material)).rgb * tint;
    float paintedLight=0., damp=0.;
    if(material>=48.) {
        vec4 texel=texture(u_painted,vec3(st,material-48.));
        if(material>=68. && texel.a<.40) discard;
        vec2 slopeUV=vec2(world.x*1.8,world.z*1.9);
        vec3 substrate=texture(u_craft,vec3(slopeUV,material>=65. ? 14. : 2.)).rgb;
        a=mix(substrate,texel.rgb,smoothstep(.12,.70,texel.a))*tint;
        paintedLight=smoothstep(.61,.84,a.r)*smoothstep(.12,.28,a.r-a.g)*smoothstep(.07,.24,a.g-a.b);
    } else if(material>=16.) a=texture(u_craft,vec3(st,material-16.)).rgb*tint;
    else if(material==14.) {
        float threads=texture(u_craft,vec3(st,11.)).g;
        float seam=1.-smoothstep(.007,.026,min(fract(st.x),1.-fract(st.x)));
        // Retain the faded textile pattern from the stall painting on the curved cloth.
        float layer=tint.r>tint.b ? 20. : 21.;
        vec2 clothUV=vec2(st.x/3.,mix(.965,.775,st.y));
        float dye=dot(texture(u_painted,vec3(clothUV,layer)).rgb,vec3(.28,.57,.15));
        a=tint*(.54+.57*dye+.32*threads-.13*seam);
    }
    else if(material==15.) {
        vec2 radial=vec2(cos(6.28318*st.x),sin(6.28318*st.x));
        float radialWeight=dot(n.xz,radial);
        n=normalize(vec3(radial.x*radialWeight,n.y,radial.y*radialWeight));
        float turned=sin(st.y*86.)*.018+sin(st.y*173.)*.008;
        float foot=smoothstep(.07,.13,st.y);
        float grain=texture(u_craft,vec3(st*vec2(2.,1.),12.)).g;
        float rings=1.-smoothstep(.008,.022,min(abs(st.y-.64),abs(st.y-.71)));
        a=tint*mix(vec3(.76,.60,.45),vec3(.85+.29*grain+turned),foot)*(1.-.21*rings);
    }
    else if(material==12. || material==13.) a=tint;
    else if(material>10.5) {
        vec3 grass=texture(u_materials,vec3(world.xz*.22,0.)).rgb*vec3(.94,1.04,.79);
        vec3 blend=pow(abs(n),vec3(3.));
        blend/=max(.001,blend.x+blend.y+blend.z);
        vec3 stone=texture(u_materials,vec3(world.zy*.29,6.)).rgb*blend.x+
                   texture(u_materials,vec3(world.xz*.29,6.)).rgb*blend.y+
                   texture(u_materials,vec3(world.xy*.29,6.)).rgb*blend.z;
        vec3 path=texture(u_materials,vec3(world.xz*.34,1.)).rgb*vec3(1.05,1.03,.86);
        float verge=smoothstep(.52,1.25,st.x+(grass.g-.4)*.40);
        a=mix(path,mix(grass,stone,smoothstep(.19,.89,st.y)),verge);
    }
    else if(material>9.5) a=texture(u_altar,vec2(st.x,1.-st.y)).rgb*tint;
    if (n.y>.98 && (material<2.5 || material==6.)) {
        ivec2 here=ivec2(floor(world.xz)), size=textureSize(u_ground,0);
        vec2 f=fract(world.xz)-.5;
        ivec2 stepDir=abs(f.x)>abs(f.y)?ivec2(sign(f.x),0):ivec2(0,sign(f.y));
        ivec2 nearCell=here+stepDir;
        if(all(greaterThanEqual(nearCell,ivec2(0))) && all(lessThan(nearCell,size))) {
            vec2 neighbor=texelFetch(u_ground,nearCell,0).rg;
            if(neighbor.x>=0. && neighbor.x!=material && abs(world.y-neighbor.y)<.20) {
                float grain=texture(u_materials,vec3(st*1.9,0.)).g;
                float d=.5-max(abs(f.x),abs(f.y));
                float height=dot(a,vec3(.24,.62,.14));
                float speck=fract(dot(floor(world.xz*48.),vec2(.754877,.56984)));
                float edge=.12+.21*grain-.17*height+.045*speck;
                float mixAmount=(1.-smoothstep(edge-.031,edge+.031,d))*.70;
                a=mix(a,texture(u_materials,vec3(st,neighbor.x)).rgb*tint,mixAmount);
            }
        }
    }
    if(n.y>.70 && (material<2.5 || material==11.)){
        vec2 coord=world.xz/vec2(textureSize(u_ground,0));
        vec4 zone=texture(u_plots,coord);
        if(material==2.) {
            a=mix(a,texture(u_garden,vec3(world.xz*.25,0.)).rgb*tint,zone.r);
            a=mix(a,texture(u_garden,vec3(world.xz*.26,1.)).rgb*tint,zone.g);
        } else {
            float land=material==11.?smoothstep(.7,1.40,st.x):1.;
            a=mix(a,texture(u_garden,vec3(world.xz*.24,2.)).rgb*vec3(.84,.92,.81),zone.b*.82*land);
            a=mix(a,texture(u_garden,vec3(world.xz*.29,3.)).rgb,zone.a*.94*land);
        }
    }
    if(material==2. && n.y>.65){
        vec2 mapUV=world.xz/vec2(textureSize(u_ground,0));
        float bank=texture(u_ground,mapUV).b;
        float grain=texture(u_materials,vec3(world.xz*.083,1.)).g;
        float joint=1.-smoothstep(.23,.50,dot(a,vec3(.24,.62,.14)));
        damp=clamp(bank*(.66+.62*grain)+.16*joint,0.,1.);
        a*=mix(vec3(1.),vec3(.72,.80,.79),damp);
    }
    if (material > 7.5 && material<8.5) {
        // Cast bronze panels, scale engraving and oxide in the recessed bands.
        vec2 stamp = floor(st*vec2(380.,115.))/vec2(380.,115.);
        float mottling = sin(stamp.x*87.+sin(stamp.y*23.))*sin(stamp.y*31.+stamp.x*51.);
        vec2 loop = fract(stamp*vec2(20.,7.))-.5;
        float scroll = 1.-smoothstep(.025,.095,abs(length(loop*vec2(1.,.84))-.31));
        float band = step(.80,stamp.y)*step(stamp.y,1.42);
        a = mix(vec3(.29,.265,.16),vec3(.42,.49,.37),.48+.30*mottling);
        a += band*scroll*vec3(.18,.14,.065);
        a *= .84+.16*smoothstep(.0,.09,abs(fract(stamp.x*8.)-.5));
    }
    // Use the visible material after terrain blending. Screen derivatives convert
    // its fine height changes to world slopes on floors, roof pitches and walls.
    float luminance=dot(a,vec3(.24,.62,.14));
    vec3 ds=dFdx(world),dt=dFdy(world);
    vec3 axisS=cross(dt,n),axisT=cross(n,ds);
    float det=dot(ds,axisS);
    float relief=material<7. || material==11. ? .0635 : (material>=16. && material<48. ? .0405 : .0);
    vec3 slope=sign(det)*(axisS*dFdx(luminance)+axisT*dFdy(luminance))/max(abs(det),.00001);
    n=normalize(n-relief*slope/max(1.,length(slope)*relief/.36));
    a = pow(clamp(a, 0.0, 1.0), vec3(2.0));
    if (u_reflect)
        a *= u_ambient * 1.20 + max(dot(n, u_sun_dir), 0.0) * u_sun * 0.68;
    g_color = vec4(a, u_reflect ? 1. : material / 8.0);
    float tag = (material>8.5 && material<9.5) || material==22. || material==13. ? .32 : 0.;
    if(material>=48. && material<60.) tag=.10+.08*paintedLight;
    if(material==15.) tag=.055;
    if(material==2.) tag=.027*damp;
    g_normal = vec4(n * 0.5 + 0.5, tag);
}
