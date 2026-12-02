#version 410 core
uniform sampler2D u_scene;
uniform sampler2D u_bloom,u_far,u_near,u_normals;
uniform sampler3D u_grade,u_night_grade;
uniform float u_dusk;
uniform sampler2D u_depth;
uniform mat4 u_inverse_view;
uniform vec3 u_eye;
uniform vec3 u_focus;
uniform float u_dim;
uniform vec4 u_shock;
uniform float u_motion;
uniform int u_mode;
in vec2 uv;
out vec4 color;
vec3 aces(vec3 x) {
    return clamp((x*(2.51*x+.03))/(x*(2.43*x+.59)+.14),0.,1.);
}
void main() {
    vec2 pos = uv;
    vec2 v = uv-u_shock.xy;
    v.x *= 1.7778;
    float d = length(v);
    float envelope = exp(-abs(d-u_shock.z)*46.)*u_shock.w*u_motion;
    pos += (uv-u_shock.xy)*envelope*sin((d-u_shock.z)*58.);
    pos = clamp(pos,.003,.997);
    vec3 raw = texture(u_scene,pos).rgb;
    if (u_mode > 0) {
        color = vec4(pow(max(vec3(0.),raw),vec3(.47)),1.);
        return;
    }
    float depth = texture(u_depth,pos).r;
    vec4 world = u_inverse_view*vec4(pos*2.-1.,depth*2.-1.,1.);
    float dist = length(world.xyz/world.w-u_eye);
    float delta=dist-length(u_eye-u_focus);
    float coc=sign(delta)*smoothstep(2.6,13.,abs(delta))*(.72+.28*smoothstep(.23,.52,abs(uv.y-.5)));
    // Preserve in-focus sprite edges when sampling the half-resolution layers.
    float actor=step(.80,texture(u_normals,pos).a);
    float keep=1.-actor*(1.-smoothstep(4.,8.,abs(delta)));
    vec3 result=mix(raw,texture(u_far,pos).rgb,max(coc,0.)*keep);
    vec4 nearLayer=texture(u_near,pos);
    result=mix(result,nearLayer.rgb,max(-coc,0.)*smoothstep(.05,.50,nearLayer.a)*keep);
    result += texture(u_bloom,pos).rgb*.1296;
    result *= (1.-u_dim*.42)*.98;
    float vignette = smoothstep(.27,.81,length((uv-.5)*vec2(1.03,.96)));
    result *= 1.-vignette*.39;
    result = aces(result * 1.06);
    result = pow(result,vec3(1./2.2));
    // Subtle HD-2D filmic S-curve deepens under-eave shadows while preserving warm highlights
    result = mix(result, result * result * (3.0 - 2.0 * result), 0.24);
    vec3 grid=result*(15./16.)+vec3(.5/16.);
    result=mix(texture(u_grade,grid).rgb,texture(u_night_grade,grid).rgb,u_dusk);
    float grain = fract(52.9829189*fract(dot(floor(gl_FragCoord.xy),
                                             vec2(.06711056,.00583715))));
    result += (grain-.5)*.011;
    color = vec4(result,1.);
}
