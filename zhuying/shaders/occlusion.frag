#version 410 core
uniform int u_taps;
uniform sampler2D u_depth;
uniform sampler2D u_normal;
uniform mat4 u_inverse_view;
in vec2 uv;
out float occlusion;
vec3 position(vec2 coord, float depth) {
    vec4 p = u_inverse_view * vec4(coord*2.-1., depth*2.-1., 1.);
    return p.xyz/p.w;
}
void main() {
    float d = texture(u_depth,uv).r;
    if (d >= .99999) { occlusion = 1.; return; }
    vec3 p = position(uv,d);
    vec3 normal = normalize(texture(u_normal,uv).rgb*2.-1.);
    vec2 texel = 1./vec2(textureSize(u_depth,0));
    float worldPixel = max(.002,length(dFdx(p))*.5);
    float radius = clamp(.6/worldPixel,5.,38.);
    float sum = 0.;
    for(int i=0;i<u_taps;++i) {
        float theta = float(i)*2.39996+6.28318*fract(52.9829189*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715))));
        vec2 delta = vec2(cos(theta),sin(theta))*radius*sqrt((float(i)+.5)/float(u_taps))*texel;
        vec2 q = clamp(uv+delta,0.,1.);
        vec3 v = position(q,texture(u_depth,q).r)-p;
        float r = length(v);
        sum += max(0.,dot(v,normal)/max(.001,r)-.12)*(1.-smoothstep(.08,1.0,r));
    }
    occlusion = clamp(1.-sum*(2.3/float(u_taps)),.32,1.);
}
