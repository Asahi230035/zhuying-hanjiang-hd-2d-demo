// Cloud cover sampled on the same sun ray by the surface, water, fog and GI passes.
uniform bool u_quay;
uniform vec2 u_sun_anchor;
float cloudHash(vec2 p){
    return fract(sin(dot(p,vec2(127.1,311.7)))*43758.5453);
}
float cloudNoise(vec2 p){
    vec2 i=floor(p), f=fract(p);
    f=f*f*(3.-2.*f);
    return mix(mix(cloudHash(i),cloudHash(i+vec2(1,0)),f.x),
               mix(cloudHash(i+vec2(0,1)),cloudHash(i+1.),f.x),f.y);
}
float daylightAt(vec3 p,vec3 sun,float time,float day){
    vec2 q=(p.xz+sun.xz*max(0.,10.-p.y)/max(.20,sun.y))*.105;
    q+=vec2(-.035,.018)*time;
    float cover=.70*cloudNoise(q)+.30*cloudNoise(q*2.31+2.7);
    float transmission=1.-.57*smoothstep(.41,.72,cover);
    if(u_quay){
        // Diagonal sunlight corridor anchored to the North Bank steps & upper white wall.
        vec2 ground=p.xz-sun.xz*p.y/max(.20,sun.y);
        vec2 delta=ground-u_sun_anchor;
        float across=dot(delta,normalize(vec2(1.,.46)));
        float opening=1.-smoothstep(2.2,7.2,abs(across)+(cover-.5)*5.6);
        float harbor=1.-smoothstep(11.,22.,length(delta*vec2(.78,1.)));
        transmission=mix(transmission,mix(.12,1.08,opening)*(.86+.14*cover),harbor);
    }
    return mix(1.,transmission,day);
}
