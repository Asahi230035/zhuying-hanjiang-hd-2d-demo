float shadow_at(vec3 p, vec3 n) {
    vec4 lc = u_light_matrix * vec4(p,1.);
    vec3 s = lc.xyz / lc.w * .5 + .5;
    if (any(lessThan(s.xy,vec2(.004))) || any(greaterThan(s.xy,vec2(.996))) || s.z <= 0. || s.z >= 1.)
        return 1.;
    float bias = max(.00023,.00085*(1.-max(dot(n,normalize(u_sun_dir)),0.)));
    vec2 px = 1./vec2(textureSize(u_shadow,0));
    float center=texture(u_shadow,s.xy).r;
    float separation=max(0.,s.z-bias-center), blockers=float(center<s.z-bias);
    for(int i=0;i<8;i++){
        float a=float(i)*2.39996;
        float z=texture(u_shadow,s.xy+vec2(cos(a),sin(a))*px*(1.5+.42*float(i))).r;
        if(z<s.z-bias){separation+=s.z-z;blockers+=1.;}
    }
    if(blockers==0.)return 1.;
    float radius=clamp(1.+separation/max(blockers,1.)*55.,1.,4.8);
    float result=0.;
    for(int i=0;i<12;i++){
        float a=float(i)*2.39996;
        vec2 offset=vec2(cos(a),sin(a))*sqrt((float(i)+.5)/12.)*radius;
        result+=step(s.z-bias,texture(u_shadow,s.xy+offset*px).r);
    }
    return result/12.;
}
