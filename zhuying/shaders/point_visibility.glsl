float localVisibility(int slot,vec3 toSurface,float far,vec3 normal){
    vec3 d=toSurface, ad=abs(d);
    int face;
    vec2 plane;
    float z=max(max(ad.x,ad.y),ad.z);
    if(z<=.34) return 1.;
    if(ad.x>=ad.y && ad.x>=ad.z) {
        face=d.x>=0.?0:1; plane=vec2(d.x>=0.?-d.z:d.z,-d.y);
    } else if(ad.y>=ad.z) {
        face=d.y>=0.?2:3; plane=vec2(d.x,d.y>=0.?d.z:-d.z);
    } else {
        face=d.z>=0.?4:5; plane=vec2(d.z>=0.?d.x:-d.x,-d.y);
    }
    vec2 uvFace=plane/z*.5+.5;
    const float nearPlane=.32;
    float bias=.011+.017*(1.-max(0.,dot(normal,normalize(-d))));
    float depth=far/(far-nearPlane)*(1.-nearPlane/max(nearPlane,z-bias));
    vec2 atlasSize=vec2(textureSize(u_point_shadow,0));
    float side=atlasSize.x/6.;
    float sum=0.;
    for(int j=-1;j<=1;j++) for(int i=-1;i<=1;i++){
        vec2 texel=clamp(uvFace*side+vec2(i,j)*1.22,.5,side-.5);
        vec2 coord=(vec2(face,slot)*side+texel)/atlasSize;
        sum+=step(depth,min(texture(u_point_shadow,coord).r,texture(u_static_shadow,coord).r));
    }
    return sum/9.;
}
float coarseVisibility(vec3 p,vec3 n,vec3 delta,float r){
    vec3 start=p+n*.28;
    vec3 dir=delta/max(.001,r);
    float visibility=1.;
    for(float t=.85;t<r-.65;t+=.62){
        vec3 q=(start+dir*t-u_volume_origin)/u_volume_dim;
        if(all(greaterThanEqual(q,vec3(0.))) && all(lessThan(q,vec3(1.))))
            visibility*=1.-.68*texture(u_surface,q).a*smoothstep(.0,.75,r-.65-t);
        if(visibility<.03) break;
    }
    return visibility;
}
float pointVisibility(int light,vec3 p,vec3 n,vec3 delta,float r){
    if(!u_cast_shadows) return 1.;
    int slot=light==u_local_ids0.x?0:light==u_local_ids0.y?1:light==u_local_ids0.z?2:
             light==u_local_ids1.x?3:light==u_local_ids1.y?4:light==u_local_ids1.z?5:-1;
    return slot>=0?localVisibility(slot,-delta,u_points[light].w,n):coarseVisibility(p,n,delta,r);
}
