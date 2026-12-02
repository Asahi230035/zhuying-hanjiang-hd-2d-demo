"""Physical scene pieces with UVs registered to the approved frontal artwork."""
from math import cos, pi, sin, sqrt
import random

from zhuying.world.maps import CLIFF, PAVING

CRAFT = ("tile","straw","timber","masonry","door","plaster","window","frieze",
         "shelves","weave","lacquer","cloth","bronze","bark","granite","boards","roofslate","roofinn","roofstraw","innbanner")
TILE,STRAW,TIMBER,MASONRY,DOOR,PLASTER,WINDOW,FRIEZE,SHELVES,WEAVE,LACQUER,CLOTH,BRONZE,BARK,GRANITE,BOARDS = range(16,32)
PAINTED = ("house","inn","records","ropeshop","lakepavilion","paifang","bellcourt","lookout",
           "medicine","foodstall","hall","teahouse","ferry","quay","censer","wall","cargo","crag","bankrocks","swordrock","silkshed","crateshed","oilumbrella","quayflower","herbshop","moon_entry","dye_rack","kiln","portload","gardenbed")
OAK=(.82,.74,.61)
IVORY=(1.,1.,1.)


def spar(mesh,a,b,r1,r2,mat,tint=IVORY,sides=6):
    """Tapered round timber in arbitrary orientation, with a longitudinal UV seam."""
    dx,dy,dz=(b[i]-a[i] for i in range(3))
    length=sqrt(dx*dx+dy*dy+dz*dz)
    if length<.001:
        return
    dx,dy,dz=dx/length,dy/length,dz/length
    horizontal=sqrt(dx*dx+dz*dz)
    u=(dz/horizontal,0.,-dx/horizontal) if horizontal>.001 else (1.,0.,0.)
    v=(dy*u[2],dz*u[0]-dx*u[2],-dy*u[0])
    def edge(point,r,j):
        theta=j*2*pi/sides
        return tuple(point[k]+r*(u[k]*cos(theta)+v[k]*sin(theta)) for k in range(3))
    for i in range(sides):
        mesh.quad((edge(a,r1,i),edge(b,r2,i),edge(b,r2,i+1),edge(a,r1,i+1)),mat,tint,
                  uv=((i/sides,0.),(i/sides,length),( (i+1)/sides,length),((i+1)/sides,0.)))


class PaintedModel:
    """Local space is normalized to building width. The front faces positive Z."""
    def __init__(self,mesh,key,x,y,z,width,art_height):
        self.key=key
        self.mesh=mesh
        self.x,self.y,self.z=x,y,z
        self.w=width
        self.h=art_height/width
        self.mat=48+PAINTED.index(key)

    def point(self,u,v,z):
        # The reference was painted looking down at 30 degrees. Convert a measured
        # image landmark and its architectural setback into actual world coordinates.
        return self.x+(u-.5)*self.w,self.y+(v*self.h+.57*z)*self.w,self.z+z*self.w

    def patch(self,corners,material=None,tint=IVORY):
        pts=[self.point(*c) for c in corners]
        uv=[c[:2] for c in corners] if material is None else None
        self.mesh.quad(pts,self.mat if material is None else material,tint,uv=uv)

    def panel(self,u1,u2,v1,v2,z):
        self.patch(((u1,v1,z),(u2,v1,z),(u2,v2,z),(u1,v2,z)))

    def post(self,u,v1,v2,z,r,mat=TIMBER):
        a=self.point(u,v1,z)
        b=self.point(u,v2,z)
        spar(self.mesh,a,b,self.w*r,self.w*r*.92,mat,IVORY,8)
        self.mesh.prism(a[0],a[1],a[2],r*self.w*1.46,r*self.w*1.46,.14,8,MASONRY,IVORY)

    def beam(self,a,b,r,mat=TIMBER):
        spar(self.mesh,self.point(*a),self.point(*b),r*self.w,r*self.w,mat,IVORY,5)

    def roof(self,left,right,eave,ridge,front,back,top_left=.17,top_right=.83):
        # A hipped shell with short lifted corners. The same illustrated tile courses
        # wrap both slopes; the hip ends have their own properly scaled tile UVs.
        w=self.w
        crest=(front+back)*.5
        base_y=self.point(.5,eave,front)[1]
        rise=max(.085,(ridge-eave)*self.h*.68)*w
        def row(i,t,rear=False):
            f=i/16
            u=(left+(right-left)*f)*(1-t)+(top_left+(top_right-top_left)*f)*t
            # Pronounced upturned Chinese flying-eave corners and subtle concave roof curve
            lip=.068*abs(2*f-1)**5*(1.-.78*t)
            # Subtle 3D corrugated tile-ridge micro-relief across the roof width
            ridge_bump=.0085*abs(sin(i*pi*.5))*(1.-.55*t)
            dz=(back if rear else front)*(1.-t)+crest*t
            return (self.x+(u-.5)*w,base_y+rise*(t**1.48)+lip*w+ridge_bump*w,self.z+dz*w)
        for i in range(16):
            for j in range(6):
                t,q=j/6,(j+1)/6
                corners=((i,t),(i+1,t),(i+1,q),(i,q))
                # Sample the original painted tile field as a rectified covering. The
                # silhouette, ridge and eave now come from geometry rather than alpha.
                cover=34 if self.key=="ropeshop" else 33 if self.key=="inn" else 32
                uv=tuple((k/16*w*(right-left)*.59,v*max(.69,(front-back)*w*.64)) for k,v in corners)
                for rear in (False,True):
                    pts=tuple(row(k,v,rear) for k,v in corners)
                    self.mesh.quad(pts[::-1] if rear else pts,cover,
                                   (.86,.87,.89) if rear else IVORY,uv=uv[::-1] if rear else uv)
            for rear in (False,True):
                a,b=row(i,0.,rear),row(i+1,0.,rear)
                self.mesh.quad((a,b,(b[0],b[1]-.065,b[2]),(a[0],a[1]-.065,a[2])),TIMBER,OAK)
        for end in (0,16):
            for j in range(6):
                t,q=j/6,(j+1)/6
                corners=((t,False),(t,True),(q,True),(q,False))
                pts=tuple(row(end,v,rear) for v,rear in corners)
                uv=tuple(((p[2]-self.z)*1.75,(p[1]-base_y)*1.55) for p in pts)
                self.mesh.quad(pts,cover,(.88,.91,.89),uv=tuple((u*.36,v*.56) for u,v in uv))
                for rear in (False,True):
                    spar(self.mesh,row(end,t,rear),row(end,q,rear),.008*w,.008*w,TILE)
        spar(self.mesh,row(0,1),row(16,1),.014*w,.014*w,MASONRY,(.70,.70,.61))
        for end,sgn in ((0,-1),(16,1)):
            a=row(end,1)
            b=(a[0]+sgn*.035*w,a[1]+.021*w,a[2])
            c=(b[0]+sgn*.012*w,b[1]+.034*w,b[2])
            spar(self.mesh,a,b,.017*w,.014*w,MASONRY)
            spar(self.mesh,b,c,.014*w,.005*w,MASONRY)
        for i in (1,3,5,7,9,11,13,15):
            u=left+(right-left)*i/16
            a=self.point(u,eave-.045,front)
            b=self.point(u,eave+.004,front-.09)
            spar(self.mesh,a,b,.011*w,.011*w,TIMBER)
            # Layered under-eave corbel bracket block (斗拱) for crisp 3D depth shadows
            if i in (3,7,9,13):
                self.mesh.box(b[0],b[1]-.022*w,b[2],.034*w,.026*w,.042*w,FRIEZE,OAK)

    def room(self,left,right,bottom,top,front,depth):
        m=self.mesh
        a=self.point(left,bottom,front)
        b=self.point(right,top,front)
        w,h=b[0]-a[0],b[1]-a[1]
        d=depth*self.w
        for side in (a[0],b[0]):
            m.box(side,a[1],a[2]-d/2,.08,h,d,PLASTER,(.86,.84,.72))
            for q in (.26,.74):
                m.box(side,a[1],a[2]-d*q,.115,h,.10,TIMBER,OAK)
        m.box((a[0]+b[0])/2,a[1],a[2]-d,w,h,.09,PLASTER,(.77,.78,.69))
        # The doorway is recessed. Its jambs and lintel cast separate shadows.
        dl,dr=.43,.59
        self.panel(left,dl,bottom,top,front)
        self.panel(dr,right,bottom,top,front)
        lintel=bottom+(top-bottom)*.84
        self.panel(dl,dr,lintel,top,front)
        recess=front-.048
        self.panel(dl,dr,bottom,lintel,recess)
        for u in (dl,dr):
            self.patch(((u,bottom,front),(u,bottom,recess),(u,lintel,recess),(u,lintel,front)),TIMBER)
        for u in (left,right):
            self.post(u,bottom,top,front,.011)

    def steps(self,width=.46):
        for j in range(3):
            self.mesh.box(self.x,self.y-.10+j*.068,self.z+(.085-j*.036)*self.w,
                          width*self.w,.075,.19*self.w,MASONRY,(.89,.87,.79))

    def shell(self,kind):
        inn=kind=="inn"
        roofline={"house":.59,"inn":.72,"records":.61,"ropeshop":.55,
                  "hall":.57,"teahouse":.67}[kind]
        self.mesh.box(self.x,self.y-.16,self.z-.19*self.w,.84*self.w,.25,.52*self.w,MASONRY,IVORY)
        self.room(.11,.89,.12, .48 if inn else roofline,-.11,.43)
        self.steps(.48)
        if inn:
            deck=self.point(.5,.48,-.095)
            self.mesh.box(self.x,deck[1]-.12,deck[2]-.10*self.w,.86*self.w,.15,.48*self.w,BOARDS,IVORY)
            self.room(.16,.84,.52,roofline,-.22,.29)
            for u in (.12,.37,.63,.88):
                self.post(u,.08,.73,-.048,.014)
            self.beam((.12,.52,-.035),(.88,.52,-.035),.013)
            for j in range(14):
                u=.14+.72*j/13
                self.beam((u,.42,-.037),(u,.52,-.037),.005)
            self.roof(.05,.95,.35,.44,.045,-.20,.10,.90)
            self.panel(.31,.66,.457,.549,.045)
            self.panel(.12,.89,.418,.451,-.038)
        else:
            for u in (.13,.87):
                self.post(u,.075,roofline,-.038,.016,LACQUER if kind in ("hall","records") else TIMBER)
        # Close the gap between a recessed room head and the projecting eave.
        # Its side elevation is the street-facing gable on rotated courtyard wings.
        front=-.22 if inn else -.11
        depth=.29 if inn else .43
        body_width=.68 if inn else .78
        zmid=self.z+(front-depth*.5)*self.w
        wall_top=self.point(.5,roofline,front)[1]
        eave_y=self.point(.5,roofline,.025)[1]
        self.mesh.box(self.x,wall_top-.025,zmid,body_width*self.w,eave_y-wall_top+.04,
                      depth*self.w,FRIEZE,(.78,.74,.64))
        self.mesh.box(self.x,eave_y-.045,zmid,(body_width+.06)*self.w,.10,
                      (depth+.075)*self.w,TIMBER,OAK)
        if not inn:
            for side in (-1,1):
                xx=self.x+side*(body_width*.5*self.w+.055)
                for bay in (-.21,.21):
                    zz=zmid+bay*depth*self.w
                    self.mesh.box(xx,self.y+.21*self.w,zz,.056,.18*self.w,.12*self.w,
                                  WINDOW,(.82,.84,.71))
                    self.mesh.box(xx,self.y+.205*self.w,zz,.091,.028*self.w,.145*self.w,TIMBER,OAK)
        self.roof(.015,.985,roofline,.95,.025,-.57,.18,.82)

    def open_structure(self,kind):
        m=self.mesh
        isgate=kind=="paifang"
        lower=.06
        if kind=="lookout":
            m.box(self.x,self.y,self.z-.18*self.w,.69*self.w,.31*self.w,.49*self.w,MASONRY,IVORY)
            lower=.35
        elif not isgate:
            m.box(self.x,self.y-.07,self.z-.18*self.w,.82*self.w,.22,.54*self.w,MASONRY,IVORY)
        roofline=.63 if isgate else .60
        for z in (-.035,-.41):
            for u in ((.31,.69) if isgate else (.15,.85)):
                self.post(u,lower,roofline,z,.019,LACQUER if isgate else TIMBER)
            self.beam((.10,roofline-.04,z),(.90,roofline-.04,z),.025)
        if not isgate:
            # Lintel painted from the same pavilion; solid bracket blocks extend from columns.
            self.panel(.14,.86,roofline-.07,roofline+.014,-.034)
            for u in (.15,.85):
                for j in range(3):
                    a=self.point(u,roofline-.115+j*.027,-.035)
                    m.box(a[0],a[1],a[2],(.06+j*.021)*self.w,.026*self.w,
                          (.064+j*.02)*self.w,FRIEZE,OAK)
        if isgate:
            for u in (.07,.93):
                self.post(u,.07,.46,-.055,.017,LACQUER)
            self.roof(.005,.32,.43,.57,.0,-.35,.07,.29)
            self.roof(.68,.995,.43,.57,.0,-.35,.72,.93)
            self.roof(.18,.82,.64,.94,.025,-.44,.30,.70)
            self.panel(.33,.67,.54,.67,-.04)
        else:
            self.roof(.01,.99,roofline,.94,.02,-.52,.27,.73)
            if kind=="bellcourt":
                self.bell()
            else:
                for z in (-.36,-.05):
                    self.beam((.15,lower+.19,z),(.85,lower+.19,z),.012)
                if kind=="lookout":
                    self.panel(.20,.80,lower+.07,roofline-.06,-.25)
            self.steps(.50)

    def bell(self):
        # Hollow bronze casting with a flared lip and a separate suspension pin.
        x,y,z,w=self.x,self.y,self.z-.19*self.w,self.w
        for a,b,r,t in ((.12,.16,.208,.195),(.16,.36,.192,.165),(.36,.46,.165,.108),(.46,.50,.108,.046)):
            for j in range(32):
                corners=((j,a,r),(j,b,t),(j+1,b,t),(j+1,a,r))
                pts=[]; uv=[]
                for k,vy,rad in corners:
                    ang=k*pi/16
                    pts.append((x+w*rad*cos(ang),y+w*vy,z+w*rad*sin(ang)))
                    uv.append((.50+.15*(rad/.208)*cos(ang),.235+(vy-.12)*.90))
                self.mesh.quad(pts,self.mat,IVORY,uv=uv)
        for a,r in ((.135,.206),(.19,.193),(.34,.171),(.40,.147)):
            self.mesh.prism(x,y+a*w,z,r*w,r*w,.012*w,36,BRONZE,(1.16,1.12,.91),1.)
        spar(self.mesh,(x,y+.49*w,z),(x,y+.62*w,z),.024*w,.024*w,TIMBER)

    def stall(self):
        m,w=self.mesh,self.w
        for u in (.10,.90):
            for z in (-.02,-.37):
                self.post(u,.08,.68,z,.012)
        m.box(self.x,self.y+.24*w,self.z-.14*w,.77*w,.09,.37*w,BOARDS,OAK)
        self.panel(.08,.92,.08,.41,-.14)
        self.patch(((.02,.61,.025),(.98,.61,.025),(.96,.90,-.35),(.04,.90,-.35)))
        for j in range(4):
            xx=self.x+(j-1.5)*w*.18
            m.prism(xx,self.y+.24*w+.08,self.z+.01,.077*w,.067*w,.047*w,10,WEAVE,IVORY,1.2)


def crown(mesh,plants,kind,x,y,z,size,seed):
    rng=random.Random(seed)
    if kind=="bamboo":
        for j in range(3):
            a=2*pi*j/3+rng.random()*.5
            bx,bz=x+cos(a)*size*.105,z+sin(a)*size*.1
            tx,tz=bx+cos(a)*size*.12,bz+sin(a)*size*.11
            top=size*(.72+.26*rng.random())
            spar(mesh,(bx,y,bz),(tx,y+top,tz),size*.013,size*.004,BARK,(.55,.76,.39),5)
            for k in range(3):
                t=.37+k*.22
                px,pz=bx+(tx-bx)*t,bz+(tz-bz)*t
                plants.append(("bambooleaf",px,y+top*t,pz,size*(.29+.06*rng.random()),a+k*2.0))
        return
    bough={"ginkgo":"goldleaf","camphor":"camphorleaf","old_pine":"pineleaf","willowtree":"willowleaf","cherry":"cherryleaf","cherry_young":"cherryleaf"}[kind]
    root=(x,y,z)
    trunk=(x+.035*size,y+size*.43,z-.04*size)
    spar(mesh,root,trunk,size*.074,size*.040,BARK,(.82,.84,.73),8)
    # 3D flared root buttresses anchoring the tree firmly into the terrain
    for r_i in range(4):
        ra=r_i*pi*.5+rng.random()*.45
        spar(mesh,(x+cos(ra)*size*.14,y-.03,z+sin(ra)*size*.14),
             (x+cos(ra)*size*.025,y+size*.11,z+sin(ra)*size*.025),size*.026,size*.038,BARK,(.72,.74,.65),5)
    for j in range(7):
        angle=2*pi*j/7+rng.random()*.38
        reach=size*(.19+.16*rng.random())
        rise=size*(.08+.32*rng.random())
        bend=(trunk[0]+cos(angle)*reach*.57,trunk[1]+rise*.32,trunk[2]+sin(angle)*reach*.57)
        tip=(trunk[0]+cos(angle)*reach,trunk[1]+rise,trunk[2]+sin(angle)*reach)
        spar(mesh,trunk,bend,size*.028,size*.017,BARK,OAK)
        spar(mesh,bend,tip,size*.017,size*.005,BARK,OAK,5)
        h=size*(.23+.07*rng.random())
        base_y=tip[1]-h*(.64 if kind=="willowtree" else .30)
        plants.append((bough,tip[0],base_y,tip[2],h,angle))
        plants.append((bough,tip[0]-.04*size,base_y+.055*size,tip[2]+.05*size,h*.84,angle+1.55))


def moon_wall(model):
    m,w=model.mesh,model.w
    center=(.51,.51)
    # Build the opening as a real tunnel; rays from the camera and the sun can pass through.
    def ring(i,inner,z):
        a=i*pi/20
        dx,dy=cos(a),sin(a)/model.h
        if inner:
            dist=.118
        else:
            dist=min(.495/max(abs(dx),.0001),.48/max(abs(dy),.0001))
        u,v=center[0]+dx*dist,center[1]+dy*dist
        p=(model.x+(u-.5)*w,model.y+v*model.h*w,model.z+z*w)
        return p,(u,v)
    for i in range(40):
        for z in (0.,-.10):
            band=[ring(j,inner,z) for j,inner in ((i,True),(i,False),(i+1,False),(i+1,True))]
            pts,uv=zip(*band)
            m.quad(pts if not z else pts[::-1],model.mat,IVORY,uv=uv if not z else uv[::-1])
        for inner in (True,False):
            pts=[ring(j,inner,z)[0] for j,z in ((i,0),(i+1,0),(i+1,-.10),(i,-.10))]
            m.quad(pts,MASONRY,(.75,.79,.69))
    m.box(model.x,model.y+model.h*w*.92,model.z-w*.05,w*1.01,w*.035,w*.16,TILE,(.85,.90,.89))


def dressed_prop(model,kind):
    m,x,y,z,w=model.mesh,model.x,model.y,model.z,model.w
    if kind=="wall":
        moon_wall(model)
    elif kind=="quay":
        for side in (-1,1):
            m.box(x+side*.34*w,y,z-.07*w,w*.34,w*.27,w*.24,MASONRY,IVORY)
        for j in range(7):
            h=(j+1)*w*.034
            m.box(x,y,z+(.19-.046*j)*w,w*.38,h,w*.085,MASONRY,(.93,.91,.81))
    elif kind=="censer":
        for j in range(3):
            a=j*2*pi/3+.3
            spar(m,(x+cos(a)*w*.24,y,z+sin(a)*w*.24),
                 (x+cos(a)*w*.16,y+.28*w,z+sin(a)*w*.16),.042*w,.065*w,BRONZE)
        for base,h,rad,top in ((.19,.24,.19,1.65),(.43,.06,.315,1.05),(.49,.13,.32,.83),
                              (.62,.085,.265,1.16),(.705,.11,.303,.54),(.815,.055,.16,.25)):
            m.prism(x,y+base*w,z,rad*w,rad*w,h*w,24,BRONZE,IVORY,top)
        for side in (-1,1):
            for j in range(9):
                def handle(i):
                    a=pi*i/9
                    return x+side*(.285+.13*sin(a))*w,y+(.46+i*.024)*w,z
                spar(m,handle(j),handle(j+1),.024*w,.024*w,BRONZE)
    elif kind=="moon_entry":
        for left,right in ((.0,.36),(.66,1.)):
            model.panel(left,right,.04,.72,0.)
            m.box(x+((left+right)/2-.5)*w,y,z-.09*w,(right-left)*w,model.h*w*.53,.17*w,PLASTER,IVORY)
            cx=x+((left+right)/2-.5)*w
            m.box(cx,y+model.h*w*.52,z-.075*w,(right-left+.025)*w,.07*w,.22*w,TILE,(.73,.77,.70))
            m.box(cx,y-.045,z-.075*w,(right-left+.018)*w,.11*w,.20*w,MASONRY,IVORY)
        model.roof(.16,.86,.70,.96,.025,-.26,.31,.72)
        for u in (.35,.67):
            model.post(u,.05,.72,-.012,.018)
        model.panel(.30,.72,.61,.72,-.035)
    elif kind=="dye_rack":
        for u in (.05,.95):
            model.post(u,.02,.93,0.,.013)
        model.beam((.02,.90,0.),(.98,.90,0.),.012)
        for a,b,depth in ((.13,.48,-.04),(.51,.84,.025)):
            for j in range(6):
                u1,u2=a+(b-a)*j/6,a+(b-a)*(j+1)/6
                def fold(u):return depth+.028*sin(u*52.)
                model.patch(((u1,.11,fold(u1)),(u2,.11,fold(u2)),
                             (u2,.88,depth),(u1,.88,depth)))
    elif kind in ("herbshop","kiln"):
        model.room(.07,.93,.06,.66,-.17,.26)
        model.roof(.01,.99,.68,.95,.03,-.45,.12,.87)
        for u in (.08,.92):model.post(u,.04,.70,0.,.015)
        model.panel(.08,.94,.10,.35,.02)
        m.box(x,y+.27*w,z-.12*w,.83*w,.06*w,.34*w,BOARDS,IVORY)
        for j in range(3):
            px=x+(j-1)*.19*w
            m.prism(px,y+.30*w,z-.02*w,.062*w,.064*w,.12*w,12,19,(.91,.88,.79),1.15)
    elif kind=="gardenbed":
        m.box(x,y,z,w*.86,.40*w,.46*w,MASONRY,IVORY)
        m.box(x,y+.38*w,z,w*.93,.06*w,.53*w,MASONRY,IVORY)
        model.panel(.06,.93,.05,.47,.242)
    elif kind in ("cargo","portload"):
        for dx,dz,scale in ((-.26,-.08,.78),(.18,-.13,1.),(.24,.14,.64),(-.12,.17,.7)):
            px,pz=x+dx*w,z+dz*w
            r=.17*w*scale
            m.prism(px,y,pz,r,r*1.12,r*1.54,12,WEAVE,IVORY,1.16)
            m.prism(px,y+r*1.5,pz,r*1.18,r*1.28,r*.11,12,TIMBER,OAK,1.)
    elif kind in ("crag","bankrocks","swordrock"):
        # Closed ring contours, tapered foot and offset peak, with painted granite faces.
        tall=kind=="crag"
        h=w*(model.h if tall else (.74 if kind=="swordrock" else .47))
        radius=w*(.39 if tall else .46)
        rng=random.Random(int(33*x+97*z))
        rib=[rng.uniform(.78,1.18) for _ in range(11)]
        profile=((-.13,.72),(.08,1.),(.35,.83),(.59,.66),(.82,.53),(1.,.21))
        def pt(k,v,r):
            a=k*2*pi/11
            return (x+cos(a)*radius*r*rib[k%11]+v*.08*w,y+h*v,
                    z+sin(a)*radius*r*rib[k%11]*.70)
        for (v,r),(t,q) in zip(profile,profile[1:]):
            for i in range(11):
                pts=(pt(i,v,r),pt(i,t,q),pt(i+1,t,q),pt(i+1,v,r))
                uv=tuple((.5+(p[0]-x)/w,.05+.9*(p[1]-y)/h) for p in pts)
                m.quad(pts,model.mat,(.88,.92,.86),uv=uv)
        for i in range(11):
            m.triangle(((x+.08*w,y+h,z),pt(i+1,1.,.21),pt(i,1.,.21)),GRANITE,IVORY)
        if kind=="swordrock":
            for j in range(5):
                dx,dz=rng.uniform(-.27,.24)*w,rng.uniform(-.14,.14)*w
                bottom=(x+dx,y+h*.62,z+dz)
                top=(bottom[0]+rng.uniform(-.18,.18)*w,y+h*(1.25+.57*rng.random()),bottom[2]+.06*w)
                spar(m,bottom,top,w*.024,w*.027,7,(.65,.73,.70),4)
                m.box(top[0],top[1],top[2],.16*w,.03*w,.033*w,BRONZE,IVORY)
                m.box(top[0],top[1],top[2],.032*w,.11*w,.035*w,TIMBER,OAK)
