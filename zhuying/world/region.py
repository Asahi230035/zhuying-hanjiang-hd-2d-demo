"""Navigable regional diorama. Roads, miniature sites and bridge use local scene materials."""
from heapq import heappop, heappush
from math import cos, exp, floor, hypot, sin
from functools import lru_cache
import random

import numpy as np

from zhuying.world.maps import Surface, MOSS, EARTH, CLIFF, ROOF_WIDTH

SITES={0:(14,36),3:(40,32),4:(62,12)}
ROADS=(
    ((14,36),(20,36),(25,34),(32,34),(36,33),(40,32)),
    ((40,32),(45,29),(48,25),(48,22),(52,20),(56,16),(62,12)),
)
PEAKS=((5,22,4.8,5.,7.),(11,10,6.1,6.,5.),(24,5,7.4,7.,5.),(36,14,4.2,4.,4.5),
       (40,41,5.2,5.,6.),(51,9,5.8,5.,4.),(57,28,6.8,6.,6.),(63,5,7.8,4.,5.),
       (72,15,8.2,4.,6.),(72,36,6.4,7.,7.),(5,48,4.6,6.,4.),(44,12,5.6,4.5,4.5))

ROAD_EVENTS={
    "merchant": ("游方百晓生", (35, 33), "merchant", "与游商交易 / 问剑"),
    "wanderer": ("云游剑客", (47, 25), "guest", "与过路侠客切磋"),
}


SETTLEMENTS={
        0:(("house",-2.25,-2.4,.49),("house",.65,-3.05,.52),("bellcourt",3.1,-2.1,.52),("lakepavilion",-3.35,.15,.33),("teahouse",1.9,-.5,.88)),
        3:(("inn",-2.0,-1.9,.54),("records",2.0,-2.5,.50),("house",-.4,-4.2,.46),("foodstall",2.9,-.30,.34),("ropeshop",-3.4,.35,.40),("watchshed",4.2,-1.1,.52)),
        4:(("paifang",0,-1.5,.76),("lookout",2.35,-2.25,.48),("swordrock",-2.2,-2.1,1.35),("crag",-3.4,-3.0,2.2)),
    }


class Region:
    index=5
    width,depth=80,50
    water_y=0.
    night=False
    name="江湖行旅"
    encounters=()
    events={}
    props=()
    def __init__(self):
        self.cells={}
        self.bridge_cells=set()
        self.road_field=self._road_field()
        self.road_cells=set()
        for z in range(self.depth):
            for x in range(self.width):
                h=self.ground(x+.5,z+.5)
                isroad=self.road_distance(x+.5,z+.5)<1.05
                bridge=isroad and (22.25<z+.5<23.75 or 33.25<z+.5<34.75) and abs(x+.5-self.river(z+.5))<4.5
                if bridge:self.bridge_cells.add((x,z))
                if isroad:self.road_cells.add((x,z))
                self.cells[x,z]=Surface(.63 if bridge else h,EARTH if isroad else CLIFF if h>3.6 else MOSS,
                                        bridge or (h>.10 and h<3.3))
        for site,group in SETTLEMENTS.items():
            ax,az=SITES[site]
            for kind,dx,dz,scale in group:
                cx,cz=ax+.5+dx,az+.5+dz
                radius=(1.80 if kind in ("house","inn","records") else .88)*scale
                for p in tuple(self.cells):
                    if abs(p[0]+.5-cx)<radius and abs(p[1]+.5-cz)<radius*.62 and p!=SITES[site]:
                        c=self.cells[p]
                        self.cells[p]=Surface(c.y,c.kind,False)
        self.sites=SITES
        self.road_events=ROAD_EVENTS

    @staticmethod
    def river(z):
        return 30.+3.4*sin(z*.119)

    @classmethod
    def natural_height(cls,x,z):
        channel=abs(x-cls.river(z))-3.30
        lake=(hypot((x-10.)*.82,(z-42.)*1.35)-6.1+
              .76*sin(x*.69+z*.32)+.44*cos(z*.83-x*.17))
        if 9.<x<cls.river(z):
            lake=min(lake,abs(z-42.-1.5*sin((x-10.)*.26))-1.12)
        bank=min(channel,lake)
        y=max(-2.2,min(.72,.27+bank*.63))
        if bank>0.:
            hill=sum(h*exp(-(((x-cx)/rx)**2+((z-cz)/rz)**2)*1.65) for cx,cz,h,rx,rz in PEAKS)
            # Continue the basin beyond the travel roads into receding mountain ranges.
            outside=max(0.,-z+1.,z-47.,5.-x,x-76.)
            hill+=min(8.3,outside*.35)*(.77+.23*sin(x*.12+z*.085))*(1.+.19*sin(x*.26-z*.20))
            y+=(.17*sin(x*.48+z*.34)+.13*cos(z*.55)+hill*(.94+.06*sin(x*1.85+z*.71)))*min(1.,bank*.42)
        return y

    @classmethod
    @lru_cache(maxsize=8)
    def site_grade(cls,site):
        x,z=SITES[site]
        return max(.55,cls.natural_height(x+.5,z+.5))

    @classmethod
    def ground(cls,x,z):
        y=cls.natural_height(x,z)
        for site,(sx,sz) in SITES.items():
            # Level a plot for the model town, then ease the outer edges into the slope.
            edge=max(abs(x-sx-.5)-4.3,abs(z-sz+1.5)-2.65)
            if edge<1.6:
                t=max(0.,edge/1.6)
                t=t*t*(3.-2.*t)
                return cls.site_grade(site)*(1.-t)+y*t
        return y

    def height(self,x,z):
        if (floor(x),floor(z)) in self.bridge_cells:return .63
        return self.ground(x,z)

    def _road_field(self):
        # A continuous soft verge avoids separate road quads crossing the river surface.
        zz,xx=np.mgrid[0:self.depth+.5:.5,0:self.width+.5:.5]
        dist=np.full_like(xx,1e6)
        for line in ROADS:
            knots=np.asarray(line,dtype=float)+.5
            for j in range(len(knots)-1):
                a,b=knots[j:j+2]
                m=(b-knots[max(0,j-1)])*.5
                n=(knots[min(j+2,len(knots)-1)]-a)*.5
                start=a
                for t in np.linspace(.125,1.,8):
                    end=(2*t**3-3*t*t+1)*a+(t**3-2*t*t+t)*m+(-2*t**3+3*t*t)*b+(t**3-t*t)*n
                    dx,dz=end-start
                    k=np.clip(((xx-start[0])*dx+(zz-start[1])*dz)/(dx*dx+dz*dz),0,1)
                    dist=np.minimum(dist,(xx-start[0]-dx*k)**2+(zz-start[1]-dz*k)**2)
                    start=end
        return np.sqrt(dist)

    def road_distance(self,x,z):
        return self.road_field[int(np.clip(round(z*2),0,self.depth*2)),int(np.clip(round(x*2),0,self.width*2))]

    def cell(self,x,z):
        return self.cells.get((x,z))

    def walkable(self,p):
        cell=self.cells.get(p)
        return bool(cell and cell.walk)

    def point_walkable(self,x,z,pad=.12):
        return all(self.walkable((floor(x+dx),floor(z+dz))) for dx,dz in ((-pad,0),(pad,0),(0,-pad),(0,pad)))

    def path(self,src,dest):
        start=(floor(src[0]),floor(src[1]))
        goal=SITES[dest]
        todo=[(0.,0.,start)]
        costs={start:0.}
        prev={}
        while todo:
            _,cost,p=heappop(todo)
            if cost!=costs[p]:continue
            if p==goal:
                route=[]
                while p!=start:
                    route.append((p[0]+.5,p[1]+.5));p=prev[p]
                return list(reversed(route))
            for dx,dz in ((1,0),(-1,0),(0,1),(0,-1),(1,1),(-1,1),(1,-1),(-1,-1)):
                q=p[0]+dx,p[1]+dz
                if not self.walkable(q):continue
                if dx and dz and not (self.walkable((q[0],p[1])) and self.walkable((p[0],q[1]))):continue
                new=cost+hypot(dx,dz)*(1 if q in self.road_cells else 3.7)
                if new<costs.get(q,1e9):
                    costs[q]=new;prev[q]=p
                    heappush(todo,(new+hypot(q[0]-goal[0],q[1]-goal[1]),new,q))
        return []


REGION=Region()


def build_region(mesh):
    from zhuying.world.scenery3d import BOARDS, TIMBER
    rng=random.Random(615)
    plants=[]
    xs=np.arange(-33,114,.5)
    zs=np.arange(-38,74,.5)
    zz,xx=np.meshgrid(zs,xs,indexing="ij")
    heights=np.array([[REGION.ground(x,z) for x in xs] for z in zs])
    dz,dx=np.gradient(heights,.5)
    normals=np.stack((-dx,np.ones_like(dx),-dz),axis=-1)
    normals/=np.linalg.norm(normals,axis=-1,keepdims=True)
    coords=np.stack((xx,heights,zz),axis=-1)
    xidx=np.clip(np.rint(xx*2).astype(int),0,REGION.width*2)
    zidx=np.clip(np.rint(zz*2).astype(int),0,REGION.depth*2)
    road=REGION.road_field[zidx,xidx].copy()
    road[(xx<0)|(xx>=80)|(zz<0)|(zz>=50)]=8.
    rock=np.clip((heights-2.1)*.29+np.hypot(dx,dz)*.18,0.,1.)
    tones=np.ones_like(coords)
    points=np.concatenate((coords,normals,np.stack((road,rock),axis=-1),tones,
                           np.full_like(xx[...,None],11.)),axis=-1).astype("f4")
    a,b,c,d=points[:-1,:-1],points[1:,:-1],points[1:,1:],points[:-1,1:]
    mesh.data.extend(np.stack((a,b,c,a,c,d),axis=2).reshape(-1).tolist())
    for z in (23.5,34.5):
        x=REGION.river(z)
        for j in range(32):
            mesh.box(x-4.35+j*.28,.42,z,.26,.22,1.68,BOARDS,(.93,.78,.55))
        for side in (-1,1):
            mesh.box(x,.99,z+side*.79,9.,.055,.06,TIMBER,(.86,.78,.59))
            for j in range(8):
                mesh.box(x-4.1+j*1.17,.25,z+side*.79,.10,.85,.10,TIMBER,(.86,.78,.59))
    for site,details in SETTLEMENTS.items():
        x,z=SITES[site]
        for kind,dx,dz,s in details:
            px,pz=x+.5+dx,z+.5+dz
            plants.append((kind,px,REGION.ground(px,pz),pz,s,0.))
    roof_boxes=[]
    regional_width=dict(ROOF_WIDTH,lakepavilion=5.15,bellcourt=4.65,lookout=4.65,paifang=5.35,foodstall=3.15)
    for site,group in SETTLEMENTS.items():
        for kind,dx,dz,s in group:
            if kind in regional_width:
                w=regional_width[kind]*s
                roof_boxes.append((SITES[site][0]+.5+dx,SITES[site][1]+.5+dz-w*.27,w*.54,w*.34))
    def fits(x,z,h):
        return all(hypot(max(0,abs(x-cx)-rx),max(0,abs(z-cz)-rz))>h*.68+.25
                   for cx,cz,rx,rz in roof_boxes)
    for j in range(2300):
        x,z=rng.uniform(-9,89),rng.uniform(-14,59)
        h=REGION.ground(x,z)
        if h<.22 or REGION.road_distance(x,z)<1.45 or min(hypot(x-u,z-v) for u,v in SITES.values())<3.:continue
        if sin(x*.43)+cos(z*.49)<-.22:continue
        kind=rng.choice(("camphor","camphor","old_pine","ginkgo"))
        if j%3==0 and ((x-19.)**2+(z-28.)**2<53 or (x-47.)**2+(z-30.)**2<49):
            kind="cherry"
        # At regional scale a stand of trees reads as one group of canopies.
        height=rng.uniform(1.05,2.35)
        if fits(x,z,height):
            plants.append((kind+"_regional",x,h,z,height,rng.uniform(-.38,.38)))
    # Crops follow short contour strips near settlements. River plants only grow on banks.
    for ox,oz in ((10.8,31.),(24.,13.6),(41.8,36.7)):
        for row in range(3):
            for col in range(5):
                px,pz=ox+col*.69,oz+row*.65+.12*sin(col)
                if REGION.ground(px,pz)>.23 and REGION.road_distance(px,pz)>.90:
                    plants.append(("tea_bush",px,REGION.ground(px,pz),pz,.43,.1))
    for z in np.arange(3.,48.,1.12):
        for side in (-1,1):
            px=REGION.river(z)+side*(3.2+.35*rng.random())
            if REGION.road_distance(px,z)>1.25:
                plants.append(("silverreed",px,max(-.04,REGION.ground(px,z)),z,.58+.39*rng.random(),.05))
    for px,pz,h in ((20.1,33.2,2.35),(19.3,31.2,1.80),(9.,33.4,2.15),(26.9,15.,2.12),
                    (21.2,12.2,1.76),(46.5,30.8,2.26),(47.8,28.3,1.86)):
        if fits(px,pz,h):
            plants.append(("cherry",px,REGION.ground(px,pz),pz,h,0.))
    return plants
