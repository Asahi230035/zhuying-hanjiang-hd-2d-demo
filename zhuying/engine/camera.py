"""Small-angle perspective camera and CPU tile picking."""
import math

import numpy as np


def unit(v):
    return v / max(.00001, float(np.linalg.norm(v)))


def look_at(eye, center):
    f = unit(center - eye)
    r = unit(np.cross(f, np.array((0., 1., 0.))))
    u = np.cross(r, f)
    view = np.eye(4, dtype="f4")
    view[:3,:3] = (r, u, -f)
    view[:3,3] = -view[:3,:3] @ eye
    return view, r, u


def perspective(fov, aspect):
    near, far = .4, 135.
    tangent = 1/math.tan(math.radians(fov)/2)
    return np.array(((tangent/aspect,0,0,0),(0,tangent,0,0),
                     (0,0,-(far+near)/(far-near),-2*near*far/(far-near)),
                     (0,0,-1,0)), dtype="f4")


def orthographic(half, far):
    return np.array(((1/half,0,0,0),(0,1/half,0,0),(0,0,-2/(far-1),-(far+1)/(far-1)),
                     (0,0,0,1)), dtype="f4")


class Camera:
    def __init__(self):
        self.focus = np.array((11.8, .1, 17.9), dtype="f4")
        self.eye = self.focus.copy()
        self.fov = 34.
        self.chart_zoom=1.
        self.update(self.focus, 1., title=True, snap=True)

    def update(self, target, delta, *, title=False, ending=False, battle=False,
               time=0., shake=0., snap=False, motion=True, closeup=0., regional=False, overview=False, harbor=False, sailing=0., indoor=False):
        target = np.asarray(target, dtype="f4")
        amount = 1. if snap else 1-math.exp(-delta*(3.7 if battle else 5.8))
        self.focus += (target-self.focus)*amount
        fov = 34. if title else 36. if ending else 28.-3.2*closeup if battle else 34. if regional else 29. if indoor else 28.
        self.fov += (fov-self.fov)*amount
        offset = np.array((2.0, 8.5, 17.1) if title else
                          (1.4, 8.6, 14.2) if ending else
                          (0., 12.7, 18.5) if battle else
                          (0., 24.5, 29.5) if regional else
                          (0., 10.2, 16.4) if indoor else (0., 14.1, 23.2))
        zoom=2.48 if overview else 1.
        self.chart_zoom+=(zoom-self.chart_zoom)*(1. if snap else 1.-math.exp(-delta*5.))
        if regional:
            offset*=self.chart_zoom
        elif harbor and not battle:
            offset=np.array((0.,11.65+4.4*sailing,24.25-2.65*sailing))
        if title and motion:
            offset[0] += math.sin(time*.19)*.65
        if motion and shake:
            offset[0] += math.sin(time*65.)*shake*.25
            offset[1] += math.cos(time*58.)*shake*.13
        self.eye = self.focus+offset
        view, self.right, self.up = look_at(self.eye, self.focus)
        self.vp = perspective(self.fov, 16/9) @ view
        self.inverse = np.linalg.inv(self.vp)

    def reflect(self, height):
        mirror = np.eye(4, dtype="f4")
        mirror[1,1] = -1.
        mirror[1,3] = height*2
        return self.vp @ mirror

    def project(self, p, size=(1280,720)):
        pp = self.vp @ np.array((*p,1.))
        if pp[3] < .01:
            return None
        return (float(pp[0]/pp[3]+1.) * size[0]/2, float(1.-pp[1]/pp[3]) * size[1]/2)

    def pick(self, xy, battle):
        x, y = 2*xy[0]/1280-1, 1-2*xy[1]/720
        ray = self.inverse @ np.array((x,y,1.,1.))
        ray = ray[:3]/ray[3]-self.eye
        if ray[1] >= -.01:
            return None
        best_point, best_t = None, 100.
        for cell in battle.cells:
            h = battle.world.cell(*cell).y
            p = (h-self.eye[1])/ray[1]
            if not 0 < p < best_t:
                continue
            where = self.eye+ray*p
            if cell[0] <= where[0] < cell[0]+1 and cell[1] <= where[2] < cell[1]+1:
                best_point, best_t = cell, p
        return best_point
