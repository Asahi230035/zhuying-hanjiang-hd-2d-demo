"""World-space embers, footsteps, wind-borne leaves, HDR sword ribbons, and skill choreography."""
from dataclasses import dataclass, field
from functools import lru_cache
from math import cos, exp, hypot, pi, sin
import random

import numpy as np


CYAN = (0.31, 1.46, 1.52)
BLADE = (0.85, 2.25, 2.48)
AMBER = (2.55, 1.08, 0.30)
FIRE = (3.20, 0.64, 0.18)
WHITE_FIRE = (3.45, 1.58, 0.52)
JADE = (0.38, 1.72, 0.92)
INK_DARK = (0.06, 0.09, 0.11)


def ease(t):
    t = max(0.0, min(1.0, t))
    return t * t * (3 - 2 * t)


def cross3(a, b):
    return np.array((a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]))


def xyz(world, cell, height=0.06):
    x, z = cell[0] + 0.5, cell[1] + 0.5
    return np.array((x, world.height(x, z) + height, z), dtype="f4")


@dataclass
class Burst:
    key: str
    center: np.ndarray
    target: np.ndarray
    time: float
    duration: float
    seed: int
    area: tuple = field(default_factory=tuple)


@dataclass
class FlyText:
    label: str
    point: tuple
    time: float
    color: tuple
    lane: int = 0


@dataclass
class StepPuff:
    pos: np.ndarray
    vel: np.ndarray
    color: tuple
    time: float
    duration: float
    size: float
    additive: bool = False


class Effects:
    def __init__(self):
        self.bursts = []
        self.text = []
        self.ripples = []
        self.ghosts = []
        self.steps = []
        self.serial = 0
        self.impact = None
        self.screen_dim = 0.0
        self.shake = 0.0

    def burst(self, key, source, target, time, duration, area=()):
        self.serial += 1
        self.bursts.append(Burst(key, source, target, time, duration, self.serial * 673, area))

    def add_step(self, point, kind, now, sprint=False):
        """Spawn grounded 3D footstep particles matching terrain surface material."""
        self.serial += 1
        rng = random.Random(self.serial * 911)
        count = 4 if sprint else 2
        palette = {
            "water": ((0.62, 1.05, 1.25), True),
            "stone": ((0.58, 0.56, 0.50), False),
            "wood": ((0.52, 0.42, 0.30), False),
            "soil": ((0.44, 0.39, 0.29), False),
        }
        col, additive = palette.get(kind, ((0.46, 0.43, 0.35), False))
        base = np.asarray(point, dtype="f4")
        for _ in range(count):
            ang = rng.uniform(0.0, 2.0 * pi)
            spd = rng.uniform(0.35, 1.15 if sprint else 0.72)
            vel = np.array((cos(ang) * spd, rng.uniform(0.45, 1.05 if kind == "water" else 0.75), sin(ang) * spd), dtype="f4")
            self.steps.append(StepPuff(
                pos=base + np.array((rng.uniform(-0.12, 0.12), 0.04, rng.uniform(-0.12, 0.12)), dtype="f4"),
                vel=vel,
                color=col,
                time=now,
                duration=rng.uniform(0.32, 0.55),
                size=rng.uniform(0.14, 0.28 if sprint else 0.21),
                additive=additive,
            ))
        if len(self.steps) > 48:
            self.steps = self.steps[-48:]

    def impact_at(self, point, now, energy):
        self.impact = point, now, energy
        self.shake = max(self.shake, energy)

    def update(self, now, delta):
        self.bursts = [fx for fx in self.bursts if now - fx.time < fx.duration]
        self.ghosts = [g for g in self.ghosts if now - g[1] < 0.24]
        self.steps = [s for s in self.steps if now - s.time < s.duration]
        self.ripples = [r for r in self.ripples if now - r[3] < 1.15][-8:]
        self.text = [text for text in self.text if now - text.time < 1.25]
        self.shake *= exp(-11.0 * delta)
        self.screen_dim = max(
            (sin(pi * min(1.0, (now - f.time) / f.duration)) for f in self.bursts if f.key == "ultimate"),
            default=0.0,
        )

    def lighting(self, now):
        lights = []
        for f in self.bursts:
            a = (now - f.time) / f.duration
            if not 0 <= a < 1:
                continue
            if f.key == "scorch" and a < 0.45:
                lights.append((*f.target, 1.85, FIRE, 0.95 * (1.0 - a / 0.45)))
            if f.key == "ultimate":
                charge = exp(-((a - 0.69) * 3.8) ** 2)
                lights.append((*f.target, 7.2, CYAN, 3.4 * charge))
                lights.append((*(f.target + np.array((0.0, 2.2, 0.0))), 6.0, AMBER, 2.1 * sin(pi * a)))
            elif f.key in ("strike", "wave", "sweep", "dash", "pierce", "shatter", "palm", "inferno", "omen", "stele", "cleave", "hit"):
                color = FIRE if f.key in ("palm", "inferno", "omen", "cleave") else AMBER if f.key == "shatter" else CYAN
                dest = f.center * (1 - a) + f.target * a + np.array((0.0, 0.74, 0.0))
                radius = 5.4 if f.key == "stele" else 4.2 if f.key in ("inferno", "sweep", "wave") else 3.4
                lights.append((*dest, radius, color, (sin(pi * a) ** 0.55) * 2.9))
        return lights

    def shock(self, camera, now, reduced):
        if self.impact is None or reduced:
            return 0.5, 0.5, 0.0, 0.0
        p, time, energy = self.impact
        age = now - time
        xy = camera.project(p)
        if xy is None or age > 0.56:
            return 0.5, 0.5, 0.0, 0.0
        return xy[0] / 1280.0, 1.0 - xy[1] / 720.0, age * 0.68, 0.27 * energy * (1 - age / 0.56) ** 2


class Art:
    corners = ((0, 1, 2), (0, 2, 3))

    def __init__(self, atlas, camera):
        self.atlas = atlas
        self.camera = camera
        self.light = []
        self.opaque = []

    def quad(self, coords, color, alpha, style, opaque=False, sprite=None, ends=None):
        uv = ((0, 0), (1, 0), (1, 1), (0, 1))
        if sprite:
            u, v, s, t, *_ = self.atlas[sprite]
            uv = (u, v), (s, v), (s, t), (u, t)
        out = self.opaque if opaque else self.light
        vertices = [
            (*point, *uv[i], *color, float(ends[i] if ends is not None else alpha), float(style))
            for i, point in enumerate(coords)
        ]
        out.extend(vertices[0] + vertices[1] + vertices[2] + vertices[0] + vertices[2] + vertices[3])

    def billboard(self, point, w, h, color, alpha, style=0, sprite=None, angle=0, opaque=False):
        right, up = self.camera.right, self.camera.up
        a = (right * cos(angle) + up * sin(angle)) * w / 2
        b = (-right * sin(angle) + up * cos(angle)) * h / 2
        self.quad((point - a - b, point + a - b, point + a + b, point - a + b), color, alpha, style, opaque, sprite)

    def horizontal(self, p, size, color, alpha, style=2, sprite=None, ratio=1.0, opaque=False):
        a = np.array((size / 2, 0.0, 0.0))
        b = np.array((0.0, 0.0, size / 2 * ratio))
        self.quad((p - a - b, p + a - b, p + a + b, p - a + b), color, alpha, style, opaque=opaque, sprite=sprite)

    def streak(self, a, b, width, color, alpha, tail=0.0, style=1):
        side = cross3(b - a, self.camera.eye - a)
        side *= width / max(0.001, float(np.linalg.norm(side)))
        self.quad((a - side, b - side, b + side, a + side), color, alpha, style, ends=(alpha * tail, alpha, alpha, alpha * tail))

    def arc(self, point, angle, t, radius, color, reach=3.6, thickness=0.22, style=6, tilt=0.58):
        """Swept 3D sword-qi ribbon with flowing FBM HDR edge and inner razor core."""
        age = ease(t * 2.75)
        span = reach * (0.38 + age * 0.62)
        end = angle - reach * 0.48 + reach * age
        fade = min(1.0, t * 18.0) * max(0.0, 1.0 - t) ** 0.72
        prev_outer = None
        prev_inner = None
        steps = 26
        for i in range(steps):
            k = i / (steps - 1)
            a = end - span * (1.0 - k)
            base = point + np.array((cos(a) * radius, sin(k * pi) * 0.44 + (k - 0.45) * tilt, sin(a) * radius))
            direction = np.array((cos(a) * 0.36, 0.84, sin(a) * 0.36))
            w_out = (sin(pi * k) ** 0.78) * thickness * 1.45 + 0.015
            w_in = (sin(pi * k) ** 1.1) * thickness * 0.42 + 0.008
            panel_out = base - direction * w_out, base + direction * w_out
            panel_in = base - direction * w_in, base + direction * w_in
            if prev_outer:
                a0 = fade * max(0.0, k - 0.05)
                a1 = fade * k
                self.quad((prev_outer[0], panel_out[0], panel_out[1], prev_outer[1]), color, fade, style, ends=(a0, a1, a1, a0))
                # White-hot inner blade filament for crisp bloom punch
                core_col = (color[0] * 0.7 + 1.4, color[1] * 0.7 + 1.4, color[2] * 0.7 + 1.4)
                self.quad((prev_inner[0], panel_in[0], panel_in[1], prev_inner[1]), core_col, fade * 0.88, 1, ends=(a0 * 0.85, a1, a1, a0 * 0.85))
            prev_outer = panel_out
            prev_inner = panel_in

    def render_step_particles(self, steps, now):
        for s in steps:
            age = (now - s.time) / s.duration
            if not 0.0 <= age < 1.0:
                continue
            pos = s.pos + s.vel * (age * s.duration) + np.array((0.0, -1.6 * (age * s.duration) ** 2, 0.0), dtype="f4")
            sz = s.size * (0.75 + 0.95 * age)
            alpha = (1.0 - age) ** 1.35 * (0.72 if s.additive else 0.56)
            self.billboard(pos, sz, sz * 0.85, s.color, alpha, style=0 if s.additive else 9, opaque=not s.additive)

    def ribbon_batch(self, positions, color, alpha, style):
        count = len(positions)
        if not count:
            return
        data = np.empty((count, 4, 10), dtype="f4")
        data[:, :, :3] = positions
        data[:, :, 3:5] = ((0, 0), (1, 0), (1, 1), (0, 1))
        data[:, :, 5:8] = color
        data[:, :, 8] = np.broadcast_to(np.asarray(alpha).reshape(-1, 1), (count, 4))
        data[:, :, 9] = style
        self.light.extend(data[:, (0, 1, 2, 0, 2, 3)].ravel().tolist())

    def streak_batch(self, a, b, width, color, alpha):
        side = np.cross(b - a, self.camera.eye - a)
        side *= np.broadcast_to(width, (len(a),))[:, None] / np.maximum(0.001, np.linalg.norm(side, axis=1)[:, None])
        self.ribbon_batch(np.stack((a - side, b - side, b + side, a + side), axis=1), color, alpha, 1.0)

    def blade_batch(self, tip, direction, length, width, color, alpha):
        axis = direction / np.maximum(0.001, np.linalg.norm(direction, axis=1)[:, None])
        side = np.cross(axis, self.camera.eye - tip)
        side *= width / np.maximum(0.001, np.linalg.norm(side, axis=1)[:, None])
        base = tip - axis * length
        spine = base + axis * length * 0.25
        self.ribbon_batch(np.stack((tip, base + side, base, spine), axis=1), color, alpha, 1.0)
        self.ribbon_batch(np.stack((tip, spine, base, base - side), axis=1), (1.05, 1.85, 2.05), alpha, 1.0)
        self.streak_batch(base - side * 1.95, base + side * 1.95, width * 0.30, AMBER, alpha)
        self.streak_batch(base - axis * length * 0.24, base, width * 0.32, color, alpha)

    @staticmethod
    @lru_cache(maxsize=128)
    def spark_seeds(seed, count):
        rng = np.random.default_rng(seed)
        azimuth = rng.uniform(0.0, 2 * pi, count)
        return (
            np.column_stack((np.cos(azimuth), np.zeros(count), np.sin(azimuth))),
            rng.uniform(0.6, 2.6, count),
            rng.uniform(0.32, 1.75, count),
            rng.uniform(0.016, 0.044, count),
        )

    def flying_blade(self, tip, direction, length, width, color, alpha):
        shaft = direction / max(0.001, float(np.linalg.norm(direction)))
        across = cross3(shaft, self.camera.eye - tip)
        across *= width / max(0.001, float(np.linalg.norm(across)))
        base = tip - shaft * length
        spine = base + shaft * length * 0.25
        self.quad((tip, base + across, base, spine), color, alpha, 1.0)
        self.quad((tip, spine, base, base - across), (1.1, 1.95, 2.15), alpha, 1.0)
        self.streak(base - across * 1.95, base + across * 1.95, width * 0.30, AMBER, alpha, 1.0)
        self.streak(base - shaft * length * 0.24, base, width * 0.32, color, alpha, 1.0)

    @staticmethod
    @lru_cache(maxsize=3072)
    def drift_seed(gx, gz):
        rng = random.Random(gx * 579 + gz * 8381 + 71)
        return tuple(rng.random() for _ in range(6))

    def ambient(self, world, time, lights, focus, reduced, marker=None, danger=None, lamp_gain=1.0, fast=False):
        fx, _, fz = focus
        night = world.night or (world.index == 3 and lamp_gain > 0.76)
        allowance = 16 if reduced else 44 if fast else 88

        def mote(*args, **kwargs):
            nonlocal allowance
            if allowance <= 0:
                return
            self.billboard(*args, **kwargs)
            allowance -= 1

        sources = {
            0: ((25.2, 21.0, 2.25, "smoke"), (43.9, 24.25, 0.92, "smoke"), (61.5, 11.5, 2.5, "drip"), (57.5, 19.5, 1.9, "drip")),
            3: ((19.8, 24.6, 2.55, "smoke"), (56.0, 15.0, 2.05, "moth")),
            4: ((26.5, 19.0, 1.4, "ember"), (38.2, 33.4, 1.6, "ember"), (55.5, 10.5, 0.45, "spirit"), (46.0, 18.5, 0.35, "mist")),
            6: ((9.4, 5.8, 1.5, "smoke"), (6.8, 8.4, 1.1, "moth"), (15.4, 6.2, 1.3, "moth")),
        }
        for x, z, height, kind in sources.get(world.index, ()):
            if hypot(x - fx, z - fz) > 15:
                continue
            for j in range(2 if reduced else 7):
                t = (time * (0.84 if kind == "drip" else 0.29) + j * 0.153 + x) % 1.0
                p = np.array((x + t * 0.48 + 0.17 * sin(t * 6 + j), world.height(x, z) + height + t * 1.4, z + 0.22 * cos(j)))
                if kind == "drip":
                    p[1] = world.height(x, z) + height * (1.0 - t * t)
                color = {
                    "smoke": (0.68, 0.64, 0.51), "ember": FIRE, "moth": AMBER,
                    "spirit": CYAN, "mist": (0.40, 0.72, 0.81), "drip": (0.51, 0.86, 1.06),
                }[kind]
                size = 0.28 + t * 0.42 if kind in ("smoke", "mist") else 0.09
                mote(p, size, size * (1.65 if kind == "drip" else 0.85), color, 0.34 * sin(pi * t), 0)
        if not reduced:
            for tree in getattr(world, "blossoms", ()):
                if hypot(tree.x - fx, tree.z - fz) > 12:
                    continue
                for j in range(5 if fast else 9):
                    t = (time * 0.23 + j * 0.137 + tree.x * 0.12) % 1.0
                    swirl = t * 5.0 + j * 2.4
                    p = np.array((
                        tree.x + (t - 0.22) * 2.0 + 0.46 * cos(swirl),
                        world.height(tree.x, tree.z) + (0.09 + 0.76 * (1.0 - t)) * tree.size,
                        tree.z + 0.68 * sin(swirl),
                    ))
                    mote(p, 0.096, 0.041 + 0.023 * abs(cos(swirl * 2.0)), (0.98, 0.63, 0.68), min(1.0, t * 9, (1.0 - t) * 7) * 0.82, 3, angle=swirl, opaque=True)
        for i, (x, y, z, _, color, _strength) in enumerate(lights):
            if hypot(x - fx, z - fz) > 13.0:
                continue
            p = np.array((x, y, z))
            flicker = 0.88 + 0.12 * sin(time * 5.3 + i * 13.0)
            mote(p, 0.40, 0.40, color, 0.22 * flicker * lamp_gain, 5, "fx_gold_glow")
            if night and not reduced:
                a = time * 1.7 + i * 2.41
                mote(p + (0.29 * sin(a), 0.12 * cos(2 * a), 0.20 * cos(a)), 0.07, 0.038, AMBER, 0.55, 3, angle=a)
        ox, oz = int(fx // 3) * 3, int(fz // 3) * 3
        for gx in range(ox - 12, ox + 15, 3):
            for gz in range(oz - 9, oz + 15, 3):
                if allowance <= 0:
                    break
                a, b, c, d, e, f = self.drift_seed(gx, gz)
                x, z = gx + 2.8 * a, gz + 2.8 * b
                y = world.height(x, z)
                t = (time * (0.12 if reduced else 0.22) + c) % 1.0
                p = np.array((x + 0.65 * t, y + 0.15 + 2.55 * (1.0 - t), z + 0.47 * sin(t * 5.0 + d)))
                if night or world.index == 1:
                    color = (1.9, 1.45, 0.48) if world.index in (0, 3) else (0.31, 0.88, 1.46)
                    mote(p, 0.095, 0.09, color, 0.15 + 0.50 * sin(time * 1.4 + d * 6) ** 2)
                elif world.index == 0 and e > 0.44:
                    mote(p, 0.18, 0.068, (0.46, 0.60, 0.27), sin(pi * t) * 0.85, 5, "leaf_plant", t * 3 + f, True)
                elif world.index == 4:
                    mote(p, 0.095, 0.046, (0.75, 0.63, 0.43), sin(pi * t) * 0.47, 3, angle=f * 3.0)
                else:
                    mote(p, 0.065, 0.08, (0.68, 0.78, 0.82) if world.index == 2 else (1.26, 0.97, 0.55), sin(pi * t) * 0.37)
        if marker is not None:
            p, tone = marker
            pulse = 0.80 + 0.15 * sin(time * 3.0)
            self.horizontal(p, 0.82, tone, 0.44 * pulse, style=7)
            self.billboard(p + np.array((0.0, 0.95 + 0.1 * sin(time * 2.7), 0.0)), 0.15, 0.15, tone, 0.90, 8, angle=pi / 2.0)
        if danger:
            for p in danger:
                charge = sin((p[0] + p[2]) * 3.0 + time * 6) * 0.5 + 0.5
                self.billboard(p + np.array((0, 0.17 + 0.28 * charge, 0)), 0.22, 0.42, FIRE, 0.34 + charge * 0.24)

    def render_bursts(self, items, now, reduced):
        for f in items:
            t = (now - f.time) / f.duration
            if not 0 <= t < 1:
                continue
            rng = random.Random(f.seed)
            angle = np.arctan2(f.target[2] - f.center[2], f.target[0] - f.center[0])
            s = f.center
            p = f.target
            travel = p - s
            image_angle = np.arctan2(np.dot(travel, self.camera.up), np.dot(travel, self.camera.right))
            brush = min(3, int(t * 4))
            strength = 0.58 if reduced else 1.0

            if f.key in ("scar", "fracture", "scorch"):
                grip = min(1.0, (1.0 - t) * 3.0)
                color = (0.095, 0.065, 0.042) if f.key == "scorch" else (0.18, 0.24, 0.22)
                width = 1.55 if f.key == "fracture" else 1.05
                a = f.seed * 0.007
                dx = np.array((cos(a), 0.0, sin(a))) * width * 0.5
                dz = np.array((-sin(a), 0.0, cos(a))) * width * 0.43
                self.quad((p - dx - dz, p + dx - dz, p + dx + dz, p - dx + dz), color, 0.88 * grip, 5, True, "fx_ink_" + f.key)
                if f.key == "scorch" and t < 0.45 and not reduced:
                    self.billboard(p + (0, t * 2.1 + 0.09, 0), 0.15, 0.26, FIRE, (0.45 - t) * 1.6, 5, "fx_ink_ash")
                continue

            if f.key in ("splash", "dust", "disperse"):
                for j in range(2 if reduced else 4):
                    a = f.seed + j * 1.9
                    pos = p + (cos(a) * 0.36 * t, 0.08 + 0.28 * sin(pi * t), sin(a) * 0.30 * t)
                    stamp = "ash" if f.key == "disperse" else f.key
                    color = (0.36, 0.30, 0.23) if stamp == "dust" else (0.36, 0.68, 0.82) if stamp == "splash" else (0.14, 0.16, 0.18)
                    self.billboard(pos, 0.26 + 0.28 * t, 0.18 + 0.28 * t, color, 0.68 * (1 - t), 5, "fx_ink_" + stamp, a, True)
                continue

            if f.key in ("strike", "cleave", "bite", "shatter", "charge_hit"):
                pulse = ease((t - 0.14) / 0.18) * (1.0 - ease((t - 0.48) / 0.44))
                tone = AMBER if f.key == "shatter" else BLADE if f.key == "strike" else WHITE_FIRE
                style_name = "jade" if f.key == "strike" else "fire"
                tip = s + travel * 0.65 + np.array((0.0, 0.74, 0.0))
                self.billboard(tip, 2.75 if f.key == "shatter" else 2.45, 1.75, tone, pulse * 0.94 * strength, 5, f"fx_{style_name}{brush}", image_angle)
                # Starburst clash flash at impact peak
                if 0.16 < t < 0.56:
                    peak = sin(pi * (t - 0.16) / 0.40)
                    self.billboard(p + np.array((0.0, 0.68, 0.0)), 1.65 + 0.9 * peak, 1.65 + 0.9 * peak, tone, peak * 0.95 * strength, 8, angle=angle)
                if f.key == "shatter":
                    self.horizontal(p, 1.0 + 3.2 * ease(t), AMBER, sin(pi * t) * 0.85, style=7)
                    self.arc(p + np.array((0, 0.52, 0)), angle, t, 1.38, AMBER, reach=4.1, thickness=0.28, style=6)

            elif f.key == "wave":
                launch = ease((t - 0.18) / 0.24)
                tip = s + travel * launch + np.array((0.0, 0.75, 0.0))
                alpha = ease((t - 0.12) / 0.15) * (1.0 - ease((t - 0.54) / 0.36)) * strength
                self.billboard(tip, 3.4, 1.72, (0.58, 1.95, 1.38), alpha, 5, f"fx_jade{brush}", image_angle)
                # Flowing HDR shockwave ribbons flanking the sword wave
                if not reduced and 0.18 < t < 0.76:
                    for j in (-1, 1):
                        wing = np.array((-sin(angle) * j, 0.22, cos(angle) * j))
                        self.streak(s + wing * 0.62 + np.array((0, 0.50, 0)), tip + wing * 0.12, 0.075, BLADE, alpha * 0.92, style=6)

            elif f.key == "hit":
                self.billboard(p + np.array((0.0, 0.42, 0.0)), 1.55 + 1.05 * t, 1.35 + 0.65 * t, (2.25, 1.48, 0.78), (1.0 - t) ** 1.1 * strength, 5, f"fx_burst{brush}", rng.uniform(-0.27, 0.27))
                self.billboard(p + np.array((0.0, 0.54, 0.0)), 1.35 * (1.0 - t * 0.4), 1.35 * (1.0 - t * 0.4), WHITE_FIRE, (1.0 - t) ** 1.5 * strength, 8, angle=f.seed)
                self.horizontal(p + np.array((0.0, 0.08, 0.0)), 0.7 + 2.1 * ease(t), AMBER, (1.0 - t) * 0.65, style=2)

            if f.key in ("strike", "cleave", "bite"):
                tone = AMBER if f.key != "strike" else BLADE
                center = s * 0.38 + p * 0.62 + np.array((0, 0.50, 0))
                # Dual counter-angled HDR sword-qi arcs for dramatic wuxia weight
                self.arc(center, angle, t, 1.24, tone, reach=3.95, thickness=0.25, style=6, tilt=0.62)
                if not reduced:
                    self.arc(center + np.array((0, 0.12, 0)), angle - 0.35, min(1.0, t * 1.15), 1.02, INK_DARK if f.key == "strike" else FIRE, reach=3.1, thickness=0.18, style=1, tilt=-0.45)
                self.billboard(center, 1.95, 1.42, tone, sin(pi * t) * 0.64, 5, "fx_ink_crescent", image_angle)
                self.billboard(center, 1.85, 1.02, tone, sin(pi * t) * 0.55, 5, "fx_slash", angle * 0.38)

            elif f.key == "wave":
                if t > 0.44:
                    wt = (t - 0.44) / 0.56
                    self.arc(p + (0, 0.56, 0), angle + 1.1, wt, 1.42, BLADE, 3.35, 0.26, style=6)
                    self.arc(p + (0, 0.46, 0), angle - 1.0, wt, 1.18, JADE, 2.85, 0.20, style=6, tilt=-0.55)
                    self.billboard(p + (0, 0.62, 0), 2.15, 1.42, CYAN, (1.0 - t) * 1.35, 5, "fx_ink_twin", -image_angle)
                    self.billboard(p + (0, 0.60, 0), 1.8 * (1.0 - wt * 0.5), 1.8 * (1.0 - wt * 0.5), BLADE, (1.0 - wt) * 0.92, 8)
                delta = p - s
                heading = delta / max(0.01, float(np.linalg.norm(delta)))
                side = np.array((-heading[2], 0.0, heading[0]))
                tr = ease((t - 0.18) / 0.24)
                for j in (-2, -1, 0, 1, 2):
                    if reduced and abs(j) == 2:
                        continue
                    dist_k = tr * (1.0 - abs(j) * 0.065)
                    tip = s + delta * dist_k + side * (j * 0.22) + np.array((0.0, 0.54 + 0.16 * abs(j), 0.0))
                    alpha = ease(t / 0.16) * (1.0 - ease((t - 0.48) / 0.38))
                    self.flying_blade(tip, heading, 0.88, 0.078, BLADE if j == 0 else CYAN, alpha)
                if 0.22 < t < 0.72:
                    self.streak(s + np.array((0, 0.49, 0)), s + delta * tr + np.array((0, 0.56, 0)), 0.11, BLADE, sin(pi * (t - 0.22) / 0.50) * 0.88, style=6)

            elif f.key == "palm":
                dist_k = min(1.0, t * 1.65)
                moving = s * (1 - dist_k) + p * dist_k + np.array((0, 0.50, 0))
                self.billboard(moving, 2.35, 1.35, FIRE, sin(pi * t) * 0.95, 5, "fx_slash", angle * 0.55)
                self.arc(moving, angle, t, 1.02, WHITE_FIRE, reach=3.2, thickness=0.25, style=6)
                self.billboard(moving, 1.45, 1.45, WHITE_FIRE, sin(pi * t) * 0.82, 8)

            elif f.key == "sweep":
                radius = 0.18 + 2.55 * ease(t)
                for i in (0, 1, 2, 3):
                    if reduced and i == 3:
                        continue
                    self.arc(s + np.array((0, 0.32 + 0.08 * i, 0)), time_angle(t, i), t, radius * (0.85 + 0.08 * i), BLADE if i % 2 == 0 else JADE, reach=2.95, thickness=0.24, style=6)
                self.horizontal(s + np.array((0, 0.08, 0)), radius * 2.45, CYAN, sin(pi * t) * 0.78, style=7)
                self.horizontal(s + np.array((0, 0.05, 0)), radius * 2.75, BLADE, sin(pi * t) * 0.55, style=2)
                for j in range(4 if reduced else 14):
                    theta = j * 2.1 + t * 5.6
                    mote = s + np.array((cos(theta) * radius, 0.24 + 1.05 * sin(t * pi), sin(theta) * radius))
                    self.billboard(mote, 0.24, 0.11, (0.58, 0.95, 0.48), sin(t * pi), 5, "leaf_plant", theta, True)

            elif f.key in ("dash", "pierce"):
                tint = (0.95, 1.95, 2.35) if f.key == "pierce" else BLADE
                self.streak(s + np.array((0, 0.42, 0)), p + np.array((0, 0.50, 0)), 0.34 if f.key == "pierce" else 0.26, tint, sin(pi * t) * 0.94, style=6)
                self.streak(s + np.array((0, 0.42, 0)), p + np.array((0, 0.50, 0)), 0.10, (2.6, 2.9, 3.2), sin(pi * t) * 0.95, style=1)
                self.arc(p + np.array((0, 0.42, 0)), angle, t, 1.38 if f.key == "pierce" else 1.15, tint, reach=3.6, thickness=0.26, style=6)
                self.billboard(p + np.array((0, 0.56, 0)), 1.9 * sin(pi * t), 1.9 * sin(pi * t), tint, sin(pi * t) * 0.92, 8, angle=angle)

            elif f.key in ("crash", "horn"):
                color = FIRE if f.key == "crash" else AMBER
                self.horizontal(p, 1.1 + 3.8 * ease(t), color, sin(pi * t) * 0.88, style=7 if f.key == "horn" else 2)
                self.billboard(p + np.array((0.0, 0.48, 0.0)), 1.9 + t * 1.2, 1.45 + t * 0.7, color, (1.0 - t) * 0.92, 5, f"fx_burst{brush}", angle)
                self.billboard(p + np.array((0.0, 0.58, 0.0)), 1.7 * (1.0 - t * 0.5), 1.7 * (1.0 - t * 0.5), WHITE_FIRE, (1.0 - t) * 0.85, 8)

            elif f.key in ("rest", "heal", "qi", "stele"):
                color = AMBER if f.key == "heal" else JADE if f.key == "rest" else BLADE
                self.horizontal(s + np.array((0, 0.05, 0)), 1.7 + 2.2 * ease(t), color, sin(pi * t) * 0.78, style=7)
                if f.key == "stele":
                    self.streak(s, s + np.array((0.0, 5.2 * ease(t), 0.0)), 0.42 * sin(pi * t), BLADE, sin(pi * t) * 0.88, style=6)
                for i in range(16):
                    ang = i * pi * 2 / 16 + t * 4.8
                    rad = 0.72 + sin(t * pi) * 0.38
                    a = s + np.array((cos(ang) * rad, 0.25 + t * 1.85, sin(ang) * rad))
                    self.billboard(a, 0.14, 0.26, color, sin(pi * t) * 0.82)

            elif f.key in ("omen", "inferno"):
                if f.key == "inferno" and 0.10 < t < 0.84:
                    it = (t - 0.10) / 0.74
                    self.arc(s * 0.36 + p * 0.64 + (0, 0.58, 0), angle, it, 2.35, WHITE_FIRE, 4.4, 0.34, style=6)
                    self.arc(s * 0.36 + p * 0.64 + (0, 0.42, 0), angle + 0.5, it, 1.85, FIRE, 3.8, 0.26, style=6, tilt=-0.4)
                for center in f.area or (p,):
                    if f.key == "omen":
                        self.horizontal(center, 1.05, FIRE, sin(pi * t) * 0.76, style=7)
                    else:
                        burst = (1.0 - t) * (0.76 + 0.24 * sin(t * 21 + center[0] * 3))
                        self.billboard(center + np.array((0, 0.52, 0)), 1.52, 1.95, WHITE_FIRE, burst * 0.82, 8)
                        self.billboard(center + np.array((0, 0.82 + t * 0.48, 0)), 1.48, 2.15, FIRE, burst * 0.88, 5, "fx_mist", center[2] * 2.0)
                        self.horizontal(center, 2.05 + t * 1.15, AMBER, burst * 0.58, style=7)

            elif f.key == "ultimate":
                self.ultimate(f, s, p, t, reduced)

            elif f.key == "resonance":
                for i in range(3):
                    age = (t - i * 0.16) / 0.68
                    if 0.0 < age < 1.0:
                        self.horizontal(s, 1.0 + age * 13.5, AMBER, (1.0 - age) * 0.62, style=7 if i == 0 else 2)

            # Rich directional spark shower on hits & major slashes
            if f.key in ("hit", "strike", "wave", "shatter", "pierce", "cleave", "inferno"):
                tint = FIRE if f.key in ("inferno", "cleave", "palm", "bite") else AMBER if f.key == "shatter" else BLADE
                fly = ease(t)
                count = 10 if reduced else (32 if f.key in ("hit", "shatter", "inferno") else 18)
                direction, speeds, rises, widths = self.spark_seeds(f.seed, count)
                start = p + direction * (speeds * fly)[:, None]
                start[:, 1] += 0.34 + rises * sin(pi * t)
                end = start + direction * 0.24
                end[:, 1] += 0.04 + 0.18 * t
                self.streak_batch(start, end, widths, tint, ((1.0 - t) ** 1.55) * strength)

    def ultimate(self, f, s, p, t, reduced):
        """《万剑归宗》— Multi-ring rune array, 28 swirling 3D flying swords, heavenly pillar & detonation."""
        ring = p + np.array((0, 0.045, 0))
        swell = ease(t / 0.50)
        # Layered rotating sword-array rune circles
        for j in range(3):
            self.horizontal(ring + np.array((0, j * 0.03, 0)), (j + 1) * 1.68 + swell * 2.2, BLADE if j != 1 else AMBER, sin(pi * t) * (0.68 - j * 0.12), style=7)
        self.horizontal(ring, 3.6 + 3.8 * swell, (2.15, 1.68, 0.72), sin(pi * t) * 0.88, style=5, sprite=f"fx_seal{min(3, int(t * 4))}")

        # Swirling skyward formation of luminous 3D flying swords
        number = 10 if reduced else 28
        i = np.arange(number)
        a = i * (2 * pi / number)
        delay = np.take((0.35, 0.44, 0.52, 0.59), i % 4)
        fdrop = np.clip((t - delay) / 0.12, 0.0, 1.0)
        fall = (fdrop * fdrop * (3.0 - 2.0 * fdrop))[:, None]
        angle = a + t * 3.6 * (1.0 - fall[:, 0])
        radius = (2.85 + (i % 4) * 0.58) * (ease(t / 0.26) * 0.88 + 0.32)
        reference = p + np.column_stack((np.cos(angle) * radius, 2.75 + (i % 5) * 0.48, np.sin(angle) * radius))
        destination = (
            np.asarray(f.area)[i % len(f.area)]
            if f.area
            else p + np.column_stack((np.cos(a) * 2.1, np.zeros(number), np.sin(a) * 2.1))
        )
        emergence = ease(t / 0.25)
        reference = (s + (0.0, 1.45, 0.0)) * (1.0 - emergence) + reference * emergence
        tip = reference * (1.0 - fall) + destination * fall
        opacity = ease(t / 0.16) * (1.0 - ease((t - 0.74) / 0.25))
        axis = reference - destination
        axis /= np.maximum(0.001, np.linalg.norm(axis, axis=1)[:, None])
        bank = ease((t - 0.20) / 0.20)
        axis = axis * bank + np.column_stack((0.18 * np.cos(a), np.ones(number), 0.18 * np.sin(a))) * (1.0 - bank)
        self.blade_batch(tip - axis * 0.36, -axis, 1.48, 0.088, (0.65, 1.55, 2.25), opacity)
        flying = (fall[:, 0] > 0.03) & (fall[:, 0] < 0.97)
        self.streak_batch(reference[flying] * 0.65 + tip[flying] * 0.35, tip[flying], 0.068, BLADE, opacity * 0.92)
        for pos in tip[flying]:
            self.billboard(pos, 0.56, 0.68, CYAN, opacity * 0.52)

        # Giant celestial main sword descending at climax
        if 0.65 <= t < 0.95:
            drop = ease((t - 0.65) / 0.15)
            ctip = p + np.array((0.28 * (1.0 - drop), 5.4 * (1.0 - drop) + 0.07, 0.0))
            self.flying_blade(ctip, np.array((-0.07, -1.0, 0.0)), 3.8, 0.28, (2.65, 2.15, 0.92), 1.0 - ease((t - 0.84) / 0.11))
            self.streak(ctip + np.array((0.0, 3.8, 0.0)), ctip, 0.36, BLADE, (1.0 - ease((t - 0.84) / 0.11)) * 0.75, style=6)

        if t >= 0.55:
            release = (t - 0.55) / 0.45
            # Towering golden-cyan impact light pillar + starburst
            self.streak(p, p + np.array((0.0, 6.2 * (1.0 - release * 0.3), 0.0)), 0.78 * (1.0 - release), BLADE, (1.0 - release) ** 1.3 * 0.88, style=6)
            self.billboard(p + np.array((0, 0.65, 0)), 3.2 * (1.0 - release * 0.35), 2.8 * (1.0 - release * 0.35), WHITE_FIRE, (1 - release) ** 1.4 * 0.92, 8)
            self.horizontal(p, 2.0 + 6.4 * ease(release), BLADE, (1 - release) * 0.95, style=2)
            self.horizontal(p + np.array((0, 0.12, 0)), 1.4 + 4.8 * ease(release), AMBER, (1 - release) * 0.80, style=7)
            if not reduced:
                for j in range(7):
                    ang = j * (2.0 * pi / 7.0) + f.seed * 0.001
                    dst = p + np.array((cos(ang) * ease(release) * 2.55, 0.64 + sin(pi * release) * 0.58, sin(ang) * ease(release) * 2.55))
                    self.billboard(dst, 1.65, 1.25, (2.05, 1.78, 1.02), (1 - release) * 0.85, 5, f"fx_burst{min(3, int(release * 4))}", ang)
        else:
            self.billboard(s + np.array((0, 1.45, 0)), 1.65, 1.65, BLADE, swell * 0.82, 8)


def time_angle(t, i):
    return t * 6.28 + i * 6.28 / 3
