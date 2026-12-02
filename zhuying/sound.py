"""Music transitions between scene soundtracks and synthesized sound effects."""
import numpy as np
import pygame as pg

from zhuying.paths import ASSETS


class Sound:
    def __init__(self, disabled=False, bgm_volume=1.0, sfx_volume=1.0):
        self.muted = disabled
        self.bgm_volume = max(0.0, min(1.0, float(bgm_volume)))
        self.sfx_volume = max(0.0, min(1.0, float(sfx_volume)))
        self.current = None
        self.gain = 0.0
        self.effects = {}
        self.available = False
        if disabled:
            return
        try:
            pg.mixer.init(frequency=44100, size=-16, channels=2, buffer=512)
        except pg.error:
            return
        self.available = True
        rng = np.random.default_rng(21)
        specs = [
            ("tap", 0.08, 0.12),
            ("step", 0.19, 0.12),
            ("bell", 1.25, 0.18),
            ("foot_stone", 0.11, 0.10),
            ("foot_wood", 0.14, 0.11),
            ("foot_water", 0.16, 0.09),
            ("foot_soil", 0.12, 0.08),
            ("swing", 0.29, 0.23),
            ("slash", 0.36, 0.26),
            ("charge", 0.66, 0.15),
            ("big", 0.73, 0.31),
        ]
        for name, length, gain in specs:
            t = np.linspace(0.0, length, round(44100 * length), endpoint=False)
            n = rng.uniform(-1.0, 1.0, len(t))
            if name == "bell":
                wave = (
                    np.sin(2 * np.pi * 538 * t)
                    + 0.53 * np.sin(2 * np.pi * 1148 * t)
                    + 0.31 * np.sin(2 * np.pi * 1681 * t)
                )
                envelope = (1.0 - np.exp(-t * 142)) * np.exp(-t * 4.8)
            elif name == "tap":
                wave = np.sin(2 * np.pi * 480 * t) + 0.4 * np.sin(2 * np.pi * 660 * t)
                envelope = (1.0 - np.exp(-t * 140)) * np.exp(-t * 57)
            elif name.startswith("foot_"):
                pitch = {"foot_stone": 270, "foot_wood": 145, "foot_water": 790, "foot_soil": 60}[name]
                wave = np.sin(2 * np.pi * pitch * t) * np.exp(-t * 45) + n * (0.34 if name == "foot_wood" else 0.65)
                if name == "foot_water":
                    wave += 0.31 * np.sin(2 * np.pi * (490 * t + 1500 * t * t))
                envelope = (1.0 - np.exp(-t * 360)) * np.exp(-t * 35)
            elif name == "charge":
                wave = np.sin(2 * np.pi * (167 * t + 240 * t * t)) + 0.34 * np.sin(2 * np.pi * (340 * t + 520 * t * t))
                envelope = np.sin(np.pi * t / length) ** 1.7
            else:
                base = {"step": 85, "swing": 320, "slash": 193, "big": 62}[name]
                wave = n * (0.41 if name != "big" else 0.49) + np.sin(2 * np.pi * (base * t + 210 * t * t))
                envelope = (1.0 - np.exp(-t * 84)) * np.exp(-t * (20 if name != "big" else 7))
            modulated = np.clip(wave * envelope * gain, -1.0, 1.0)
            pcm = (np.column_stack((modulated, modulated)) * 32767).astype("int16")
            self.effects[name] = pg.sndarray.make_sound(pcm)

    def set_track(self, key, delta, quiet=False):
        if not self.available:
            return
        base_target = 0.0 if self.muted else (0.13 if quiet else 0.42)
        target = base_target * self.bgm_volume
        if key != self.current:
            self.gain = max(0.0, self.gain - delta * 2.0)
            if self.gain <= 0.001:
                track_path = ASSETS / "audio" / f"bgm_{key}.mp3"
                if track_path.exists():
                    pg.mixer.music.load(str(track_path))
                    pg.mixer.music.set_volume(0.0)
                    pg.mixer.music.play(-1, fade_ms=75)
                    self.current = key
        else:
            self.gain += max(-delta, min(delta, target - self.gain))
        pg.mixer.music.set_volume(max(0.0, min(1.0, self.gain)))

    def play(self, name):
        if self.available and not self.muted and name in self.effects:
            snd = self.effects[name]
            snd.set_volume(self.sfx_volume)
            snd.play()
