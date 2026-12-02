"""JSON save/load persistence and user settings storage."""
from datetime import datetime
import json
from pathlib import Path

import numpy as np

from zhuying.gameplay.battle import Supplies
from zhuying.paths import SAVE_DIR, SETTINGS_FILE
from zhuying.world.maps import ALL_WORLDS

SAVE_VERSION = 1


def _slot_path(slot="slot1"):
    return SAVE_DIR / f"{slot}.json"


def has_save(slot="slot1"):
    return _slot_path(slot).exists() or _slot_path("autosave").exists()


def latest_save_slot():
    candidates = [p for p in (_slot_path("slot1"), _slot_path("autosave")) if p.exists()]
    if not candidates:
        return None
    best = max(candidates, key=lambda p: p.stat().st_mtime)
    return best.stem


def save_game(game, slot="slot1"):
    """Persist current exploration progress to a JSON slot."""
    if game.state in ("title", "ending") or game.battle is not None:
        return False
    # If currently on the regional road map, store the last concrete map & start position
    dep_idx = game.departure[0] if getattr(game, "departure", None) else 0
    map_index = game.index if game.index in ALL_WORLDS else dep_idx
    pos = [float(game.pos[0]), float(game.pos[1])] if game.index in ALL_WORLDS else list(ALL_WORLDS[map_index].start)
    payload = {
        "version": SAVE_VERSION,
        "saved_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "map_name": ALL_WORLDS[map_index].name,
        "index": int(map_index),
        "pos": pos,
        "dir8": int(game.dir8),
        "north_bank": bool(game.north_bank),
        "dusk": float(game.dusk),
        "forced_night": game.forced_night,
        "visited": sorted(int(v) for v in game.visited),
        "cleared": sorted(game.cleared),
        "used": sorted(game.used),
        "road_cleared": sorted(game.road_cleared),
        "supplies": {
            "hp": int(game.supplies.hp),
            "qi": int(game.supplies.qi),
            "spirit": int(game.supplies.spirit),
            "heals": int(game.supplies.heals),
            "pills": int(game.supplies.pills),
            "learned": bool(game.supplies.learned),
            "clues": sorted(game.supplies.clues),
            "xinfa": str(game.supplies.xinfa),
            "xinfa_unlocked": sorted(game.supplies.xinfa_unlocked),
            "skills_unlocked": sorted(game.supplies.skills_unlocked),
        },
    }
    try:
        SAVE_DIR.mkdir(parents=True, exist_ok=True)
        tmp = _slot_path(slot).with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(_slot_path(slot))
        return True
    except OSError:
        return False


def save_summary(slot="slot1"):
    path = _slot_path(slot)
    if not path.exists():
        path = _slot_path("autosave")
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return f"{data.get('map_name', '听竹湖')} · {data.get('saved_at', '')}"
    except (OSError, ValueError):
        return None


def load_game(game, slot=None):
    """Restore progress from the given or latest available save slot."""
    chosen = slot or latest_save_slot()
    if not chosen:
        return False
    path = _slot_path(chosen)
    if not path.exists():
        return False
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        legacy = {1: 4, 2: 0, 7: 6}
        map_index = legacy.get(int(data["index"]), int(data["index"]))
        if map_index not in ALL_WORLDS:
            return False
    except (OSError, ValueError, KeyError):
        return False

    game.reset()
    game.index = map_index
    px, pz = data.get("pos", ALL_WORLDS[map_index].start)
    game.pos = np.array((float(px), float(pz)), dtype="f4")
    game.y = game.world.height(*game.pos)
    game.dir8 = int(data.get("dir8", 6)) % 8
    game.north_bank = bool(data.get("north_bank", False))
    game.dusk = float(data.get("dusk", 0.0))
    game.forced_night = data.get("forced_night", None)
    game.visited = {int(v) for v in data.get("visited", [0])} | {map_index}
    game.cleared = set(data.get("cleared", []))
    game.used = set(data.get("used", []))
    game.road_cleared = set(data.get("road_cleared", []))

    sup = data.get("supplies", {})
    game.supplies = Supplies(
        hp=int(sup.get("hp", 300)),
        qi=int(sup.get("qi", 100)),
        spirit=int(sup.get("spirit", 22)),
        heals=int(sup.get("heals", 2)),
        pills=int(sup.get("pills", 1)),
        learned=bool(sup.get("learned", False)),
        clues=set(sup.get("clues", [])),
        xinfa=str(sup.get("xinfa", "bamboo")),
        xinfa_unlocked=set(sup.get("xinfa_unlocked", ["bamboo"])) or {"bamboo"},
        skills_unlocked=set(sup.get("skills_unlocked", [])),
    )
    game.state = "explore"
    game.paused = False
    game.battle = None
    game.story = []
    game.camera.update(
        game.exploration_focus(),
        1.0,
        snap=True,
        harbor=game.index == 3,
        indoor=getattr(game.world, "indoor", False),
    )
    game.region = ("继续江湖", game.world.name, game.time + 2.6)
    return True


def load_settings():
    defaults = {
        "fast_quality": False,
        "reduced_motion": False,
        "muted": False,
        "bgm_volume": 1.0,
        "sfx_volume": 1.0,
        "cast_shadows": True,
        "global_light": True,
    }
    if not SETTINGS_FILE.exists():
        return defaults
    try:
        saved = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
        defaults.update({k: saved[k] for k in defaults if k in saved})
    except (OSError, ValueError):
        pass
    return defaults


def save_settings(game):
    data = {
        "fast_quality": bool(game.fast_quality),
        "reduced_motion": bool(game.reduced),
        "muted": bool(game.audio.muted),
        "bgm_volume": round(float(game.audio.bgm_volume), 2),
        "sfx_volume": round(float(game.audio.sfx_volume), 2),
        "cast_shadows": bool(game.cast_shadows),
        "global_light": bool(game.global_light),
    }
    try:
        SETTINGS_FILE.parent.mkdir(parents=True, exist_ok=True)
        SETTINGS_FILE.write_text(json.dumps(data, indent=2), encoding="utf-8")
    except OSError:
        pass
