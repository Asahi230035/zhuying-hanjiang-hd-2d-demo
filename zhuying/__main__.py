"""Launch Zhuying Hanjiang (竹影寒江录) via `python -m zhuying`."""
import argparse
from datetime import datetime
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import pygame as pg

from zhuying import __title__
from zhuying.engine.gl_native import GLError
from zhuying.engine.renderer import Renderer
from zhuying.gameplay.game import Game
from zhuying.gameplay.save import load_settings, save_settings
from zhuying.paths import SCREENSHOT_DIR
from zhuying.sound import Sound
from zhuying.ui.hud import UI


def build_parser():
    p = argparse.ArgumentParser(description="竹影寒江录 · HD-2D 武侠战棋 RPG (Native OpenGL 4.1)")
    p.add_argument("--res", default="1280x720", help="16:9 internal render resolution (e.g. 1280x720, 1920x1080)")
    p.add_argument("--mute", action="store_true", help="Start with audio muted")
    p.add_argument("--release", action="store_true", help="Hide F1-F5 debug buffer shortcuts")
    p.add_argument("--capture", type=Path, help="Save a frame after startup and exit")
    p.add_argument("--first-frame", action="store_true", help="Capture the first completed frame with --capture")
    p.add_argument("--quality", choices=("high", "fast"), default=None, help="Override graphics quality preset")
    p.add_argument("--gl-debug", action="store_true", help="Enable PyOpenGL per-call error checking")
    p.add_argument("--fullscreen", action="store_true", help="Start in desktop fullscreen mode")
    return p


def start_window(size, vsync=True, fullscreen=False, hidden=False):
    pg.display.init()
    pg.font.init()
    flags = pg.OPENGL | pg.DOUBLEBUF
    if hidden:
        flags |= pg.HIDDEN
    elif fullscreen:
        flags |= pg.FULLSCREEN
    else:
        flags |= pg.RESIZABLE
    pg.display.gl_set_attribute(pg.GL_CONTEXT_MAJOR_VERSION, 4)
    pg.display.gl_set_attribute(pg.GL_CONTEXT_MINOR_VERSION, 1)
    pg.display.gl_set_attribute(pg.GL_CONTEXT_PROFILE_MASK, pg.GL_CONTEXT_PROFILE_CORE)
    pg.display.gl_set_attribute(pg.GL_DEPTH_SIZE, 24)
    screen = pg.display.get_desktop_sizes()[0]
    if fullscreen:
        dimensions = screen
    else:
        limit = min(1.0, (screen[0] - 88) / size[0], (screen[1] - 95) / size[1])
        dimensions = tuple(max(2, round(x * limit)) for x in size)
    pg.display.set_mode(dimensions, flags, vsync=int(vsync))
    pg.display.set_caption(__title__)
    return dimensions


def take_screenshot(renderer):
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = SCREENSHOT_DIR / f"竹影寒江录-{stamp}.png"
    renderer.capture(path)
    print(path, flush=True)
    return path


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        width, height = map(int, args.res.lower().split("x"))
        if width < 512 or width > 3840 or height < 288 or abs(width / height - 16 / 9) > 0.015:
            raise ValueError()
    except ValueError:
        parser.error("--res needs a 16:9 resolution such as 1280x720")

    cfg = load_settings()
    fullscreen = bool(args.fullscreen)
    windowed_size = start_window((width, height), vsync=True, fullscreen=fullscreen)
    sound = Sound(
        disabled=args.mute or bool(args.capture),
        bgm_volume=cfg["bgm_volume"],
        sfx_volume=cfg["sfx_volume"],
    )
    if cfg["muted"] and not args.mute:
        sound.muted = True
    game = Game(sound)
    game.fast_quality = (args.quality == "fast") if args.quality is not None else cfg["fast_quality"]
    game.reduced = cfg["reduced_motion"]
    game.cast_shadows = cfg["cast_shadows"]
    game.global_light = cfg["global_light"]

    renderer = Renderer(game.camera, (width, height), gl_debug=args.gl_debug)
    ui = UI()
    clock = pg.time.Clock()
    print(f"Native OpenGL {renderer.ctx.info['GL_VERSION']} / {renderer.ctx.info['GL_RENDERER']}", flush=True)
    captured = False
    fps_smooth = 60.0
    frame_ms_smooth = 16.6

    try:
        while not game.request_quit:
            t_frame = time.perf_counter()
            dt = min(0.075, clock.tick(60) / 1000.0)
            for event in pg.event.get():
                if event.type == pg.QUIT:
                    game.request_quit = True
                elif event.type in (pg.WINDOWSIZECHANGED, pg.VIDEORESIZE):
                    renderer.set_window(pg.display.get_window_size())
                elif event.type == pg.KEYDOWN:
                    if event.key == pg.K_F12:
                        captured = True
                    elif event.key == pg.K_F11 or (event.key == pg.K_RETURN and (event.mod & pg.KMOD_ALT)):
                        fullscreen = not fullscreen
                        if fullscreen:
                            windowed_size = pg.display.get_window_size()
                            pg.display.set_mode(pg.display.get_desktop_sizes()[0], pg.OPENGL | pg.DOUBLEBUF | pg.FULLSCREEN, vsync=1)
                        else:
                            pg.display.set_mode(windowed_size, pg.OPENGL | pg.DOUBLEBUF | pg.RESIZABLE, vsync=1)
                        renderer.set_window(pg.display.get_window_size())
                        game.toast_for("全屏模式" if fullscreen else "窗口模式", seconds=1.2)
                    elif event.key == pg.K_F9:
                        game.command("quality")
                    elif event.key == pg.K_F3:
                        game.show_perf_hud = not game.show_perf_hud
                        game.toast_for("图形学管线观测 HUD 开" if game.show_perf_hud else "图形学管线观测 HUD 关", "jade", 1.5)
                    elif event.key == pg.K_m:
                        game.command("mute")
                    elif event.key == pg.K_v:
                        game.command("motion")
                    elif event.key == pg.K_F8:
                        game.cast_shadows = not game.cast_shadows
                        game.toast_for("物体投影 开" if game.cast_shadows else "物体投影 关", seconds=1.4)
                        save_settings(game)
                    elif event.key == pg.K_F7:
                        game.global_light = not game.global_light
                        game.toast_for("间接光 开" if game.global_light else "间接光 关", seconds=1.4)
                        save_settings(game)
                    elif event.key == pg.K_F6:
                        game.debug = 0 if game.debug == 5 else 5
                    elif not (args.release or getattr(sys, "frozen", False)) and event.key == pg.K_F4:
                        game.debug = (game.debug + 1) % 6
                    elif not (args.release or getattr(sys, "frozen", False)) and event.key in (pg.K_F1, pg.K_F2, pg.K_F5):
                        game.debug = {pg.K_F1: 0, pg.K_F2: 1, pg.K_F5: 4}[event.key]
                    else:
                        game.key(event.key)
                elif event.type == pg.MOUSEMOTION and game.state == "battle":
                    mouse = renderer.unscale(event.pos)
                    if not ui.click(mouse):
                        game.select_mouse(mouse)
                elif event.type == pg.MOUSEBUTTONDOWN:
                    if event.button == 1:
                        mouse = renderer.unscale(event.pos)
                        command = ui.click(mouse)
                        if command:
                            game.command(command)
                        elif game.select_mouse(mouse):
                            game.confirm_battle()
                    elif event.button == 3 and game.state == "battle":
                        game.cancel()
            game.update(dt, pg.key.get_pressed())
            renderer.render(game)
            frame_ms = (time.perf_counter() - t_frame) * 1000.0
            frame_ms_smooth = frame_ms_smooth * 0.9 + frame_ms * 0.1
            fps_now = clock.get_fps() or (1000.0 / max(0.1, frame_ms_smooth))
            fps_smooth = fps_smooth * 0.9 + fps_now * 0.1
            game.render_stats["fps"] = fps_smooth
            game.render_stats["frame_ms"] = frame_ms_smooth
            renderer.present(ui.draw(game, renderer.unscale(pg.mouse.get_pos())))
            if captured:
                take_screenshot(renderer)
                game.toast_for("截图已保存到 图片 / 竹影寒江录", "jade", 2.8)
                captured = False
            if args.capture and (args.first_frame or game.time > 0.48):
                renderer.capture(args.capture)
                break
            pg.display.flip()
    finally:
        save_settings(game)
        renderer.release()
        pg.quit()
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (pg.error, GLError) as error:
        print(f"竹影寒江录启动失败: {error}", file=sys.stderr)
        raise
