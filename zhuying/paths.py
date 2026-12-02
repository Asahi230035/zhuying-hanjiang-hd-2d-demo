"""Unified resource, save, and screenshot paths for Zhuying Hanjiang."""
from pathlib import Path
import sys

ROOT = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
ASSETS = ROOT / "assets"
MODELS = ASSETS / "models"
SHADERS = ROOT / "shaders"
DATA = ROOT / "data"

USER_DATA_DIR = Path.home() / ".zhuying_hanjiang"
SAVE_DIR = USER_DATA_DIR / "saves"
SETTINGS_FILE = USER_DATA_DIR / "settings.json"
SCREENSHOT_DIR = Path.home() / "Pictures" / "竹影寒江录"
