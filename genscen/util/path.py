from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent.parent
RES_DIR = BASE_DIR / "results"
GEN_DIR = RES_DIR / "scenarios_generated"
INFO_DIR = RES_DIR / "scenarios_with_parsed"

GEN_DIR.mkdir(parents=True, exist_ok=True)
INFO_DIR.mkdir(parents=True, exist_ok=True)
