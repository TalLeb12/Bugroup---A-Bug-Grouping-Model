"""Finding Stage 4's output without being told where it is."""
import json
from pathlib import Path

import config


def _is_stage4_output(path: Path) -> bool:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, OSError):
        return False
    return (isinstance(data, dict) and {"root_causes", "unknown", "bugs"} <= set(data)
            and all("severity" in b for b in data["bugs"]))


def find_stage4_results() -> Path:
    """Stage 4's results/severity.json; otherwise the newest Stage 4 output next to this project."""
    candidates = [config.STAGE4_RESULTS] if config.STAGE4_RESULTS.exists() else []
    candidates += [p for p in config.PROJECT_DIR.parent.glob("*/results/*.json")
                   if config.PROJECT_DIR.resolve() not in p.resolve().parents]
    candidates = [p for p in dict.fromkeys(candidates) if _is_stage4_output(p)]
    if not candidates:
        raise FileNotFoundError(f"No Stage 4 results found. Expected {config.STAGE4_RESULTS}\n"
                                f"Run Stage 4 first (python stage4_severity.py), or pass --input.")
    return max(candidates, key=lambda p: p.stat().st_mtime)
