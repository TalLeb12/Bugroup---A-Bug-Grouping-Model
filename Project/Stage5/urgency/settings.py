"""
Which α, β, aggregation and thresholds to use: the calibrated ones from
saved_models/calibration.json if calibrate.py has been run, otherwise config.py.
"""
import json

import config


def load_settings(path=config.CALIBRATION_FILE) -> dict:
    defaults = {"alpha": config.ALPHA, "beta": config.BETA, "rc_aggregation": config.RC_AGGREGATION,
                "thresholds": {"bug": None, "root_cause": None}, "calibrated": False}
    if not path.exists():
        return defaults
    saved = json.loads(path.read_text(encoding="utf-8"))
    return {**defaults, **saved, "calibrated": True}


def describe(settings: dict) -> str:
    source = f"calibrated ({config.CALIBRATION_FILE.name})" if settings["calibrated"] else \
        "not calibrated yet: values from config.py"
    levels = "thresholds from calibration" if settings["thresholds"].get("bug") else \
        f"relative levels (top {config.HIGH_SHARE:.0%} HIGH, next {config.MEDIUM_SHARE:.0%} MEDIUM)"
    return (f"α={settings['alpha']}, β={settings['beta']}, root cause = {settings['rc_aggregation']} "
            f"of its bugs, {levels} - {source}")
