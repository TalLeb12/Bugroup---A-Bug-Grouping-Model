"""
Game rules (slide 15): "a crash is at least HIGH" and the like, from config.GAME_RULES.

A rule can only raise a prediction, never lower it. Whether the rules help is
tested by train.py (scores with and without), not assumed.
"""
import re

import config


def apply_game_rules(texts, predicted_levels):
    """Returns (new levels, which rule fired for each text or None)."""
    new_levels, fired = [], []
    for text, level in zip(texts, predicted_levels):
        text = str(text).lower()
        rule = None
        for words, minimum in config.GAME_RULES:
            if any(re.search(rf"\b{re.escape(w)}\b", text) for w in words) and \
                    config.LEVEL_SCORE[minimum] > config.LEVEL_SCORE[level]:
                level, rule = minimum, f"'{words[0]}' -> at least {config.LEVEL_NAMES[minimum]}"
        new_levels.append(level)
        fired.append(rule)
    return new_levels, fired
