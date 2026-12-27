"""
Baseline from the proposal (slide 20): a hand-written keyword rule. No training.

The first level whose words appear in the text wins, checked from the most severe
down. No word found -> MEDIUM, with low confidence (it is only a default).
"""
import re

import numpy as np

import config
from .base import SeverityClassifier

KEYWORDS = {
    "very_high": ["crash on launch", "won't launch", "can't play", "cannot play", "unplayable", "corrupt",
                  "save is gone", "lost all", "lost my", "wiped", "deleted", "can't progress", "cannot progress",
                  "can't be finished", "can't be completed", "softlock", "hard lock", "charged", "money taken",
                  "black screen"],
    "high": ["crash", "crashes", "freeze", "freezes", "disconnect", "stuck", "can't", "cannot", "doesn't work",
             "don't work", "not working", "never", "invincible", "fps", "lag"],
    "low": ["typo", "spelling", "misspelled", "texture", "flicker", "clips", "clipping", "floating", "pixel",
            "blurry", "icon", "font", "aligned", "seam", "slightly", "a little", "a bit"],
}


def _contains(text, words):
    return any(re.search(rf"\b{re.escape(w)}\b", text) for w in words)


class RulesClassifier(SeverityClassifier):
    model_type = "rules"

    def fit(self, texts, labels, val_texts=None, val_labels=None):
        return self   # hand-written: nothing to learn

    def predict_proba(self, texts):
        probs = []
        for text in texts:
            text = str(text).lower()
            row = np.zeros(len(config.LEVELS))
            level = next((lvl for lvl in ["very_high", "high", "low"] if _contains(text, KEYWORDS[lvl])), None)
            if level:
                row[config.LEVELS.index(level)] = 1.0
            else:
                row[:] = 0.6 / (len(config.LEVELS) - 1)
                row[config.LEVELS.index("medium")] = 0.4   # a default, not a finding -> uncertain
            probs.append(row)
        return np.array(probs)

    def save(self, folder):
        pass   # nothing to save; the rules are in this file

    @classmethod
    def load(cls, folder):
        return cls()
