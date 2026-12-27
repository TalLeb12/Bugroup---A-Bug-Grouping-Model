"""
All the settings for Stage 3 in one place.
Change values here instead of hunting through the code.
"""
from pathlib import Path

PROJECT_DIR = Path(__file__).parent
DATA_DIR = PROJECT_DIR / "data"
RESULTS_DIR = PROJECT_DIR / "results"

# ---------------------------------------------------------------- Synthetic data
# One free-text description of a game per .txt file. The file name is the game's id.
GAMES_DIR = DATA_DIR / "games"
# Everything the pipeline writes: one folder per game, plus the combined dataset.
SYNTHETIC_DIR = DATA_DIR / "synthetic"

# How much to generate per game.
ROOT_CAUSES_PER_GAME = 20
BUGS_PER_ROOT_CAUSE = 10        # bugs caused by one root cause
MULTI_CAUSE_BUGS = 30           # bugs caused by two root causes together (slide 13)
STANDALONE_BUGS = 20            # one-off bugs with no root cause -> Stage 3 should say Unknown
REPORTS_PER_BUG = (1, 5)       # each bug gets between 1 and 3 player reports

# Every report is written in one of these player voices, picked at random, so
# the model learns the bug and not one writing style (slide 18: style bias).
PERSONAS = [
    "casual player, short, lowercase, little punctuation",
    "detailed player who lists exactly what they did, step by step",
    "angry player, exaggerates, uses caps and exclamation marks",
    "non-native English speaker, simple words, small grammar mistakes",
    "experienced gamer who uses gaming slang (fps, softlock, clipping, CTD)",
    "confused player who is not sure what happened but describes what they saw",
    "speedrunner who mentions exact spots and timings",
    "polite player writing a careful bug report on a forum",
]

# Quality control (slide 18).
QUALITY_CHECK = True               # an LLM checks every bug (False = skip, saves calls)
NEAR_DUPLICATE_THRESHOLD = 0.85    # reports more similar than this (TF-IDF cosine) to
                                   # another bug's report are dropped as near-identical
REVIEW_SAMPLE_SIZE = 20            # bugs per game written to a CSV for checking by hand

# No train / validation / test split here: Stage 3 trains on one game and splits it by
# root cause itself. The seed only fixes the random choices (voices, report counts).
RANDOM_SEED = 42

# ---------------------------------------------------------------- LLMs
# Proposal rule: the model that GENERATES the data must not be the model that is
# EVALUATED on it. Use a different model here than the one Stage 3 will use.
GENERATOR_BACKEND = "claude"       # writes root causes, bugs and reports
CHECKER_BACKEND = "ollama"         # quality check, ideally a different model from the generator

LLM_MODELS = {
    "ollama": "qwen2.5:7b",
    "claude": "claude-sonnet-5-5",
    "openai": "gpt-4o",
}
OLLAMA_URL = "http://localhost:11434"

GENERATOR_TEMPERATURE = 0.8        # some variety in the generated bugs
CHECKER_TEMPERATURE = 0.0          # the check should be repeatable
LLM_MAX_TOKENS = 8192              # generated batches are long
LLM_MAX_RETRIES = 2                # ask again if the LLM returns broken JSON
