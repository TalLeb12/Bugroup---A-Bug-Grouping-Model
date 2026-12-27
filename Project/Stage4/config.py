"""
All the settings for Stage 4 in one place.
Change values here instead of hunting through the code.
"""
from pathlib import Path

PROJECT_DIR = Path(__file__).parent
DATA_DIR = PROJECT_DIR / "data"
MODELS_DIR = PROJECT_DIR / "saved_models"
RESULTS_DIR = PROJECT_DIR / "results"

# ---------------------------------------------------------------- Input from Stage 3
# Stage 4 finds Stage 3's root-cause list on its own. It looks here first...
STAGE3_RESULTS = PROJECT_DIR.parent / "Stage3" / "results" / "root_causes.json"
# ...and if that file is missing, it searches every folder next to this one for a
# `results/*.json` written by stage3_root_cause.py and takes the newest.
# The bugs' report texts come from the Stage 2 file that Stage 3 was run on.

# ---------------------------------------------------------------- Severity levels (slide 15)
LEVELS = ["low", "medium", "high", "very_high"]
LEVEL_NAMES = {"low": "LOW", "medium": "MEDIUM", "high": "HIGH", "very_high": "VERY HIGH"}
LEVEL_SCORE = {"low": 1, "medium": 2, "high": 3, "very_high": 4}   # S in the proposal

# Bugzilla's labels mapped to our 4 levels (proposal: initial mapping).
# Rows labeled with anything not listed here (e.g. "enhancement") are skipped.
BUGZILLA_MAPPING = {
    "blocker": "very_high", "critical": "very_high",
    "major": "high",
    "normal": "medium",
    "minor": "low", "trivial": "low",
}

# ---------------------------------------------------------------- Training data
# Every .csv file in this folder is used for training. Drop your own files here:
# a text column (text / summary / description) and a severity column, with either
# our 4 levels or Bugzilla's labels. See README, section 4.
TRAINING_DATA_DIR = DATA_DIR / "severity"

# Bugzilla dumps are huge and mostly "normal". Keep at most this many rows per
# level, so training is fast and the model does not just learn "always medium".
MAX_ROWS_PER_LEVEL = 5000

# Train / validation / test split (proposal: 70 / 15 / 15)
VAL_FRACTION = 0.15
TEST_FRACTION = 0.15
RANDOM_SEED = 42

# Transformer settings (English only, as in Stage 1A).
TRANSFORMER_NAME = "roberta-base"
TRANSFORMER_EPOCHS = 8
TRANSFORMER_BATCH_SIZE = 16
TRANSFORMER_LEARNING_RATE = 2e-5
TRANSFORMER_MAX_LENGTH = 128

# Below this confidence a bug's severity is marked "uncertain" (proposal: "not
# enough information: low confidence"). It still gets a level; a developer checks it.
CONFIDENCE_THRESHOLD = 0.50

# ---------------------------------------------------------------- Game rules (slide 15)
# Rules like "a crash is at least HIGH". The proposal says they must be TESTED,
# not assumed: train.py scores every model with and without them. Turn them on
# here only if they helped on validation.
USE_GAME_RULES = False
GAME_RULES = [
    # (words that trigger the rule, the lowest level the bug can get)
    (["crash", "crashes", "crashed", "ctd", "closes to desktop"], "high"),
    (["save is gone", "save file", "corrupt", "lost my progress", "lost all progress", "progress is gone"], "high"),
    (["can't progress", "cannot progress", "can't continue", "softlock", "soft lock", "hard lock"], "high"),
    (["charged", "money taken", "payment", "purchase"], "high"),
]

# ---------------------------------------------------------------- Root-cause severity (slide 15)
# A root cause's severity = the plain average severity of the bugs under it.
# Report counts play no part: how many players reported a bug says how urgent it
# is, not how severe, so counts are used only in Stage 5 (urgency).
# The score (1-4) is rounded to the nearest level (a .5 tie goes up).

# ---------------------------------------------------------------- Output
# Severities you set by hand (bug_id,severity). They are kept as they are
# ("if a bug already has a severity, we keep it").
OVERRIDES_FILE = DATA_DIR / "severity_overrides.csv"
OUTPUT_FILE = RESULTS_DIR / "severity.json"
