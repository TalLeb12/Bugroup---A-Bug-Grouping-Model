"""
All the settings for Stage 3 in one place.
Change values here instead of hunting through the code.
"""
from pathlib import Path

PROJECT_DIR = Path(__file__).parent
MODELS_DIR = PROJECT_DIR / "saved_models"    # one folder per game and LLM: <game>-<backend>
RESULTS_DIR = PROJECT_DIR / "results"
CACHE_DIR = PROJECT_DIR / "cache"

# ---------------------------------------------------------------- Input from Stage 2
# Stage 3 finds Stage 2's bug store on its own. It looks here first...
STAGE2_RESULTS = PROJECT_DIR.parent / "Stage2" / "results" / "bugs.json"
# ...and if that file is missing, it searches every folder next to this one for a
# `results/*.json` bug store written by stage2_merge.py and takes the newest.

# ---------------------------------------------------------------- Synthetic data (for training)
# Made by Stage3_SyntheticData. Found the same way: here first, then any
# `data/synthetic/dataset.jsonl` in the folders next to this one.
SYNTHETIC_DIR = PROJECT_DIR.parent / "Stage3_SyntheticData" / "data" / "synthetic"

# Stage 3 is trained for ONE game at a time (the game you are getting reports about).
# Training gives it that game's LIST OF ROOT CAUSES (the catalog). Stage 3 then works
# as a classifier: each bug is put under the root causes in the list it belongs to,
# or under Unknown if none fits.
#
# Because every root cause must be known, the game's bugs are split BY BUG, and every
# root cause has bugs in train (the worked examples), validation and test:
VAL_FRACTION = 0.15
TEST_FRACTION = 0.15
# Bugs of a root cause that has fewer than this many single-cause bugs all go to train,
# so the LLM sees at least one example of it.
MIN_BUGS_TO_SPLIT_A_CAUSE = 3

# How many solved examples from the TRAIN part go into the LLM's instructions.
# A mix of kinds teaches it all three answers: one cause, two causes, and Unknown.
FEW_SHOT_EXAMPLES = {"single": 3, "multi": 1, "standalone": 2}

RANDOM_SEED = 42

# ---------------------------------------------------------------- The classifier
# A bug can belong to more than one root cause (two faults together). At most this many.
MAX_CAUSES_PER_BUG = 2

# The LLM gives a confidence for every root cause it picks. Picks below MIN_CONFIDENCE are
# dropped; a bug with no pick left is Unknown. train.py chooses the value on validation.
CONFIDENCE_LEVELS = ["low", "medium", "high"]
MIN_CONFIDENCE = "medium"   # starting value
MIN_CONFIDENCE_GRID = ["low", "medium", "high"]

# A game with a long catalog: only the SHORTLIST_SIZE root causes closest to the bug
# (cosine on embeddings) are shown to the LLM, to keep the prompt short. With a
# catalog this size or smaller, the LLM always sees the whole list.
SHORTLIST_SIZE = 15

# How many reports per bug, and example bugs per root cause, the LLM is shown.
REPORTS_SHOWN_PER_BUG = 3
EXAMPLE_BUGS_PER_CAUSE = 2   # train bugs listed under each root cause in the catalog

# ---------------------------------------------------------------- Embeddings
# "bge" = BGE-M3 (proposal, slide 19), "tfidf" = no download, no GPU.
EMBEDDER = "bge"
EMBEDDING_NAME = "BAAI/bge-m3"

# ---------------------------------------------------------------- Baselines
# 1. Nearest root cause: each bug goes to the catalog root cause whose description is
#    closest (cosine), or Unknown below a similarity threshold. No LLM.
NEAREST_SIMILARITY_GRID = {
    "bge": [0.30, 0.40, 0.50, 0.60, 0.70],
    "tfidf": [0.02, 0.05, 0.10, 0.20, 0.30],
}
# 2. Plain clustering on the bugs' embeddings (the proposal's baseline, slide 14).
#    It makes groups, not classes, so only the pairwise scores apply to it.
CLUSTER_DISTANCE_GRID = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]

# ---------------------------------------------------------------- LLM
# Which LLM to use: "ollama" (local), "claude" or "openai".
# Proposal rule: NOT the model that generated the synthetic data (claude-sonnet by default).
LLM_BACKEND = "ollama"

LLM_MODELS = {
    "ollama": "qwen2.5:7b",
    "claude": "claude-haiku-5-5",
    "openai": "gpt-4o-mini",
}
OLLAMA_URL = "http://localhost:11434"

# How many times to ask the LLM again if it returns broken JSON.
LLM_MAX_RETRIES = 2
LLM_MAX_TOKENS = 2048

# Every LLM answer is saved here, so asking the same question again is free
# (train.py asks the same questions for every setting it tries).
LLM_CACHE = CACHE_DIR / "llm_cache.jsonl"

# ---------------------------------------------------------------- Output
# The root-cause store: every root cause of the catalog with the bugs put under it, and
# the Unknown bugs. Each run adds the new Stage 2 bugs to it; use --fresh to start over.
ROOT_CAUSE_STORE = RESULTS_DIR / "root_causes.json"
