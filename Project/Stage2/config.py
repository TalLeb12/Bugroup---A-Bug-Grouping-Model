"""
All the settings for Stage 2 in one place.
Change values here instead of hunting through the code.
"""
from pathlib import Path

PROJECT_DIR = Path(__file__).parent
DATA_DIR = PROJECT_DIR / "data"
MODELS_DIR = PROJECT_DIR / "saved_models"
RESULTS_DIR = PROJECT_DIR / "results"

# ---------------------------------------------------------------- Input from Stage 1
# Stage 2 finds Stage 1's output on its own. It looks here first...
STAGE1_DIR = PROJECT_DIR.parent / "Stage1"
STAGE1_RESULTS = STAGE1_DIR / "results" / "triage_results.json"
# ...and if that file is missing, it searches every folder next to this one for a
# `results/*.json` file written by stage1_triage.py and takes the newest.

# ---------------------------------------------------------------- Stage 2A
# Reports grouped by bug: one line per report, with `bug_id`, `report` and
# `structured` (the Stage 1B JSON). Reports with the same bug_id are duplicates.
EMBEDDER_DATA = DATA_DIR / "bug_reports.jsonl"

# Train / validation / test split (proposal: 70 / 15 / 15).
# The split is by bug, so the same bug never appears in both training and test.
VAL_FRACTION = 0.15
TEST_FRACTION = 0.15
RANDOM_SEED = 42

# Embedding model (proposal: BGE-M3). It needs ~12 GB of GPU memory to fine-tune.
# On a smaller GPU use "BAAI/bge-small-en-v1.5" or "intfloat/multilingual-e5-base".
EMBEDDING_NAME = "BAAI/bge-m3"
EMBEDDING_EPOCHS = 3            # 0 = use the model as downloaded, no fine-tuning
EMBEDDING_BATCH_SIZE = 16
EMBEDDING_LEARNING_RATE = 2e-5
EMBEDDING_MAX_LENGTH = 128
EMBEDDING_TEMPERATURE = 0.05    # contrastive-loss temperature (smaller = sharper)

# Which fields of the structured report go into the vector. `frequency` is left
# out on purpose: "happened once" vs "every time" does not make it a different bug.
EMBED_FIELDS = ["what_happened", "location", "steps"]

# Candidate retrieval: how many nearest bugs to look at for each new report.
# Proposal: choose k from 5, 10, 20 on the validation set (train.py prints Recall@k).
CANDIDATE_K = 10
K_VALUES_TO_COMPARE = [1, 5, 10, 20]

# Candidates less similar than this are not even sent to the LLM (saves calls).
# Similarity scales differ a lot between models (TF-IDF ~0.3 for duplicates,
# BGE-M3 ~0.8), so by default train.py picks it on validation: the value that
# still keeps CANDIDATE_KEEP_SHARE of real duplicate pairs. Set a number to override.
CANDIDATE_MIN_SIMILARITY = None
CANDIDATE_KEEP_SHARE = 0.95

# ---------------------------------------------------------------- Stage 2B
MATCHER_GOLD = DATA_DIR / "matcher_gold.jsonl"

# How a new report is merged:
#   "cosine"       baseline: merge into the nearest bug if similarity >= the threshold
#                  picked on validation by stage2a_embedder.train
#   "llm"          embedding finds candidates, the LLM says "same" or "different"
#   "llm_abstain"  like "llm", but the LLM may also say "unsure" -> not merged,
#                  flagged for review ("when in doubt, don't merge")
MERGE_METHOD = "llm_abstain"

# How many reports of an existing bug the LLM is shown when comparing.
REPORTS_SHOWN_PER_BUG = 3

# Which LLM to use: "ollama" (local), "claude" or "openai". Same as Stage 1B.
LLM_BACKEND = "ollama"

LLM_MODELS = {
    "ollama": "qwen2.5:7b",
    "claude": "claude-haiku-5-5",
    "openai": "gpt-4o-mini",
}
OLLAMA_URL = "http://localhost:11434"

# How many times to ask the LLM again if it returns broken JSON.
LLM_MAX_RETRIES = 2

# ---------------------------------------------------------------- Output
# The bug store: every bug with its reports and count. Each run adds to it
# ("one store that keeps updating"); use --fresh to start over.
BUG_STORE = RESULTS_DIR / "bugs.json"
