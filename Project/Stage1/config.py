"""
All the settings for Stage 1 in one place.
Change values here instead of hunting through the code.
"""
from pathlib import Path

PROJECT_DIR = Path(__file__).parent
DATA_DIR = PROJECT_DIR / "data"
MODELS_DIR = PROJECT_DIR / "saved_models"
CONTRACTS_DIR = PROJECT_DIR.parent / "Contracts" / "schemas"
TRIAGE_RESULT_SCHEMA = CONTRACTS_DIR / "triage-result.schema.json"
INPUT_REPORT_SCHEMA = CONTRACTS_DIR / "input-report.schema.json"
SPLIT_MANIFEST_SCHEMA = CONTRACTS_DIR / "split-manifest.schema.json"

# ---------------------------------------------------------------- Stage 1A
# The three classes from the proposal.
LABELS = ["valid_bug", "spam", "missing_info"]

CLASSIFIER_DATA = DATA_DIR / "starter_reports.csv"   # columns: text,label

# Train / validation / test split (approximate; components are never divided).
VAL_FRACTION = 0.15
TEST_FRACTION = 0.15
RANDOM_SEED = 42
SPLIT_SEARCH_TRIALS = 512
SPAM_PRECISION_TARGET = 0.95

# Transformer settings (English only, so plain RoBERTa is enough).
TRANSFORMER_NAME = "roberta-base"
TRANSFORMER_EPOCHS = 8
TRANSFORMER_BATCH_SIZE = 16
TRANSFORMER_LEARNING_RATE = 2e-5
TRANSFORMER_MAX_LENGTH = 128

# If the classifier's top score is below this, the report goes to
# human review instead of being accepted or rejected ("real bugs are not
# thrown away"). Tune it on the validation set.
CONFIDENCE_THRESHOLD = 0.60

# ---------------------------------------------------------------- Stage 1B
SIMPLIFIER_GOLD = DATA_DIR / "simplifier_gold.jsonl"

# Which LLM to use: "ollama" (local), "claude" or "openai".
LLM_BACKEND = "ollama"

LLM_MODELS = {
    "ollama": "qwen2.5:7b",
    "claude": "claude-haiku-5-5",
    "openai": "gpt-4o-mini",
}
OLLAMA_URL = "http://localhost:11434"

# How many times to ask the LLM again if it returns broken JSON.
LLM_MAX_RETRIES = 2
