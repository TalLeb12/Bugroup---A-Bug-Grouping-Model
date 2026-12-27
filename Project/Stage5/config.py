"""
All the settings for Stage 5 in one place.
Change values here instead of hunting through the code.
"""
from pathlib import Path

PROJECT_DIR = Path(__file__).parent
DATA_DIR = PROJECT_DIR / "data"
MODELS_DIR = PROJECT_DIR / "saved_models"
RESULTS_DIR = PROJECT_DIR / "results"

# ---------------------------------------------------------------- Input from Stage 4
# Stage 5 finds Stage 4's list on its own. It looks here first...
STAGE4_RESULTS = PROJECT_DIR.parent / "Stage4" / "results" / "severity.json"
# ...and if that file is missing, it searches every folder next to this one for a
# `results/*.json` written by stage4_severity.py and takes the newest.

# ---------------------------------------------------------------- The formula (slide 16)
# Per bug:        Urgency = ALPHA * S + BETA * log2(1 + N)
#                 S = severity, 1 (LOW) to 4 (VERY HIGH);  N = number of reports
# These are the starting values. calibrate.py picks them against the manual
# rankings and saves them in saved_models/calibration.json, which then wins.
ALPHA = 2.0
BETA = 1.0
SEVERITY_SCORE = {"low": 1, "medium": 2, "high": 3, "very_high": 4}

# Per root cause, from the urgency of the bugs under it. The proposal starts with the
# sum, and compares it with the others (a sum rewards many minor bugs):
#   "sum"            Σ Urgency(bug)
#   "mean"           average Urgency(bug)
#   "weighted_mean"  average Urgency(bug), weighted by each bug's report count
RC_AGGREGATION = "sum"
RC_AGGREGATIONS = ["sum", "mean", "weighted_mean"]

# Urgency levels: LOW / MEDIUM / HIGH. calibrate.py sets the thresholds on
# validation (if the raters gave levels). Until then, levels are relative to the
# list: the top HIGH_SHARE are HIGH, the next MEDIUM_SHARE are MEDIUM, the rest LOW.
URGENCY_LEVELS = ["low", "medium", "high"]
HIGH_SHARE = 0.20
MEDIUM_SHARE = 0.30

# ---------------------------------------------------------------- Calibration (slide 16)
# Manual rankings by the raters: every CSV in this folder whose name starts with
# "bugs" or "root_causes". See README, section 4.
RANKINGS_DIR = DATA_DIR / "rankings"
# Raters' names, used as column names when exporting a list to rate.
RATERS = ["rater1", "rater2", "rater3"]
# Items without a split are divided into validation and test (calibrate on one, check on the other).
VALIDATION_SHARE = 0.5
RANDOM_SEED = 42

# Only the ratio ALPHA / BETA changes the order of the list, so calibration keeps
# BETA = 1 and tries these values of ALPHA.
ALPHA_GRID = [0.25, 0.5, 1, 1.5, 2, 3, 4, 6, 8]

CALIBRATION_FILE = MODELS_DIR / "calibration.json"

# ---------------------------------------------------------------- Output
OUTPUT_FILE = RESULTS_DIR / "urgency.json"

# ---------------------------------------------------------------- Mozilla test (slide 16 of the midterm)
# Until our raters rank game bugs, the formula is tested on real Mozilla bugs:
# truth = the priority developers set (P1 = most urgent), N = 1 + people on the CC list.
# Built by tools/convert_lamkanfi_urgency.py; run with  python -m urgency.evaluate_mozilla
MOZILLA_DATA = DATA_DIR / "mozilla" / "mozilla_urgency.csv"
MOZILLA_SPLIT = (0.70, 0.15, 0.15)          # train / validation / test, stratified by priority
# Spearman ignores scale, so only the ratio α / β matters; β = 0 means "severity only".
MOZILLA_ALPHA_GRID = [0.5, 1, 1.5, 2, 3, 4, 6, 8]
MOZILLA_BETA_GRID = [0, 0.25, 0.5, 1, 2]
# Priority as an urgency level, for the level thresholds set on validation.
MOZILLA_PRIORITY_LEVEL = {1: "high", 2: "medium", 3: "low", 4: "low", 5: "low"}
# This test does NOT change the pipeline: stage5_urgency.py keeps ALPHA and BETA above
# (β = 1), because the CC list is a weak stand-in for the number of player reports.
