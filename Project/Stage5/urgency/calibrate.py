"""
Calibrate the urgency formula against manual rankings (proposal, slide 16).

    1. α and β: the values whose ranking agrees best (Spearman) with the raters, on validation
    2. root causes: compare sum · mean · weighted mean, on validation
    3. levels: LOW / MEDIUM / HIGH thresholds set on validation (if the raters gave levels)
    then everything is checked on test, against the COUNT × SEVERITY baseline and against
    how well the raters agree with each other.

Run from the project folder (needs rankings in data/rankings/, see README section 4):
    python -m urgency.calibrate
Saves to saved_models/calibration.json; stage5_urgency.py then uses it.
"""
import json
from itertools import combinations_with_replacement

import pandas as pd

import config
from .formula import aggregate, baseline_score, bug_urgency, level
from .metrics import inter_rater_agreement, level_accuracy, spearman_with_ranking
from .rankings import consensus_rank, load_rankings, majority_level, parse_bugs, rater_columns


# ---------------------------------------------------------------- scoring items
def bug_scores(df, alpha, beta):
    return pd.Series([bug_urgency(s, n, alpha, beta) for s, n in zip(df["severity"], df["report_count"])],
                     index=df.index)


def bug_baseline(df):
    return pd.Series([baseline_score(s, n) for s, n in zip(df["severity"], df["report_count"])], index=df.index)


def rc_scores(df, alpha, beta, method):
    values = []
    for text in df["bugs"]:
        bugs = [(bug_urgency(s, n, alpha, beta), n) for s, n in parse_bugs(text)]
        values.append(aggregate(bugs, method))
    return pd.Series(values, index=df.index)


def rc_baseline(df):
    return pd.Series([sum(baseline_score(s, n) for s, n in parse_bugs(t)) for t in df["bugs"]], index=df.index)


# ---------------------------------------------------------------- helpers
def spearman(scores, df):
    return spearman_with_ranking(scores, consensus_rank(df))


def fit_thresholds(scores, true_levels):
    """The (medium, high) thresholds that match the raters' levels best."""
    candidates = sorted(set(scores))
    best, best_accuracy = None, -1.0
    for medium, high in combinations_with_replacement(candidates, 2):
        thresholds = {"medium": medium, "high": high}
        accuracy = level_accuracy([level(s, thresholds) for s in scores], list(true_levels))
        if accuracy > best_accuracy:
            best, best_accuracy = thresholds, accuracy
    return best, best_accuracy


def print_table(title, rows):
    print(f"\n=== {title} ===")
    for name, value in rows:
        print(f"  {name:<40} {value:>6.3f}")


def calibrate_levels(kind, val, test, val_scores, test_scores):
    """Thresholds from the raters' levels; None if they gave no levels."""
    true_val, true_test = majority_level(val), majority_level(test)
    if true_val is None or true_val.isna().all():
        print(f"\n{kind}: no level_<rater> columns, so levels stay relative (see config.py)")
        return None
    thresholds, val_accuracy = fit_thresholds(list(val_scores), true_val)
    test_accuracy = level_accuracy([level(s, thresholds) for s in test_scores], list(true_test))
    print(f"\n{kind} levels: HIGH from {thresholds['high']:.2f}, MEDIUM from {thresholds['medium']:.2f} | "
          f"agreement with the raters' levels: validation {val_accuracy:.1%}, TEST {test_accuracy:.1%}")
    return {k: round(v, 4) for k, v in thresholds.items()}


# ---------------------------------------------------------------- main
def main():
    print(f"Rankings from {config.RANKINGS_DIR}:")
    bugs = load_rankings("bugs")
    if bugs is None:
        raise SystemExit("No ranked bugs yet. Export a list for the raters with\n"
                         "    python -m urgency.export_for_rating\nand fill in the rank_ columns (README, section 4).")
    val, test = bugs[bugs["split"] == "validation"], bugs[bugs["split"] == "test"]
    raters = rater_columns(bugs, "rank_")
    print(f"bugs: validation {len(val)} | test {len(test)} | raters: {', '.join(r[5:] for r in raters)}")

    # 1. α, β on validation. Only α/β changes the order, so β stays 1.
    beta = 1.0
    tried = [(alpha, spearman(bug_scores(val, alpha, beta), val)) for alpha in config.ALPHA_GRID]
    print_table("Bugs - validation: Spearman with the raters, for each α (β = 1)",
                [(f"α = {a}", s) for a, s in tried] + [("COUNT x SEVERITY (baseline)", spearman(bug_baseline(val), val))])
    alpha = max(tried, key=lambda t: (round(t[1], 4), -abs(t[0] - config.ALPHA)))[0]

    print_table(f"Bugs - TEST (chosen α = {alpha}, β = {beta})", [
        ("calibrated formula", spearman(bug_scores(test, alpha, beta), test)),
        (f"starting formula (α = {config.ALPHA}, β = {config.BETA})",
         spearman(bug_scores(test, config.ALPHA, config.BETA), test)),
        ("COUNT x SEVERITY (baseline)", spearman(bug_baseline(test), test)),
        ("raters with each other (for reference)", inter_rater_agreement(test, raters)),
    ])
    bug_thresholds = calibrate_levels("Bugs", val, test, bug_scores(val, alpha, beta), bug_scores(test, alpha, beta))

    # 2. Root causes: sum · mean · weighted mean
    print("\nRankings of root causes:")
    rcs = load_rankings("root_causes")
    rc_aggregation, rc_thresholds, rc_test = config.RC_AGGREGATION, None, {}
    if rcs is None:
        print(f"No ranked root causes: keeping RC_AGGREGATION = {rc_aggregation!r} from config.py")
    else:
        rc_val, rc_test_df = rcs[rcs["split"] == "validation"], rcs[rcs["split"] == "test"]
        tried = [(m, spearman(rc_scores(rc_val, alpha, beta, m), rc_val)) for m in config.RC_AGGREGATIONS]
        print_table(f"Root causes - validation ({len(rc_val)})",
                    tried + [("COUNT x SEVERITY summed (baseline)", spearman(rc_baseline(rc_val), rc_val))])
        rc_aggregation = max(tried, key=lambda t: round(t[1], 4))[0]
        rc_test = {m: spearman(rc_scores(rc_test_df, alpha, beta, m), rc_test_df) for m in config.RC_AGGREGATIONS}
        print_table(f"Root causes - TEST ({len(rc_test_df)}, chosen: {rc_aggregation})",
                    list(rc_test.items()) + [
                        ("COUNT x SEVERITY summed (baseline)", spearman(rc_baseline(rc_test_df), rc_test_df)),
                        ("raters with each other (for reference)",
                         inter_rater_agreement(rc_test_df, rater_columns(rcs, "rank_")))])
        rc_thresholds = calibrate_levels("Root causes", rc_val, rc_test_df,
                                         rc_scores(rc_val, alpha, beta, rc_aggregation),
                                         rc_scores(rc_test_df, alpha, beta, rc_aggregation))

    # 3. Save, so stage5_urgency.py uses it
    config.MODELS_DIR.mkdir(exist_ok=True)
    config.CALIBRATION_FILE.write_text(json.dumps({
        "alpha": alpha, "beta": beta, "rc_aggregation": rc_aggregation,
        "thresholds": {"bug": bug_thresholds, "root_cause": rc_thresholds},
        "test_spearman": {"bugs": round(spearman(bug_scores(test, alpha, beta), test), 4),
                          "bugs_baseline": round(spearman(bug_baseline(test), test), 4),
                          "root_causes": {m: round(v, 4) for m, v in rc_test.items()}},
    }, indent=2), encoding="utf-8")
    print(f"\nSaved to {config.CALIBRATION_FILE}: α = {alpha}, β = {beta}, root cause = {rc_aggregation}")


if __name__ == "__main__":
    main()
