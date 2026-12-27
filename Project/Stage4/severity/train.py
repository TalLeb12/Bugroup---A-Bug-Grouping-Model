"""
Train and evaluate a Stage 4 severity classifier.

Run from the project folder:
    python -m severity.train --model tfidf
    python -m severity.train --model transformer
    python -m severity.train --model rules                         (the baseline; nothing to train)
    python -m severity.train --model transformer --data data/bugzilla
    python -m severity.train --model transformer --eval-data data/game_sample.csv
    python -m severity.train --model transformer --save-as roberta_lr3e-5   (keep runs side by side)

Compare all saved models afterwards with:  python compare_models.py

--data: a CSV file or a folder of CSVs (default: every CSV in data/severity/).
--eval-data: an extra test set that is never trained on, e.g. hand-labeled reports
             from your game (proposal: "test the mapping on a game sample").
"""
import argparse

import config
from . import create_classifier, save_classifier
from .data import load_training_data, split_data
from .game_rules import apply_game_rules
from .metrics import evaluate


def scores_with_and_without_rules(classifier, texts, labels, title):
    """Evaluate plain, then with the game rules on top. Returns both score dicts."""
    texts, labels = list(texts), list(labels)
    plain = classifier.predict(texts)
    with_rules, _ = apply_game_rules(texts, plain)
    return (evaluate(labels, plain, title=title),
            evaluate(labels, with_rules, title=f"{title} + game rules", show=False))


def main():
    parser = argparse.ArgumentParser(description="Train the Stage 4 severity classifier")
    parser.add_argument("--model", choices=["rules", "tfidf", "transformer"], default="tfidf")
    parser.add_argument("--data", default=config.TRAINING_DATA_DIR, help="CSV file or folder of CSVs")
    parser.add_argument("--eval-data", default=None, help="Extra labeled CSV to test on (never trained on)")
    parser.add_argument("--save-as", default=None,
                        help="Folder name under saved_models/ (default: the model type). Use it to keep several runs.")
    args = parser.parse_args()

    # 1. Data
    train, val, test = split_data(load_training_data(args.data))
    print(f"train {len(train)} | validation {len(val)} | test {len(test)}")

    # 2. Train (the transformer uses validation to pick its best epoch)
    classifier = create_classifier(args.model)
    classifier.fit(train["text"], train["label"], val["text"], val["label"])

    # 3. Evaluate. Validation is for tuning; test is the final number to report.
    val_plain, val_rules = scores_with_and_without_rules(classifier, val["text"], val["label"],
                                                         f"{args.model} - validation")
    test_plain, test_rules = scores_with_and_without_rules(classifier, test["text"], test["label"],
                                                           f"{args.model} - TEST")
    if args.model != "rules":
        baseline = create_classifier("rules")
        evaluate(test["label"], baseline.predict(test["text"]), title="rules baseline - TEST")
    if args.eval_data:
        extra = load_training_data(args.eval_data)
        scores_with_and_without_rules(classifier, extra["text"], extra["label"], f"{args.model} - extra test set")

    # The proposal: game rules are tested, not assumed.
    helped = val_rules["macro_f1"] > val_plain["macro_f1"]
    print(f"\nGame rules (config.GAME_RULES): validation Macro-F1 {val_plain['macro_f1']:.3f} -> "
          f"{val_rules['macro_f1']:.3f}, test {test_plain['macro_f1']:.3f} -> {test_rules['macro_f1']:.3f}")
    print(f"  {'They helped on validation: consider' if helped else 'They did not help on validation: keep'} "
          f"USE_GAME_RULES = {helped} in config.py (now {config.USE_GAME_RULES})")

    # How many bugs would be marked uncertain? Use this to tune CONFIDENCE_THRESHOLD.
    confidence = classifier.predict_proba(val["text"]).max(axis=1)
    uncertain = (confidence < config.CONFIDENCE_THRESHOLD).mean()
    print(f"With CONFIDENCE_THRESHOLD={config.CONFIDENCE_THRESHOLD}: "
          f"{uncertain:.0%} of validation reports would be marked uncertain")

    # 4. Save, so stage4_severity.py can use it
    folder = config.MODELS_DIR / (args.save_as or args.model)
    save_classifier(classifier, folder, extra={
        "trained_on": str(args.data),
        "test_macro_f1": round(test_plain["macro_f1"], 4),
        "test_macro_f1_with_game_rules": round(test_rules["macro_f1"], 4),
        "game_rules_helped_on_validation": helped,
    })
    print(f"\nSaved to {folder}")


if __name__ == "__main__":
    main()
