"""
Train and evaluate a Stage 1A classifier.

Run from the project folder:
    python -m stage1a_classifier.train --model baseline
    python -m stage1a_classifier.train --model transformer
    python -m stage1a_classifier.train --model baseline --data data/our_pilot_set.csv
"""
import argparse

import config
from . import create_classifier, save_classifier
from .data import load_reports, split_reports
from .metrics import evaluate


def main():
    parser = argparse.ArgumentParser(description="Train the Stage 1A validity classifier")
    parser.add_argument("--model", choices=["baseline", "transformer"], default="baseline")
    parser.add_argument("--data", default=config.CLASSIFIER_DATA, help="CSV with text,label columns")
    args = parser.parse_args()

    # 1. Data
    train, val, test = split_reports(load_reports(args.data))
    print(f"train {len(train)} | validation {len(val)} | test {len(test)}")

    # 2. Train (the transformer uses validation to pick its best epoch)
    classifier = create_classifier(args.model)
    classifier.fit(train["text"], train["label"], val["text"], val["label"])

    # 3. Evaluate. Validation is for tuning; test is the final number to report.
    evaluate(val["label"], classifier.predict(val["text"]), title=f"{args.model} - validation")
    evaluate(test["label"], classifier.predict(test["text"]), title=f"{args.model} - TEST")

    # How many reports would go to human review at the current threshold?
    # Use this to tune CONFIDENCE_THRESHOLD in config.py.
    confidence = classifier.predict_proba(val["text"]).max(axis=1)
    to_review = (confidence < config.CONFIDENCE_THRESHOLD).mean()
    print(f"\nWith CONFIDENCE_THRESHOLD={config.CONFIDENCE_THRESHOLD}: "
          f"{to_review:.0%} of validation reports would be sent to review")

    # 4. Save, so stage1_triage.py can use it
    folder = config.MODELS_DIR / args.model
    save_classifier(classifier, folder)
    print(f"\nSaved to {folder}")


if __name__ == "__main__":
    main()
