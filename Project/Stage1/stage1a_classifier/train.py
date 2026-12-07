"""
Train, compare, and evaluate Stage 1A classifiers on locked group splits.

Run from the Stage1 folder:
    python -m stage1a_classifier.train --model both --data data/pilot.csv
"""
import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
import random
import sys
from pathlib import Path

import numpy as np

import config
from . import create_classifier, save_classifier
from .data import dataset_fingerprint, load_reports, split_reports
from .metrics import evaluate, tune_threshold


def _seed_model(model_type):
    random.seed(config.RANDOM_SEED)
    np.random.seed(config.RANDOM_SEED)
    if model_type == "transformer":
        import torch
        torch.manual_seed(config.RANDOM_SEED)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(config.RANDOM_SEED)


def _runtime_versions():
    packages = ("pandas", "scikit-learn", "joblib", "torch", "transformers", "jsonschema")
    versions = {}
    for package in packages:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return {"python": sys.version.split()[0], "packages": versions}


def _model_configuration(model_type, classifier):
    if model_type == "baseline":
        return {
            "algorithm": "TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True) + "
                         "LogisticRegression(C=10, class_weight='balanced', max_iter=2000)"
        }
    return {
        "model": config.TRANSFORMER_NAME,
        "resolved_revision": getattr(classifier.model.config, "_commit_hash", None),
        "epochs": config.TRANSFORMER_EPOCHS,
        "batch_size": config.TRANSFORMER_BATCH_SIZE,
        "learning_rate": config.TRANSFORMER_LEARNING_RATE,
        "max_length": config.TRANSFORMER_MAX_LENGTH,
    }


def main():
    parser = argparse.ArgumentParser(description="Train and compare Stage 1A classifiers")
    parser.add_argument("--model", choices=["baseline", "transformer", "both"], default="both")
    parser.add_argument("--data", default=str(config.CLASSIFIER_DATA), help="CSV with text,label columns")
    parser.add_argument("--dataset-version", default=None, help="Stable data version (defaults to SHA-256)")
    parser.add_argument("--split-manifest", default=None, help="Locked split manifest JSON path")
    parser.add_argument(
        "--spam-precision-target", type=float, default=config.SPAM_PRECISION_TARGET,
        help="Validation spam precision target used to tune the review threshold",
    )
    args = parser.parse_args()

    fingerprint = dataset_fingerprint(args.data)
    version = (
        f"{args.dataset_version}@sha256:{fingerprint}"
        if args.dataset_version else fingerprint
    )
    reports = load_reports(args.data, dataset_version=version)
    manifest_path = Path(args.split_manifest) if args.split_manifest else (
        config.PROJECT_DIR / "results" / f"{Path(args.data).stem}_split.json"
    )
    train, val, test, manifest = split_reports(
        reports, manifest_path=manifest_path, dataset_version=version
    )
    print(f"Dataset: {args.data} (version {version})")
    print(f"Locked split: {manifest_path}")
    print(f"train {len(train)} | validation {len(val)} | test {len(test)}")
    print(f"Groups: {sum(g['split'] == 'train' for g in manifest['groups'])} train | "
          f"{sum(g['split'] == 'validation' for g in manifest['groups'])} validation | "
          f"{sum(g['split'] == 'test' for g in manifest['groups'])} test")

    model_types = ["baseline", "transformer"] if args.model == "both" else [args.model]
    run_results = {}
    for model_type in model_types:
        _seed_model(model_type)
        classifier = create_classifier(model_type)
        classifier.fit(train["text"], train["label"], val["text"], val["label"])
        val_probabilities = classifier.predict_proba(val["text"])
        selected, target_met = tune_threshold(
            val["label"], val_probabilities, args.spam_precision_target
        )
        val_predictions = classifier.predict(val["text"])
        val_metrics = evaluate(
            val["label"], val_predictions, val_probabilities.max(axis=1),
            selected["threshold"], f"{model_type} - validation (threshold selection)",
        )
        print(f"Spam precision target {args.spam_precision_target:.3f}: "
              f"{'met' if target_met else 'not met'}")

        test_probabilities = classifier.predict_proba(test["text"])
        test_predictions = classifier.predict(test["text"])
        test_metrics = evaluate(
            test["label"], test_predictions, test_probabilities.max(axis=1),
            selected["threshold"], f"{model_type} - held-out TEST",
        )

        model_folder = config.MODELS_DIR / model_type
        if model_folder.exists():
            run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            model_folder = config.MODELS_DIR / f"{model_type}_{run_id}"
        save_classifier(classifier, model_folder, selected["threshold"])
        relative_model_path = str(model_folder.relative_to(config.PROJECT_DIR))
        run_results[model_type] = {
            "configuration": _model_configuration(model_type, classifier),
            "model_path": relative_model_path,
            "threshold": selected["threshold"],
            "validation": val_metrics,
            "validation_target_met": target_met,
            "test": test_metrics,
        }
        (model_folder / "evaluation.json").write_text(
            json.dumps(run_results[model_type], indent=2) + "\n", encoding="utf-8"
        )
        print(f"Saved model and evaluation to {model_folder}")

    selected_model = max(
        run_results,
        key=lambda name: (
            run_results[name]["validation"]["macro_f1"],
            run_results[name]["validation"]["spam_precision"],
            -run_results[name]["validation"]["review_rate"],
        ),
    )
    report = {
        "dataset": str(Path(args.data)),
        "dataset_role": (
            "AI-authored development fixture; not representative pilot data"
            if Path(args.data).resolve() == config.CLASSIFIER_DATA.resolve()
            else "provided dataset; provenance and label adjudication not verified"
        ),
        "dataset_version": version,
        "split_manifest": str(manifest_path),
        "seed": config.RANDOM_SEED,
        "runtime": _runtime_versions(),
        "split_method": manifest["split_method"],
        "model_selection": "highest validation Macro-F1; ties use spam precision then lower review rate",
        "selected_model": selected_model,
        "spam_precision_target": args.spam_precision_target,
        "models": run_results,
    }
    results_path = config.PROJECT_DIR / "results" / f"{Path(args.data).stem}_evaluation.json"
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nValidation-selected model: {selected_model}")
    print(f"Run summary saved to {results_path}")


if __name__ == "__main__":
    main()
