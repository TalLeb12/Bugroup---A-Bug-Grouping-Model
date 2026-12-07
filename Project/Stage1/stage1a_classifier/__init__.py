"""
Stage 1A - validity classifier.
Decides if a report is a valid bug, spam, or missing info.
"""
import json
from pathlib import Path

META_FILE = "bugroup_meta.json"


def _get_class(model_type: str):
    # Imports happen here, so the baseline works even if torch is not installed.
    if model_type == "baseline":
        from .baseline import BaselineClassifier
        return BaselineClassifier
    if model_type == "transformer":
        from .transformer import TransformerClassifier
        return TransformerClassifier
    raise ValueError(f"Unknown classifier type: {model_type!r}")


def create_classifier(model_type: str):
    """A new, untrained classifier: 'baseline' or 'transformer'."""
    return _get_class(model_type)()


def save_classifier(classifier, folder, confidence_threshold=None):
    classifier.save(folder)
    metadata = {"model_type": classifier.model_type}
    if confidence_threshold is not None:
        metadata["confidence_threshold"] = float(confidence_threshold)
    (Path(folder) / META_FILE).write_text(json.dumps(metadata), encoding="utf-8")


def load_classifier(folder):
    """Load any saved classifier; the folder itself records which type it is."""
    meta = json.loads((Path(folder) / META_FILE).read_text(encoding="utf-8"))
    classifier = _get_class(meta["model_type"]).load(folder)
    if "confidence_threshold" in meta:
        classifier.confidence_threshold = float(meta["confidence_threshold"])
    return classifier
