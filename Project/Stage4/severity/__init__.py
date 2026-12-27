"""
Stage 4 - severity classifier.
Gives every bug a severity: LOW, MEDIUM, HIGH or VERY HIGH.
"""
import json
from pathlib import Path

META_FILE = "bugroup_meta.json"
MODEL_TYPES = ["rules", "tfidf", "transformer"]


def _get_class(model_type: str):
    # Imports happen here, so the rules and TF-IDF work even if torch is not installed.
    if model_type == "rules":
        from .rules import RulesClassifier
        return RulesClassifier
    if model_type == "tfidf":
        from .tfidf import TfidfClassifier
        return TfidfClassifier
    if model_type == "transformer":
        from .transformer import TransformerClassifier
        return TransformerClassifier
    raise ValueError(f"Unknown classifier type: {model_type!r}")


def create_classifier(model_type: str):
    """A new, untrained classifier: 'rules', 'tfidf' or 'transformer'."""
    return _get_class(model_type)()


def save_classifier(classifier, folder, extra=None):
    Path(folder).mkdir(parents=True, exist_ok=True)
    classifier.save(folder)
    (Path(folder) / META_FILE).write_text(json.dumps({"model_type": classifier.model_type, **(extra or {})},
                                                     indent=2))


def load_classifier(folder):
    """Load any saved classifier; the folder itself records which type it is."""
    meta_file = Path(folder) / META_FILE
    if not meta_file.exists():
        model = Path(folder).name
        raise SystemExit(f"No trained classifier in {folder}\nTrain it first (from the Stage4 folder):\n"
                         f"    python -m severity.train --model {model if model in MODEL_TYPES else 'tfidf'}")
    meta = json.loads(meta_file.read_text())
    return _get_class(meta["model_type"]).load(folder)
