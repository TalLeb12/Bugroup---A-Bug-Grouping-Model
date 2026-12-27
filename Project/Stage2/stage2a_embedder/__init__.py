"""
Stage 2A - embedder.
Turns each structured report into a vector, so similar reports can be found fast.
"""
import json
from pathlib import Path

META_FILE = "bugroup_meta.json"


def _get_class(model_type: str):
    # Imports happen here, so the baseline works even if torch is not installed.
    if model_type == "baseline":
        from .baseline import BaselineEmbedder
        return BaselineEmbedder
    if model_type == "transformer":
        from .transformer import TransformerEmbedder
        return TransformerEmbedder
    raise ValueError(f"Unknown embedder type: {model_type!r}")


def create_embedder(model_type: str):
    """A new, untrained embedder: 'baseline' or 'transformer'."""
    return _get_class(model_type)()


def save_embedder(embedder, folder, cosine_threshold=None, candidate_min_similarity=None, extra=None):
    """
    Save the embedder, plus two similarity values picked on validation:
      cosine_threshold          - the cosine-only baseline merges at or above it
      candidate_min_similarity  - candidates below it are not sent to the LLM
    """
    embedder.save(folder)
    meta = {"model_type": embedder.model_type, "cosine_threshold": cosine_threshold,
            "candidate_min_similarity": candidate_min_similarity, **(extra or {})}
    (Path(folder) / META_FILE).write_text(json.dumps(meta, indent=2))


def load_embedder(folder):
    """Load any saved embedder; the folder itself records which type it is."""
    meta_file = Path(folder) / META_FILE
    if not meta_file.exists():
        model = Path(folder).name
        raise SystemExit(
            f"No trained embedder in {folder}\n"
            f"Train it first (from the Stage2 folder):\n"
            f"    python -m stage2a_embedder.train --model {model if model in ('baseline', 'transformer') else 'baseline'}")
    meta = json.loads(meta_file.read_text())
    embedder = _get_class(meta["model_type"]).load(folder)
    embedder.cosine_threshold = meta.get("cosine_threshold")
    embedder.candidate_min_similarity = meta.get("candidate_min_similarity")
    return embedder
