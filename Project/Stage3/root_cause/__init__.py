"""
Stage 3 - Root Cause classifier.
Puts each bug under the game's known root causes, with a confidence level and
evidence, or under Unknown if none fits.

A trained classifier is a folder in saved_models/ with:
    classifier.json   the game, which LLM, the CATALOG of the game's root causes,
                      the worked examples from its synthetic train part, and the
                      settings picked on its validation part
    tfidf.joblib      only when the embedder is TF-IDF
"""
import json
from pathlib import Path

SETTINGS_FILE = "classifier.json"


def model_folder(game: str, backend: str) -> Path:
    """Where the classifier trained for this game and LLM is saved: saved_models/<game>-<backend>/."""
    import config
    return config.MODELS_DIR / f"{game}-{backend}"


def find_trained(game=None, backend=None) -> Path:
    """
    The trained classifier to use: for this game (and LLM, if given). If only one has been
    trained, that one. Otherwise stop and list the choices.
    """
    import config
    trained = sorted(p.parent for p in config.MODELS_DIR.glob(f"*/{SETTINGS_FILE}"))
    settings = {p: json.loads((p / SETTINGS_FILE).read_text(encoding="utf-8")) for p in trained}
    matches = [p for p in trained if (game is None or settings[p]["game"] == game)
               and (backend is None or settings[p]["backend"] == backend)]
    if len(matches) == 1:
        return matches[0]
    if not matches:
        wanted = " ".join(f"--{k} {v}" for k, v in [("game", game), ("backend", backend)] if v)
        raise SystemExit("No trained classifier" + (f" for {wanted}" if wanted else "") + ". Train it first "
                         "(from the Stage3 folder):\n    python -m root_cause.train --game <game>")
    raise SystemExit("Several trained classifiers. Choose one:\n" + "\n".join(
        f"    --game {settings[p]['game']} --backend {settings[p]['backend']}" for p in matches))


def save_trained(folder, settings: dict, embedder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    embedder.save(folder)
    (folder / SETTINGS_FILE).write_text(json.dumps(settings, indent=2, ensure_ascii=False), encoding="utf-8")


def load_trained(folder):
    """Returns (settings, embedder)."""
    from .embedder import load_embedder
    settings_file = Path(folder) / SETTINGS_FILE
    if not settings_file.exists():
        raise SystemExit(f"No trained classifier in {folder}\n"
                         f"Train it first (from the Stage3 folder):\n    python -m root_cause.train")
    settings = json.loads(settings_file.read_text(encoding="utf-8"))
    return settings, load_embedder(settings["embedder"], folder)


def load_catalog(path):
    """
    A list of root causes written by hand (for a real game), as JSON: a list of objects
    with rc_id, name, system, description and, optionally, affected_areas and typical_symptoms.
    """
    causes = json.loads(Path(path).read_text(encoding="utf-8"))
    causes = causes.get("catalog", causes) if isinstance(causes, dict) else causes
    for c in causes:
        missing = {"rc_id", "name", "system", "description"} - set(c)
        if missing:
            raise SystemExit(f"{path}: root cause {c.get('rc_id', '?')} is missing {', '.join(sorted(missing))}")
    return [{"affected_areas": [], "typical_symptoms": [], "example_bugs": [], **c} for c in causes]


def build_classifier(settings: dict, embedder, llm=None, store=None, catalog=None):
    """A Classifier with the trained settings and catalog. `llm` defaults to the backend it was trained with."""
    from .classifier import Classifier
    from .llm_json import CachedLLM
    llm = llm or CachedLLM(settings["backend"], settings["model"])
    catalog = catalog or settings["catalog"]
    # With your own catalog, keep only the worked examples whose answers use its ids
    # (the Unknown examples always fit), so the LLM is not shown root causes it cannot pick.
    ids = {c["rc_id"] for c in catalog}
    examples = [e for e in settings["examples"] if {m["rc_id"] for m in e["answer"]["matches"]} <= ids]
    if len(examples) < len(settings["examples"]):
        print(f"note: {len(settings['examples']) - len(examples)} worked examples use root causes that are not in "
              f"this catalog, so they are left out ({len(examples)} kept)")
    return Classifier(llm, embedder, catalog, examples, settings["min_confidence"], store)
