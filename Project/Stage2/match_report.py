"""Match an incoming report to canonical bugs with retrieval plus an LLM check."""
import argparse
import json
from pathlib import Path

from embedding_checker import EmbeddingDuplicateChecker
from matching import LLMMatchJudge, OllamaJSONClient, resolve_incoming_report
from report_utils import canonical_bug_to_report
from tfidf_checker import TfidfDuplicateChecker


def _read_json(path):
    with Path(path).open(encoding="utf-8") as file:
        return json.load(file)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--new", required=True, help="Incoming report JSON")
    parser.add_argument("--collection", required=True, help="Canonical bugs JSON array")
    parser.add_argument("--output", required=True, help="Path for updated canonical bugs")
    parser.add_argument("--audit", required=True, help="Path for the decision audit JSON")
    parser.add_argument(
        "--calibration",
        required=True,
        help="Calibration JSON emitted by evaluate_matching.py",
    )
    parser.add_argument("--ollama-url", default="http://localhost:11434")
    parser.add_argument("--device", choices=["cpu", "cuda"], default=None)
    args = parser.parse_args()

    incoming = _read_json(args.new)
    bugs = _read_json(args.collection)
    if not isinstance(bugs, list):
        parser.error("--collection must contain a JSON array")
    calibration = _read_json(args.calibration)
    if isinstance(calibration, dict) and "calibration" in calibration:
        calibration = calibration["calibration"]
    try:
        method = calibration["methods"]["embedding_plus_llm"]
        ranker_kind = calibration["ranker"]
        model_name = calibration["retrieval_model"]
        llm_model = calibration["decision_model"]["model"]
        threshold = method["threshold"]
        k = method["k"]
    except (KeyError, TypeError) as error:
        parser.error(f"invalid calibration file: {error}")
    if ranker_kind not in {"embedding", "tfidf"}:
        parser.error("calibration ranker must be embedding or tfidf")
    if ranker_kind == "embedding" and not isinstance(model_name, str):
        parser.error("embedding calibration must specify retrieval_model")
    if not isinstance(llm_model, str) or not llm_model:
        parser.error("calibration must specify an LLM decision model")
    if not isinstance(k, int) or k < 1:
        parser.error("calibrated k must be an integer of at least 1")
    if not isinstance(threshold, (int, float)) or not 0 <= threshold <= 1:
        parser.error("calibrated threshold must be between 0 and 1")

    report_views = [
        canonical_bug_to_report(bug, f"canonical_bugs[{i}]")
        for i, bug in enumerate(bugs)
    ]
    if ranker_kind == "embedding":
        ranker = EmbeddingDuplicateChecker(
            report_views, model_name=model_name, device=args.device
        )
    else:
        ranker = TfidfDuplicateChecker(report_views)

    updated, audit = resolve_incoming_report(
        incoming,
        bugs,
        ranker,
        LLMMatchJudge(OllamaJSONClient(llm_model, args.ollama_url)),
        k=k,
        threshold=threshold,
    )
    audit["retriever"] = {
        "type": ranker_kind,
        "model": model_name,
    }
    audit["decision_model"] = {"provider": "ollama", "model": llm_model}
    with Path(args.output).open("w", encoding="utf-8") as file:
        json.dump(updated, file, indent=2, ensure_ascii=False)
        file.write("\n")
    with Path(args.audit).open("w", encoding="utf-8") as file:
        json.dump(audit, file, indent=2, ensure_ascii=False)
        file.write("\n")
    print(json.dumps(audit, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
