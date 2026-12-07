"""Tune retrieval and compare cosine-only with embedding-plus-LLM decisions."""
import argparse
import json
from pathlib import Path

from embedding_checker import DEFAULT_MODEL, EmbeddingDuplicateChecker
from matching import LLMMatchJudge, OllamaJSONClient, has_sufficient_evidence
from report_utils import canonical_bug_to_report
from tfidf_checker import TfidfDuplicateChecker

DEFAULT_THRESHOLDS = [0.5, 0.6, 0.7, 0.8, 0.9]
DEFAULT_K_VALUES = [1, 3, 5, 10]
KNOWN_LABELS = {"duplicate", "not_duplicate"}


def _read_groups(path):
    with Path(path).open(encoding="utf-8") as file:
        groups = [json.loads(line) for line in file if line.strip()]
    for index, group in enumerate(groups):
        if not isinstance(group, dict):
            raise ValueError(f"line {index + 1} must be a JSON object")
        required = {
            "query_id", "query_report_id", "split", "dataset_type",
            "report_a", "candidates",
        }
        if not required.issubset(group):
            raise ValueError(f"line {index + 1} is missing {sorted(required - set(group))}")
        if group["split"] not in {"train", "validation", "test"}:
            raise ValueError(f"line {index + 1} has an invalid split")
        if not isinstance(group["dataset_type"], str) or not group["dataset_type"].strip():
            raise ValueError(f"line {index + 1} dataset_type must be a non-empty string")
        if not isinstance(group["candidates"], list):
            raise ValueError(f"line {index + 1} candidates must be a list")
        candidate_ids = set()
        for candidate in group["candidates"]:
            if not isinstance(candidate, dict):
                raise ValueError(f"line {index + 1} candidates must be JSON objects")
            if not {"candidate_id", "report", "label", "review_status"}.issubset(candidate):
                raise ValueError(f"line {index + 1} candidate is missing required fields")
            if candidate["candidate_id"] in candidate_ids:
                raise ValueError(f"line {index + 1} candidate_id values must be unique")
            candidate_ids.add(candidate["candidate_id"])
            if candidate.get("review_status") not in {"reviewed", "adjudicated"}:
                raise ValueError("all candidate labels must be reviewed or adjudicated")
            if candidate.get("label") not in KNOWN_LABELS | {"unknown"}:
                raise ValueError("candidate label must be duplicate, not_duplicate, or unknown")
    group_ids = {}
    entity_splits = {}
    for group in groups:
        if group["query_id"] in group_ids:
            raise ValueError(f"query_id {group['query_id']!r} must be unique")
        group_ids[group["query_id"]] = group["split"]
        entity_ids = [group["query_report_id"]]
        entity_ids.extend(candidate["candidate_id"] for candidate in group["candidates"])
        for entity_id in entity_ids:
            prior_split = entity_splits.setdefault(entity_id, group["split"])
            if prior_split != group["split"]:
                raise ValueError(
                    f"report/candidate {entity_id!r} occurs in multiple splits"
                )
    return groups


def _make_ranker(kind, reports, model, device):
    if kind == "embedding":
        return EmbeddingDuplicateChecker(reports, model_name=model, device=device)
    return TfidfDuplicateChecker(reports)


def _metrics(records):
    tp = fp = fn = tn = abstentions = known = 0
    for label, decision in records:
        if label not in KNOWN_LABELS:
            continue
        known += 1
        if decision == "abstain":
            abstentions += 1
            if label == "duplicate":
                fn += 1
        elif decision == "merge":
            if label == "duplicate":
                tp += 1
            else:
                fp += 1
        elif label == "duplicate":
            fn += 1
        else:
            tn += 1
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    decided = known - abstentions
    return {
        "pair_count": known,
        "true_positive": tp,
        "false_positive": fp,
        "false_negative": fn,
        "true_negative": tn,
        "abstentions": abstentions,
        "coverage": round(decided / known, 4) if known else 0.0,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


def _evaluate(groups, threshold, k, ranker_kind, model, device, judge=None,
              decision_cache=None):
    pair_decisions = []
    retrieved_positive = eligible_positive = threshold_positive = 0

    for group in groups:
        candidates = group["candidates"]
        reports = [
            canonical_bug_to_report(candidate["report"], "candidate.report")
            for candidate in candidates
        ]
        ranker = _make_ranker(ranker_kind, reports, model, device)
        ranked = ranker.rank_reports(group["report_a"])
        top_k = ranked[:k]
        retrieved = ranker.retrieve_candidates(group["report_a"], k, threshold)
        top_k_indices = {item["collection_index"] for item in top_k}
        retrieved_indices = {item["collection_index"] for item in retrieved}
        positives = {
            index for index, candidate in enumerate(candidates)
            if candidate["label"] == "duplicate"
        }
        eligible_positive += len(positives)
        retrieved_positive += len(positives & top_k_indices)
        threshold_positive += len(positives & retrieved_indices)

        decisions = {index: "do_not_merge" for index in range(len(candidates))}
        if not has_sufficient_evidence(group["report_a"]):
            decisions = {
                index: "abstain" for index, candidate in enumerate(candidates)
                if candidate["label"] in KNOWN_LABELS
            }
        elif judge is None:
            for item in retrieved:
                index = item["collection_index"]
                candidate_report = canonical_bug_to_report(
                    candidates[index]["report"], "candidate.report"
                )
                if not has_sufficient_evidence(candidate_report):
                    decisions[index] = "abstain"
                    for lower in retrieved:
                        if lower["collection_index"] != index:
                            decisions[lower["collection_index"]] = "abstain"
                    break
                decisions[index] = "merge"
                break
        else:
            for item in retrieved:
                index = item["collection_index"]
                candidate_report = canonical_bug_to_report(
                    candidates[index]["report"], "candidate.report"
                )
                if not has_sufficient_evidence(candidate_report):
                    decisions[index] = "abstain"
                    for lower in retrieved:
                        if lower["collection_index"] != index:
                            decisions[lower["collection_index"]] = "abstain"
                    break
                key = json.dumps(
                    [group["report_a"], candidates[index]["report"]],
                    sort_keys=True,
                    ensure_ascii=False,
                )
                if key not in decision_cache:
                    decision_cache[key] = judge.decide(
                        group["report_a"], candidates[index]["report"]
                    )["decision"]
                decision = decision_cache[key]
                decisions[index] = decision
                if decision in {"merge", "abstain"}:
                    if decision == "merge":
                        for lower in retrieved:
                            if lower["collection_index"] != index:
                                decisions[lower["collection_index"]] = "do_not_merge"
                    else:
                        for lower in retrieved:
                            if lower["collection_index"] != index:
                                decisions[lower["collection_index"]] = "abstain"
                    break

        pair_decisions.extend(
            (candidate["label"], decisions[index])
            for index, candidate in enumerate(candidates)
        )

    return {
        **_metrics(pair_decisions),
        "candidate_recall_at_k": round(
            retrieved_positive / eligible_positive, 4
        ) if eligible_positive else 0.0,
        "retrieved_positive_pairs": retrieved_positive,
        "eligible_positive_pairs": eligible_positive,
        "candidate_recall_at_k_with_threshold": round(
            threshold_positive / eligible_positive, 4
        ) if eligible_positive else 0.0,
    }


def _select(validation_groups, thresholds, k_values, ranker, model, device, judge):
    cache = {}
    results = []
    for threshold in thresholds:
        for k in k_values:
            metrics = _evaluate(
                validation_groups, threshold, k, ranker, model, device,
                judge=judge, decision_cache=cache,
            )
            results.append({"threshold": threshold, "k": k, **metrics})
    return sorted(
        results,
        key=lambda item: (
            item["precision"], item["recall"], item["f1"],
            -item["k"], item["threshold"],
        ),
        reverse=True,
    )[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", required=True, help="Grouped JSONL pilot/evaluation data")
    parser.add_argument("--ranker", choices=["embedding", "tfidf"], default="embedding")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--device", choices=["cpu", "cuda"], default=None)
    parser.add_argument("--llm-model", required=True, help="Ollama model used for LLM decisions")
    parser.add_argument("--ollama-url", default="http://localhost:11434")
    parser.add_argument("--thresholds", nargs="+", type=float, default=DEFAULT_THRESHOLDS)
    parser.add_argument("--k-values", nargs="+", type=int, default=DEFAULT_K_VALUES)
    parser.add_argument("--output", help="Optional path for the evaluation/calibration JSON")
    args = parser.parse_args()
    if any(not 0 <= value <= 1 for value in args.thresholds):
        parser.error("all thresholds must be between 0 and 1")
    if any(value < 1 for value in args.k_values):
        parser.error("all k values must be at least 1")
    try:
        groups = _read_groups(args.pairs)
    except (ValueError, KeyError, TypeError) as error:
        parser.error(str(error))

    validation = [group for group in groups if group["split"] == "validation"]
    test = [group for group in groups if group["split"] == "test"]
    if not validation or not test:
        parser.error("dataset must contain validation and test groups")
    for split_name, split_groups in (("validation", validation), ("test", test)):
        labels = {
            candidate["label"]
            for group in split_groups
            for candidate in group["candidates"]
        }
        if not KNOWN_LABELS.issubset(labels):
            parser.error(
                f"{split_name} data must contain reviewed duplicate and not_duplicate labels"
            )
    judge = LLMMatchJudge(OllamaJSONClient(args.llm_model, args.ollama_url))

    reports = {}
    for method, method_judge in (
        ("cosine_only", None),
        ("embedding_plus_llm", judge),
    ):
        selected = _select(
            validation, args.thresholds, args.k_values, args.ranker,
            args.model, args.device, method_judge,
        )
        test_metrics = _evaluate(
            test, selected["threshold"], selected["k"], args.ranker,
            args.model, args.device, judge=method_judge, decision_cache={},
        )
        reports[method] = {
            "validation_selection": {
                "threshold": selected["threshold"],
                "k": selected["k"],
                "precision": selected["precision"],
                "recall": selected["recall"],
                "f1": selected["f1"],
            },
            "test_metrics": test_metrics,
        }

    dataset_types = sorted({group["dataset_type"] for group in groups})
    output = {
        "dataset_types": dataset_types,
        "validation_group_count": len(validation),
        "test_group_count": len(test),
        "ranker": args.ranker,
        "retrieval_model": args.model if args.ranker == "embedding" else None,
        "decision_model": {"provider": "ollama", "model": args.llm_model},
        "methods": reports,
        "calibration": {
            "ranker": args.ranker,
            "retrieval_model": args.model if args.ranker == "embedding" else None,
            "decision_model": {"provider": "ollama", "model": args.llm_model},
            "methods": {
                method: {
                    "threshold": result["validation_selection"]["threshold"],
                    "k": result["validation_selection"]["k"],
                }
                for method, result in reports.items()
            },
            "selected_on": "validation",
            "selection_priority": ["precision", "recall", "f1"],
        },
        "note": (
            "Use adjudicated real-pilot data for pilot claims. Synthetic or "
            "development fixtures are not real-pilot evaluation."
        ),
    }
    rendered = json.dumps(output, indent=2, ensure_ascii=False)
    if args.output:
        with Path(args.output).open("w", encoding="utf-8") as file:
            file.write(rendered)
            file.write("\n")
    print(rendered)


if __name__ == "__main__":
    main()
