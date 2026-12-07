"""Strict LLM pair decisions and safe updates to canonical bug records."""
from copy import deepcopy
from datetime import datetime, timezone
import json
import re
from urllib.request import Request, urlopen

from report_utils import canonical_bug_to_report, report_to_text

DECISIONS = {"merge", "do_not_merge", "abstain"}

SYSTEM_PROMPT = """You decide whether two bug reports describe the same actionable bug.
Return only JSON with exactly these keys: decision and rationale.
decision must be merge, do_not_merge, or abstain. Use merge only when the
symptom AND reproduction conditions/context materially match. A shared general
symptom is not enough. Vague, conflicting, or insufficient evidence requires
abstain. Materially different symptoms or triggers require do_not_merge.
Keep rationale to one short sentence. Do not infer missing facts."""


def has_sufficient_evidence(report):
    text = report_to_text(report, "new report")
    structured = report.get("structured", report)
    symptom = structured.get("what_happened") or ""
    informative = re.findall(r"(?u)\b\w+\b", symptom.lower())
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

    specific_words = set(informative) - ENGLISH_STOP_WORDS
    has_context = bool(structured.get("steps")) or bool(structured.get("location"))
    return bool(text) and len(specific_words) >= 2 and has_context


class OllamaJSONClient:
    """Local Ollama adapter implementing the project's common complete() API."""

    def __init__(self, model, base_url="http://localhost:11434"):
        self.model = model
        self.base_url = base_url.rstrip("/")

    def complete(self, system_prompt, messages):
        body = json.dumps({
            "model": self.model,
            "messages": [{"role": "system", "content": system_prompt}, *messages],
            "format": "json",
            "stream": False,
            "options": {"temperature": 0},
        }).encode("utf-8")
        request = Request(
            f"{self.base_url}/api/chat",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(request, timeout=300) as response:
            payload = json.loads(response.read().decode("utf-8"))
        return payload["message"]["content"]


class LLMMatchJudge:
    def __init__(self, client):
        self.client = client

    def decide(self, incoming, candidate):
        response = self.client.complete(SYSTEM_PROMPT, [{
            "role": "user",
            "content": json.dumps({
                "incoming_report": incoming,
                "candidate_bug": candidate,
            }, ensure_ascii=False),
        }])
        try:
            result = json.loads(response)
        except (TypeError, json.JSONDecodeError) as error:
            raise ValueError("LLM match response must be valid JSON") from error
        if not isinstance(result, dict) or set(result) != {"decision", "rationale"}:
            raise ValueError("LLM match response must contain decision and rationale only")
        if not isinstance(result["decision"], str) or result["decision"] not in DECISIONS:
            raise ValueError("LLM decision must be merge, do_not_merge, or abstain")
        if (not isinstance(result["rationale"], str)
                or not result["rationale"].strip()
                or len(result["rationale"]) > 300):
            raise ValueError("LLM rationale must be a non-empty string of at most 300 characters")
        return {
            "decision": result["decision"],
            "rationale": result["rationale"].strip(),
        }


def resolve_incoming_report(
    incoming, canonical_bugs, ranker, judge, *, k, threshold=0.0, now=None
):
    """Return one audited outcome; mutate only the accepted canonical bug copy."""
    if not isinstance(incoming, dict):
        raise ValueError("incoming report must be a JSON object")
    if not isinstance(canonical_bugs, list):
        raise ValueError("canonical bugs must be a JSON array")
    if k < 1:
        raise ValueError("k must be at least 1")
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be between 0 and 1")

    timestamp = (now or datetime.now(timezone.utc)).isoformat()
    updated_bugs = deepcopy(canonical_bugs)
    incoming_report_id = incoming.get("report_id")
    if incoming_report_id and any(
        source.get("report_id") == incoming_report_id
        for bug in canonical_bugs
        for source in bug.get("source_reports", [])
    ):
        raise ValueError(f"report {incoming_report_id!r} is already linked to a canonical bug")
    if not has_sufficient_evidence(incoming):
        return updated_bugs, {
            "decision": "abstain",
            "rationale": "Incoming report lacks a specific symptom and reproduction context.",
            "incoming_report_id": incoming.get("report_id"),
            "threshold": threshold,
            "k": k,
            "candidates": [],
            "merged_bug_id": None,
            "decided_at": timestamp,
        }

    candidates = ranker.retrieve_candidates(incoming, k, threshold)
    audit_candidates = []
    outcome = None
    selected_index = None

    for item in candidates:
        index = item["collection_index"]
        bug = canonical_bugs[index]
        candidate_report = canonical_bug_to_report(bug, f"canonical_bugs[{index}]")
        if has_sufficient_evidence(candidate_report):
            decision = judge.decide(incoming, bug)
        else:
            decision = {
                "decision": "abstain",
                "rationale": "Candidate bug lacks a specific symptom or reproduction context.",
            }
        entry = {
            "collection_index": index,
            "bug_id": bug.get("bug_id"),
            "similarity": item["similarity"],
            "decision": decision["decision"],
            "rationale": decision["rationale"],
        }
        audit_candidates.append(entry)
        if decision["decision"] == "merge":
            outcome = decision
            selected_index = index
            break
        if decision["decision"] == "abstain":
            outcome = decision
            break

    if outcome is None:
        outcome = {
            "decision": "do_not_merge",
            "rationale": "No retrieved candidate was accepted as the same actionable bug.",
        }

    merged_bug_id = None
    if outcome["decision"] == "merge":
        if selected_index is None:
            raise RuntimeError("merge decision has no selected canonical bug")
        bug = updated_bugs[selected_index]
        bug_id = bug.get("bug_id")
        report_id = incoming.get("report_id")
        schema_version = bug.get("schema_version")
        if schema_version not in {"1.0.0", "1.1.0"}:
            raise ValueError("accepted canonical bug must use schema version 1.0.0 or 1.1.0")
        if not isinstance(bug_id, str) or not bug_id:
            raise ValueError("accepted canonical bug must have a bug_id")
        if not isinstance(report_id, str) or not report_id:
            raise ValueError("incoming report must have a report_id before merge")
        source_reports = bug.get("source_reports")
        if not isinstance(source_reports, list):
            raise ValueError("canonical bug source_reports must be a JSON array")
        if any(source.get("report_id") == report_id for source in source_reports):
            raise ValueError(f"report {report_id!r} is already linked to this bug")
        if "report_count" in bug and bug["report_count"] != len(source_reports):
            raise ValueError("canonical bug report_count must equal source_reports length")
        source = incoming.get("source", {})
        received_at = (
            incoming.get("received_at")
            or (source.get("received_at") if isinstance(source, dict) else None)
            or timestamp
        )
        source_reports.append({
            "report_id": report_id,
            "link_type": "supporting",
            "linked_at": received_at,
        })
        bug["report_count"] = len(source_reports)
        bug["schema_version"] = "1.1.0"
        merged_bug_id = bug_id

    return updated_bugs, {
        "decision": outcome["decision"],
        "rationale": outcome["rationale"],
        "incoming_report_id": incoming.get("report_id"),
        "threshold": threshold,
        "k": k,
        "candidates": audit_candidates,
        "merged_bug_id": merged_bug_id,
        "decided_at": timestamp,
    }
