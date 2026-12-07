import json
import unittest

from matching import LLMMatchJudge, resolve_incoming_report


class FixedRanker:
    def rank_reports(self, _report):
        return [
            {"collection_index": 0, "similarity": 0.94},
            {"collection_index": 1, "similarity": 0.82},
        ]

    def retrieve_candidates(self, report, k, threshold):
        return [
            item for item in self.rank_reports(report)
            if item["similarity"] >= threshold
        ][:k]


class FixedJudge:
    def __init__(self, decisions):
        self.decisions = list(decisions)
        self.calls = 0

    def decide(self, _incoming, _candidate):
        self.calls += 1
        return self.decisions.pop(0)


def _bug(bug_id):
    return {
        "schema_version": "1.0.0",
        "bug_id": bug_id,
        "title": "Map crashes after saving",
        "description": "Open the map after saving the game.",
        "source_reports": [{
            "report_id": "original-report",
            "link_type": "origin",
            "linked_at": "2026-01-01T00:00:00Z",
        }],
        "status": "active",
        "superseded_by": None,
    }


def _incoming():
    return {
        "report_id": "incoming-report",
        "what_happened": "The map crashes after I save the game",
        "steps": ["Save the game", "Open the map"],
        "location": "Map screen",
    }


class MatchingTests(unittest.TestCase):
    def setUp(self):
        self.bugs = [_bug("bug-a"), _bug("bug-b")]

    def test_paraphrase_merges_and_updates_count_and_provenance(self):
        judge = FixedJudge([{
            "decision": "merge",
            "rationale": "The symptom and reproduction steps match.",
        }])
        updated, audit = resolve_incoming_report(
            _incoming(), self.bugs, FixedRanker(), judge, k=2, now=None
        )

        self.assertEqual(audit["decision"], "merge")
        self.assertEqual(audit["merged_bug_id"], "bug-a")
        self.assertEqual(updated[0]["report_count"], 2)
        self.assertEqual(updated[0]["schema_version"], "1.1.0")
        self.assertEqual(len(updated[0]["source_reports"]), 2)
        self.assertEqual(updated[0]["source_reports"][-1]["report_id"], "incoming-report")
        self.assertEqual(len(self.bugs[0]["source_reports"]), 1)

    def test_hard_negative_does_not_change_any_bug(self):
        judge = FixedJudge([{
            "decision": "do_not_merge",
            "rationale": "The outcomes differ despite the similar location.",
        }, {
            "decision": "do_not_merge",
            "rationale": "The reproduction conditions differ.",
        }])
        updated, audit = resolve_incoming_report(
            _incoming(), self.bugs, FixedRanker(), judge, k=2
        )

        self.assertEqual(audit["decision"], "do_not_merge")
        self.assertEqual(updated, self.bugs)

    def test_ambiguous_report_abstains_without_calling_llm(self):
        judge = FixedJudge([])
        incoming = {"report_id": "vague", "what_happened": "The game crashes"}

        updated, audit = resolve_incoming_report(
            incoming, self.bugs, FixedRanker(), judge, k=2
        )

        self.assertEqual(audit["decision"], "abstain")
        self.assertEqual(judge.calls, 0)
        self.assertEqual(updated, self.bugs)

    def test_general_candidate_abstains_without_calling_llm(self):
        self.bugs[0]["title"] = "The game crashes"
        self.bugs[0]["description"] = ""
        judge = FixedJudge([])

        updated, audit = resolve_incoming_report(
            _incoming(), self.bugs, FixedRanker(), judge, k=2
        )

        self.assertEqual(audit["decision"], "abstain")
        self.assertEqual(audit["candidates"][0]["decision"], "abstain")
        self.assertEqual(judge.calls, 0)
        self.assertEqual(updated, self.bugs)

    def test_llm_abstention_keeps_reports_separate(self):
        judge = FixedJudge([{
            "decision": "abstain",
            "rationale": "The available reproduction information is inconclusive.",
        }])

        updated, audit = resolve_incoming_report(
            _incoming(), self.bugs, FixedRanker(), judge, k=2
        )

        self.assertEqual(audit["decision"], "abstain")
        self.assertIsNone(audit["merged_bug_id"])
        self.assertEqual(updated, self.bugs)

    def test_only_first_accepted_candidate_is_merged(self):
        judge = FixedJudge([{
            "decision": "merge",
            "rationale": "Both reports describe the same map crash.",
        }])

        updated, audit = resolve_incoming_report(
            _incoming(), self.bugs, FixedRanker(), judge, k=2
        )

        self.assertEqual(audit["merged_bug_id"], "bug-a")
        self.assertEqual(judge.calls, 1)
        self.assertEqual(updated[1], self.bugs[1])

    def test_invalid_llm_response_is_an_error_not_a_merge(self):
        class Client:
            def complete(self, _system, _messages):
                return json.dumps({"decision": "maybe", "rationale": "unclear"})

        judge = LLMMatchJudge(Client())
        with self.assertRaises(ValueError):
            judge.decide(_incoming(), self.bugs[0])


if __name__ == "__main__":
    unittest.main()
