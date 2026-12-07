"""Utilities for reading structured bug reports."""


def _structured_report(report, context):
    if not isinstance(report, dict):
        raise ValueError(f"{context} must be a JSON object")

    if "structured" in report:
        report = report["structured"]
        if not isinstance(report, dict):
            raise ValueError(f"{context}.structured must be a JSON object")

    what_happened = report.get("what_happened")
    if what_happened is not None and not isinstance(what_happened, str):
        raise ValueError(f"{context}.what_happened must be a string or null")

    steps = report.get("steps", [])
    if not isinstance(steps, list) or not all(isinstance(step, str) for step in steps):
        raise ValueError(f"{context}.steps must be a list of strings")

    location = report.get("location")
    if location is not None and not isinstance(location, str):
        raise ValueError(f"{context}.location must be a string or null")

    return what_happened, steps, location


def report_to_text(report, context):
    what_happened, steps, location = _structured_report(report, context)
    fields = []
    if what_happened:
        fields.append(f"what happened: {what_happened}")
    if steps:
        fields.append(f"steps: {' '.join(steps)}")
    if location:
        fields.append(f"location: {location}")
    return " ".join(fields)


def canonical_bug_to_report(bug, context="canonical bug"):
    """Project a canonical bug onto the fields used by the retrieval rankers."""
    if not isinstance(bug, dict):
        raise ValueError(f"{context} must be a JSON object")
    if "what_happened" in bug or "structured" in bug:
        return bug

    title = bug.get("title")
    description = bug.get("description")
    if not isinstance(title, str) or not title.strip():
        raise ValueError(f"{context}.title must be a non-empty string")
    if description is not None and not isinstance(description, str):
        raise ValueError(f"{context}.description must be a string or null")
    return {
        "what_happened": title,
        "steps": [description] if description else [],
        "location": bug.get("location"),
    }
