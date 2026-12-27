"""
The fixed format of the LLM's answer.

Pydantic checks the LLM's JSON for us: a missing field or an unknown confidence
level raises a ValidationError, and the LLM is asked again. Root-cause ids that are
not in the catalog are dropped in classifier.py (the LLM cannot invent a cause).
"""
from typing import Literal

from pydantic import BaseModel, Field

Confidence = Literal["low", "medium", "high"]


class CauseMatch(BaseModel):
    """One root cause from the catalog that this bug belongs to."""
    rc_id: str = Field(description="The id of the root cause, exactly as written in the list, e.g. 'RC-03'.")
    evidence: str = Field(description="What in the reports matches this root cause.")
    confidence: Confidence = Field(description="high = the reports clearly match it (same place, action or system); "
                                               "medium = plausible; low = a guess.")


class Classification(BaseModel):
    # `reason` comes first on purpose: the model explains before it decides.
    reason: str = Field(description="One or two sentences: which root causes fit and why, or why none does.")
    matches: list[CauseMatch] = Field(description="The root causes this bug belongs to, most confident first. "
                                                  "An empty list means Unknown: no root cause in the list fits.")
