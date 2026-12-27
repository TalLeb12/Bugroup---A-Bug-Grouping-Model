"""
The fixed format of the LLM's answer when comparing a new report with an existing bug.

Pydantic checks the LLM's JSON for us: a missing field or an unknown decision
raises a ValidationError.
"""
from typing import Literal

from pydantic import BaseModel, Field

Decision = Literal["same", "different", "unsure"]


class MatchDecision(BaseModel):
    # `reason` comes first on purpose: the model explains before it decides.
    reason: str = Field(description="One short sentence: what matches or differs (symptom, place, trigger).")
    decision: Decision = Field(
        description="same = exactly the same bug in other words; different = another bug; "
                    "unsure = not enough information to tell (the report is not merged)."
    )
