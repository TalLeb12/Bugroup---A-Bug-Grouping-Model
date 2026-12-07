"""
The fixed format every simplified report must follow.

Pydantic checks the LLM's JSON for us: wrong types, missing fields or an
unknown frequency value all raise a ValidationError.
"""
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

Frequency = Literal["once", "recurring", "always", "unknown"]


class StructuredReport(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    missing_info: bool = Field(
        description="True if the report is too vague to say what actually happened."
    )
    steps: list[str] = Field(
        default_factory=list,
        description="Short actions that led to the bug, in order. Empty if unknown.",
    )
    what_happened: Optional[str] = Field(
        default=None, description="The visible problem, in one short sentence."
    )
    location: Optional[str] = Field(
        default=None, description="Where in the game it happened (level, menu, screen, area)."
    )
    frequency: Frequency = Field(
        default="unknown",
        description="once = happened one time; recurring = several times; "
                    "always = every time the steps are done; unknown = not stated.",
    )
