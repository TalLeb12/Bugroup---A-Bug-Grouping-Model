"""
The fixed formats of everything the LLM writes.

Pydantic checks the LLM's JSON for us: wrong types, missing fields or an
unknown value all raise a ValidationError, and the LLM is asked again.
"""
from typing import Literal, Optional

from pydantic import BaseModel, Field

# ---------------------------------------------------------------- Step 1: root causes


class RootCause(BaseModel):
    name: str = Field(description="Short name, e.g. 'Audio streaming in large levels'.")
    system: str = Field(description="The game system it lives in, e.g. audio, save/load, physics, UI, networking.")
    description: str = Field(description="What is technically wrong, in 1-2 sentences.")
    affected_areas: list[str] = Field(description="Places or features of THIS game where it shows up.")
    typical_symptoms: list[str] = Field(description="3-5 different things a player would see.")


class RootCauseList(BaseModel):
    root_causes: list[RootCause]


# ---------------------------------------------------------------- Step 2: bugs
# The same format Stage 1B outputs, so synthetic bugs look like real ones.
Frequency = Literal["once", "recurring", "always", "unknown"]


class StructuredReport(BaseModel):
    missing_info: bool = False
    steps: list[str] = Field(default_factory=list, description="Short actions that led to the bug, in order.")
    what_happened: Optional[str] = Field(default=None, description="The visible problem, in one short sentence.")
    location: Optional[str] = Field(default=None, description="Where in the game it happened.")
    frequency: Frequency = "unknown"


class GeneratedReport(BaseModel):
    report: str = Field(description="What the player wrote, in their own voice. Only what they saw.")
    structured: StructuredReport


class GeneratedBug(BaseModel):
    title: str = Field(description="The bug in one short line, as a developer would name it.")
    location: Optional[str] = None
    root_causes: list[str] = Field(description="Ids of the root causes behind this bug ([] for standalone bugs).")
    evidence: str = Field(description="How the root cause(s) lead to this bug; for standalone bugs, why none do.")
    reports: list[GeneratedReport]


class BugBatch(BaseModel):
    bugs: list[GeneratedBug]


# ---------------------------------------------------------------- Step 3: quality check


class QualityCheck(BaseModel):
    # `reason` comes first on purpose: the model explains before it decides.
    reason: str = Field(description="One or two sentences explaining the answers below.")
    cause_fits: bool = Field(description="The labeled root cause(s) really could produce this bug "
                                         "(for a bug with no root cause: none of the listed causes would produce it).")
    reports_match_bug: bool = Field(description="Every report describes this same bug, not another one.")
    reports_leak_cause: bool = Field(description="A report names the technical cause, which a player could not know.")
