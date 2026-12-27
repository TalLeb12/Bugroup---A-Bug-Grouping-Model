"""
Stage 2B - matcher.
An LLM checks whether a new report is exactly the same bug as an existing one.
"""
from .matcher import Matcher, MatcherError
from .schema import MatchDecision

__all__ = ["Matcher", "MatcherError", "MatchDecision"]
