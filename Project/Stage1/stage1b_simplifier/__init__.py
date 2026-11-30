"""
Stage 1B - simplifier.
Turns a free-text report into a fixed JSON format with an LLM.
"""
from .schema import StructuredReport
from .simplifier import Simplifier, SimplifierError

__all__ = ["Simplifier", "SimplifierError", "StructuredReport"]
