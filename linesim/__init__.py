"""linesim: LLM-driven discrete-event simulation of serial production lines."""

from .experiment import (
    Comparison, Estimate, Summary, WelchCurve, compare, compare_results, replicate, summarize, welch_warmup,
)
from .model import RunResult, StationResult, simulate
from .spec import LineSpec, Station, load_spec
from .validate import GateReport, run_gate

__all__ = [
    "LineSpec", "Station", "load_spec",
    "simulate", "RunResult", "StationResult",
    "replicate", "summarize", "compare", "compare_results", "Estimate", "Summary", "Comparison",
    "welch_warmup", "WelchCurve",
    "run_gate", "GateReport",
]
