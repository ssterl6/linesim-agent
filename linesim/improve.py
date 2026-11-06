"""Suggest improvements: try every one-step change to a line and rank them.

compare_scenario answers "what happens if I change X?". This module answers
the question that comes first: "what should I change?"

How it works
------------
1. List the candidates (`candidates`): one more machine at each station, and
   a bigger buffer in front of each station whose buffer is limited.
2. Simulate each candidate with the same seeds as the current line (common
   random numbers, see experiment.py) and run the validation gate on it.
3. Compare each candidate with the current line (paired) and rank them, best
   improvement first (`suggest`).

Nothing is guessed: a candidate's place in the ranking comes only from its
simulated difference, and every difference has a 95% confidence interval.
A difference whose interval includes zero could be noise, and is marked so.

Each candidate is labeled with its kind ("machine" or "buffer"), because an
extra machine usually costs far more than an extra buffer slot. The ranking
says which change helps most, not which one is worth the money.
"""

from dataclasses import dataclass
from typing import Callable, List, Optional

from .experiment import HIGHER_IS_BETTER, METRICS, Comparison, Estimate, compare_results, confidence_interval
from .model import RunResult
from .spec import LineSpec
from .validate import GateFailed, run_gate

Runner = Callable[[LineSpec], List[RunResult]]  # simulates a line: replications with fixed seeds
KINDS = ("both", "machines", "buffers")  # which kinds of change to try


@dataclass(frozen=True)
class Candidate:
    """One small change to one station."""

    station: str
    kind: str  # "machine" or "buffer"
    old: int
    new: int

    @property
    def description(self) -> str:
        if self.kind == "machine":
            return f"{self.station}: {self.old} → {self.new} machines"
        return f"{self.station} buffer: {self.old} → {self.new}"

    def apply(self, spec: LineSpec) -> LineSpec:
        """The line with this change made (a copy: `spec` itself is not changed)."""
        field = "machines" if self.kind == "machine" else "buffer_capacity"
        return spec.with_station(self.station, **{field: self.new})


@dataclass
class Tried:
    """A candidate after simulation."""

    candidate: Candidate
    comparison: Optional[Comparison]  # None when the candidate failed the validation gate
    failed_checks: List[str]  # names of the gate checks it failed (empty when it passed)

    @property
    def gain(self) -> float:
        """How much better the metric gets, as a fraction of the current value (negative = worse)."""
        sign = 1 if HIGHER_IS_BETTER[self.comparison.metric] else -1
        return sign * self.comparison.relative_change

    @property
    def helps(self) -> bool:
        """A real improvement: better, and the interval for the difference excludes zero."""
        return self.comparison.significant and self.gain > 0


@dataclass
class Suggestions:
    metric: str
    baseline: Estimate  # the current line's value of the metric
    ranked: List[Tried]  # passed the gate, best first
    failed: List[Tried]  # failed the gate, so not compared

    @property
    def best(self) -> Optional[Tried]:
        """The top real improvement, or None if no change makes a real improvement."""
        return next((t for t in self.ranked if t.helps), None)


def candidates(spec: LineSpec, kinds: str = "both", buffer_slots: int = 1) -> List[Candidate]:
    """Every one-step change, station by station.

    The first station has no buffer, and an unlimited buffer cannot get bigger,
    so neither gets a buffer candidate.
    """
    if kinds not in KINDS:
        raise ValueError(f"kinds must be one of {list(KINDS)}")
    if buffer_slots < 1:
        raise ValueError("buffer_slots must be at least 1")
    found = []
    for s in spec.stations:
        if kinds in ("both", "machines"):
            found.append(Candidate(s.name, "machine", s.machines, s.machines + 1))
        if kinds in ("both", "buffers") and s.buffer_capacity is not None:
            found.append(Candidate(s.name, "buffer", s.buffer_capacity, s.buffer_capacity + buffer_slots))
    return found


def suggest(
    spec: LineSpec,
    run: Runner,
    metric: str = "throughput",
    kinds: str = "both",
    buffer_slots: int = 1,
    on_try: Optional[Callable[[int, int, Candidate], None]] = None,
) -> Suggestions:
    """Simulate every candidate, compare each with the current line, and rank them.

    `run` must give every line the same seeds (like `replicate` with a fixed
    base_seed), so that the comparisons are paired. `on_try(k, total, candidate)`
    is called before candidate k is simulated, for progress messages.
    """
    if metric not in METRICS:
        raise ValueError(f"metric must be one of {list(METRICS)}")
    todo = candidates(spec, kinds, buffer_slots)
    if not todo:
        raise ValueError("there is nothing to try: no station has a limited buffer to enlarge")

    baseline = run(spec)
    gate = run_gate(spec, baseline)
    if not gate.passed:
        raise GateFailed(gate)

    ranked, failed = [], []
    for k, candidate in enumerate(todo, start=1):
        if on_try is not None:
            on_try(k, len(todo), candidate)
        scenario = candidate.apply(spec)
        runs = run(scenario)
        scenario_gate = run_gate(scenario, runs)
        if scenario_gate.passed:
            ranked.append(Tried(candidate, compare_results(baseline, runs, metric), []))
        else:
            failed.append(Tried(candidate, None, [c.name for c in scenario_gate.failures]))

    ranked.sort(key=lambda t: t.gain, reverse=True)
    current = confidence_interval([getattr(r, metric) for r in baseline])
    return Suggestions(metric, current, ranked, failed)
