"""Output per shift: how many parts the line makes in real working hours.

The rest of linesim answers a long-run question: the line's steady rate
(parts per minute) once it has warmed up. A planner asks something else:
"how many parts do we make in an 8-hour shift, and can we count on 400?"

That is a *terminating* simulation: it has a natural start and end. Here every
replication is one shift, with its own seed, so the shifts are independent and
the spread between them is the real shift-to-shift variation.

How a shift starts (`ShiftPlan.start`)
--------------------------------------
carry_over  parts stay in the buffers between shifts, so a shift picks up where
            the last one stopped. We simulate a warm-up first, then measure one
            shift: a typical shift of a line that is already running.
empty       the line is emptied at the end of every shift. The first parts need
            time to travel down the line, so a shift makes fewer parts than the
            long-run rate suggests. The difference is the start-up loss.

Breaks: the whole line stops and parts wait where they are, so a break just
shortens the productive time of the shift.

Besides the average, the report gives two planning numbers:

* a safe plan: the output that 9 shifts in 10 reach (the 10th percentile);
* how often a shift reaches a target, with a 95% confidence interval.
"""

import math
from dataclasses import dataclass
from typing import Callable, List, Literal, Optional, Sequence

from pydantic import BaseModel, Field, model_validator
from scipy import stats

from .experiment import Estimate, confidence_interval
from .model import RunResult, simulate
from .spec import LineSpec
from .validate import GateFailed, run_gate

DEFAULT_SHIFTS = 100  # shifts to simulate: each one is a replication
UNITS_PER_HOUR = {"second": 3600, "minute": 60, "hour": 1}


class ShiftPlan(BaseModel):
    """When the line works."""

    hours: float = Field(gt=0, le=24, description="length of one shift in hours, breaks included")
    break_minutes: float = Field(
        default=0, ge=0, description="minutes per shift when the whole line stops (lunch, breaks)"
    )
    shifts_per_day: int = Field(default=1, ge=1, le=4)
    days_per_week: int = Field(default=5, ge=1, le=7)
    start: Literal["carry_over", "empty"] = Field(
        default="carry_over",
        description="carry_over: parts stay in the buffers between shifts; empty: the line is emptied after every shift",
    )
    target: Optional[int] = Field(default=None, ge=1, description="parts per shift to reach (optional)")

    @model_validator(mode="after")
    def _check_plan(self):
        if self.break_minutes >= self.hours * 60:
            raise ValueError("the breaks must be shorter than the shift")
        if self.hours * self.shifts_per_day > 24:
            raise ValueError("the shifts do not fit in 24 hours")
        return self

    @property
    def productive_hours(self) -> float:
        return self.hours - self.break_minutes / 60

    def describe(self) -> str:
        """E.g. "8 h shift, 30 min of breaks: 7.5 productive hours"."""
        breaks = f", {self.break_minutes:g} min of breaks" if self.break_minutes else ""
        return f"{self.hours:g} h shift{breaks}: {self.productive_hours:g} productive hours"


def units_per_hour(spec: LineSpec) -> float:
    """How many of the line's time units fit in an hour (60 when times are in minutes)."""
    unit = spec.time_unit.lower()
    unit = unit[:-1] if unit.endswith("s") else unit
    if unit not in UNITS_PER_HOUR:
        raise ValueError(f"work hours need times in seconds, minutes or hours, not {spec.time_unit!r}")
    return UNITS_PER_HOUR[unit]


# --------------------------------------------------------------------------
# A share of shifts, with a confidence interval
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Share:
    """`hits` of `n` shifts, with a 95% confidence interval for the true share."""

    hits: int
    n: int
    low: float
    high: float

    @property
    def value(self) -> float:
        return self.hits / self.n


def wilson(hits: int, n: int, level: float = 0.95) -> Share:
    """Wilson interval for a share. Unlike "p ± z * sqrt(p(1-p)/n)", it stays inside
    0..1 and does not shrink to nothing when every shift (or none) hits the target."""
    z = stats.norm.ppf((1 + level) / 2)
    p = hits / n
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return Share(hits, n, max(0.0, center - half), min(1.0, center + half))


# --------------------------------------------------------------------------
# The report
# --------------------------------------------------------------------------
@dataclass
class ShiftReport:
    plan: ShiftPlan
    shift_time: float  # productive time of one shift, in the line's time unit
    parts: List[int]  # parts finished in each simulated shift
    long_run: Estimate  # parts per shift at the long-run rate, for comparison

    @property
    def per_shift(self) -> Estimate:
        return confidence_interval(self.parts)

    @property
    def per_day(self) -> Estimate:
        return _times(self.per_shift, self.plan.shifts_per_day)

    @property
    def per_week(self) -> Estimate:
        return _times(self.per_day, self.plan.days_per_week)

    @property
    def nine_in_ten(self) -> int:
        """Safe plan: at least 9 shifts in 10 make this many parts (the 10th percentile)."""
        ordered = sorted(self.parts)
        return ordered[len(ordered) // 10]

    @property
    def reaching_target(self) -> Optional[Share]:
        if self.plan.target is None:
            return None
        return wilson(sum(p >= self.plan.target for p in self.parts), len(self.parts))

    @property
    def startup_loss(self) -> Estimate:
        """Long-run parts per shift minus simulated parts per shift.

        With start="empty" this is what starting empty costs. With carry_over
        it should be close to zero. The two intervals are independent, so the
        half-widths combine as sqrt(a^2 + b^2) (approximately).
        """
        shift = self.per_shift
        return Estimate(self.long_run.mean - shift.mean, math.hypot(self.long_run.half_width, shift.half_width))


def _times(e: Estimate, factor: float) -> Estimate:
    """Scale an estimate (2 shifts a day, a rate times hours): the average and its interval scale alike."""
    return Estimate(e.mean * factor, e.half_width * factor, e.level)


def shift_output(
    spec: LineSpec,
    plan: ShiftPlan,
    steady: Sequence[RunResult],
    warmup: float,
    n_shifts: int = DEFAULT_SHIFTS,
    base_seed: int = 1,
    progress: Optional[Callable[[int, int], None]] = None,
) -> ShiftReport:
    """Simulate `n_shifts` independent shifts of `spec`. Shift k uses seed base_seed + k.

    `steady` are the line's ordinary (long-run) replications. They must pass the
    validation gate, and they give the long-run rate to compare with. `warmup`
    is how long a carry_over shift runs before it is measured.
    """
    if n_shifts < 2:
        raise ValueError("need at least 2 shifts for a confidence interval")
    gate = run_gate(spec, steady)
    if not gate.passed:
        raise GateFailed(gate)
    if plan.start == "carry_over" and warmup <= 0:
        raise ValueError("carry_over needs a warm-up longer than 0, so the line is running when the shift starts")

    shift_time = plan.productive_hours * units_per_hour(spec)
    before = warmup if plan.start == "carry_over" else 0.0
    parts = []
    for k in range(n_shifts):
        run = simulate(spec, run_length=before + shift_time, warmup=before, seed=base_seed + k)
        parts.append(run.completed)
        if progress is not None:
            progress(k + 1, n_shifts)

    rate = confidence_interval([r.throughput for r in steady])
    return ShiftReport(plan, shift_time, parts, _times(rate, shift_time))
