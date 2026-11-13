"""Validation gate: checks that must pass before any result is reported.

Before showing numbers, we check that the model behaves the way theory says
it must. If any check FAILS, the results are withheld. This is the poka-yoke
(mistake-proofing) that makes the agent trustworthy: a bad spec or a model
bug gets caught here instead of ending up in a recommendation.

Every check returns a `Check` with a status and the numbers behind it:

    pass  - fine
    warn  - usable, but needs care (shown, does not block)
    fail  - not trustworthy; the gate fails and results are withheld

The checks
----------
Stability        arrivals must be slower than the bottleneck can work, otherwise
                 the queue grows forever and there is no steady state.
Flow balance     with random arrivals, parts out per unit time must equal parts in.
                 Catches lines that look stable on paper but lose capacity to
                 blocking between stations.
Capacity bound   throughput can never exceed the bottleneck's maximum rate.
Little's Law     average WIP = throughput x average flow time (L = lambda * W).
                 It holds for any stable system, so a mismatch means a bug or no
                 steady state.
Conservation     parts in = parts out + parts still in the line, in every
                 replication. Parts are never created or lost, so any gap is a
                 model bug.
Warm-up          Welch's method (experiment.py) shows when the line has filled
                 up; warns if the warm-up is shorter, or if WIP never settles.
Engine check     the simulator reproduces a textbook M/M/2 queue (Erlang C).
"""

import math
import statistics
from dataclasses import dataclass
from functools import lru_cache
from typing import List, Optional, Sequence

from .experiment import Summary, summarize, welch_warmup
from .model import RunResult, simulate
from .spec import LineSpec
from .theory import erlang_c_wip

LITTLE_TOLERANCE = 0.05  # max relative gap between L and lambda * W
FLOW_TOLERANCE = 0.02  # output may fall this far below the arrival rate before we fail
NEAR_CAPACITY = 0.95  # warn when the offered load is above this fraction of capacity


@dataclass
class Check:
    name: str
    status: str  # "pass", "warn" or "fail"
    detail: str  # one sentence with the numbers behind the verdict


@dataclass
class GateReport:
    checks: List[Check]

    @property
    def passed(self) -> bool:
        return all(c.status != "fail" for c in self.checks)

    @property
    def failures(self) -> List[Check]:
        return [c for c in self.checks if c.status == "fail"]

    @property
    def warnings(self) -> List[Check]:
        return [c for c in self.checks if c.status == "warn"]


class GateFailed(Exception):
    """The current line fails the validation gate, so there is no trustworthy baseline to work from."""

    def __init__(self, gate: GateReport):
        super().__init__("the current line fails the validation gate")
        self.gate = gate


# --------------------------------------------------------------------------
# Checks on the spec (before looking at any results)
# --------------------------------------------------------------------------
def check_stability(spec: LineSpec) -> Check:
    name = "Stability"
    if spec.interarrival is None:
        return Check(name, "pass", "Saturated line: material is always available, so arrivals cannot overload it.")

    arrival_rate = 1.0 / spec.interarrival.mean
    capacity = spec.bottleneck_rate
    load = arrival_rate / capacity
    numbers = (
        f"Parts arrive at {arrival_rate:.3f} {spec.rate_unit}; the bottleneck "
        f"({spec.bottleneck.name}) can do at most {capacity:.3f}. Offered load {load:.0%}."
    )
    if load >= 1:
        return Check(name, "fail", numbers + " The queue grows without limit, so there is no steady state to report.")
    if load > NEAR_CAPACITY:
        return Check(name, "warn", numbers + " Very close to capacity: queues get long and settle slowly.")
    return Check(name, "pass", numbers)


# --------------------------------------------------------------------------
# Checks on the results
# --------------------------------------------------------------------------
def check_flow_balance(spec: LineSpec, summary: Summary) -> Optional[Check]:
    if spec.interarrival is None:
        return None  # a saturated line has no arrival rate to balance against
    arrival_rate = 1.0 / spec.interarrival.mean
    tp = summary.throughput
    if tp.high < arrival_rate * (1 - FLOW_TOLERANCE):
        return Check(
            "Flow balance",
            "fail",
            f"Parts leave at {tp} but arrive at {arrival_rate:.4f} {spec.rate_unit}: the line cannot keep up, "
            "so parts pile up in front of it. (If Stability passed, blocking between stations has cut the "
            "real capacity below the bottleneck rate.)",
        )
    return Check("Flow balance", "pass", f"Parts out ({tp}) match parts in ({arrival_rate:.4f} {spec.rate_unit}).")


def check_capacity_bound(spec: LineSpec, summary: Summary) -> Check:
    tp, capacity = summary.throughput, spec.bottleneck_rate
    where = f"the bottleneck ({spec.bottleneck.name}: {capacity:.4f} {spec.rate_unit})"
    if tp.low > capacity:  # the whole interval is above the limit
        return Check(
            "Capacity bound",
            "fail",
            f"Throughput {tp} is above {where}. A line cannot outrun its slowest station, so this is a model bug.",
        )
    return Check("Capacity bound", "pass", f"Throughput {tp} does not exceed {where}.")


def check_littles_law(summary: Summary, results: Sequence[RunResult]) -> Check:
    wip = summary.avg_wip.mean  # L
    lambda_w = statistics.fmean(r.throughput * r.avg_flow_time for r in results)  # lambda * W
    gap = abs(wip - lambda_w) / max(wip, 1e-12)
    detail = f"Average WIP {wip:.3f} vs throughput × flow time {lambda_w:.3f} (gap {gap:.1%})."
    if math.isnan(gap) or gap > LITTLE_TOLERANCE:
        return Check("Little's Law", "fail", detail + " They should match in steady state.")
    return Check("Little's Law", "pass", detail)


def check_warmup(spec: LineSpec, results: Sequence[RunResult]) -> Check:
    # A warning, never a failure: a short warm-up biases the results a little, it does not make them wrong.
    name = "Warm-up (Welch)"
    curve = welch_warmup(results)
    used, unit = results[0].warmup, spec.time_unit
    if not curve.settled:
        return Check(
            name,
            "warn",
            f"WIP has not settled by the middle of the run (it averages {curve.level:,.2f} parts in the second "
            "half), so there may be no steady state yet. Run longer, or check that the line can keep up.",
        )
    detail = f"WIP settles after about {curve.warmup:,.0f} {unit} (Welch's method); the warm-up is {used:,.0f} {unit}."
    if used < curve.warmup:
        return Check(
            name,
            "warn",
            detail + f" Part of the start-up is being measured: raise the warm-up to at least {curve.warmup:,.0f}.",
        )
    return Check(name, "pass", detail)


def check_conservation(results: Sequence[RunResult]) -> Check:
    # An exact count, not a statistic: there is no tolerance, a single missing part fails.
    broken = [k for k, r in enumerate(results, start=1) if r.parts_in != r.parts_out + r.parts_inside]
    if broken:
        r = results[broken[0] - 1]
        return Check(
            "Conservation",
            "fail",
            f"Replication {broken[0]}: {r.parts_in:,} parts entered, but {r.parts_out:,} left and "
            f"{r.parts_inside:,} are still in the line. Parts were lost or duplicated: this is a model bug.",
        )
    totals = [sum(getattr(r, field) for r in results) for field in ("parts_in", "parts_out", "parts_inside")]
    return Check(
        "Conservation",
        "pass",
        f"Every replication accounts for every part: {totals[0]:,} entered = {totals[1]:,} left "
        f"+ {totals[2]:,} still in the line at the end.",
    )


# --------------------------------------------------------------------------
# Check on the simulator itself
# --------------------------------------------------------------------------
@lru_cache(maxsize=1)  # the answer never changes, so compute it once per session
def check_engine() -> Check:
    arrival_rate, service_rate, servers = 1.2, 1.0, 2
    spec = LineSpec.model_validate(
        {
            "name": "M/M/2 reference",
            "interarrival": {"kind": "exponential", "mean": 1 / arrival_rate},
            "stations": [
                {"name": "S", "machines": servers, "cycle_time": {"kind": "exponential", "mean": 1 / service_rate}}
            ],
        }
    )
    r = simulate(spec, run_length=50_000, warmup=1_000, seed=2024)
    rho = arrival_rate / (servers * service_rate)
    wip = erlang_c_wip(arrival_rate, service_rate, servers)
    util_gap = abs(r.stations[0].utilization - rho) / rho
    wip_gap = abs(r.avg_wip - wip) / wip
    detail = (
        f"M/M/2 reference queue: utilization {r.stations[0].utilization:.3f} vs theory {rho:.3f}, "
        f"WIP {r.avg_wip:.3f} vs Erlang C {wip:.3f}."
    )
    ok = util_gap < 0.03 and wip_gap < 0.08
    return Check("Engine check", "pass" if ok else "fail", detail)


# --------------------------------------------------------------------------
# The gate
# --------------------------------------------------------------------------
def run_gate(spec: LineSpec, results: Sequence[RunResult], level: float = 0.95) -> GateReport:
    """Run every check on a set of replications of `spec`."""
    summary = summarize(results, level)
    checks = [
        check_stability(spec),
        check_flow_balance(spec, summary),
        check_capacity_bound(spec, summary),
        check_littles_law(summary, results),
        check_conservation(results),
        check_warmup(spec, results),
        check_engine(),
    ]
    return GateReport([c for c in checks if c is not None])
