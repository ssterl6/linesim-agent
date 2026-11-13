"""Replications, confidence intervals and paired comparisons.

Why this module exists
----------------------
One simulation run is one random sample: run it again with another seed and
the throughput comes out a little different. So we never report a single run.
Instead we:

1. run several independent replications (same line, different seeds),
2. average each output across the replications, and
3. put a confidence interval around each average.

"Throughput 0.876 ± 0.004" (95%) means: if we repeated this whole experiment
many times, about 95% of the intervals built this way would contain the true
long-run throughput.

Comparing two scenarios
-----------------------
`compare_results` is a *paired* comparison. Replication k of the baseline and
replication k of the scenario use the same seed, and the model gives every
station its own random stream (see model.py), so both see the same random
cycle times. Subtracting pair by pair cancels most of that shared noise, so
the interval for the difference is much tighter than the two separate
intervals would suggest. This is called "common random numbers".

Choosing the warm-up (Welch's method)
-------------------------------------
A line that starts empty takes a while to fill up; measuring that start-up
biases the results. `welch_warmup` shows how long it takes: average the WIP
over time across the replications, smooth the curve, and see where it levels
off. The validation gate uses it to warn when the warm-up is too short.
"""

import math
import statistics
from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence, Tuple

from scipy import stats

from .model import RunResult, simulate
from .spec import LineSpec

# Outputs of a RunResult that can be compared between scenarios.
METRICS = ("throughput", "avg_wip", "avg_flow_time")
HIGHER_IS_BETTER = {"throughput": True, "avg_wip": False, "avg_flow_time": False}


def metric_unit(spec: LineSpec, metric: str) -> str:
    """Unit of one of the METRICS, e.g. "parts/minute" for throughput."""
    return {"throughput": spec.rate_unit, "avg_wip": "parts", "avg_flow_time": spec.time_unit}[metric]


# --------------------------------------------------------------------------
# Estimate: a mean plus its confidence interval
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Estimate:
    mean: float
    half_width: float  # the interval is mean ± half_width
    level: float = 0.95

    @property
    def low(self) -> float:
        return self.mean - self.half_width

    @property
    def high(self) -> float:
        return self.mean + self.half_width

    def contains(self, value: float) -> bool:
        return self.low <= value <= self.high

    def as_strings(self) -> Tuple[str, str]:
        """(mean, half_width) as text, rounded to the precision the interval supports.

        A half-width of 0.0042 means the third decimal is uncertain, so we show
        4 decimals ("0.8760", "0.0042"). Printing more digits than that would
        claim a precision the experiment does not have.
        """
        hw = self.half_width
        if not math.isfinite(hw) or hw <= 0:
            return f"{self.mean:.4f}", ("∞" if math.isinf(hw) else f"{hw:.4f}")
        decimals = min(6, max(0, 1 - math.floor(math.log10(hw))))
        return f"{self.mean:.{decimals}f}", f"{hw:.{decimals}f}"

    def __str__(self) -> str:
        mean, hw = self.as_strings()
        return f"{mean} ± {hw}"


def confidence_interval(values: Sequence[float], level: float = 0.95) -> Estimate:
    """Mean and t-distribution confidence interval of independent observations.

    half_width = t(level, n-1) * s / sqrt(n), where s is the sample standard
    deviation. We use t instead of the normal distribution because n is small
    (typically 5-30 replications) and s is itself only an estimate.
    """
    n = len(values)
    if n == 0:
        raise ValueError("need at least one value")
    mean = statistics.fmean(values)
    if n == 1:
        return Estimate(mean, math.inf, level)  # one sample says nothing about spread
    std_error = statistics.stdev(values) / math.sqrt(n)
    t = stats.t.ppf((1 + level) / 2, df=n - 1)
    return Estimate(mean, t * std_error, level)


# --------------------------------------------------------------------------
# Running replications
# --------------------------------------------------------------------------
def replicate(
    spec: LineSpec,
    n_reps: int,
    run_length: float,
    warmup: float,
    base_seed: int = 0,
    progress: Optional[Callable[[int, int], None]] = None,
) -> List[RunResult]:
    """Run `n_reps` independent replications. Replication k uses seed base_seed + k.

    `progress(done, total)` is called after each run if given (the dashboard
    uses it to move its progress bar).
    """
    if n_reps < 1:
        raise ValueError("need at least one replication")
    results = []
    for k in range(n_reps):
        results.append(simulate(spec, run_length=run_length, warmup=warmup, seed=base_seed + k))
        if progress is not None:
            progress(k + 1, n_reps)
    return results


# --------------------------------------------------------------------------
# Summaries across replications
# --------------------------------------------------------------------------
@dataclass
class StationSummary:
    name: str
    machines: int
    utilization: Estimate
    blocked: Estimate
    starved: Estimate
    avg_buffer: Optional[Estimate]  # None when the station has no buffer in front


@dataclass
class Summary:
    n_reps: int
    level: float
    throughput: Estimate
    avg_wip: Estimate
    avg_flow_time: Estimate
    stations: List[StationSummary]

    @property
    def busiest(self) -> StationSummary:
        """Station with the highest busy fraction: the simulated bottleneck."""
        return max(self.stations, key=lambda s: s.utilization.mean)


def summarize(results: Sequence[RunResult], level: float = 0.95) -> Summary:
    """Turn a list of replications into means with confidence intervals."""
    if not results:
        raise ValueError("no results to summarize")

    def ci(values):
        return confidence_interval(values, level)

    stations = []
    for i, first in enumerate(results[0].stations):
        per_rep = [r.stations[i] for r in results]  # station i in every replication
        stations.append(
            StationSummary(
                name=first.name,
                machines=first.machines,
                utilization=ci([s.utilization for s in per_rep]),
                blocked=ci([s.blocked for s in per_rep]),
                starved=ci([s.starved for s in per_rep]),
                avg_buffer=None if first.avg_buffer is None else ci([s.avg_buffer for s in per_rep]),
            )
        )
    return Summary(
        n_reps=len(results),
        level=level,
        throughput=ci([r.throughput for r in results]),
        avg_wip=ci([r.avg_wip for r in results]),
        avg_flow_time=ci([r.avg_flow_time for r in results]),
        stations=stations,
    )


# --------------------------------------------------------------------------
# Comparing two scenarios (paired, common random numbers)
# --------------------------------------------------------------------------
@dataclass
class Comparison:
    metric: str
    baseline: Estimate
    scenario: Estimate
    difference: Estimate  # scenario minus baseline, from the paired differences

    @property
    def significant(self) -> bool:
        """True when the interval for the difference excludes 0 (a real effect, not noise)."""
        return not self.difference.contains(0.0)

    @property
    def relative_change(self) -> float:
        return self.difference.mean / self.baseline.mean


def compare_results(
    baseline: Sequence[RunResult],
    scenario: Sequence[RunResult],
    metric: str = "throughput",
    level: float = 0.95,
) -> Comparison:
    """Paired comparison of two sets of replications on one output.

    Both lists must come from `replicate()` with the same n_reps and base_seed,
    so that baseline[k] and scenario[k] used the same random numbers.
    """
    if metric not in METRICS:
        raise ValueError(f"metric must be one of {METRICS}")
    if len(baseline) != len(scenario):
        raise ValueError("baseline and scenario need the same number of replications")
    a = [getattr(r, metric) for r in baseline]
    b = [getattr(r, metric) for r in scenario]
    diffs = [y - x for x, y in zip(a, b)]
    return Comparison(
        metric=metric,
        baseline=confidence_interval(a, level),
        scenario=confidence_interval(b, level),
        difference=confidence_interval(diffs, level),
    )


def compare(
    spec_a: LineSpec,
    spec_b: LineSpec,
    n_reps: int,
    run_length: float,
    warmup: float,
    base_seed: int = 0,
    metric: str = "throughput",
    level: float = 0.95,
) -> Comparison:
    """Run both scenarios with the same seeds, then compare them."""
    base = replicate(spec_a, n_reps, run_length, warmup, base_seed)
    scen = replicate(spec_b, n_reps, run_length, warmup, base_seed)
    return compare_results(base, scen, metric, level)


# --------------------------------------------------------------------------
# Choosing the warm-up (Welch's method)
# --------------------------------------------------------------------------
WELCH_TOLERANCE = 0.05  # smallest band: within 5% of the long-run WIP counts as settled


@dataclass
class WelchCurve:
    """Result of welch_warmup: the curve to plot and the warm-up read from it."""

    times: List[float]  # middle of each time window
    average: List[float]  # WIP in each window, averaged across the replications
    smoothed: List[float]  # moving average of `average` (a few windows shorter)
    level: float  # long-run WIP: average over the second half of the run
    band: float  # the curve counts as settled within level ± band
    warmup: Optional[float]  # suggested warm-up; None if WIP has not settled by mid-run

    @property
    def settled(self) -> bool:
        return self.warmup is not None


def welch_warmup(results: Sequence[RunResult], half_window: int = 2) -> WelchCurve:
    """Welch's method for choosing the warm-up period, plus a rule to read its graph.

    1. Each replication records the average WIP in equal time windows from
       time 0, warm-up included (`RunResult.wip_trace`, see model.py).
    2. Average the replications window by window. Random noise shrinks; the
       start-up shape, which every replication shares, stays.
    3. Smooth with a centered moving average of 2w + 1 windows (w =
       half_window). Near the start the window shrinks so it stays centered.
    4. Read the graph. The long-run level is the average over the second half
       of the run. The curve has settled where it first comes within `band`
       of that level. The band is 5% of the level, or twice the curve's own
       wobble if that is wider, so noise is not mistaken for start-up.

    The wobble is measured around a straight line fitted to the second half,
    so a line whose WIP keeps climbing (overloaded) gets a narrow band and
    never settles in the first half. Then `warmup` is None: there is no
    steady state yet, and the run should be longer.
    """
    traces = [r.wip_trace for r in results]
    m = len(traces[0])
    width = results[0].run_length / m

    # Step 2: average across replications, window by window.
    average = [statistics.fmean(window) for window in zip(*traces)]

    # Step 3: moving average. The last w windows have no full window around them.
    smoothed = []
    for i in range(m - half_window):
        k = min(i, half_window)
        smoothed.append(statistics.fmean(average[i - k : i + k + 1]))

    # Step 4: the long-run level, and the wobble around the trend of the second half.
    half = m // 2
    level = statistics.fmean(average[half:])
    xs = range(half, len(smoothed))
    trend = statistics.linear_regression(xs, smoothed[half:])
    wobble = statistics.pstdev([y - (trend.slope * x + trend.intercept) for x, y in zip(xs, smoothed[half:])])
    band = max(WELCH_TOLERANCE * level, 2 * wobble)

    # The first window inside the band. Only the first half counts: settling later means no steady state.
    first = next((i for i, y in enumerate(smoothed) if abs(y - level) <= band), None)
    settled = first is not None and first < half

    return WelchCurve(
        times=[(i + 0.5) * width for i in range(m)],
        average=average,
        smoothed=smoothed,
        level=level,
        band=band,
        warmup=(first + 1) * width if settled else None,  # end of the first settled window
    )
