"""Tests for replications, confidence intervals and paired comparisons."""

import math

import pytest

from linesim.experiment import Estimate, compare, compare_results, confidence_interval, replicate, summarize, welch_warmup
from linesim.spec import LineSpec


def _line():
    return LineSpec.model_validate(
        {
            "name": "test",
            "stations": [
                {"name": "A", "cycle_time": {"kind": "exponential", "mean": 1.0}},
                {"name": "B", "cycle_time": {"kind": "exponential", "mean": 1.2}, "buffer_capacity": 3},
            ],
        }
    )


def test_confidence_interval_matches_hand_calculation():
    # mean 3, sample std dev sqrt(2.5), t(0.975, df=4) = 2.776445
    est = confidence_interval([1, 2, 3, 4, 5])
    assert est.mean == 3
    assert est.half_width == pytest.approx(2.776445 * math.sqrt(2.5) / math.sqrt(5), rel=1e-6)
    assert est.low < 3 < est.high


def test_one_value_has_infinite_interval():
    assert math.isinf(confidence_interval([4.2]).half_width)


def test_estimate_rounds_to_supported_precision():
    assert str(Estimate(0.866123, 0.004123)) == "0.8661 ± 0.0041"
    assert str(Estimate(8.5531, 0.0642)) == "8.553 ± 0.064"
    assert str(Estimate(733.2, 77.4)) == "733 ± 77"


def test_replications_use_different_seeds_and_are_reproducible():
    spec = _line()
    a = replicate(spec, 3, run_length=2_000, warmup=100, base_seed=5)
    b = replicate(spec, 3, run_length=2_000, warmup=100, base_seed=5)
    assert a == b
    assert len({r.throughput for r in a}) == 3


def test_summary_has_one_entry_per_station():
    results = replicate(_line(), 4, run_length=2_000, warmup=100)
    s = summarize(results)
    assert [st.name for st in s.stations] == ["A", "B"]
    assert s.stations[0].avg_buffer is None  # saturated line: no buffer in front of A
    assert s.busiest.name == "B"  # B is the slower station


def test_identical_scenarios_differ_by_exactly_zero():
    # Same seeds + same line = same random numbers, so every paired difference is 0.
    spec = _line()
    c = compare(spec, spec, n_reps=4, run_length=2_000, warmup=100)
    assert c.difference.mean == 0
    assert c.difference.half_width == 0
    assert not c.significant


def test_adding_a_machine_at_the_bottleneck_helps():
    spec = _line()
    c = compare(spec, spec.with_station("B", machines=2), n_reps=5, run_length=5_000, warmup=200)
    assert c.difference.mean > 0
    assert c.significant


def test_paired_interval_is_tighter_than_separate_intervals():
    # Common random numbers: the noise shared by both scenarios cancels out.
    spec = _line()
    base = replicate(spec, 8, run_length=5_000, warmup=200)
    scen = replicate(spec.with_station("B", buffer_capacity=6), 8, run_length=5_000, warmup=200)
    c = compare_results(base, scen)
    assert c.difference.half_width < c.baseline.half_width


def test_compare_rejects_unknown_metric_and_unequal_lengths():
    results = replicate(_line(), 2, run_length=1_000, warmup=0)
    with pytest.raises(ValueError):
        compare_results(results, results, metric="profit")
    with pytest.raises(ValueError):
        compare_results(results, results[:1])


# --------------------------------------------------------------------------
# Welch's method for the warm-up
# --------------------------------------------------------------------------
def _filling_line():
    # A makes a part every minute, B takes 2: the buffer of 200 fills at 0.5 parts per minute, so the
    # line is full at about t = 400 and WIP stays at 202 from then on (200 waiting, 1 in B, 1 blocked in A).
    return LineSpec.model_validate(
        {
            "name": "filling",
            "stations": [
                {"name": "A", "cycle_time": {"kind": "constant", "value": 1.0}},
                {"name": "B", "cycle_time": {"kind": "constant", "value": 2.0}, "buffer_capacity": 200},
            ],
        }
    )


def test_welch_finds_when_the_line_is_full():
    curve = welch_warmup(replicate(_filling_line(), 3, run_length=10_000, warmup=1_000))
    assert curve.level == pytest.approx(202)
    assert curve.settled
    assert 400 <= curve.warmup <= 800  # full at 400; the moving average makes it a little cautious
    assert len(curve.average) == len(curve.times) == 100


def test_welch_says_an_overloaded_line_never_settles():
    overloaded = LineSpec.model_validate(
        {
            "name": "overloaded",
            "interarrival": {"kind": "exponential", "mean": 0.8},
            "stations": [{"name": "S", "cycle_time": {"kind": "exponential", "mean": 1.0}}],
        }
    )
    curve = welch_warmup(replicate(overloaded, 3, run_length=5_000, warmup=500))
    assert not curve.settled
    assert curve.warmup is None
