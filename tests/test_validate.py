"""Tests for the validation gate."""

import pathlib
from dataclasses import replace

import pytest

from linesim.experiment import replicate
from linesim.spec import LineSpec, load_spec
from linesim.validate import (
    check_conservation, check_engine, check_stability, check_warmup, erlang_c_wip, run_gate,
)

EXAMPLES = pathlib.Path(__file__).parent.parent / "examples"


def _statuses(report):
    return {c.name: c.status for c in report.checks}


def test_erlang_c_matches_mm1_formula():
    # With one server, Erlang C reduces to M/M/1: L = rho / (1 - rho).
    assert erlang_c_wip(0.5, 1.0, 1) == pytest.approx(1.0)
    # M/M/2, lambda 1.2, mu 1 (worked by hand): Lq = 0.675, L = 1.875.
    assert erlang_c_wip(1.2, 1.0, 2) == pytest.approx(1.875)


def test_engine_reproduces_mm2_queue():
    assert check_engine().status == "pass"


@pytest.mark.parametrize("name", ["three_station_line", "random_arrivals_line"])
def test_example_lines_pass_the_gate(name):
    spec = load_spec(EXAMPLES / f"{name}.json")
    report = run_gate(spec, replicate(spec, 5, run_length=5_000, warmup=500))
    assert report.passed, report.failures


def test_overloaded_line_fails_the_gate():
    spec = load_spec(EXAMPLES / "overloaded_line.json")
    report = run_gate(spec, replicate(spec, 5, run_length=5_000, warmup=500))
    assert not report.passed
    statuses = _statuses(report)
    assert statuses["Stability"] == "fail"
    assert statuses["Flow balance"] == "fail"


def test_conservation_catches_a_lost_part():
    spec = load_spec(EXAMPLES / "three_station_line.json")
    results = replicate(spec, 3, run_length=3_000, warmup=300)
    assert check_conservation(results).status == "pass"
    # Pretend the model lost one part in replication 2: in no longer equals out + inside.
    results[1] = replace(results[1], parts_out=results[1].parts_out - 1)
    check = check_conservation(results)
    assert check.status == "fail"
    assert "Replication 2" in check.detail
    assert not run_gate(spec, results).passed


def test_warmup_check_warns_when_the_warmup_is_too_short():
    # A fills a buffer of 200 in front of B; the line is full at about t = 400.
    spec = LineSpec.model_validate(
        {
            "name": "filling",
            "stations": [
                {"name": "A", "cycle_time": {"kind": "constant", "value": 1.0}},
                {"name": "B", "cycle_time": {"kind": "constant", "value": 2.0}, "buffer_capacity": 200},
            ],
        }
    )
    short = check_warmup(spec, replicate(spec, 3, run_length=10_000, warmup=100))
    assert short.status == "warn"
    assert "raise the warm-up" in short.detail
    assert check_warmup(spec, replicate(spec, 3, run_length=10_000, warmup=1_000)).status == "pass"


def test_warmup_check_flags_a_line_that_never_settles():
    spec = load_spec(EXAMPLES / "overloaded_line.json")
    check = check_warmup(spec, replicate(spec, 3, run_length=5_000, warmup=500))
    assert check.status == "warn"
    assert "not settled" in check.detail


def test_stability_warns_near_capacity():
    data = load_spec(EXAMPLES / "three_station_line.json").model_dump()
    # Bottleneck rate is 2 / 2.2 = 0.909; arrivals every 1.12 -> 0.893 -> 98% load.
    data["interarrival"] = {"kind": "exponential", "mean": 1.12}
    assert check_stability(LineSpec.model_validate(data)).status == "warn"
