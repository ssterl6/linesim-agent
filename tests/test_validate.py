"""Tests for the validation gate."""

import pathlib

import pytest

from linesim.experiment import replicate
from linesim.spec import LineSpec, load_spec
from linesim.validate import check_engine, check_stability, erlang_c_wip, run_gate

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


def test_stability_warns_near_capacity():
    data = load_spec(EXAMPLES / "three_station_line.json").model_dump()
    # Bottleneck rate is 2 / 2.2 = 0.909; arrivals every 1.12 -> 0.893 -> 98% load.
    data["interarrival"] = {"kind": "exponential", "mean": 1.12}
    assert check_stability(LineSpec.model_validate(data)).status == "warn"
