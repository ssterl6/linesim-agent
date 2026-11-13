"""Sanity tests: does the simulation agree with theory we can compute by hand?"""

import pytest

from linesim.model import TRACE_WINDOWS, simulate
from linesim.spec import LineSpec


def _line(stations, interarrival=None):
    return LineSpec.model_validate(
        {"name": "test", "interarrival": interarrival, "stations": stations}
    )


def _expo(name, mean, **extra):
    return {"name": name, "cycle_time": {"kind": "exponential", "mean": mean}, **extra}


def _const(name, value, **extra):
    return {"name": name, "cycle_time": {"kind": "constant", "value": value}, **extra}


def test_mm1_matches_queueing_theory():
    # Arrivals every 2.0 on average, service 1.0 on average: lambda=0.5, mu=1, rho=0.5.
    # Theory: utilization = rho, L = rho/(1-rho) = 1, W = 1/(mu-lambda) = 2.
    spec = _line([_expo("S", 1.0)], interarrival={"kind": "exponential", "mean": 2.0})
    r = simulate(spec, run_length=200_000, warmup=2_000, seed=7)
    assert r.stations[0].utilization == pytest.approx(0.5, rel=0.03)
    assert r.throughput == pytest.approx(0.5, rel=0.03)
    assert r.avg_wip == pytest.approx(1.0, rel=0.08)
    assert r.avg_flow_time == pytest.approx(2.0, rel=0.08)


def test_deterministic_line_runs_at_bottleneck_rate():
    # Cycle times 1, 2, 1 -> station B is the bottleneck, throughput = 1/2.
    # A is blocked half the time, C is starved half the time, B never waits.
    spec = _line(
        [_const("A", 1.0), _const("B", 2.0, buffer_capacity=2), _const("C", 1.0, buffer_capacity=2)]
    )
    r = simulate(spec, run_length=10_000, warmup=500, seed=1)
    a, b, c = r.stations
    assert r.throughput == pytest.approx(0.5, rel=0.01)
    assert b.utilization == pytest.approx(1.0, rel=0.01)
    assert a.utilization == pytest.approx(0.5, rel=0.02)
    assert a.blocked == pytest.approx(0.5, rel=0.02)
    assert c.starved == pytest.approx(0.5, rel=0.02)
    assert r.most_utilized.name == "B"


def test_states_add_up_to_one():
    spec = _line([_expo("A", 1.0), _expo("B", 1.2, machines=2, buffer_capacity=3), _expo("C", 0.9, buffer_capacity=2)])
    r = simulate(spec, run_length=20_000, warmup=1_000, seed=3)
    for s in r.stations:
        assert s.utilization + s.blocked + s.starved == pytest.approx(1.0, abs=1e-9)


def test_throughput_never_exceeds_bottleneck_rate():
    spec = _line([_expo("A", 1.0), _expo("B", 1.0, buffer_capacity=4), _expo("C", 1.0, buffer_capacity=4)])
    r = simulate(spec, run_length=50_000, warmup=2_000, seed=5)
    assert r.throughput <= spec.bottleneck_rate * 1.01


def test_littles_law_holds():
    # In steady state: average WIP = throughput x average flow time.
    spec = _line([_expo("A", 1.0), _expo("B", 1.1, buffer_capacity=3), _expo("C", 0.9, buffer_capacity=3)])
    r = simulate(spec, run_length=100_000, warmup=2_000, seed=11)
    assert r.avg_wip == pytest.approx(r.throughput * r.avg_flow_time, rel=0.03)


def test_bigger_buffers_raise_throughput():
    def throughput(cap):
        spec = _line(
            [_expo("A", 1.0), _expo("B", 1.0, buffer_capacity=cap), _expo("C", 1.0, buffer_capacity=cap)]
        )
        return simulate(spec, run_length=50_000, warmup=2_000, seed=9).throughput

    assert throughput(1) < throughput(10)


@pytest.mark.parametrize(
    "spec",
    [
        # Fixed times: parts finish exactly at the end of the run, the trickiest moment to count.
        _line([_const("A", 1.0), _const("B", 2.0, buffer_capacity=2), _const("C", 1.0, buffer_capacity=2)]),
        # Random arrivals, parallel machines, blocking.
        _line([_expo("A", 0.8), _expo("B", 1.5, machines=2, buffer_capacity=2)],
              interarrival={"kind": "exponential", "mean": 1.0}),
        # Overloaded: thousands of parts are still inside at the end.
        _line([_expo("A", 1.0)], interarrival={"kind": "exponential", "mean": 0.8}),
    ],
    ids=["fixed-times", "random-arrivals", "overloaded"],
)
def test_every_part_is_accounted_for(spec):
    r = simulate(spec, run_length=5_000, warmup=500, seed=4)
    assert r.parts_in == r.parts_out + r.parts_inside


def test_wip_trace_shows_the_line_filling_up():
    # A makes a part every minute, B takes 2: the buffer of 200 fills at 0.5 parts per minute and is
    # full at about t = 400. From then on WIP is 200 waiting + 1 in B + 1 blocked in A = 202.
    spec = _line([_const("A", 1.0), _const("B", 2.0, buffer_capacity=200)])
    r = simulate(spec, run_length=4_000, warmup=1_000, seed=1)
    assert len(r.wip_trace) == TRACE_WINDOWS
    assert r.wip_trace[0] < 20  # first window (0 to 40): the line has only just started
    assert r.wip_trace[-1] == pytest.approx(202)
    # After the warm-up the windows hold the same time average the model reports.
    after_warmup = r.wip_trace[25:]  # windows of 40 minutes: 25 windows = the 1,000 of warm-up
    assert sum(after_warmup) / len(after_warmup) == pytest.approx(r.avg_wip, rel=1e-9)


def test_same_seed_is_reproducible():
    spec = _line([_expo("A", 1.0), _expo("B", 1.3, buffer_capacity=2)])
    r1 = simulate(spec, run_length=5_000, warmup=100, seed=42)
    r2 = simulate(spec, run_length=5_000, warmup=100, seed=42)
    r3 = simulate(spec, run_length=5_000, warmup=100, seed=43)
    assert r1 == r2
    assert r1.throughput != r3.throughput
