"""Tests for output per shift: hand-checked counts, the planning numbers, and the agent tool (fake model)."""

import json
import pathlib

import pytest
from fakes import FakeModel, text, tool_call
from pydantic import ValidationError

from linesim.agent import LineAgent
from linesim.experiment import Estimate, replicate
from linesim.shifts import ShiftPlan, ShiftReport, shift_output, units_per_hour, wilson
from linesim.spec import LineSpec, load_spec
from linesim.validate import GateFailed

EXAMPLES = pathlib.Path(__file__).parent.parent / "examples"
FAST = {"n_reps": 3, "run_length": 3_000, "warmup": 300, "base_seed": 1}

# Fixed times, so the counts can be worked out by hand: A takes 1 minute, B takes 2 (the bottleneck).
FIXED = LineSpec.model_validate(
    {
        "name": "Fixed two-step line",
        "stations": [
            {"name": "A", "cycle_time": {"kind": "constant", "value": 1.0}},
            {"name": "B", "cycle_time": {"kind": "constant", "value": 2.0}, "buffer_capacity": 1},
        ],
    }
)
SHIFT = ShiftPlan(hours=8, break_minutes=30)  # 7.5 productive hours = 450 minutes


def test_time_units():
    assert units_per_hour(FIXED) == 60
    assert units_per_hour(FIXED.model_copy(update={"time_unit": "seconds"})) == 3600
    assert units_per_hour(FIXED.model_copy(update={"time_unit": "Hours"})) == 1
    with pytest.raises(ValueError, match="seconds, minutes or hours"):
        units_per_hour(FIXED.model_copy(update={"time_unit": "days"}))


def test_impossible_plans_are_rejected():
    with pytest.raises(ValidationError, match="breaks must be shorter"):
        ShiftPlan(hours=1, break_minutes=60)
    with pytest.raises(ValidationError, match="do not fit in 24 hours"):
        ShiftPlan(hours=10, shifts_per_day=3)
    assert SHIFT.describe() == "8 h shift, 30 min of breaks: 7.5 productive hours"


def test_counts_match_the_hand_calculation():
    steady = replicate(FIXED, n_reps=2, run_length=5_000, warmup=500)
    # Starting empty, the first part leaves at minute 3 (1 + 2), then one every 2 minutes:
    # 3, 5, ..., 449 is 224 parts by minute 450.
    empty = shift_output(FIXED, SHIFT.model_copy(update={"start": "empty"}), steady, warmup=1_000, n_shifts=3)
    assert empty.parts == [224, 224, 224]
    # A running line makes one part every 2 minutes: 450 / 2 = 225, the long-run rate times the shift.
    running = shift_output(FIXED, SHIFT, steady, warmup=1_000, n_shifts=3)
    assert running.parts == [225, 225, 225]
    assert running.long_run.mean == pytest.approx(225)
    assert empty.startup_loss.mean == pytest.approx(1)


def test_planning_numbers():
    plan = ShiftPlan(hours=8, shifts_per_day=2, days_per_week=5, target=51)
    report = ShiftReport(plan, 480, list(range(1, 101)), Estimate(50.5, 0.0))  # shifts made 1, 2, ..., 100 parts
    assert report.per_shift.mean == pytest.approx(50.5)
    assert report.per_day.mean == pytest.approx(101) and report.per_week.mean == pytest.approx(505)
    assert report.per_day.half_width == pytest.approx(2 * report.per_shift.half_width)
    assert report.nine_in_ten == 11  # 90 of the 100 shifts made 11 or more
    share = report.reaching_target
    assert (share.hits, share.n) == (50, 100) and share.low < 0.5 < share.high


def test_wilson_interval_stays_sensible_at_the_edges():
    every = wilson(20, 20)
    assert every.high == 1.0 and 0.8 < every.low < 1.0  # not "100% ± 0%"
    assert wilson(0, 20).low == 0.0
    assert wilson(50, 100).low == pytest.approx(0.404, abs=0.001)


def test_carry_over_shifts_agree_with_the_long_run_rate():
    spec = load_spec(EXAMPLES / "three_station_line.json")
    steady = replicate(spec, n_reps=5, run_length=10_000, warmup=1_000)
    report = shift_output(spec, SHIFT, steady, warmup=1_000, n_shifts=40)
    assert report.startup_loss.contains(0.0)


def test_a_line_that_fails_the_gate_gets_no_shift_numbers():
    spec = load_spec(EXAMPLES / "overloaded_line.json")
    with pytest.raises(GateFailed):
        shift_output(spec, SHIFT, replicate(spec, **FAST), warmup=300)


def test_carry_over_needs_a_warmup():
    with pytest.raises(ValueError, match="warm-up"):
        shift_output(FIXED, SHIFT, replicate(FIXED, **FAST), warmup=0)


def test_agent_tool_reports_shift_day_week_and_target():
    model = FakeModel(
        tool_call("simulate_shifts", {"hours": 8, "break_minutes": 30, "shifts_per_day": 2, "target": 224}),
        text("You make 225 parts per shift."),
    )
    agent = LineAgent(settings=FAST, client=model, spec=FIXED)
    agent.ask("We run two 8-hour shifts with 30 minutes of breaks. How many parts per week?")
    result = json.loads(agent.messages[2]["content"])
    assert result["parts_per_shift"].startswith("225")
    assert result["parts_per_week"].startswith("2250")  # 225 x 2 shifts x 5 days
    assert result["at_least_9_in_10_shifts"] == 225
    assert result["target"]["shifts_reaching_it"].startswith("100 of 100")


def test_agent_tool_sends_plan_errors_back():
    model = FakeModel(tool_call("simulate_shifts", {"hours": 1, "break_minutes": 90}), text("Breaks are too long."))
    agent = LineAgent(settings=FAST, client=model, spec=FIXED)
    agent.ask("One-hour shift with a 90-minute break?")
    result = json.loads(agent.messages[2]["content"])
    assert result["ok"] is False and "breaks must be shorter" in result["errors"][0]
