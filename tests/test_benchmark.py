"""Tests for the benchmark: grading, the answer key, and a full run with a fake model (no cost)."""

import json

import pytest
from fakes import FakeModel, text, tool_call

from linesim.benchmark import (
    CASES, FIELDS, FOLLOW_UP, TIERS, check_answer_key, grade, misses, parse_answer, run_benchmark,
    same_line, save_report, saved_reports,
)

FAST = {"n_reps": 3, "run_length": 3_000, "warmup": 300, "base_seed": 1}
BY_ID = {case.id: case for case in CASES}


def answer_block(**values):
    return "```json\n" + json.dumps(values) + "\n```"


def test_cases_are_well_formed():
    assert len(BY_ID) == len(CASES) == 15  # unique ids
    for case in CASES:
        case.spec  # the line is a valid spec
        assert case.tier in TIERS
        assert case.truth and set(case.truth) <= set(FIELDS)
        assert all(f'"{key}"' in case.prompt for key in case.truth)  # it asks for exactly what is graded
    assert BY_ID["buffer_choice"].truth["best_buffer"] == "Grind"  # not Weld, the slowest station


def test_parse_answer_takes_the_last_json_block():
    reply = "First guess " + answer_block(throughput=1.0) + " no wait " + answer_block(throughput=0.8)
    assert parse_answer(reply) == {"throughput": 0.8}
    assert parse_answer('The answer is {"throughput": 0.8}.') == {"throughput": 0.8}  # no code fence
    assert parse_answer("I need to know the buffer size.") is None


def test_grading():
    truth = {"throughput": 0.8, "bottleneck": "Finish", "keeps_up": True}
    grades = grade(truth, {"throughput": 0.82, "bottleneck": " finish ", "keeps_up": True})
    assert all(g["correct"] for g in grades.values())  # 2.5% off is inside the 5% tolerance
    assert grades["throughput"]["error"] == pytest.approx(0.025)

    grades = grade(truth, {"throughput": "1.0 parts/min", "bottleneck": "Mill", "keeps_up": "yes"})
    assert not any(g["correct"] for g in grades.values())
    assert grade(truth, None)["throughput"] == {"truth": 0.8, "given": None, "error": None, "correct": False}


def test_same_line_ignores_names_but_not_buffers():
    case = BY_ID["blocking_unequal"]
    renamed = case.spec.model_copy(update={"name": "My line"})
    assert same_line(renamed, case.spec)
    assert not same_line(case.spec.with_station("Finish", buffer_capacity=2), case.spec)
    assert not same_line(BY_ID["blocking"].spec, case.spec)  # different cycle time


def test_answer_key_matches_the_simulator():
    # Shorter runs than the real benchmark, on the cases that settle quickly; `python -m
    # linesim.benchmark --check` runs every case at full length.
    cases = [BY_ID[i] for i in ("fixed", "parallel", "blocking", "blocking_unequal", "overloaded",
                                "hidden_overload", "three_balanced")]
    rows = check_answer_key(cases, {"n_reps": 5, "run_length": 20_000, "warmup": 1_000, "base_seed": 1})
    assert all(row["ok"] for row in rows), [row for row in rows if not row["ok"]]


def test_full_run_grades_both_contestants(tmp_path):
    case = BY_ID["blocking"]
    model = FakeModel(
        # The agent: writes the spec, simulates, answers.
        tool_call("set_line_spec", case.line, "c1"),
        tool_call("run_simulation", {}, "c2"),
        text("Throughput is 0.80 parts/minute. " + answer_block(throughput=0.80, bottleneck=None)),
        # The LLM alone: the classic mistake of ignoring blocking.
        text("Both stations do 1 part per minute, so about 1.0. " + answer_block(throughput=1.0)),
    )
    report = run_benchmark([case], client=model, settings=FAST, workers=1, progress=lambda line: None)

    agent, alone = report["cases"][0]["attempts"]["agent"], report["cases"][0]["attempts"]["baseline"]
    assert agent["solved"] and agent["spec_ok"]
    assert agent["steps"] == ["set_line_spec", "run_simulation"]
    assert not alone["solved"]
    assert misses(alone) == ["throughput 1 (true 0.8)"]
    assert report["totals"]["agent"]["solved"] == 1 and report["totals"]["baseline"]["solved"] == 0
    # No tools were offered to the LLM alone.
    assert "tools" not in model.requests[-1]

    path = save_report(report, tmp_path)
    assert saved_reports(tmp_path) == [path]
    assert json.loads(path.read_text())["totals"] == report["totals"]


def test_a_clarifying_question_gets_one_follow_up():
    case = BY_ID["mm1"]
    model = FakeModel(text("Is the queue unlimited?"), text(answer_block(throughput=0.8)))
    report = run_benchmark([case], client=model, settings=FAST, contestants=("baseline",),
                           workers=1, progress=lambda line: None)
    assert model.requests[1]["messages"][-1] == {"role": "user", "content": FOLLOW_UP}
    assert report["cases"][0]["attempts"]["baseline"]["answer"] == {"throughput": 0.8}


def test_a_failed_model_call_is_recorded_not_raised():
    model = FakeModel(RuntimeError("network down"), RuntimeError("network down"))
    report = run_benchmark([BY_ID["fixed"]], client=model, settings=FAST, workers=1, progress=lambda line: None)
    for attempt in report["cases"][0]["attempts"].values():
        assert attempt["error"] == "RuntimeError: network down"
        assert not attempt["solved"]
