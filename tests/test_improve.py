"""Tests for suggest_improvements: the candidates, the ranking, and the agent tool (fake model, no cost)."""

import json
import pathlib

import pytest
from fakes import FakeModel, text, tool_call

from linesim.agent import LineAgent
from linesim.experiment import replicate
from linesim.improve import candidates, suggest
from linesim.spec import load_spec
from linesim.validate import GateFailed

EXAMPLES = pathlib.Path(__file__).parent.parent / "examples"
FAST = {"n_reps": 3, "run_length": 3_000, "warmup": 300, "base_seed": 1}
LINE = load_spec(EXAMPLES / "three_station_line.json")  # Cut -> Weld (2 machines, the bottleneck) -> Pack


def fast_run(spec):
    return replicate(spec, **FAST)


def test_candidates_cover_every_station_once_per_kind():
    found = [c.description for c in candidates(LINE)]
    assert found == [
        "Cut: 1 → 2 machines",  # Cut is first, so it has no buffer to enlarge
        "Weld: 2 → 3 machines",
        "Weld buffer: 5 → 6",
        "Pack: 1 → 2 machines",
        "Pack buffer: 3 → 4",
    ]
    assert [c.description for c in candidates(LINE, "buffers", buffer_slots=3)] == ["Weld buffer: 5 → 8", "Pack buffer: 3 → 6"]


def test_unlimited_buffers_are_skipped():
    unlimited = LINE.with_station("Pack", buffer_capacity=None)
    assert [c.description for c in candidates(unlimited, "buffers")] == ["Weld buffer: 5 → 6"]
    with pytest.raises(ValueError, match="nothing to try"):
        suggest(unlimited.with_station("Weld", buffer_capacity=None), fast_run, kinds="buffers")


def test_a_candidate_never_changes_the_original_line():
    before = LINE.model_dump()
    changed = candidates(LINE)[1].apply(LINE)
    assert changed.stations[1].machines == 3
    assert LINE.model_dump() == before


def test_the_extra_welder_ranks_first_and_the_ranking_is_sorted():
    found = suggest(LINE, fast_run)
    assert found.best.candidate.description == "Weld: 2 → 3 machines"  # the bottleneck
    gains = [t.gain for t in found.ranked]
    assert gains == sorted(gains, reverse=True)
    assert not found.failed


def test_lower_is_better_metrics_rank_the_biggest_drop_first():
    found = suggest(LINE, fast_run, metric="avg_flow_time")
    changes = [t.comparison.difference.mean for t in found.ranked]
    assert changes == sorted(changes)  # most negative (shortest flow time) first


def test_every_line_is_simulated_once_with_the_same_seeds():
    simulated = []

    def counting_run(spec):
        simulated.append(spec)
        return fast_run(spec)

    suggest(LINE, counting_run)
    assert len(simulated) == 1 + len(candidates(LINE))  # the current line, then each candidate once


def test_a_line_that_fails_the_gate_gets_no_suggestions():
    with pytest.raises(GateFailed) as err:
        suggest(load_spec(EXAMPLES / "overloaded_line.json"), fast_run)
    assert not err.value.gate.passed


def test_agent_tool_returns_a_ranked_list():
    model = FakeModel(tool_call("suggest_improvements", {}), text("Add a third welder."))
    events = []
    agent = LineAgent(settings=FAST, client=model, spec=LINE, on_event=events.append)
    agent.ask("How do I get more output?")
    result = json.loads(agent.messages[2]["content"])
    assert result["ranked"][0]["change"] == "Weld: 2 → 3 machines"
    assert result["ranked"][0]["significant"] is True
    assert [r["rank"] for r in result["ranked"]] == [1, 2, 3, 4, 5]
    assert "Trying Cut: 1 → 2 machines (1 of 5)" in events
    assert agent.spec == LINE  # suggestions never change the current line


def test_agent_tool_errors_go_back_to_the_model():
    model = FakeModel(
        tool_call("suggest_improvements", {"kinds": "paint"}, "c1"),
        tool_call("suggest_improvements", {}, "c2"),
        text("Your line cannot keep up yet."),
    )
    agent = LineAgent(settings=FAST, client=model, spec=load_spec(EXAMPLES / "overloaded_line.json"))
    agent.ask("What should I change?")
    bad_kind, gate_failed = [json.loads(m["content"]) for m in agent.messages if m["role"] == "tool"]
    assert "kinds must be one of" in bad_kind["error"]
    assert gate_failed["validation_gate"]["passed"] is False
