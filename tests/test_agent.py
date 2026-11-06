"""Tests for the agent loop, with a fake model instead of OpenRouter (no network, no cost)."""

import json
import pathlib
from types import SimpleNamespace

import pytest
from fakes import FakeModel, text, tool_call

from linesim.agent import LineAgent, add_usage, new_usage, system_prompt
from linesim.spec import load_spec

EXAMPLES = pathlib.Path(__file__).parent.parent / "examples"
FAST = {"n_reps": 3, "run_length": 3_000, "warmup": 300, "base_seed": 1}


def tool_results(agent):
    return [json.loads(m["content"]) for m in agent.messages if m["role"] == "tool"]


def example(name):
    return json.loads((EXAMPLES / f"{name}.json").read_text())


def test_agent_fixes_a_rejected_spec_then_simulates():
    bad = example("three_station_line")
    bad["stations"][0]["buffer_capacity"] = 4  # not allowed on the first station
    model = FakeModel(
        tool_call("set_line_spec", bad, "c1"),
        tool_call("set_line_spec", example("three_station_line"), "c2"),
        tool_call("run_simulation", {}, "c3"),
        text("Throughput is about 0.87 parts/minute; Weld is the bottleneck."),
    )
    agent = LineAgent(settings=FAST, client=model)
    reply = agent.ask("Model my cut, weld, pack line")

    rejected, accepted, simulated = tool_results(agent)
    assert rejected["ok"] is False and "buffer_capacity" in rejected["errors"][0]
    assert accepted["ok"] is True
    assert simulated["validation_gate"]["passed"] is True
    assert "parts/minute" in simulated["results"]["throughput"]
    assert agent.spec.name == "Three-station demo line"
    assert reply.startswith("Throughput")
    # Every tool result was sent back to the model before its final answer.
    assert sum(m["role"] == "tool" for m in model.requests[-1]["messages"]) == 3


def test_gate_failure_withholds_the_numbers():
    model = FakeModel(
        tool_call("set_line_spec", example("overloaded_line"), "c1"),
        tool_call("run_simulation", {}, "c2"),
        text("The line cannot keep up."),
    )
    agent = LineAgent(settings=FAST, client=model)
    agent.ask("Parts arrive every minute. Can my line keep up?")
    simulated = tool_results(agent)[1]
    assert simulated["validation_gate"]["passed"] is False
    assert simulated["results"].startswith("withheld")


def test_compare_scenario_reports_a_paired_difference():
    spec = load_spec(EXAMPLES / "three_station_line.json")
    model = FakeModel(tool_call("compare_scenario", {"station": "Weld", "machines": 3}), text("A third welder helps."))
    agent = LineAgent(settings=FAST, client=model, spec=spec)
    agent.ask("What if I add a third welder?")
    result = tool_results(agent)[0]
    assert result["significant"] is True
    assert result["relative_change"].startswith("+")
    assert agent.spec == spec  # a what-if never changes the current line


def test_bad_tool_requests_get_an_error_back_not_a_crash():
    model = FakeModel(
        tool_call("run_simulation", {}, "c1"),  # no line yet
        tool_call("compare_scenario", {"station": "Paint", "machines": 2}, "c2"),  # no such station
        text("I need more information."),
    )
    agent = LineAgent(settings=FAST, client=model, spec=None)
    agent.ask("Run it")
    no_line, _ = tool_results(agent)
    assert "set_line_spec first" in no_line["error"]


def test_failed_model_call_leaves_the_conversation_unchanged():
    model = FakeModel(RuntimeError("network down"))
    history = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "Hello!"}]
    agent = LineAgent(settings=FAST, client=model, messages=history)
    with pytest.raises(RuntimeError):
        agent.ask("Model my line")
    assert len(history) == 2


def test_system_prompt_shows_the_current_line_and_settings():
    spec = load_spec(EXAMPLES / "three_station_line.json")
    prompt = system_prompt(spec, FAST)
    assert '"Weld"' in prompt
    assert "3 replications" in prompt
    assert "none yet" in system_prompt(None, FAST)


def test_usage_adds_up_tokens_and_cost():
    totals = new_usage()
    add_usage(totals, SimpleNamespace(usage=SimpleNamespace(prompt_tokens=1200, completion_tokens=80, cost=0.0032)))
    add_usage(totals, SimpleNamespace(usage=None))  # a reply without usage still counts as a call
    assert totals == {"calls": 2, "prompt_tokens": 1200, "completion_tokens": 80, "cost": 0.0032}


def test_default_runner_simulates_each_line_once(monkeypatch):
    import linesim.agent

    simulated = []
    real = linesim.agent.replicate
    monkeypatch.setattr(linesim.agent, "replicate", lambda spec, **kw: simulated.append(spec.name) or real(spec, **kw))
    spec = load_spec(EXAMPLES / "three_station_line.json")
    model = FakeModel(
        tool_call("run_simulation", {}, "c1"),
        tool_call("compare_scenario", {"station": "Weld", "machines": 3}, "c2"),
        text("Done."),
    )
    LineAgent(settings=FAST, client=model, spec=spec).ask("Simulate it, then try a third welder")
    assert len(simulated) == 2  # the line once, the scenario once; the comparison reused the line's runs
