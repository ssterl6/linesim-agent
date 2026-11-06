"""The LLM agent: plain-English description in, validated simulation results out.

Design rule (see spec.py): the LLM never writes simulation code and never
computes a number. It can only call five tools:

    set_line_spec         submit a line as JSON. It is validated against the
                          schema; any errors go back to the LLM so it can fix them.
    run_simulation        run replications and the validation gate on that line.
    compare_scenario      paired what-if comparison (more machines, bigger buffer).
    suggest_improvements  try every one-step change and rank them (improve.py).
    simulate_shifts       parts per shift, day and week in real working hours (shifts.py).

Every number in the agent's reply comes from a tool result. When the
validation gate fails, run_simulation withholds the numbers, so the agent
cannot report them even by mistake.

The loop (`LineAgent.ask`)
--------------------------
1. Send the conversation and the tool definitions to the model.
2. If the model asks for tools, run them and send the results back.
3. Repeat until the model answers in plain text: either the answer or a
   clarifying question. The user's next message continues the conversation.

The model is reached through OpenRouter, which speaks the OpenAI chat API, so
we use the `openai` library pointed at OpenRouter's address. The key comes
from OPENROUTER_API_KEY in .env. Set LINESIM_MODEL to try another model.

Try it in the terminal:  python -m linesim.agent
"""

import json
import os
from pathlib import Path
from typing import Callable, List, Optional

from dotenv import load_dotenv
from openai import OpenAI
from pydantic import ValidationError

from .experiment import METRICS, compare_results, metric_unit, replicate, summarize
from .improve import KINDS, suggest
from .model import RunResult
from .shifts import DEFAULT_SHIFTS, ShiftPlan, shift_output
from .spec import LineSpec
from .validate import GateFailed, GateReport, run_gate

load_dotenv(Path(__file__).resolve().parent.parent / ".env")  # puts the key into os.environ

OPENROUTER_URL = "https://openrouter.ai/api/v1"
DEFAULT_MODEL = "anthropic/claude-sonnet-5.5"
MAX_STEPS = 10  # model calls per user message: a safety limit against endless tool loops
MODEL_TIMEOUT = 60  # seconds to wait for one model reply
DEFAULT_SETTINGS = {"n_reps": 10, "run_length": 10_000, "warmup": 1_000, "base_seed": 1}

Runner = Callable[[LineSpec], List[RunResult]]


# --------------------------------------------------------------------------
# What the model is told
# --------------------------------------------------------------------------
INSTRUCTIONS = """\
You are linesim, an assistant that helps people understand and improve serial production lines
with discrete-event simulation.

How you work
- You never calculate results yourself. Every number you report must come from a tool result,
  quoted as given. The only arithmetic allowed is a unit conversion (parts/minute -> parts/hour).
- To model a line, call set_line_spec with the complete line. If it returns errors, fix them and call it again.
- Then call run_simulation. If the validation gate fails, do not report throughput or any other
  result. Explain in plain words which check failed and why, and suggest a fix.
- For what-if questions (more machines, bigger buffers), call compare_scenario. Say whether the
  change is real (significant) or could be noise, and how big it is.
- When the user asks what to change ("how do I get more output?", "where should an extra buffer slot
  go?"), call suggest_improvements. Report the top changes with their intervals and say which are
  real. An extra machine usually costs far more than a buffer slot, so say which kind each one is.
- For questions about working hours ("how many parts per shift / day / week?", "can we make 2,000
  a week?"), call simulate_shifts. Assume parts stay in the buffers between shifts (start =
  carry_over) unless the user says the line is emptied, and say so. Report the average per shift with
  its interval, the number that 9 shifts in 10 reach, and, if there is a target, how often it is met.

Building the spec
- Stations go in flow order. cycle_time is the time for ONE machine to process one part.
- buffer_capacity is how many parts can wait in front of a station. The first station never has one.
- interarrival = null means raw material is always available. Use it unless the user describes
  how often parts arrive; it gives the line's maximum throughput.
- Choosing a distribution: fixed or automated time -> constant; "between a and b" -> uniform;
  "usually m, never less than a or more than b" -> triangular; manual work with an average ->
  lognormal (cv 0.2 = consistent, 0.4 = fairly variable, 0.6 = very variable); "random" -> exponential.
- If something essential is missing (a cycle time, the number of machines), ask ONE short question
  and offer a sensible default the user can accept. Do not ask about things with an obvious default:
  assume them and say so.

Replying
- Lead with the answer: throughput with its 95% confidence interval and unit, then the bottleneck
  and the evidence (busy share; stations before it blocked, stations after it starved).
- Be brief: a few sentences or a short list. Always list the assumptions you made.
- The user sees a dashboard next to this chat (line diagram, charts, validation details), so you
  do not need to repeat every number.

Current line in the dashboard (the user may have picked or edited it; change this one when asked):
{current_spec}

Simulation settings: {settings}
"""


def system_prompt(spec: Optional[LineSpec], settings: dict) -> str:
    current = spec.model_dump_json(indent=2) if spec is not None else "none yet"
    described = (
        f"{settings['n_reps']} replications of {settings['run_length']} time units each; "
        f"the first {settings['warmup']} are warm-up and not measured."
    )
    return INSTRUCTIONS.format(current_spec=current, settings=described)


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "set_line_spec",
            "description": (
                "Create or replace the production line being modeled. Send the complete line. It is "
                "validated against the schema; if there are errors you get them back: fix them and resend."
            ),
            "parameters": LineSpec.model_json_schema(),  # the same schema pydantic uses to validate
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_simulation",
            "description": (
                "Simulate the current line (several replications) and run the validation gate. Returns "
                "throughput, WIP, flow time and each station's busy/blocked/starved share with 95% "
                "confidence intervals, or only the failed checks if the gate fails."
            ),
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "compare_scenario",
            "description": (
                "What-if: change one station of the current line (number of machines and/or the buffer in "
                "front of it), simulate it with the same random numbers, and compare with the current line. "
                "The current line is not changed."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "station": {"type": "string", "description": "name of the station to change"},
                    "machines": {"type": "integer", "minimum": 1, "description": "new number of machines"},
                    "buffer_capacity": {
                        "type": "integer", "minimum": 1,
                        "description": "new buffer size in front of the station (not for the first station)",
                    },
                    "metric": {"type": "string", "enum": list(METRICS), "description": "default: throughput"},
                },
                "required": ["station"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "suggest_improvements",
            "description": (
                "Find the best single change to the current line. Tries one more machine at every station and "
                "a bigger buffer in front of every station with a limited buffer, simulates each with the same "
                "random numbers, and ranks them, best first, with 95% confidence intervals. "
                "The current line is not changed."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "kinds": {"type": "string", "enum": list(KINDS), "description": "which changes to try (default: both)"},
                    "buffer_slots": {
                        "type": "integer", "minimum": 1,
                        "description": "how many slots a buffer change adds (default: 1)",
                    },
                    "metric": {"type": "string", "enum": list(METRICS), "description": "default: throughput"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "simulate_shifts",
            "description": (
                f"Simulate {DEFAULT_SHIFTS} real working shifts of the current line, each an independent "
                "replication: parts per shift, day and week with 95% confidence intervals, the number that 9 "
                "shifts in 10 reach, and how often a shift reaches a target. The current line is not changed."
            ),
            "parameters": ShiftPlan.model_json_schema(),  # validated with the same pydantic model
        },
    },
]


# --------------------------------------------------------------------------
# Connecting to the model
# --------------------------------------------------------------------------
def has_api_key() -> bool:
    return bool(os.environ.get("OPENROUTER_API_KEY", "").strip())


def make_client(timeout: float = MODEL_TIMEOUT) -> OpenAI:
    if not has_api_key():
        raise RuntimeError("OPENROUTER_API_KEY is not set: put it in the .env file in the project folder.")
    return OpenAI(
        base_url=OPENROUTER_URL,
        api_key=os.environ["OPENROUTER_API_KEY"].strip(),
        default_headers={"X-Title": "linesim-agent"},  # app name shown in your OpenRouter activity
        # Without these, one stuck request can freeze the chat for 10+ minutes. A normal reply takes
        # a few seconds; after `timeout` seconds we retry once, then show an error the user can act on.
        timeout=timeout,
        max_retries=1,
    )


def model_name() -> str:
    return os.environ.get("LINESIM_MODEL", DEFAULT_MODEL)


def new_usage() -> dict:
    return {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "cost": 0.0}


def add_usage(totals: dict, response) -> None:
    """Add one model reply's token counts, and its price in dollars, to a running total.

    OpenRouter reports the price of each call in `usage.cost`.
    """
    totals["calls"] += 1
    usage = getattr(response, "usage", None)
    if usage is None:  # the fake model in the tests sends no usage
        return
    totals["prompt_tokens"] += usage.prompt_tokens or 0
    totals["completion_tokens"] += usage.completion_tokens or 0
    totals["cost"] += getattr(usage, "cost", None) or 0.0


# --------------------------------------------------------------------------
# The agent
# --------------------------------------------------------------------------
class LineAgent:
    """One conversation with the model about one production line.

    The agent keeps no hidden state: the conversation (`messages`) and the
    current line (`spec`) are passed in and can be read back afterwards. The
    dashboard stores both between page reruns and rebuilds the agent each time.
    """

    def __init__(
        self,
        settings: Optional[dict] = None,
        run: Optional[Runner] = None,
        messages: Optional[list] = None,
        spec: Optional[LineSpec] = None,
        client=None,
        on_event: Optional[Callable[[str], None]] = None,
    ):
        self.settings = settings or DEFAULT_SETTINGS
        # How to simulate a line. The dashboard passes its own version that
        # shows a progress bar.
        self.run = run or self._replicate
        self._runs = {}  # finished runs, by line: a what-if reuses the baseline instead of re-simulating it
        self.messages = messages if messages is not None else []  # conversation, without the system prompt
        self.spec = spec
        self.client = client or make_client()
        self.model = model_name()
        self.on_event = on_event or (lambda text: None)  # progress messages for the user interface
        self.usage = new_usage()  # tokens and dollars spent by this agent so far

    def ask(self, text: str) -> str:
        """Send one user message, run tools until the model replies in text, return that reply."""
        start = len(self.messages)
        self.messages.append({"role": "user", "content": text})
        try:
            for _ in range(MAX_STEPS):
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[{"role": "system", "content": system_prompt(self.spec, self.settings)}] + self.messages,
                    tools=TOOLS,
                    max_tokens=2000,
                )
                add_usage(self.usage, response)
                message = response.choices[0].message
                calls = message.tool_calls or []
                self.messages.append(_assistant_message(message.content, calls))
                if not calls:
                    return message.content or ""
                for call in calls:
                    result = self._call_tool(call.function.name, call.function.arguments)
                    self.messages.append({"role": "tool", "tool_call_id": call.id, "content": json.dumps(result)})
        except Exception:
            del self.messages[start:]  # forget the half-finished turn so the conversation stays valid
            raise
        reply = "I stopped because this took too many steps. Could you ask in smaller pieces?"
        self.messages.append({"role": "assistant", "content": reply})
        return reply

    def _replicate(self, spec: LineSpec) -> List[RunResult]:
        """Default runner: simulate a line once, then reuse those runs."""
        key = spec.model_dump_json()
        if key not in self._runs:
            self._runs[key] = replicate(spec, **self.settings)
        return self._runs[key]

    # -- tools --------------------------------------------------------------
    def _call_tool(self, name: str, arguments: str) -> dict:
        tools = {
            "set_line_spec": self._set_line_spec,
            "run_simulation": self._run_simulation,
            "compare_scenario": self._compare_scenario,
            "suggest_improvements": self._suggest_improvements,
            "simulate_shifts": self._simulate_shifts,
        }
        if name not in tools:
            return {"error": f"unknown tool {name!r}"}
        try:
            args = json.loads(arguments or "{}")
        except json.JSONDecodeError:
            return {"error": "the tool arguments were not valid JSON"}
        return tools[name](args)

    def _set_line_spec(self, args: dict) -> dict:
        try:
            spec = LineSpec.model_validate(args)
        except ValidationError as err:
            errors = [f"{'.'.join(str(p) for p in e['loc']) or 'spec'}: {e['msg']}" for e in err.errors()]
            self.on_event(f"The spec had {len(errors)} problem(s); the model is fixing it")
            return {"ok": False, "errors": errors}
        self.spec = spec
        self.on_event(f"Spec accepted: {len(spec.stations)} stations")
        return {
            "ok": True,
            "stations": [s.name for s in spec.stations],
            "capacity_bottleneck": f"{spec.bottleneck.name} ({spec.bottleneck_rate:.4f} {spec.rate_unit})",
        }

    def _run_simulation(self, args: dict) -> dict:
        if self.spec is None:
            return {"error": "there is no line yet: call set_line_spec first"}
        self.on_event("Running the simulation")
        results = self.run(self.spec)
        gate = run_gate(self.spec, results)
        self.on_event("Validation gate passed" if gate.passed else "Validation gate FAILED: results withheld")
        report = {"validation_gate": _gate_dict(gate)}
        if gate.passed:
            report["results"] = _results_dict(self.spec, summarize(results))
        else:
            report["results"] = "withheld: the validation gate failed, so these numbers are not trustworthy"
        return report

    def _compare_scenario(self, args: dict) -> dict:
        if self.spec is None:
            return {"error": "there is no line yet: call set_line_spec first"}
        name = args.get("station", "")
        changes = {k: args[k] for k in ("machines", "buffer_capacity") if args.get(k) is not None}
        metric = args.get("metric") or "throughput"
        if not changes:
            return {"error": "give machines and/or buffer_capacity"}
        if metric not in METRICS:
            return {"error": f"metric must be one of {list(METRICS)}"}
        try:
            scenario = self.spec.with_station(name, **changes)
        except ValueError as err:  # unknown station, or the change makes the line invalid
            return {"error": str(err)}

        change = f"{name}: " + ", ".join(f"{k} = {v}" for k, v in changes.items())
        self.on_event(f"Comparing a what-if ({change})")
        baseline, scenario_runs = self.run(self.spec), self.run(scenario)
        for label, spec, runs in (("current line", self.spec, baseline), ("scenario", scenario, scenario_runs)):
            gate = run_gate(spec, runs)
            if not gate.passed:
                return {"error": f"the {label} fails the validation gate", "validation_gate": _gate_dict(gate)}

        c = compare_results(baseline, scenario_runs, metric)
        return {
            "change": change,
            "metric": metric,
            "unit": metric_unit(self.spec, metric),
            "current_line": str(c.baseline),
            "scenario": str(c.scenario),
            "difference": str(c.difference),
            "relative_change": f"{c.relative_change:+.1%}",
            "significant": c.significant,
            "how_to_read": "significant = true: the 95% interval for the difference excludes 0, so the effect is real.",
        }

    def _suggest_improvements(self, args: dict) -> dict:
        if self.spec is None:
            return {"error": "there is no line yet: call set_line_spec first"}
        metric = args.get("metric") or "throughput"

        def progress(k, total, candidate):
            self.on_event(f"Trying {candidate.description} ({k} of {total})")

        try:
            found = suggest(
                self.spec, self.run, metric,
                kinds=args.get("kinds") or "both",
                buffer_slots=args.get("buffer_slots") or 1,
                on_try=progress,
            )
        except GateFailed as err:
            return {"error": "the current line fails the validation gate", "validation_gate": _gate_dict(err.gate)}
        except ValueError as err:  # a bad argument, or nothing to try
            return {"error": str(err)}

        best = found.best
        self.on_event(f"Best change: {best.candidate.description}" if best else "No change makes a real improvement")
        return {
            "metric": metric,
            "unit": metric_unit(self.spec, metric),
            "current_line": str(found.baseline),
            "ranked": [
                {
                    "rank": k,
                    "change": t.candidate.description,
                    "kind": t.candidate.kind,
                    "scenario": str(t.comparison.scenario),
                    "difference": str(t.comparison.difference),
                    "relative_change": f"{t.comparison.relative_change:+.1%}",
                    "significant": t.comparison.significant,
                }
                for k, t in enumerate(found.ranked, start=1)
            ],
            "failed_validation": [
                {"change": t.candidate.description, "failed_checks": t.failed_checks} for t in found.failed
            ],
            "how_to_read": (
                "Ranked best first. significant = true: the 95% interval for the difference excludes 0, so the "
                "effect is real; false: it could be noise. A real change under 1% is too small to matter in "
                "practice. Changes in failed_validation are not trustworthy."
            ),
        }

    def _simulate_shifts(self, args: dict) -> dict:
        if self.spec is None:
            return {"error": "there is no line yet: call set_line_spec first"}
        try:
            plan = ShiftPlan.model_validate(args)
        except ValidationError as err:
            return {"ok": False, "errors": [e["msg"] for e in err.errors()]}
        self.on_event(f"Simulating {DEFAULT_SHIFTS} shifts ({plan.describe()})")
        try:
            report = shift_output(
                self.spec, plan, self.run(self.spec),
                warmup=self.settings["warmup"], base_seed=self.settings["base_seed"],
            )
        except GateFailed as err:
            return {"error": "the current line fails the validation gate", "validation_gate": _gate_dict(err.gate)}
        except ValueError as err:  # e.g. times in days, or no warm-up
            return {"error": str(err)}

        days = plan.days_per_week
        result = {
            "shift": plan.describe(),
            "start": {
                "carry_over": "carry_over: parts stay in the buffers between shifts",
                "empty": "empty: the line starts every shift empty",
            }[plan.start],
            "simulated_shifts": len(report.parts),
            "parts_per_shift": f"{report.per_shift} parts",
            "parts_per_day": f"{report.per_day} parts ({plan.shifts_per_day} shift(s))",
            "parts_per_week": f"{report.per_week} parts ({days} day(s))",
            "at_least_9_in_10_shifts": report.nine_in_ten,
            "fewest_and_most_in_one_shift": [min(report.parts), max(report.parts)],
            "long_run_rate_gives": f"{report.long_run} parts per shift",
            "how_to_read": (
                "Each ± is a 95% confidence interval for the average. Single shifts vary much more: see "
                "at_least_9_in_10_shifts and fewest_and_most_in_one_shift. With start = empty, the gap to "
                "long_run_rate_gives is the start-up loss."
            ),
        }
        share = report.reaching_target
        if share is not None:
            result["target"] = {
                "parts_per_shift": plan.target,
                "shifts_reaching_it": (
                    f"{share.hits} of {share.n} ({share.value:.0%}; 95% CI {share.low:.0%} to {share.high:.0%})"
                ),
            }
        return result


# --------------------------------------------------------------------------
# Helpers: turn library objects into plain JSON for the model
# --------------------------------------------------------------------------
def _assistant_message(content: Optional[str], calls) -> dict:
    message = {"role": "assistant", "content": content or ("" if not calls else None)}
    if calls:
        message["tool_calls"] = [
            {"id": c.id, "type": "function", "function": {"name": c.function.name, "arguments": c.function.arguments}}
            for c in calls
        ]
    return message


def _gate_dict(gate: GateReport) -> dict:
    return {"passed": gate.passed, "checks": [{"name": c.name, "status": c.status, "detail": c.detail} for c in gate.checks]}


def _results_dict(spec: LineSpec, s) -> dict:
    def pct(e):
        return f"{e.mean:.1%} ± {e.half_width:.1%}"

    return {
        "replications": s.n_reps,
        "throughput": f"{s.throughput} {spec.rate_unit}",
        "average_wip": f"{s.avg_wip} parts",
        "average_flow_time": f"{s.avg_flow_time} {spec.time_unit}",
        "busiest_station": s.busiest.name,
        "capacity_bottleneck": spec.bottleneck.name,
        "stations": [
            {
                "name": st.name,
                "machines": st.machines,
                "busy": pct(st.utilization),
                "blocked": pct(st.blocked),
                "starved": pct(st.starved),
                "average_queue": None if st.avg_buffer is None else f"{st.avg_buffer} parts",
            }
            for st in s.stations
        ],
        "note": "Every ± is a 95% confidence interval across replications.",
    }


# --------------------------------------------------------------------------
# Terminal chat, for testing without the dashboard
# --------------------------------------------------------------------------
def main() -> None:
    agent = LineAgent(on_event=lambda text: print(f"  · {text}"))
    print(f"linesim agent ({agent.model}). Describe your production line. Ctrl+C to quit.")
    while True:
        try:
            text = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if text:
            print("\nagent>", agent.ask(text))


if __name__ == "__main__":
    main()
