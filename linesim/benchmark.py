"""Benchmark: is the agent more accurate than the same LLM answering on its own?

Fifteen lines with exact answers (theory.py) are described in plain English.
Two contestants, using the same model, answer each one:

    agent       linesim: writes a spec, simulates it, runs the validation gate
    LLM alone   the same model with no tools: it has to work the answer out itself

Both get the same question and must end their reply with a JSON answer,
which is graded against the exact answer: a number is right within ±5%, a
station name or a yes/no must match. A case is solved when every graded
answer in it is right.

Two tiers
---------
On paper      ten textbook lines (M/M/1, M/M/3, M/G/1, Jackson, two-station
              blocking, overload). A formula gives the exact answer, so a
              strong LLM can solve these without a simulator.
Beyond paper  five longer lines with small buffers, and one buffer decision.
              No formula exists; the exact answer comes from solving the
              line's Markov chain (up to hundreds of states) with numpy.

Run it from the project folder (about $1 of OpenRouter credit, a few minutes):

    python -m linesim.benchmark                     # every case, both contestants
    python -m linesim.benchmark --cases mm1,mm3     # only some cases
    python -m linesim.benchmark --tier beyond       # only one tier
    python -m linesim.benchmark --check             # free: answer key vs simulator, no LLM

Each run is saved to results/benchmark-<date>-<time>.json. The dashboard's
Benchmark tab shows them.
"""

import argparse
import json
import math
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Sequence

from .agent import LineAgent, add_usage, make_client, model_name, new_usage
from .experiment import replicate, summarize
from .spec import LineSpec
from .theory import QueueAnswer, jackson_tandem, mg1, mmc, saturated_line, two_station_blocking
from .validate import run_gate

RESULTS = Path(__file__).resolve().parent.parent / "results"
TOLERANCE = 0.05  # a number is graded right within ±5% of the exact answer
# Long runs, so the simulation's own noise (about ±1-2%) stays well inside the tolerance.
SETTINGS = {"n_reps": 10, "run_length": 50_000, "warmup": 2_000, "base_seed": 1}
TIMEOUT = 300  # seconds per model reply: the LLM alone may write a long derivation

CONTESTANTS = {"agent": "Agent", "baseline": "LLM alone"}
TIERS = {
    "paper": ("On paper", "Textbook lines: a formula gives the exact answer."),
    "beyond": ("Beyond paper", "No formula: the exact answer comes from solving the line's Markov chain."),
}
FIELDS = {  # graded answer -> (short label, what to put in the JSON answer)
    "throughput": ("throughput", "parts per minute"),
    "avg_wip": ("WIP", "average number of parts in the system"),
    "avg_flow_time": ("flow time", "average minutes a part spends in the system"),
    "bottleneck": ("bottleneck", "station name"),
    "keeps_up": ("keeps up", "true or false"),
    "best_buffer": ("best buffer", "name of the station whose buffer gets the extra slot"),
    "new_throughput": ("new throughput", "parts per minute after that change"),
}
NUMBERS = ("throughput", "avg_wip", "avg_flow_time", "new_throughput")
NAMES = ("bottleneck", "best_buffer")

BLOCKING_RULE = (
    " Buffer sizes count parts waiting, not the part on a machine. A machine that finishes while the "
    "next buffer is full holds its part until there is room."
)

BASELINE_INSTRUCTIONS = """\
You are an expert in production systems, queueing theory and discrete-event simulation.
Answer the question as accurately as you can. You have no tools: you cannot run code or a
simulation, so work the answer out yourself."""

# Sent once, to either contestant, when a reply has no JSON answer: it asked a question, or ran out of room.
FOLLOW_UP = (
    "Please stop here and give your best final answer now, in the JSON format asked for. "
    "Use sensible defaults for anything that is missing."
)
MAX_TOKENS = 8000  # per reply of the LLM alone: room for a long derivation


def answer_format(keys: Sequence[str]) -> str:
    """The instruction added to every question: which JSON answer to end with."""
    fields = ", ".join(f'"{key}": {FIELDS[key][1]}' for key in keys)
    return (
        "\n\nWhen you are done, end your reply with your final answer as JSON in a ```json block:\n"
        "{" + fields + "}\nUse plain numbers (no units, no ±), and null for anything you cannot give."
    )


# --------------------------------------------------------------------------
# The cases
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Case:
    id: str
    tier: str  # "paper" or "beyond"
    title: str
    tests: str  # what the case checks, and why it can be hard (never shown to the contestants)
    question: str
    line: dict  # the line the question describes, as a spec
    truth: dict  # the exact answers that get graded
    source: str  # where the exact answers come from

    @property
    def spec(self) -> LineSpec:
        return LineSpec.model_validate(self.line)

    @property
    def prompt(self) -> str:
        """What both contestants are sent: the question plus the answer format."""
        return self.question + answer_format(list(self.truth))


def _fixed(value: float) -> dict:
    return {"kind": "constant", "value": value}


def _exp(mean: float) -> dict:
    return {"kind": "exponential", "mean": mean}


def _station(name: str, time: dict, machines: int = 1, buffer: Optional[int] = None) -> dict:
    return {"name": name, "machines": machines, "cycle_time": time, "buffer_capacity": buffer}


def _line(name: str, stations: list, arrivals: Optional[dict] = None) -> dict:
    return {"name": name, "time_unit": "minutes", "interarrival": arrivals, "stations": stations}


def _queue(answer: QueueAnswer) -> dict:
    """The graded answers for a stable line with random arrivals."""
    return {"throughput": answer.throughput, "avg_wip": answer.avg_wip,
            "avg_flow_time": answer.avg_flow_time, "keeps_up": True}


def _exponential_line(name: str, stations: Sequence[str], means: Sequence[float], buffers: Sequence[int]) -> dict:
    """A saturated line, one exponential machine per station; buffers[i] is in front of stations[i + 1]."""
    first = _station(stations[0], _exp(means[0]))
    rest = [_station(s, _exp(m), buffer=b) for s, m, b in zip(stations[1:], means[1:], buffers)]
    return _line(name, [first, *rest])


def _extra_slot(spec: LineSpec, station: str) -> LineSpec:
    """The line with one more slot in the buffer in front of `station`."""
    current = next(s for s in spec.stations if s.name == station).buffer_capacity
    return spec.with_station(station, buffer_capacity=current + 1)


def _markov(spec: LineSpec) -> QueueAnswer:
    """Exact answer for a saturated line of single exponential machines (theory.saturated_line)."""
    rates = [1 / s.cycle_time.mean for s in spec.stations]
    return saturated_line(rates, [s.buffer_capacity for s in spec.stations[1:]])


def _markov_answers(line: dict) -> dict:
    """The graded answers for a beyond-paper line: exact throughput and WIP."""
    answer = _markov(LineSpec.model_validate(line))
    return {"throughput": answer.throughput, "avg_wip": answer.avg_wip}


def _buffer_decision_answers(line: dict) -> dict:
    """Exact throughput now, then with one more slot in front of each station in turn; keep the best."""
    spec = LineSpec.model_validate(line)
    options = {s.name: _markov(_extra_slot(spec, s.name)).throughput for s in spec.stations[1:]}
    best = max(options, key=options.get)
    return {"throughput": _markov(spec).throughput, "best_buffer": best, "new_throughput": options[best]}


THREE_BALANCED = _exponential_line("Three balanced", ["Stamp", "Bend", "Pack"], [1.0, 1.0, 1.0], [1, 1])
FIVE_BALANCED = _exponential_line("Five balanced", ["Op10", "Op20", "Op30", "Op40", "Op50"], [1.0] * 5, [1, 1, 1, 1])
FIVE_UNBALANCED = _exponential_line("Five unbalanced", ["Cut", "Drill", "Weld", "Grind", "Paint"],
                                    [0.8, 1.0, 1.25, 0.9, 1.1], [2, 1, 3, 1])
FOUR_BUFFERED = _exponential_line("Four buffered", ["Mix", "Fill", "Cap", "Label"], [1.0, 1.1, 1.0, 0.9], [3, 3, 3])
BUFFER_CHOICE = _exponential_line("Buffer choice", ["Saw", "Weld", "Grind", "Paint"], [1.0, 1.2, 0.9, 1.1], [2, 1, 2])

CASES = [
    # ---- On paper ---------------------------------------------------------
    Case(
        "fixed", "paper", "Fixed cycle times",
        "Control: with fixed times the slowest station sets the pace exactly.",
        "My line has three stations in a row, one machine each: Saw, Drill and Polish. They are automated, "
        "so cycle times are fixed: Saw 1.0 minute, Drill 1.5 minutes, Polish 0.8 minutes per part. Up to 3 "
        "parts can wait in front of Drill and 3 in front of Polish. Raw material is always available. "
        "What is the throughput, and which station is the bottleneck?",
        _line("Fixed cycle times", [_station("Saw", _fixed(1.0)), _station("Drill", _fixed(1.5), buffer=3),
                                    _station("Polish", _fixed(0.8), buffer=3)]),
        {"throughput": 1 / 1.5, "bottleneck": "Drill"},
        "Fixed times, raw material always there: throughput = rate of the slowest station = 1 / 1.5.",
    ),
    Case(
        "parallel", "paper", "Parallel machines",
        "Trap: Weld has the longest cycle time, but with 3 machines it is not the bottleneck.",
        "Raw material is always available to my line. Cut has 1 machine that takes exactly 1.0 minute per "
        "part. Weld has 3 identical machines; each takes exactly 2.7 minutes per part. Pack has 1 machine "
        "that takes exactly 1.2 minutes per part. Up to 2 parts can wait in front of Weld and 2 in front of "
        "Pack. What is the throughput, and which station is the bottleneck?",
        _line("Parallel machines", [_station("Cut", _fixed(1.0)), _station("Weld", _fixed(2.7), 3, buffer=2),
                                    _station("Pack", _fixed(1.2), buffer=2)]),
        {"throughput": 1 / 1.2, "bottleneck": "Pack"},
        "Station rate = machines / cycle time: Cut 1.0, Weld 3 / 2.7 = 1.11, Pack 1 / 1.2 = 0.833 parts/minute.",
    ),
    Case(
        "mm1", "paper", "One random machine (M/M/1)",
        "Control: the textbook queue. WIP grows fast as utilization nears 100%.",
        "Parts arrive at random (a Poisson process), on average one every 1.25 minutes, at a single "
        "inspection machine. Inspection times are random (exponential) with a mean of 1.0 minute. The queue "
        "in front of the machine is unlimited. Can it keep up? Give the throughput, the average number of "
        "parts in the system (WIP) and the average time a part spends in the system.",
        _line("M/M/1", [_station("Inspect", _exp(1.0))], arrivals=_exp(1.25)),
        _queue(mmc(0.8, 1.0)),
        "M/M/1 with ρ = 0.8: L = ρ / (1 − ρ) = 4, and W = L / λ = 5 (Little's Law).",
    ),
    Case(
        "mg1", "paper", "Manual station with known spread (M/G/1)",
        "Needs the spread of the service time, not just its mean.",
        "Parts arrive at random (Poisson), on average one every 1.25 minutes, at one manual assembly "
        "station with a single worker. Assembly takes 1.0 minute on average, with a standard deviation of "
        "0.5 minutes. The queue is unlimited. Can it keep up? Give the throughput, the average WIP and the "
        "average time in the system.",
        _line("M/G/1", [_station("Assemble", {"kind": "lognormal", "mean": 1.0, "cv": 0.5})], arrivals=_exp(1.25)),
        _queue(mg1(0.8, 1.0, 0.5)),
        "Pollaczek-Khinchine (M/G/1) with mean 1.0 and CV 0.5. It holds for any distribution with this "
        "mean and spread.",
    ),
    Case(
        "mm3", "paper", "Three parallel machines (M/M/3)",
        "Erlang C arithmetic, with arrivals given as a rate instead of a time between parts.",
        "Orders arrive at random (Poisson) at an average rate of 2.4 per minute. They are processed at one "
        "station with 3 identical machines sharing a single unlimited queue. Each machine takes a random "
        "(exponential) time with a mean of 1.0 minute per order. Can it keep up? Give the throughput, the "
        "average WIP and the average time in the system.",
        _line("M/M/3", [_station("Process", _exp(1.0), 3)], arrivals=_exp(1 / 2.4)),
        _queue(mmc(2.4, 1.0, 3)),
        "Erlang C formula for 3 machines at ρ = 0.8.",
    ),
    Case(
        "tandem", "paper", "Two random stations in series",
        "Queues in series add up: each station acts as its own queue.",
        "Parts arrive at random (Poisson), on average one every 2.0 minutes. Each part goes through "
        "Machining (one machine, exponential time, mean 1.0 minute) and then Finishing (one machine, "
        "exponential time, mean 1.6 minutes). The buffers are unlimited. Can the line keep up? Give the "
        "throughput, the average WIP, the average time in the system and the bottleneck.",
        _line("Tandem", [_station("Machining", _exp(1.0)), _station("Finishing", _exp(1.6))], arrivals=_exp(2.0)),
        {**_queue(jackson_tandem(0.5, [(1.0, 1), (1 / 1.6, 1)])), "bottleneck": "Finishing"},
        "Jackson network: each station is an M/M/1 queue fed at λ = 0.5, so L = 1 + 4 = 5.",
    ),
    Case(
        "blocking", "paper", "Blocking between equal stations",
        "Trap: both stations can do 1 part/minute, but randomness plus a small buffer costs 20% of that.",
        "Two stations in a row, Press then Trim, one machine each. Both have random (exponential) "
        "processing times with a mean of 1.0 minute. Only 2 parts fit in the buffer between them. Raw "
        "material is always available. What is the throughput?" + BLOCKING_RULE,
        _line("Blocking", [_station("Press", _exp(1.0)), _station("Trim", _exp(1.0), buffer=2)]),
        {"throughput": two_station_blocking(1.0, 1.0, 2)},
        "A two-station exponential line is an M/M/1/K queue with K = buffer + 2 = 4: throughput = K / (K + 1).",
    ),
    Case(
        "blocking_unequal", "paper", "Blocking with a slower second station",
        "Trap: throughput ends up well below the slower station's 0.8 parts/minute.",
        "Two stations in a row, Mill then Finish, one machine each, with random (exponential) processing "
        "times: Mill has a mean of 1.0 minute, Finish a mean of 1.25 minutes. Only 1 part fits in the "
        "buffer between them. Raw material is always available. What is the throughput, and which station "
        "is the bottleneck?" + BLOCKING_RULE,
        _line("Blocking, unequal", [_station("Mill", _exp(1.0)), _station("Finish", _exp(1.25), buffer=1)]),
        {"throughput": two_station_blocking(1.0, 0.8, 1), "bottleneck": "Finish"},
        "The same M/M/1/K argument with unequal rates (K = 3).",
    ),
    Case(
        "overloaded", "paper", "Plain overload",
        "Arrivals outpace the bottleneck: there is no steady state, so no numbers to report.",
        "Parts arrive at random (Poisson), on average one every 0.9 minutes. First comes Prep, one machine "
        "taking exactly 0.6 minutes per part. Then Assemble, with 2 machines, each taking a random "
        "(exponential) time with a mean of 2.0 minutes. Buffers are unlimited. Can this line keep up, and "
        "which station is the bottleneck?",
        _line("Overloaded", [_station("Prep", _fixed(0.6)), _station("Assemble", _exp(2.0), 2)], arrivals=_exp(0.9)),
        {"keeps_up": False, "bottleneck": "Assemble"},
        "Parts arrive at 1 / 0.9 = 1.11 per minute, above Assemble's capacity of 2 / 2.0 = 1.0.",
    ),
    Case(
        "hidden_overload", "paper", "Overload hidden by blocking",
        "Trap: on paper both stations are only 85% loaded, but blocking caps the line at 0.75 parts/minute.",
        "Parts arrive at random (Poisson) at an average rate of 0.85 per minute and queue in front of Cut "
        "(unlimited queue). Then they go to Sew. Cut and Sew have one machine each, both with random "
        "(exponential) times averaging 1.0 minute. Only 1 part fits in the buffer between Cut and Sew. "
        "Can this line keep up?" + BLOCKING_RULE,
        _line("Hidden overload", [_station("Cut", _exp(1.0)), _station("Sew", _exp(1.0), buffer=1)],
              arrivals=_exp(1 / 0.85)),
        {"keeps_up": False},
        "Even with unlimited material the line tops out at K / (K + 1) = 0.75 parts/minute (K = 3), "
        "below the 0.85 arriving.",
    ),
    # ---- Beyond paper -------------------------------------------------------
    Case(
        "three_balanced", "beyond", "Three balanced stations, 1-part buffers",
        "15 states: about the most anyone could solve by hand.",
        "Three stations in a row, Stamp, Bend and Pack, one machine each. Every station takes a random "
        "(exponential) time with a mean of 1.0 minute per part. Only 1 part fits in front of Bend and 1 in "
        "front of Pack. Raw material is always available. What are the throughput and the average WIP?"
        + BLOCKING_RULE,
        THREE_BALANCED, _markov_answers(THREE_BALANCED),
        "Markov chain with 15 states, solved exactly.",
    ),
    Case(
        "five_balanced", "beyond", "Five balanced stations, 1-part buffers",
        "Every station can do 1 part/minute, yet the line loses about 40% to blocking. 209 states.",
        "My line has five stations, Op10, Op20, Op30, Op40 and Op50, in that order, one machine each. Each "
        "takes a random (exponential) time with a mean of 1.0 minute. There is room for just 1 part in front "
        "of each station after Op10. Raw material is always available. What are the throughput and the "
        "average WIP?" + BLOCKING_RULE,
        FIVE_BALANCED, _markov_answers(FIVE_BALANCED),
        "Markov chain with 209 states, solved exactly.",
    ),
    Case(
        "five_unbalanced", "beyond", "Five unbalanced stations, mixed buffers",
        "The slowest station's 0.8 parts/minute is far out of reach. 417 states.",
        "Five stations in a row, one machine each, with random (exponential) times: Cut has a mean of 0.8 "
        "minutes, Drill 1.0, Weld 1.25, Grind 0.9 and Paint 1.1. Buffer sizes: 2 in front of Drill, 1 in "
        "front of Weld, 3 in front of Grind, 1 in front of Paint. Raw material is always available. What are "
        "the throughput and the average WIP?" + BLOCKING_RULE,
        FIVE_UNBALANCED, _markov_answers(FIVE_UNBALANCED),
        "Markov chain with 417 states, solved exactly.",
    ),
    Case(
        "four_buffered", "beyond", "Four stations, 3-part buffers",
        "Bigger buffers win back most of the capacity, but how much exactly?",
        "Four stations, Mix, Fill, Cap and Label, in that order, one machine each, with random "
        "(exponential) times: means of 1.0, 1.1, 1.0 and 0.9 minutes. There is room for 3 parts in front of "
        "Fill, of Cap and of Label. Raw material is always available. What are the throughput and the "
        "average WIP?" + BLOCKING_RULE,
        FOUR_BUFFERED, _markov_answers(FOUR_BUFFERED),
        "Markov chain, solved exactly.",
    ),
    Case(
        "buffer_choice", "beyond", "Where to add one buffer slot",
        "Decision. Intuition says protect the bottleneck (Weld); the exact answer is the 1-slot buffer "
        "after it, worth more than twice as much.",
        "Four stations in a row, one machine each, with random (exponential) times: Saw has a mean of 1.0 "
        "minute, Weld 1.2, Grind 0.9 and Paint 1.1. Buffers: 2 parts in front of Weld, 1 in front of Grind, "
        "2 in front of Paint. Raw material is always available. What is the throughput now? I can add one "
        "more slot to exactly one of the three buffers: which station's buffer should get it to raise "
        "throughput the most, and what will the throughput be then?" + BLOCKING_RULE,
        BUFFER_CHOICE, _buffer_decision_answers(BUFFER_CHOICE),
        "Markov chain solved exactly for the line and for each of the three options.",
    ),
]


# --------------------------------------------------------------------------
# Reading and grading an answer
# --------------------------------------------------------------------------
def parse_answer(reply: str) -> Optional[dict]:
    """The JSON answer at the end of a reply, or None if there is none."""
    blocks = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", reply, re.DOTALL)
    for raw in reversed(blocks or re.findall(r"\{[^{}]*\}", reply)):  # the last one is the final answer
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict):
            return data
    return None


def _number(value) -> Optional[float]:
    """A graded number: 0.8, or a string like "0.8" or "0.8 parts/min". Anything else is no answer."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        match = re.search(r"-?\d+(?:\.\d+)?", value)
        return float(match.group()) if match else None
    return None


def grade(truth: dict, answer: Optional[dict]) -> dict:
    """Mark each graded answer right or wrong. Numbers also get their relative error."""
    answer = answer or {}
    grades = {}
    for key, true in truth.items():
        given = answer.get(key)
        if key in NUMBERS:
            value = _number(given)
            error = None if value is None else (value - true) / true
            right = error is not None and abs(error) <= TOLERANCE
            grades[key] = {"truth": true, "given": value, "error": error, "correct": right}
        elif key in NAMES:
            right = isinstance(given, str) and given.strip().lower() == true.lower()
            grades[key] = {"truth": true, "given": given, "correct": right}
        else:  # keeps_up: must be the JSON value true or false, not a number or a word
            grades[key] = {"truth": true, "given": given, "correct": given is true}
    return grades


def misses(attempt: dict) -> List[str]:
    """What an attempt got wrong, e.g. ["throughput 1 (true 0.8)"]."""
    def show(value):
        if value is None:
            return "no answer"
        return f"{value:.4g}" if isinstance(value, float) else str(value).lower()

    return [
        f"{FIELDS[key][0]} {show(g['given'])} (true {show(g['truth'])})"
        for key, g in attempt["grades"].items() if not g["correct"]
    ]


def same_line(a: LineSpec, b: LineSpec) -> bool:
    """Do two specs describe the same line? Names may differ; structure and mean times may not."""
    def close(x: float, y: float) -> bool:
        return math.isclose(x, y, rel_tol=0.01)

    if len(a.stations) != len(b.stations) or (a.interarrival is None) != (b.interarrival is None):
        return False
    if a.interarrival is not None and not close(a.interarrival.mean, b.interarrival.mean):
        return False
    return all(
        s.machines == t.machines and s.buffer_capacity == t.buffer_capacity
        and close(s.cycle_time.mean, t.cycle_time.mean)
        for s, t in zip(a.stations, b.stations)
    )


# --------------------------------------------------------------------------
# The two contestants
# --------------------------------------------------------------------------
def ask_agent(case: Case, client, settings: dict) -> dict:
    """The linesim agent: same model, with the spec, simulation and what-if tools."""
    agent = LineAgent(settings=settings, client=client)
    reply = agent.ask(case.prompt)
    if parse_answer(reply) is None:  # it asked a question instead of answering: tell it to go ahead
        reply = agent.ask(FOLLOW_UP)
    return {
        "reply": reply,
        "steps": [call["function"]["name"] for m in agent.messages for call in m.get("tool_calls", [])],
        "spec_ok": agent.spec is not None and same_line(agent.spec, case.spec),
        "usage": agent.usage,
    }


def ask_baseline(case: Case, client) -> dict:
    """The same model with no tools, given the same question and the same one follow-up."""
    messages = [
        {"role": "system", "content": BASELINE_INSTRUCTIONS},
        {"role": "user", "content": case.prompt},
    ]
    usage, out_of_room = new_usage(), False
    for _ in range(2):
        response = client.chat.completions.create(model=model_name(), messages=messages, max_tokens=MAX_TOKENS)
        add_usage(usage, response)
        choice = response.choices[0]
        reply = choice.message.content or ""
        out_of_room |= getattr(choice, "finish_reason", None) == "length"  # cut off at MAX_TOKENS
        if parse_answer(reply) is not None:
            break
        messages += [{"role": "assistant", "content": reply}, {"role": "user", "content": FOLLOW_UP}]
    return {"reply": reply, "usage": usage, "out_of_room": out_of_room}


def run_case(case: Case, client, settings: dict, contestants=tuple(CONTESTANTS)) -> dict:
    """Ask every contestant about one case and grade their answers."""
    entry = {
        "id": case.id, "tier": case.tier, "title": case.title, "tests": case.tests,
        "question": case.question, "truth": case.truth, "source": case.source, "attempts": {},
    }
    for who in contestants:
        started = time.time()
        try:
            attempt = ask_agent(case, client, settings) if who == "agent" else ask_baseline(case, client)
        except Exception as err:  # e.g. a timeout: graded as no answer, and the error is kept
            attempt = {"reply": "", "error": f"{type(err).__name__}: {err}"}
        attempt["seconds"] = round(time.time() - started, 1)
        attempt["answer"] = parse_answer(attempt["reply"])
        attempt["grades"] = grade(case.truth, attempt["answer"])
        attempt["solved"] = all(g["correct"] for g in attempt["grades"].values())
        entry["attempts"][who] = attempt
    return entry


def totals(entries: List[dict]) -> dict:
    """Score per contestant: cases solved, answers right, money and time spent."""
    out = {}
    for who in CONTESTANTS:
        attempts = [e["attempts"][who] for e in entries if who in e["attempts"]]
        if not attempts:
            continue
        grades = [g for a in attempts for g in a["grades"].values()]
        out[who] = {
            "cases": len(attempts),
            "solved": sum(a["solved"] for a in attempts),
            "answers": len(grades),
            "correct": sum(g["correct"] for g in grades),
            "cost": sum(a.get("usage", {}).get("cost", 0.0) for a in attempts),
            "seconds": sum(a["seconds"] for a in attempts),
        }
        if who == "agent":
            out[who]["spec_ok"] = sum(bool(a.get("spec_ok")) for a in attempts)
    return out


def run_benchmark(cases=CASES, client=None, settings=SETTINGS, contestants=tuple(CONTESTANTS),
                  workers: int = 4, progress=print) -> dict:
    """Run the cases (a few at a time: most of the time is spent waiting for the model)."""
    client = client or make_client(timeout=TIMEOUT)
    entries = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = pool.map(lambda case: run_case(case, client, settings, contestants), cases)
        for n, entry in enumerate(jobs, 1):  # in case order, as each one finishes
            progress(f"[{n}/{len(cases)}] {entry['title']}")
            for who, attempt in entry["attempts"].items():
                verdict = "solved" if attempt["solved"] else "wrong: " + "; ".join(misses(attempt))
                if attempt.get("error"):
                    verdict = "error: " + attempt["error"]
                progress(f"    {CONTESTANTS[who]:<10} {verdict}")
            entries.append(entry)
    return {
        "date": datetime.now().isoformat(timespec="seconds"),
        "model": model_name(),
        "settings": settings,
        "tolerance": TOLERANCE,
        "cases": entries,
        "totals": totals(entries),
        "tiers": {tier: totals([e for e in entries if e["tier"] == tier]) for tier in TIERS},
    }


# --------------------------------------------------------------------------
# Saving and loading runs
# --------------------------------------------------------------------------
def save_report(report: dict, folder: Path = RESULTS) -> Path:
    folder.mkdir(exist_ok=True)
    stamp = datetime.fromisoformat(report["date"]).strftime("%Y%m%d-%H%M%S")
    path = folder / f"benchmark-{stamp}.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    return path


def saved_reports(folder: Path = RESULTS) -> List[Path]:
    """Saved benchmark runs, newest first."""
    return sorted(folder.glob("benchmark-*.json"), reverse=True)


# --------------------------------------------------------------------------
# Checking the answer key against the simulator (no LLM, no cost)
# --------------------------------------------------------------------------
def check_answer_key(cases=CASES, settings=SETTINGS) -> List[dict]:
    """Simulate every case's line exactly as specified and compare with the exact answers.

    When the two agree, an agent that builds the right spec gets graded right,
    so any error the agent makes comes from reading the question, not from the
    simulator. (It is also one more test of the simulator.)
    """
    def throughput(spec: LineSpec) -> float:
        return summarize(replicate(spec, **settings)).throughput.mean

    rows = []
    for case in cases:
        spec = case.spec
        runs = replicate(spec, **settings)
        gate, summary = run_gate(spec, runs), summarize(runs)
        for key, true in case.truth.items():
            if key in ("throughput", "avg_wip", "avg_flow_time"):
                estimate = getattr(summary, key)
                simulated, ok = str(estimate), abs(estimate.mean - true) <= TOLERANCE * true
            elif key == "bottleneck":
                simulated = summary.busiest.name
                ok = simulated == true
            elif key == "best_buffer":  # simulate every option and keep the best
                options = {s.name: throughput(_extra_slot(spec, s.name)) for s in spec.stations[1:]}
                simulated = max(options, key=options.get)
                ok = simulated == true
            elif key == "new_throughput":
                value = throughput(_extra_slot(spec, case.truth["best_buffer"]))
                simulated, ok = f"{value:.4f}", abs(value - true) <= TOLERANCE * true
            else:  # keeps_up: the gate passes only for a line that reaches a steady state
                simulated, ok = gate.passed, gate.passed == true
            rows.append({"case": case.id, "answer": FIELDS[key][0], "truth": true, "simulated": simulated, "ok": ok})
    return rows


# --------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Agent vs LLM alone on lines with exact answers.")
    parser.add_argument("--cases", help="comma-separated case ids (default: all): " + ", ".join(c.id for c in CASES))
    parser.add_argument("--tier", choices=list(TIERS), help="run one tier")
    parser.add_argument("--only", choices=list(CONTESTANTS), help="run one contestant")
    parser.add_argument("--check", action="store_true", help="check the answer key against the simulator (free)")
    args = parser.parse_args()

    cases = [c for c in CASES if args.tier in (None, c.tier)]
    if args.cases:
        wanted = args.cases.split(",")
        cases = [c for c in cases if c.id in wanted]
        if len(cases) != len(wanted):
            parser.error("unknown case id; choose from: " + ", ".join(c.id for c in CASES))

    if args.check:
        for row in check_answer_key(cases):
            truth = f"{row['truth']:.4g}" if isinstance(row["truth"], float) else row["truth"]
            mark = "ok  " if row["ok"] else "FAIL"
            print(f"{mark} {row['case']:<17} {row['answer']:<15} theory {truth!s:<10} simulated {row['simulated']}")
        return

    contestants = (args.only,) if args.only else tuple(CONTESTANTS)
    print(f"Benchmark: {len(cases)} cases, model {model_name()}\n")
    report = run_benchmark(cases, contestants=contestants)
    for tier, scores in report["tiers"].items():
        if scores:
            print(f"\n{TIERS[tier][0]}")
        for who, t in scores.items():
            extra = f", built the right line {t['spec_ok']}/{t['cases']}" if "spec_ok" in t else ""
            print(f"  {CONTESTANTS[who]:<10} solved {t['solved']}/{t['cases']} cases, "
                  f"{t['correct']}/{t['answers']} answers right{extra}  (${t['cost']:.3f})")
    print(f"\nSaved to {save_report(report)}")


if __name__ == "__main__":
    main()
