# linesim-agent

An LLM agent that builds, validates and analyzes discrete-event simulations of
serial production lines (CSC 4700 individual project).

You describe a line in plain English (stations, cycle times, variability,
buffers). The agent turns it into a structured spec, builds a SimPy model,
checks the model against known queueing results, runs replicated experiments,
finds the bottleneck, tests improvements and reports results with confidence
intervals.

## Design idea

The LLM never writes simulation code. It fills in a JSON **spec**
(`linesim/spec.py`); deterministic code (`linesim/model.py`) turns a validated
spec into the simulation. The spec is the work order, the builder is standard
work. This keeps the agent reliable and makes every result reproducible.

```
Describe -> Spec -> Build -> Validate (gate) -> Experiment -> Analyze -> Report
```

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

pytest                                            # tests vs queueing theory
streamlit run app.py                              # dashboard in the browser
python -m linesim examples/three_station_line.json   # same line, in the terminal
python scripts/export_schema.py                   # writes schema/linespec.schema.json
python -m linesim.benchmark --check               # benchmark answer key vs simulator (free)
python -m linesim.benchmark                       # agent vs LLM alone (about $1 of credit)
```

## Agent setup

The agent reaches the model through [OpenRouter](https://openrouter.ai). Put your key in a
`.env` file in the project folder (it is gitignored):

```
OPENROUTER_API_KEY=sk-or-v1-...
```

The default model is `anthropic/claude-sonnet-5.5`; set `LINESIM_MODEL` to try another.
A question usually takes 2 to 4 model calls at about $0.01 each (measured: "What single change would
raise my output the most?" cost $0.026). The simulations run on your computer and cost nothing.
`python -m linesim.agent` starts a terminal chat without the dashboard.

## Dashboard

`streamlit run app.py` opens the dashboard at http://localhost:8501.

* **Agent**: describe a line in plain English. The agent writes the spec (the schema rejects
  mistakes and it fixes them), runs the simulation and the gate, and answers what-if questions.
  Each reply lists the tool steps it took. Every number comes from a tool result.
* **Line diagram**: stations, buffers and capacities, with the capacity bottleneck highlighted.
* **Results**: throughput, WIP and flow time with 95% confidence intervals; where each
  station's time goes (busy / blocked / starved); throughput of every replication.
* **Validation**: every check of the gate. If one fails, results are withheld. Below the checks,
  the warm-up chart (Welch's method): WIP over time averaged across the replications, where the
  line settles, and a button to use that warm-up.
* **Improve**: finds the best single change. It tries one more machine at every station and a
  bigger buffer wherever the buffer is limited, and ranks them with confidence intervals (the
  agent's `suggest_improvements` tool uses the same code).
* **What-if**: add a machine or resize a buffer, rerun with the same random numbers,
  and see whether the change is real or noise (paired comparison).
* **Shifts**: output in real working hours. Set the shift length, breaks, shifts per day, days per
  week and an optional target; each simulated shift is one replication. Shows parts per shift, day
  and week, a safe plan (what 9 shifts in 10 reach), how often a shift hits the target, and what
  starting each shift with an empty line costs (the agent's `simulate_shifts` tool).
* **Spec**: the JSON the simulation is built from, editable and schema-checked.
* **Benchmark**: the saved results of `python -m linesim.benchmark` (see below).

`examples/overloaded_line.json` is there on purpose: it shows the gate refusing to report.

## Benchmark: agent vs the same LLM alone

`linesim/benchmark.py` describes 15 lines in plain English. Every line has an exact answer
(`linesim/theory.py`), so the answer key never comes from our simulator. Two contestants use the
same model and get the same question:

* **Agent**: writes the spec, simulates and runs the validation gate.
* **LLM alone**: no tools. It has to work the answer out itself.

Both end their reply with a JSON answer. A number counts as right within ±5% of the exact answer;
a station name or a yes/no must match.

| Tier | Cases | Where the exact answer comes from |
|---|---|---|
| On paper | 10: fixed times, parallel machines, M/M/1, M/G/1, M/M/3, two stations in series, two-station blocking (2), overload, overload hidden by blocking | textbook formulas |
| Beyond paper | 5: longer lines with small buffers, and one decision (where to add a buffer slot) | the line's Markov chain (up to hundreds of states), solved exactly with numpy |

`python -m linesim.benchmark --check` simulates every case's line and compares it with the
answer key. It makes no model calls and costs nothing. Each run is saved in `results/`.

### Results (run of 2026-11-04, `anthropic/claude-sonnet-5.5`, `results/benchmark-20261104-222516.json`)

| Tier | Agent | LLM alone |
|---|---|---|
| On paper (10 cases) | 10/10 solved, 27/27 answers right | 10/10 solved, 27/27 answers right |
| Beyond paper (5 cases) | 5/5 solved, 11/11 answers right | 1/5 solved, 2/11 answers right |
| Cost | $0.56 | $0.61 |

* **On paper, the model needs no simulator.** It solved every textbook case exactly, including
  two-station blocking (it set up the Markov chain in its head).
* **Beyond paper, it guesses.** It solved the 3-station line (15 states) exactly. On larger lines
  it was 9% to 26% off on throughput or WIP. On the buffer decision it spent its whole budget
  reasoning and never answered. A separate single try with 16,000 tokens also ran out.
* **The agent built the right line from the English description in 15 of 15 cases.** Each of its
  26 graded numbers was within 2% of the exact answer (the largest gap, 1.75%, is simulation noise),
  and each came with a confidence interval.
* **Cost depends on the tier.** On paper, the agent costs more ($0.35 vs $0.08): it calls tools
  where the LLM alone just answers. Beyond paper, it costs less ($0.22 vs $0.53): running a
  simulation is cheaper than reasoning for thousands of tokens.

This run predates the `suggest_improvements` tool. Caveats: one run per case (the LLM's answers vary from run to run), one model, exponential lines
only in the beyond-paper tier (that is what makes an exact answer possible).

## Layout

| Path | Purpose | Status |
|---|---|---|
| `linesim/spec.py` | Pydantic schema for a line (distributions, stations, buffers) | done |
| `linesim/model.py` | SimPy serial line, blocking after service, per-station random streams | done |
| `linesim/experiment.py` | Replications, confidence intervals, paired comparison, Welch warm-up | done |
| `linesim/validate.py` | Validation gate (stability, flow balance, capacity bound, Little's Law, conservation, warm-up, M/M/2 engine check) | done |
| `app.py` | Streamlit dashboard; UI only, calls the library | done |
| `linesim/agent.py` | LLM tool-calling loop (OpenRouter), clarifying questions, what-if tools | done |
| `linesim/improve.py` | Suggest improvements: try every one-step change, rank them (paired) | done |
| `linesim/shifts.py` | Output per shift, day and week in real working hours (terminating simulation) | done |
| `linesim/theory.py` | Exact answers: queueing formulas and an exact Markov-chain solver | done |
| `linesim/benchmark.py` | 15-case benchmark, agent vs LLM alone, graded against `theory.py` | done |
| `results/` | Saved benchmark runs (JSON), shown in the dashboard | |
| `tests/` | Spec, model, experiment, gate, agent, improvement, shift, theory and benchmark tests | ongoing |
| `examples/` | Example line specs | ongoing |

## Modeling assumptions (current scope)

* One part type, serial line, finite or infinite buffers between stations.
* Blocking after service: a finished part waits in the machine if the next buffer is full.
* Machines never break down (stretch goal).
* `buffer_capacity` counts parts waiting, not the part in the machine, and must be at least 1.

## Roadmap

1. Spec + model + sanity tests (done)
2. Experiment runner, validation gate and dashboard (done)
3. LLM layer: description to spec, clarifying questions, tool loop (done)
4. What-if agent: bottleneck detection, scenario proposals, paired comparisons (done)
5. Benchmark set (15 lines with exact answers) and one-shot-LLM baseline (done)
6. Demo, slides, code-review prep
