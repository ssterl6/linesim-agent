"""Turn a validated LineSpec into a SimPy model and run it.

Flow logic: "blocking after service"
------------------------------------
A machine takes a part from the buffer in front of it, processes it, then tries
to put it in the next station's buffer. If that buffer is full, the machine
sits there holding the finished part (BLOCKED) until space opens up. If the
buffer in front of a machine is empty, the machine waits (STARVED).
Every machine is therefore always in exactly one of three states:

    busy     - processing a part
    blocked  - finished, but the downstream buffer is full
    starved  - waiting for a part from upstream

Utilization, blocked and starved fractions per station add up to 1. These
fractions are the raw evidence the analysis agent will use to name the
bottleneck (high utilization, starved downstream, blocked upstream).

Random numbers
--------------
Each station has its own random stream, seeded from (seed, station name).
Changing one station's parameters or a buffer size does not shift the random
numbers used by the others. This is "common random numbers": two what-if
scenarios run with the same seed see the same random cycle times, so their
difference is much less noisy. (Used in Week 4 for paired comparisons.)

Warm-up
-------
Everything is measured only after `warmup`. A line that starts empty is not
in steady state; including that start-up period biases the results.
One thing ignores the warm-up on purpose: `wip_trace`, the average WIP in
each of TRACE_WINDOWS equal slices of the run, starting at time 0. It shows
the line filling up, which is what Welch's method (experiment.py) needs to
tell how long the warm-up should be.

Conservation
------------
The model counts every part that enters and leaves during the whole run.
At the end it also counts the parts it can find in the line (in a buffer,
or held by a busy or blocked machine). The validation gate checks that
in = out + inside, so a part that gets lost or duplicated is caught.
"""

import math
import random
from dataclasses import dataclass
from typing import List, Optional

import simpy

from .spec import LineSpec


# --------------------------------------------------------------------------
# Small measurement helpers
# --------------------------------------------------------------------------
@dataclass
class Part:
    created: float  # time the part entered the system


class TimeAverage:
    """Time-weighted average of a piecewise-constant level (WIP, buffer content).

    Call update(now, new_level) every time the level changes. Time before the
    warm-up is ignored.
    """

    def __init__(self, warmup: float):
        self.warmup = warmup
        self.last_t = 0.0
        self.last_level = 0
        self.area = 0.0  # integral of level over time, after warm-up

    def update(self, now: float, level: int) -> None:
        start = max(self.last_t, self.warmup)
        if now > start:
            self.area += self.last_level * (now - start)
        self.last_t = now
        self.last_level = level

    def mean(self, end: float) -> float:
        self.update(end, self.last_level)  # close the final interval
        return self.area / (end - self.warmup)


TRACE_WINDOWS = 100  # number of time slices in RunResult.wip_trace


class WindowAverages:
    """Time-weighted average of a level in each of `n` equal windows covering [0, end].

    Same idea as TimeAverage, but split over time and including the warm-up:
    it records how the level builds up from an empty line.
    """

    def __init__(self, end: float, n: int):
        self.width = end / n
        self.edges = [self.width * (k + 1) for k in range(n)]  # right edge of each window
        self.edges[-1] = end  # exact, so rounding can never push the last event past it
        self.area = [0.0] * n  # integral of level over each window
        self.k = 0  # window the clock is in now
        self.last_t = 0.0
        self.last_level = 0

    def update(self, now: float, level: int) -> None:
        # The old level held from last_t until now. Fill each window it spans.
        while now > self.edges[self.k]:
            self.area[self.k] += self.last_level * (self.edges[self.k] - self.last_t)
            self.last_t = self.edges[self.k]
            self.k += 1
        self.area[self.k] += self.last_level * (now - self.last_t)
        self.last_t = now
        self.last_level = level

    def means(self) -> List[float]:
        self.update(self.edges[-1], self.last_level)  # close the final interval
        return [a / self.width for a in self.area]


class StateClock:
    """Accumulates time spent in each machine state, after warm-up."""

    def __init__(self, warmup: float):
        self.warmup = warmup
        self.totals = {"busy": 0.0, "blocked": 0.0, "starved": 0.0}

    def add(self, state: str, t0: float, t1: float) -> None:
        self.totals[state] += max(0.0, t1 - max(t0, self.warmup))


# --------------------------------------------------------------------------
# Results
# --------------------------------------------------------------------------
@dataclass
class StationResult:
    name: str
    machines: int
    utilization: float  # fraction of machine-time spent processing
    blocked: float  # fraction of machine-time blocked by a full downstream buffer
    starved: float  # fraction of machine-time waiting for a part
    avg_buffer: Optional[float]  # time-average parts waiting in front; None = no buffer


@dataclass
class RunResult:
    run_length: float
    warmup: float
    completed: int  # parts finished after warm-up
    throughput: float  # completed / (run_length - warmup)
    avg_wip: float  # time-average parts in the system
    avg_flow_time: float  # mean time in system for parts finished after warm-up
    stations: List[StationResult]
    # Conservation counts, over the whole run (warm-up included):
    parts_in: int  # parts that entered the line
    parts_out: int  # parts that left it
    parts_inside: int  # parts found in the line at the end (buffers + busy or blocked machines)
    wip_trace: List[float]  # average WIP in each of TRACE_WINDOWS equal slices, from time 0

    @property
    def most_utilized(self) -> StationResult:
        """Simple bottleneck heuristic. The analysis agent will refine this."""
        return max(self.stations, key=lambda s: s.utilization)


# --------------------------------------------------------------------------
# The model
# --------------------------------------------------------------------------
class _LineModel:
    def __init__(self, spec: LineSpec, seed: int, warmup: float, run_length: float):
        self.spec = spec
        self.warmup = warmup
        self.run_length = run_length
        self.env = simpy.Environment()
        n = len(spec.stations)

        # One random stream per station, plus one for arrivals (see module docstring).
        self.rngs = [random.Random(f"{seed}|{s.name}") for s in spec.stations]
        self.arrival_rng = random.Random(f"{seed}|arrivals")

        # buffers[i] is the queue in front of station i.
        # Station 0 has no buffer in a saturated line (material is always there).
        self.buffers: List[Optional[simpy.Store]] = []
        for i, st in enumerate(spec.stations):
            if i == 0:
                store = simpy.Store(self.env) if spec.interarrival is not None else None
            else:
                cap = st.buffer_capacity if st.buffer_capacity is not None else math.inf
                store = simpy.Store(self.env, capacity=cap)
            self.buffers.append(store)

        # Measurement.
        self.buffer_level = [TimeAverage(warmup) for _ in range(n)]
        self.clocks = [StateClock(warmup) for _ in range(n)]
        self.state = [[("starved", 0.0)] * st.machines for st in spec.stations]
        self.in_system = 0
        self.wip = TimeAverage(warmup)
        self.wip_trace = WindowAverages(run_length, TRACE_WINDOWS)
        self.parts_in = 0
        self.parts_out = 0
        self.completed = 0
        self.flow_times: List[float] = []

        # Processes.
        if spec.interarrival is not None:
            self.env.process(self._source())
        for i, st in enumerate(spec.stations):
            for m in range(st.machines):
                self.env.process(self._machine(i, m))

    # -- bookkeeping helpers ------------------------------------------------
    def _set_state(self, i: int, m: int, new_state: str) -> None:
        """Close the machine's current state interval and start a new one."""
        old_state, since = self.state[i][m]
        self.clocks[i].add(old_state, since, self.env.now)
        self.state[i][m] = (new_state, self.env.now)

    def _buffer_changed(self, i: int) -> None:
        self.buffer_level[i].update(self.env.now, len(self.buffers[i].items))

    def _part_enters(self) -> Part:
        self.parts_in += 1
        self.in_system += 1
        self.wip.update(self.env.now, self.in_system)
        self.wip_trace.update(self.env.now, self.in_system)
        return Part(created=self.env.now)

    def _part_leaves(self, part: Part) -> None:
        self.parts_out += 1
        self.in_system -= 1
        self.wip.update(self.env.now, self.in_system)
        self.wip_trace.update(self.env.now, self.in_system)
        if self.env.now >= self.warmup:
            self.completed += 1
            self.flow_times.append(self.env.now - part.created)

    # -- processes ----------------------------------------------------------
    def _source(self):
        """Random arrivals into the (unlimited) buffer of station 0."""
        while True:
            yield self.env.timeout(self.spec.interarrival.sample(self.arrival_rng))
            part = self._part_enters()
            yield self.buffers[0].put(part)
            self._buffer_changed(0)

    def _machine(self, i: int, m: int):
        """One machine: take a part, process it, hand it on (blocking after service)."""
        st = self.spec.stations[i]
        rng = self.rngs[i]
        inbuf = self.buffers[i]
        is_last = i == len(self.spec.stations) - 1
        outbuf = None if is_last else self.buffers[i + 1]

        while True:
            self._set_state(i, m, "starved")
            if inbuf is None:
                part = self._part_enters()  # saturated line: material always available
            else:
                part = yield inbuf.get()
                self._buffer_changed(i)

            self._set_state(i, m, "busy")
            yield self.env.timeout(st.cycle_time.sample(rng))

            if is_last:
                self._part_leaves(part)
            else:
                self._set_state(i, m, "blocked")
                yield outbuf.put(part)  # waits here if the next buffer is full
                self._buffer_changed(i + 1)

    # -- run ----------------------------------------------------------------
    def _count_inside(self) -> int:
        """Parts in the line right now, counted where they physically are.

        Deliberately not `in_system` (that is just parts_in - parts_out): an
        independent count is what lets the conservation check catch a part
        the flow logic lost or duplicated. A starved machine holds no part;
        a busy or blocked one holds exactly one.
        """
        in_buffers = sum(len(b.items) for b in self.buffers if b is not None)
        in_machines = sum(1 for machines in self.state for state, _ in machines if state != "starved")
        return in_buffers + in_machines

    def run(self) -> RunResult:
        run_length = self.run_length
        self.env.run(until=run_length)
        parts_inside = self._count_inside()  # before the states are closed below

        # Close every machine's open state interval at the end of the run.
        for i, st in enumerate(self.spec.stations):
            for m in range(st.machines):
                self._set_state(i, m, "starved")

        observed = run_length - self.warmup
        stations = []
        for i, st in enumerate(self.spec.stations):
            machine_time = st.machines * observed
            totals = self.clocks[i].totals
            has_buffer = self.buffers[i] is not None
            stations.append(
                StationResult(
                    name=st.name,
                    machines=st.machines,
                    utilization=totals["busy"] / machine_time,
                    blocked=totals["blocked"] / machine_time,
                    starved=totals["starved"] / machine_time,
                    avg_buffer=self.buffer_level[i].mean(run_length) if has_buffer else None,
                )
            )

        avg_flow = (
            sum(self.flow_times) / len(self.flow_times) if self.flow_times else float("nan")
        )
        return RunResult(
            run_length=run_length,
            warmup=self.warmup,
            completed=self.completed,
            throughput=self.completed / observed,
            avg_wip=self.wip.mean(run_length),
            avg_flow_time=avg_flow,
            stations=stations,
            parts_in=self.parts_in,
            parts_out=self.parts_out,
            parts_inside=parts_inside,
            wip_trace=self.wip_trace.means(),
        )


def simulate(
    spec: LineSpec, run_length: float, warmup: float = 0.0, seed: int = 0
) -> RunResult:
    """Run one replication of the line and return steady-state statistics."""
    if not 0 <= warmup < run_length:
        raise ValueError("need 0 <= warmup < run_length")
    return _LineModel(spec, seed, warmup, run_length).run()
