"""Exact answers from queueing theory: the benchmark's answer key.

The benchmark (benchmark.py) asks the agent and a plain LLM about lines with
known exact answers and grades both against the numbers computed here, so
the answer key never comes from our own simulator.

Two kinds of exact answer:

* Formulas (M/M/c, M/G/1, Jackson, two-station blocking): lines simple
  enough to solve on paper.
* `saturated_line`: longer lines with exponential times and small buffers.
  There is no formula, but the line is a Markov chain with a few hundred
  states, and numpy solves it exactly. Nobody does that by hand.

Notation: lambda = arrival rate, mu = service rate of one machine (1 / mean
time), c = number of machines, rho = lambda / (c * mu) = utilization.
Little's Law links the outputs of every stable queue: W = L / lambda.
"""

import math
from dataclasses import dataclass
from typing import List, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class QueueAnswer:
    throughput: float  # parts per time unit
    avg_wip: float  # L: average parts in the system
    avg_flow_time: float  # W: average time in the system


def _stable(rho: float) -> None:
    if rho >= 1:
        raise ValueError("unstable: utilization must be below 1 for a steady state")


def erlang_c_wip(arrival_rate: float, service_rate: float, servers: int) -> float:
    """Average number in system (L) of an M/M/c queue, from the Erlang C formula."""
    a = arrival_rate / service_rate  # offered load, in busy machines
    rho = a / servers
    _stable(rho)
    tail = a**servers / (math.factorial(servers) * (1 - rho))
    p_wait = tail / (sum(a**k / math.factorial(k) for k in range(servers)) + tail)  # chance a part must wait
    queue = p_wait * rho / (1 - rho)  # Lq: average number waiting
    return queue + a  # plus the average number being served


def mmc(arrival_rate: float, service_rate: float, servers: int = 1) -> QueueAnswer:
    """Random (Poisson) arrivals, c machines with exponential times, one unlimited queue.

    With one machine this is M/M/1, where L = rho / (1 - rho).
    """
    wip = erlang_c_wip(arrival_rate, service_rate, servers)
    return QueueAnswer(arrival_rate, wip, wip / arrival_rate)


def mg1(arrival_rate: float, mean_service: float, cv: float) -> QueueAnswer:
    """Random arrivals, one machine with ANY time distribution (Pollaczek-Khinchine).

    Only the mean and the coefficient of variation (std dev / mean) of the
    service time matter:  Lq = lambda^2 * E[S^2] / (2 (1 - rho)),  E[S^2] = mean^2 (1 + cv^2).
    cv = 0 is a fixed time (M/D/1); cv = 1 gives back M/M/1.
    """
    rho = arrival_rate * mean_service
    _stable(rho)
    queue = arrival_rate**2 * mean_service**2 * (1 + cv**2) / (2 * (1 - rho))
    wip = queue + rho
    return QueueAnswer(arrival_rate, wip, wip / arrival_rate)


def jackson_tandem(arrival_rate: float, stations: Sequence[Tuple[float, int]]) -> QueueAnswer:
    """Random arrivals through stations in series, exponential times, unlimited buffers.

    `stations` is a list of (service_rate, machines). Jackson's theorem: each
    station behaves like its own M/M/c queue fed at the same arrival rate, so
    the WIP of the line is the sum of the stations' WIP.
    """
    wip = sum(erlang_c_wip(arrival_rate, mu, c) for mu, c in stations)
    return QueueAnswer(arrival_rate, wip, wip / arrival_rate)


def two_station_blocking(rate_1: float, rate_2: float, buffer: int) -> float:
    """Throughput of a saturated two-station line, exponential times, blocking after service.

    Count n = parts that have left station 1 but not station 2 (blocked at
    station 1, waiting in the buffer, or on station 2). n goes up at rate_1
    (station 1 finishes a part) and down at rate_2, between 0 and
    K = buffer + 2: when n = K station 1 is blocked. That is exactly an
    M/M/1/K queue with "arrivals" from station 1. Station 2 works whenever
    n > 0, so throughput = rate_2 * (1 - P(n = 0)).
    """
    k = buffer + 2
    r = rate_1 / rate_2
    p_empty = 1 / (k + 1) if math.isclose(r, 1.0) else (1 - r) / (1 - r ** (k + 1))
    return rate_2 * (1 - p_empty)


# --------------------------------------------------------------------------
# Longer lines: solve the Markov chain exactly
# --------------------------------------------------------------------------
STARVED, BUSY, BLOCKED = 0, 1, 2  # what each machine is doing (same three states as model.py)
MAX_STATES = 3_000  # the solver uses a dense matrix: 3,000 states solve in about a second


def _after_finish(machines: tuple, queues: tuple, i: int, room: Sequence[int]) -> tuple:
    """The state right after station i finishes a part (blocking after service).

    machines[j] is STARVED, BUSY or BLOCKED; queues[j] is the number of parts
    waiting in front of station j; room[j] is that buffer's size (queues[0]
    and room[0] are unused: the first station always has material).
    """
    m, q = list(machines), list(queues)

    def take_next(j: int) -> None:
        """Station j is free: start the next part, or wait (starve) if there is none."""
        if j == 0:
            m[0] = BUSY  # raw material is always there
        elif q[j] > 0:
            q[j] -= 1
            m[j] = BUSY
            if m[j - 1] == BLOCKED:  # a slot just opened, so the blocked station before hands its part over
                q[j] += 1
                take_next(j - 1)  # ...and is free in turn: this can ripple up the line
        else:
            m[j] = STARVED

    if i == len(m) - 1:  # the last station: the part leaves the line
        take_next(i)
    elif m[i + 1] == STARVED:  # the next machine is waiting: it takes the part directly
        m[i + 1] = BUSY
        take_next(i)
    elif q[i + 1] < room[i + 1]:  # room in the next buffer
        q[i + 1] += 1
        take_next(i)
    else:  # next buffer full: hold the part
        m[i] = BLOCKED
    return tuple(m), tuple(q)


def saturated_line(rates: Sequence[float], buffers: Sequence[int]) -> QueueAnswer:
    """Exact throughput and WIP of a saturated serial line, one exponential machine per station.

    rates[i] = 1 / mean time of station i. buffers[i] = room in front of
    station i + 1 (one fewer than the stations; each at least 1).

    With exponential times the future depends only on the current state (what
    each machine is doing and how full each buffer is), so the line is a
    continuous-time Markov chain:
      1. list every reachable state, starting from an empty line;
      2. in each state every busy station finishes at its rate: that is one
         transition (rate matrix Q);
      3. the long-run share of time in each state, pi, solves pi Q = 0 with
         sum(pi) = 1;
      4. throughput = rate of the last station x share of time it is busy;
         WIP = average number of parts on machines and in buffers.
    """
    n = len(rates)
    if len(buffers) != n - 1 or min(buffers, default=1) < 1:
        raise ValueError("need one buffer of size >= 1 in front of every station after the first")
    room = [0, *buffers]

    start = ((BUSY,) + (STARVED,) * (n - 1), (0,) * n)
    index = {start: 0}  # state -> row number
    states: List[tuple] = [start]
    moves = []  # (from, to, rate)
    for k, (machines, queues) in enumerate(states):  # `states` grows while we walk it
        for i in range(n):
            if machines[i] == BUSY:
                after = _after_finish(machines, queues, i, room)
                if after not in index:
                    index[after] = len(states)
                    states.append(after)
                moves.append((k, index[after], rates[i]))
        if len(states) > MAX_STATES:  # the count grows fast with stations and buffer sizes
            raise ValueError(f"more than {MAX_STATES} states: too big to solve exactly; simulate it instead")

    size = len(states)
    rate_matrix = np.zeros((size, size))  # Q: row = from, column = to; each row sums to 0
    for a, b, rate in moves:
        rate_matrix[a, b] += rate
        rate_matrix[a, a] -= rate
    # pi Q = 0 has many solutions; adding the row "sum of pi = 1" picks the one that is a distribution.
    system = np.vstack([rate_matrix.T, np.ones(size)])
    right_side = np.zeros(size + 1)
    right_side[-1] = 1.0
    pi = np.linalg.lstsq(system, right_side, rcond=None)[0]

    throughput = sum(p for p, (m, _) in zip(pi, states) if m[-1] == BUSY) * rates[-1]
    wip = sum(p * (sum(s != STARVED for s in m) + sum(qs)) for p, (m, qs) in zip(pi, states))
    return QueueAnswer(float(throughput), float(wip), float(wip / throughput))
