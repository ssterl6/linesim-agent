"""Tests for the queueing formulas that make up the benchmark's answer key (numbers worked by hand)."""

import pytest

from linesim.theory import erlang_c_wip, jackson_tandem, mg1, mmc, saturated_line, two_station_blocking


def test_mm1():
    # rho = 0.8: L = 0.8 / 0.2 = 4, W = L / lambda = 5.
    answer = mmc(0.8, 1.0)
    assert (answer.throughput, answer.avg_wip, answer.avg_flow_time) == pytest.approx((0.8, 4.0, 5.0))


def test_mm3_by_hand():
    # a = 2.4: sum of a^k/k! for k < 3 = 6.28; a^3 / (3! * 0.2) = 11.52; P(wait) = 11.52 / 17.8.
    p_wait = 11.52 / 17.8
    assert erlang_c_wip(2.4, 1.0, 3) == pytest.approx(p_wait * 0.8 / 0.2 + 2.4)


def test_mg1_reduces_to_known_queues():
    assert mg1(0.8, 1.0, cv=1.0).avg_wip == pytest.approx(mmc(0.8, 1.0).avg_wip)  # exponential = M/M/1
    assert mg1(0.8, 1.0, cv=0.0).avg_wip == pytest.approx(2.4)  # fixed time (M/D/1): half the queue
    assert mg1(0.8, 1.0, cv=0.5).avg_wip == pytest.approx(2.8)


def test_jackson_tandem_adds_station_queues():
    answer = jackson_tandem(0.5, [(1.0, 1), (1 / 1.6, 1)])  # rho 0.5 and 0.8: L = 1 + 4
    assert answer.avg_wip == pytest.approx(5.0)
    assert answer.avg_flow_time == pytest.approx(10.0)


def test_two_station_blocking():
    # Equal rates: throughput = K / (K + 1) with K = buffer + 2.
    assert two_station_blocking(1.0, 1.0, 2) == pytest.approx(0.8)
    assert two_station_blocking(1.0, 0.8, 1) == pytest.approx(0.661246, abs=1e-6)
    # The order of the stations does not matter (a known symmetry of two-station lines).
    assert two_station_blocking(0.8, 1.0, 1) == pytest.approx(two_station_blocking(1.0, 0.8, 1))
    # A huge buffer removes blocking: throughput approaches the slower station's rate.
    assert two_station_blocking(1.0, 0.8, 500) == pytest.approx(0.8)


def test_unstable_queues_have_no_answer():
    with pytest.raises(ValueError):
        mmc(1.2, 1.0)
    with pytest.raises(ValueError):
        mg1(1.0, 1.0, 0.5)


def test_markov_chain_agrees_with_the_two_station_formula():
    for rate_1, rate_2, buffer in [(1.0, 1.0, 2), (1.0, 0.8, 1), (0.7, 1.3, 4)]:
        exact = saturated_line([rate_1, rate_2], [buffer])
        assert exact.throughput == pytest.approx(two_station_blocking(rate_1, rate_2, buffer))
        assert exact.avg_flow_time == pytest.approx(exact.avg_wip / exact.throughput)  # Little's Law


def test_markov_chain_on_longer_lines():
    rates, buffers = [1 / 0.8, 1.0, 1 / 1.25, 1 / 0.9, 1 / 1.1], [2, 1, 3, 1]
    forward = saturated_line(rates, buffers).throughput
    assert forward < min(rates)  # blocking costs throughput
    # Reversibility: a line run backwards has the same throughput (a theorem for these lines).
    assert saturated_line(rates[::-1], buffers[::-1]).throughput == pytest.approx(forward)
    # Bigger buffers mean less blocking, so more throughput (but never above the slowest station).
    small, big = saturated_line(rates[:3], [1, 1]).throughput, saturated_line(rates[:3], [6, 6]).throughput
    assert small < big < min(rates[:3])
    with pytest.raises(ValueError):
        saturated_line(rates, [1, 1])  # one buffer missing
    with pytest.raises(ValueError, match="too big"):
        saturated_line(rates, [20] * 4)  # millions of states: refused instead of freezing the computer
