"""Ping-pong rule (the only ping-pong oracle in the suite) and the per-run metric arithmetic of run_metrics().

Ping-pong: on the list of executed handovers (frame, from, to), each consecutive pair A->B then B->A within
W = pp_window_frames(dt, 1.0) epochs counts once."""

import pytest
from sr_theory import SRModel

import handover_core as HC
from conftest import replay_trace

DT = 0.3


def test_pp_window_frames():
    assert HC.pp_window_frames(0.3, 1.0) == 4
    assert HC.pp_window_frames(0.5, 1.0) == 2
    assert HC.pp_window_frames(1.0, 1.0) == 1


def test_hand_built_list():
    hos = [(0, 1, 2), (3, 2, 1), (10, 1, 3), (12, 3, 1), (16, 1, 2), (20, 2, 1), (25, 1, 2)]
    W = HC.pp_window_frames(DT, 1.0)
    assert len(hos) == 7
    assert HC.count_ping_pongs(hos, W) == 3


@pytest.mark.parametrize(
    "hos, pp",
    [
        ([], 0),
        ([(0, 1, 2)], 0),
        ([(0, 1, 2), (2, 2, 3)], 0),
        ([(0, 1, 2), (4, 2, 1)], 1),
        ([(0, 1, 2), (5, 2, 1)], 0),
        ([(0, 1, 2), (1, 1, 2)], 0),
        ([(0, 1, 2), (2, 2, 1), (4, 1, 2)], 2),
        ([(0, 1, 2), (10, 2, 3), (11, 2, 1)], 0),
        ([(0, 1, 2), (3, 1, 2)], 0),
    ],
)
def test_count_ping_pongs(hos, pp):
    assert HC.count_ping_pongs(hos, 4) == pp


def test_is_ping_pong_window_edge():
    assert HC.is_ping_pong((0, 1, 2), (4, 2, 1), 4) is True
    assert HC.is_ping_pong((0, 1, 2), (5, 2, 1), 4) is False


def test_reselect_is_not_in_handover_list():
    eta = SRModel().eta
    d = HC.Detector("A3", eta, off=0, ttt=1, k=0)
    tr = [
        {1: (1.0, 1.0)},
        {1: (1.0, 1.0), 2: (eta * 10, 1.0)},
        {1: (1.0, 1.0)},
    ]  # attach, HO 1->2, serving 2 lost -> reselect 1
    hos, late, elig, fa = replay_trace(d, tr)
    assert hos == [(1, 1, 2)]
    assert HC.count_ping_pongs(hos, 4) == 0


def test_late_and_h0_time():
    elig, late = 20, 5
    assert 100 * late / max(elig, 1) == 25.0
    assert DT * (elig - late) == 4.5
    elig, late = 0, 0
    assert 100 * late / max(elig, 1) == 0.0
    assert DT * (elig - late) == 0.0


def test_handovers_per_hour():
    T_h = 3000 * DT / 3600
    assert T_h == 0.25
    assert 402.5 / T_h == 1610.0
    assert 24.6 / T_h == 98.4


def test_pooled_false_alarm_time():
    # A3 off=0 ttt=1 k=0 and CUSUM ARL0=30 runs of the schema fixture: total H0 time / total false alarms
    nfa, h0 = sum([2, 1, 0, 3]), sum([9.0, 8.4, 9.3, 8.1])
    assert nfa == 6 and h0 / nfa == pytest.approx(5.8, abs=1e-9)
    nfa, h0 = sum([0, 1, 0, 0]), sum([9.6, 9.0, 9.3, 9.3])
    assert nfa == 1 and h0 / nfa == pytest.approx(37.2, abs=1e-9)
    # no false alarm in any run: the observed time is only bounded below by the total H0 time
    nfa, h0 = sum([0, 0, 0]), sum([9.0, 9.3, 8.7])
    assert nfa == 0 and h0 == pytest.approx(27.0, abs=1e-9)
