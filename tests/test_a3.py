"""Shared detector core, kind "A3": reselection, L3 filter, time-to-trigger, target choice and H0/H1 labels."""

import numpy as np
from sr_theory import SRModel

import handover_core as HC
from conftest import replay_trace

eta = SRModel().eta
HY = 10 * np.log10(eta)
Y_HI, Y_LO, Y_EQ = eta * 10, eta / 10, eta  # measured margins HY+10, HY-10 and exactly HY (serving y = 1)


# ---- reselection, no coverage, no candidate ----


def test_reselect_no_coverage_no_candidate():
    d = HC.Detector("A3", eta, off=0, ttt=1, k=0)
    tr = [{1: (1, 1)}, {1: (1, 1)}, {}, {2: (4, 1), 1: (1, 1)}, {3: (10, 1)}]
    expected = [("RESELECT", 1), ("NO_CANDIDATE", 1), ("NO_COVERAGE", None), ("RESELECT", 2), ("RESELECT", 3)]
    for obs, (event, after) in zip(tr, expected):
        r = d.step(obs)
        assert (r["event"], r["serving_after"], r["eligible"]) == (event, after, False)
    hos, late, elig, fa = replay_trace(HC.Detector("A3", eta, off=0, ttt=1, k=0), tr)
    assert hos == []


def test_serving_loss_mid_trace_is_reselect_and_clears_state():
    d = HC.Detector("A3", eta, off=0, ttt=2, k=0)
    assert d.step({1: (1, 1)})["event"] == "RESELECT"
    r = d.step({1: (1, 1), 2: (Y_HI, 1)})
    assert r["event"] == "STAY" and d.C == {2: 1}
    r = d.step({2: (Y_HI, 1)})  # serving 1 lost while 2 is present
    assert r["event"] == "RESELECT" and r["serving_after"] == 2
    assert d.C == {} and d.S == {} and d.prep == set()
    r = d.step({2: (Y_HI, 1), 3: (eta * 100, 1)})  # above threshold against the new serving
    assert r["event"] == "STAY" and d.C == {3: 1}
    hos, late, elig, fa = replay_trace(
        HC.Detector("A3", eta, off=0, ttt=2, k=0), [{1: (1, 1)}, {1: (1, 1), 2: (Y_HI, 1)}, {2: (Y_HI, 1)}]
    )
    assert hos == []


def test_no_candidate_keeps_counters():
    d = HC.Detector("A3", eta, off=0, ttt=2, k=0)
    d.step({1: (1, 1)})
    d.step({1: (1, 1), 2: (Y_HI, 1)})
    r = d.step({1: (1, 1)})
    assert r["event"] == "NO_CANDIDATE" and d.C == {2: 1}
    r = d.step({1: (1, 1), 2: (Y_HI, 1)})
    assert r["event"] == "HANDOVER" and r["target"] == 2


# ---- L3 filter ----


def test_l3_filter_k0_and_k4():
    expected = {0: [0.0, 10.0, 10.0, 10.0], 4: [0.0, 5.0, 7.5, 8.75]}
    for k, a in ((0, 1.0), (4, 0.5)):
        d = HC.Detector("A3", eta, off=0, ttt=99, k=k)
        assert d.a == a
        d.step({1: (1, 1)})
        for y2, exp in zip((1, 10, 10, 10), expected[k]):
            assert d.step({1: (1, 1), 2: (y2, 1)})["delta_db"] == exp
        assert d.step({1: (1, 1)})["event"] == "NO_CANDIDATE"
        assert 2 not in d.F
        assert d.step({1: (1, 1), 2: (10, 1)})["delta_db"] == 10.0  # 2 returns: F[2] starts at the new value


# ---- time-to-trigger, target, H0/H1 ----


def test_ttt_resets_on_a_miss():
    d = HC.Detector("A3", eta, off=0, ttt=2, k=0)
    d.step({1: (1, 1)})
    for y2, c in ((Y_HI, 1), (Y_LO, 0), (Y_HI, 1)):
        r = d.step({1: (1, 1), 2: (y2, 1)})
        assert r["event"] == "STAY" and d.C[2] == c
    r = d.step({1: (1, 1), 2: (Y_HI, 1)})
    assert r["event"] == "HANDOVER"
    assert (r["target"], r["serving_before"], r["serving_after"]) == (2, 1, 2)
    assert d.C == {}


def test_margin_equal_to_threshold_does_not_trigger():
    d = HC.Detector("A3", eta, off=0, ttt=1, k=0)
    d.step({1: (1, 1)})
    assert d.step({1: (1, 1), 2: (Y_EQ, 1)})["event"] == "STAY"


def test_target_is_max_filtered_among_triggered():
    d = HC.Detector("A3", eta, off=0, ttt=1, k=0)
    d.step({1: (1, 1)})
    r = d.step({1: (1, 1), 2: (eta * 10, 1), 3: (eta * 100, 1)})
    assert r["event"] == "HANDOVER" and r["target"] == 3 and r["serving_after"] == r["target"]


def test_h1_uses_true_power_not_measured():
    d = HC.Detector("A3", eta, off=0, ttt=99, k=0)
    tr = [{1: (1, 1)}, {1: (1, 1), 2: (eta / 10, eta * 10)}, {1: (1, 1), 2: (eta / 10, eta)}]
    d.step(tr[0])
    r = d.step(tr[1])
    assert r["event"] == "STAY" and r["eligible"] is True and r["best"] == 2 and r["h1"] is True
    r = d.step(tr[2])
    assert r["eligible"] is True and r["h1"] is False  # H1 is strict: true ratio eta is H0
    hos, late, elig, fa = replay_trace(HC.Detector("A3", eta, off=0, ttt=99, k=0), tr)
    assert (hos, late, fa) == ([], 1, 0)


def test_false_alarm():
    tr = [{1: (1, 1)}, {1: (1, 1), 2: (eta * 10, 1)}]
    d = HC.Detector("A3", eta, off=0, ttt=1, k=0)
    d.step(tr[0])
    r = d.step(tr[1])
    assert r["event"] == "HANDOVER" and r["h1"] is False and r["serving_after"] == r["target"]
    hos, late, elig, fa = replay_trace(HC.Detector("A3", eta, off=0, ttt=1, k=0), tr)
    assert hos == [(1, 1, 2)] and fa == 1
