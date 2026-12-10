"""Shared detector core, kind "CUSUM", with a provided threshold vector H and a stub llr: S_j update on the raw
measured ratio, floor at 0, strict exceedance, h = H[min(N, len(H) - 1)] (H[0] never used), resets, H0/H1 labels.
"""

from sr_theory import SRModel

import handover_core as HC
from conftest import replay_trace

eta = SRModel().eta
H = [999.0, 2.0, 5.0, 9.0]  # H[0] is a trap: it must never be read
LLR = lambda T: float(T)  # S_j <- max(0, S_j + y_j / y_serv)


def test_update_strict_threshold_and_reset_on_handover():
    d = HC.Detector("CUSUM", eta, H=H, llr=LLR)
    assert d.step({1: (1, 1)})["event"] == "RESELECT"
    expected = [("STAY", 1.0), ("STAY", 2.0), ("HANDOVER", 3.0), ("STAY", 1.0)]
    for event, stat in expected:
        r = d.step({1: (1, 1), 2: (1, 1)})
        assert (r["event"], r["cusum_stat"], r["cusum_h"]) == (event, stat, 2.0)
        if event == "HANDOVER":
            assert r["target"] == 2 and r["serving_after"] == r["target"]


def test_floor_at_zero():
    d = HC.Detector("CUSUM", eta, H=H, llr=lambda T: -1.0)
    d.step({1: (1, 1)})
    r = d.step({1: (1, 1), 2: (1, 1)})
    assert r["event"] == "STAY" and d.S[2] == 0.0


def test_threshold_indexed_by_neighbour_count():
    for n_nb, h in ((1, 2.0), (2, 5.0), (4, 9.0)):
        d = HC.Detector("CUSUM", eta, H=H, llr=LLR)
        d.step({1: (1, 1)})
        obs = {j: (1, 1) for j in range(1, n_nb + 2)}
        assert d.step(obs)["cusum_h"] == h
    d = HC.Detector("CUSUM", eta, H=[None, 1.5, 2.5], llr=LLR)
    d.step({1: (1, 1)})
    assert d.step({1: (1, 1)})["event"] == "NO_CANDIDATE"
    assert d.step({1: (1, 1), 2: (1, 1)})["cusum_h"] == 1.5


def test_reset_on_reselect():
    tr = [{1: (1, 1)}, {1: (1, 1), 2: (1, 1)}, {2: (1, 1)}, {2: (1, 1), 1: (1, 1)}]
    d = HC.Detector("CUSUM", eta, H=H, llr=LLR)
    d.step(tr[0])
    d.step(tr[1])
    assert d.S == {2: 1.0}
    r = d.step(tr[2])  # serving lost
    assert r["event"] == "RESELECT" and d.S == {}
    assert d.step(tr[3])["cusum_stat"] == 1.0
    hos, late, elig, fa = replay_trace(HC.Detector("CUSUM", eta, H=H, llr=LLR), tr)
    assert hos == []


def test_neighbour_leaving_and_returning():
    d = HC.Detector("CUSUM", eta, H=H, llr=LLR)
    d.step({1: (1, 1)})
    d.step({1: (1, 1), 2: (1, 1), 3: (1, 1)})
    d.step({1: (1, 1), 2: (1, 1)})  # 3 leaves while 2 remains
    assert d.S == {2: 2.0}
    d.step({1: (1, 1), 2: (1, 1), 3: (1, 1)})
    assert d.S[3] == 1.0  # 3 starts again from 0
    d = HC.Detector("CUSUM", eta, H=H, llr=LLR)
    d.step({1: (1, 1)})
    d.step({1: (1, 1), 2: (1, 1)})
    assert d.step({1: (1, 1)})["event"] == "NO_CANDIDATE"  # S is not rebuilt
    d.step({1: (1, 1), 2: (1, 1)})
    assert d.S[2] == 2.0  # 2 keeps its old S


def test_h1_independent_of_statistic():
    tr = [{1: (1, 1)}, {1: (1, 1), 2: (1, eta * 10)}, {1: (1, 1), 2: (1, eta)}]
    d = HC.Detector("CUSUM", eta, H=H, llr=LLR)
    d.step(tr[0])
    r = d.step(tr[1])
    assert r["event"] == "STAY" and r["eligible"] is True and r["h1"] is True
    r = d.step(tr[2])
    assert r["event"] == "STAY" and r["h1"] is False
    hos, late, elig, fa = replay_trace(HC.Detector("CUSUM", eta, H=H, llr=LLR), tr)
    assert (hos, late, elig, fa) == ([], 1, 2, 0)
