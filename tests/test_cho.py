"""Shared detector core, kind "CHO": preparation from L3-filtered values CHO_D epochs old, top 3 by old value with the
off - 3 dB cut, prepared cells kept while visible, execution CHO_X dB earlier, reset on handover and reselection.
"""

import numpy as np
import pytest
from sr_theory import SRModel

import handover_core as HC
from conftest import replay_trace

eta = SRModel().eta
HY = 10 * np.log10(eta)
CHO_D, CHO_X = HC.CHO_D, HC.CHO_X


def test_preparation_delay():
    tr = [{1: (1, 1)}] + [{1: (1, 1), 2: (10, 1)}] * 4  # +10 dB from f1
    a3 = HC.Detector("A3", eta, off=0, ttt=1, k=4)
    assert [a3.step(obs)["event"] for obs in tr][1] == "HANDOVER"
    d = HC.Detector("CHO", eta, off=0, ttt=1, k=4)
    rs = [d.step(obs) for obs in tr]
    assert [r["event"] for r in rs[1:]] == ["STAY", "STAY", "STAY", "HANDOVER"]
    assert rs[4]["target"] == 2 and rs[4]["serving_after"] == rs[4]["target"]


def test_execution_relief():
    tr = [{1: (1, 1)}] + [{1: (1, 1), 2: (10 ** (1 / 10), 1)}] * 4  # +1 dB from f1
    a3 = HC.Detector("A3", eta, off=0, ttt=1, k=4)
    assert [a3.step(obs)["event"] for obs in tr][1:] == ["STAY"] * 4
    d = HC.Detector("CHO", eta, off=0, ttt=1, k=4)
    rs = [d.step(obs) for obs in tr]
    assert [r["event"] for r in rs[1:]] == ["STAY", "STAY", "STAY", "HANDOVER"]
    assert rs[4]["target"] == 2
    assert rs[4]["delta_db"] == pytest.approx(1.0)


def test_preparation_uses_old_filtered_values():
    tr = (
        [{1: (1, 1)}] + [{1: (1, 1), 2: (0.01, 1)}] * 3 + [{1: (1, 1), 2: (1000, 1)}]
    )  # -20 dB, then +30 dB at f4
    d = HC.Detector("CHO", eta, off=0, ttt=1, k=4)
    rs = [d.step(obs) for obs in tr]
    assert [r["event"] for r in rs[1:]] == ["STAY"] * 4
    assert rs[4]["delta_db"] == 5.0
    a3 = HC.Detector("A3", eta, off=0, ttt=1, k=4)
    assert [a3.step(obs)["event"] for obs in tr][1:] == ["STAY", "STAY", "STAY", "HANDOVER"]


def test_top3_by_old_value_and_h1_over_all_neighbours():
    obs = {1: (1, 1), 2: (10, eta * 10), 3: (100, 1), 4: (1000, 1), 5: (10000, 1)}
    tr = [{1: (1, 1)}] + [obs] * 4
    d = HC.Detector("CHO", eta, off=0, ttt=1, k=4)
    rs = [d.step(o) for o in tr]
    assert [r["event"] for r in rs[1:]] == ["STAY", "STAY", "STAY", "HANDOVER"]
    assert rs[4]["target"] == 5 and rs[4]["best"] == 2 and rs[4]["h1"] is True
    hos, late, elig, fa = replay_trace(HC.Detector("CHO", eta, off=0, ttt=1, k=4), tr)
    assert hos == [(4, 1, 5)] and fa == 0


def test_prepared_cell_kept_while_visible():
    y_m1 = 10 ** (-1 / 10)  # -1 dB
    busy = {1: (1, 1), 2: (y_m1, 1), 3: (100, 1), 4: (100, 1), 5: (100, 1)}
    tr = [
        {1: (1, 1)},
        {1: (1, 1), 2: (y_m1, 1)},
        busy,
        busy,
        busy,
        {1: (1, 1), 2: (10, 1), 3: (0.01, 1), 4: (0.01, 1), 5: (0.01, 1)},
    ]
    d = HC.Detector("CHO", eta, off=0, ttt=1, k=4)
    rs = [d.step(obs) for obs in tr[:5]]
    assert rs[4]["event"] == "STAY" and d.prep == {2}
    r = d.step(tr[5])
    assert r["event"] == "HANDOVER" and r["target"] == 2


def test_reset_on_handover_and_reselect():
    tr = [{1: (1, 1)}] + [{1: (1, 1), 2: (10, 1)}] * 4
    d = HC.Detector("CHO", eta, off=0, ttt=1, k=4)
    assert [d.step(obs)["event"] for obs in tr][4] == "HANDOVER"
    assert d.prep == set() and d.C == {}
    assert d.step({1: (1000, 1), 2: (10, 1)})["event"] == "STAY"  # 1 is not prepared from the new old-F
    d = HC.Detector("CHO", eta, off=0, ttt=99, k=4)
    for obs in tr:
        d.step(obs)
    assert d.prep == {2}
    r = d.step({2: (10, 1)})  # serving lost
    assert r["event"] == "RESELECT" and d.prep == set() and d.C == {}
