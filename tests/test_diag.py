"""The diagnostic CUSUM setting uses the hand-picked h = 1.25 for every neighbour count. It is not the
locked-threshold method."""

from sr_theory import SRModel

import handover_core as HC
from conftest import ROOT

eta = SRModel().eta


def test_diag_uses_1_25_for_every_n():
    for n_nb in (1, 5):
        d = HC.Detector("CUSUM", eta, H=[1.25] * 13, llr=lambda T: float(T))
        d.step({1: (1, 1)})
        obs = {j: (1, 1) for j in range(1, n_nb + 2)}
        assert d.step(obs)["cusum_h"] == 1.25


def test_diag_setting_in_source():
    bench = (ROOT / "bench.py").read_text()
    assert 'CFG["DIAG CUSUM h=1.25"] = ("CUSUM", dict(H=[1.25] * 13))' in bench
    assert "ARL0 = (3, 10, 30, 100, 300, 1000)" in bench
    assert 'CFG |= {f"CUSUM ARL0={a}": ("CUSUM", dict(H=HT[a])) for a in ARL0}' in bench
    sysb = (ROOT / "system_benchmark.py").read_text()
    assert 'elif name == "DIAG CUSUM h=1.25"' in sysb
