"""Handover classes (correct / wrong-target / false) and handover delay of handover_core.run_metrics, on tiny
synthetic traces (at most 50 epochs and 12 satellites).

Definitions under test (handover_core.run_metrics docstring):
  correct      handover in an H1 epoch to the strongest neighbour by true power
  wrong-target handover in an H1 epoch to another neighbour
  false        handover in an H0 epoch (FA)
  H1 episode   maximal run of consecutive eligible H1 epochs with the same serving satellite; detected if a
               handover is executed in it (delay = (handover epoch - first H1 epoch) * dt), otherwise missed
"""

import numpy as np
import pytest
from sr_theory import SRModel

import handover_core as HC
from conftest import replay_trace

eta = SRModel().eta
DT = 0.3


def step(serv, h1=False, eligible=True, ho_to=None, best=2):
    """One hand-built per-epoch record in the format of Detector.step()."""
    return dict(
        event="HANDOVER" if ho_to is not None else ("STAY" if eligible else "NO_CANDIDATE"),
        serving_before=serv,
        target=ho_to,
        eligible=eligible,
        h1=h1 and eligible,
        best=best if eligible else None,
    )


def test_classify_handover():
    assert HC.classify_handover(False, 2, 2) == "false"
    assert HC.classify_handover(False, 3, 2) == "false"
    assert HC.classify_handover(True, 2, 2) == "correct"
    assert HC.classify_handover(True, 3, 2) == "wrong_target"


def test_label_epoch():
    assert HC.label_epoch({2: (1, 1)}, 1, eta)[:3] == (False, False, None)  # serving not observed
    assert HC.label_epoch({1: (1, 1)}, 1, eta)[:3] == (False, False, None)  # no neighbour
    assert HC.label_epoch({1: (1, 1), 2: (9, eta)}, 1, eta)[:3] == (True, False, 2)  # ratio exactly eta is H0
    el, h1, best, d = HC.label_epoch({1: (1, 1), 2: (100, 1.1 * eta), 3: (0.1, 2 * eta)}, 1, eta)
    assert (el, h1, best) == (True, True, 3)  # best by true power
    assert d == pytest.approx(10 * np.log10(2 * eta))


def test_detected_episode_delay():
    steps = [step(1), step(1, h1=True), step(1, h1=True), step(1, h1=True, ho_to=2), step(2)]
    m = HC.run_metrics(steps, DT)
    assert (m["HO"], m["CORRECT"], m["WRONG"], m["FA"]) == (1, 1, 0, 0)
    assert (m["DETECTED"], m["MISSED"]) == (1, 0)
    assert m["DELAY_s"] == pytest.approx(2 * DT)
    assert m["LATE"] == pytest.approx(100 * 3 / 5)


def test_handover_at_onset_has_zero_delay_and_wrong_target_ends_episode():
    steps = [step(1), step(1, h1=True, ho_to=3, best=2), step(3, h1=True), step(3, h1=True, ho_to=2), step(2)]
    m = HC.run_metrics(steps, DT)
    assert (m["HO"], m["CORRECT"], m["WRONG"], m["FA"]) == (2, 1, 1, 0)
    assert (m["DETECTED"], m["MISSED"]) == (2, 0)
    assert m["DELAY_s"] == pytest.approx((0 + 1) * DT / 2)  # delays 0 and 1 epoch


def test_missed_episodes_and_false_handover():
    steps = [
        step(1, h1=True),
        step(1, h1=True),
        step(1),  # missed: H1 cleared
        step(1, h1=True),
        step(1, eligible=False),
        step(1, h1=True),  # missed: no neighbour
        step(5, h1=True),  # missed: serving changed
        step(5, ho_to=2),  # false handover (H0)
        step(2, h1=True),
        step(2, h1=True),
    ]  # missed: end of run
    m = HC.run_metrics(steps, DT)
    assert (m["HO"], m["CORRECT"], m["WRONG"], m["FA"]) == (1, 0, 0, 1)
    assert (m["DETECTED"], m["MISSED"]) == (0, 5)
    assert m["DELAY_s"] is None


def test_end_to_end_a3_correct_wrong_and_delay():
    # serving 1 (true 1); neighbour 2 true 3 eta from f2 (H1); neighbour 3 measured strongest but true weak.
    tr = [{1: (1, 1), 2: (1, 1), 3: (0.1, 0.1)}] * 2
    tr += [{1: (1, 1), 2: (3 * eta, 3 * eta), 3: (0.1, 0.1)}] * 4  # A3 ttt=3 fires at f4: correct
    tr += [{2: (1, 1), 1: (0.5, 0.5), 3: (0.1, 3 * eta)}] * 2  # 3 becomes best by true power
    tr += [{2: (1, 1), 1: (5 * eta, 0.5), 3: (0.1, 3 * eta)}] * 4  # A3 picks 1 at f10: wrong target
    d = HC.Detector("A3", eta, off=0, ttt=3, k=0)
    steps = [d.step(o) for o in tr]
    m = HC.run_metrics(steps, DT)
    assert [s["event"] for s in steps].count("HANDOVER") == 2
    assert (m["HO"], m["CORRECT"], m["WRONG"], m["FA"]) == (2, 1, 1, 0)
    assert (m["DETECTED"], m["MISSED"]) == (2, 1)  # serving 1 vs 3 after f10
    assert m["DELAY_s"] == pytest.approx(((4 - 2) + (10 - 6)) * DT / 2)


def random_trace(rng, n_epochs=50, n_sats=12):
    """Synthetic trace: a random subset of satellites visible per epoch, slowly varying true powers, faded
    measurements."""
    base = rng.uniform(0.2, 5.0, n_sats)
    tr = []
    for f in range(n_epochs):
        vis = [j for j in range(1, n_sats + 1) if rng.random() < 0.8]
        true = {j: base[j - 1] * (1 + 0.5 * np.sin(0.2 * f + j)) for j in vis}
        tr.append({j: (true[j] * rng.exponential(), true[j]) for j in vis})
    return tr


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_run_metrics_agrees_with_replay_oracle_and_invariants(seed):
    rng = np.random.default_rng(seed)
    tr = random_trace(rng)
    for kind, p in (
        ("A3", dict(off=0, ttt=2, k=4)),
        ("CHO", dict(off=2, ttt=1, k=4)),
        ("CUSUM", dict(H=[None, 1.0, 1.5, 2.0], llr=lambda T: float(np.log(T)) - 0.5)),
    ):
        d = HC.Detector(kind, eta, **p)
        m = HC.run_metrics([d.step(o) for o in tr], DT)
        hos, late, elig, fa = replay_trace(HC.Detector(kind, eta, **p), tr)
        assert m["HO"] == len(hos) and m["FA"] == fa
        assert m["PP"] == HC.count_ping_pongs(hos, HC.pp_window_frames(DT, 1.0))
        assert m["LATE"] == pytest.approx(100 * late / max(elig, 1))
        assert m["H0_s"] == pytest.approx(DT * (elig - late))
        assert m["CORRECT"] + m["WRONG"] + m["FA"] == m["HO"]
        assert m["DETECTED"] == m["CORRECT"] + m["WRONG"]
        assert set(m) == set(HC.METRIC_KEYS)
