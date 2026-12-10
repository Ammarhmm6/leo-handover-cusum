"""Result-file schema: the 78 setting names, paired per-run lists, the metric keys and the mean / 95% t
half-width pair (handover_core.mean_ci)."""

import copy
import json

import numpy as np
import pytest
from scipy import stats

import handover_core as HC
from conftest import ROOT

with open(ROOT / "tests" / "fixtures" / "per_run_tiny.json") as fh:
    PER_RUN = json.load(fh)

METRICS = {"HO", "PP", "LATE", "FA", "H0_s", "CORRECT", "WRONG", "DELAY_s", "DETECTED", "MISSED"}

ALL_KEYS = [
    "A3 off=0 ttt=1 k=0",
    "A3 off=0 ttt=1 k=4",
    "A3 off=0 ttt=2 k=0",
    "A3 off=0 ttt=2 k=4",
    "A3 off=0 ttt=4 k=0",
    "A3 off=0 ttt=4 k=4",
    "A3 off=0 ttt=8 k=0",
    "A3 off=0 ttt=8 k=4",
    "A3 off=1 ttt=1 k=0",
    "A3 off=1 ttt=1 k=4",
    "A3 off=1 ttt=2 k=0",
    "A3 off=1 ttt=2 k=4",
    "A3 off=1 ttt=4 k=0",
    "A3 off=1 ttt=4 k=4",
    "A3 off=1 ttt=8 k=0",
    "A3 off=1 ttt=8 k=4",
    "A3 off=2 ttt=1 k=0",
    "A3 off=2 ttt=1 k=4",
    "A3 off=2 ttt=2 k=0",
    "A3 off=2 ttt=2 k=4",
    "A3 off=2 ttt=4 k=0",
    "A3 off=2 ttt=4 k=4",
    "A3 off=2 ttt=8 k=0",
    "A3 off=2 ttt=8 k=4",
    "A3 off=3 ttt=1 k=0",
    "A3 off=3 ttt=1 k=4",
    "A3 off=3 ttt=2 k=0",
    "A3 off=3 ttt=2 k=4",
    "A3 off=3 ttt=4 k=0",
    "A3 off=3 ttt=4 k=4",
    "A3 off=3 ttt=8 k=0",
    "A3 off=3 ttt=8 k=4",
    "A3 off=4 ttt=1 k=0",
    "A3 off=4 ttt=1 k=4",
    "A3 off=4 ttt=2 k=0",
    "A3 off=4 ttt=2 k=4",
    "A3 off=4 ttt=4 k=0",
    "A3 off=4 ttt=4 k=4",
    "A3 off=4 ttt=8 k=0",
    "A3 off=4 ttt=8 k=4",
    "A3 off=6 ttt=1 k=0",
    "A3 off=6 ttt=1 k=4",
    "A3 off=6 ttt=2 k=0",
    "A3 off=6 ttt=2 k=4",
    "A3 off=6 ttt=4 k=0",
    "A3 off=6 ttt=4 k=4",
    "A3 off=6 ttt=8 k=0",
    "A3 off=6 ttt=8 k=4",
    "A3 off=8 ttt=1 k=0",
    "A3 off=8 ttt=1 k=4",
    "A3 off=8 ttt=2 k=0",
    "A3 off=8 ttt=2 k=4",
    "A3 off=8 ttt=4 k=0",
    "A3 off=8 ttt=4 k=4",
    "A3 off=8 ttt=8 k=0",
    "A3 off=8 ttt=8 k=4",
    "CHO off=0 ttt=1",
    "CHO off=0 ttt=2",
    "CHO off=0 ttt=4",
    "CHO off=2 ttt=1",
    "CHO off=2 ttt=2",
    "CHO off=2 ttt=4",
    "CHO off=4 ttt=1",
    "CHO off=4 ttt=2",
    "CHO off=4 ttt=4",
    "CHO off=6 ttt=1",
    "CHO off=6 ttt=2",
    "CHO off=6 ttt=4",
    "CHO off=8 ttt=1",
    "CHO off=8 ttt=2",
    "CHO off=8 ttt=4",
    "CUSUM ARL0=3",
    "CUSUM ARL0=10",
    "CUSUM ARL0=30",
    "CUSUM ARL0=100",
    "CUSUM ARL0=300",
    "CUSUM ARL0=1000",
    "DIAG CUSUM h=1.25",
]

REJECT = [
    "A3 off=0.0 ttt=1 k=0",
    "CUSUM ARL0=3.0",
    "CUSUM h=1.25",
    "DIAG CUSUM h=1.25 ",
    "A3 off=5 ttt=1 k=0",
    "CHO off=0 ttt=1 k=4",
]

EXPECTED = {
    "A3 off=0 ttt=1 k=0": {
        "HO": (11.5, 2.054260256760879),
        "PP": (1.0, 1.2992282636253374),
        "LATE": (6.5, 2.054260256760879),
        "FA": (1.5, 2.054260256760879),
        "H0_s": (8.7, 0.8715488147265820),
    },
    "CUSUM ARL0=30": {
        "HO": (5.0, 1.2992282636253374),
        "PP": (0.0, 0.0),
        "LATE": (11.0, 1.2992282636253374),
        "FA": (0.25, 0.7956115763210657),
        "H0_s": (9.3, 0.3897684790876010),
    },
}


def ci(v):
    return (float(np.mean(v)), float(stats.t.ppf(0.975, len(v) - 1) * np.std(v, ddof=1) / np.sqrt(len(v))))


def test_78_key_spellings():
    keys = [f"A3 off={o} ttt={t} k={k}" for o in (0, 1, 2, 3, 4, 6, 8) for t in (1, 2, 4, 8) for k in (0, 4)]
    keys += [f"CHO off={o} ttt={t}" for o in (0, 2, 4, 6, 8) for t in (1, 2, 4)]
    keys += [f"CUSUM ARL0={a}" for a in (3, 10, 30, 100, 300, 1000)]
    keys += ["DIAG CUSUM h=1.25"]
    assert len(keys) == len(set(keys)) == 78
    assert set(keys) == set(ALL_KEYS)
    assert not set(REJECT) & set(keys)


def test_per_run_and_benchmark_results_shape():
    agg = {n: {m: ci([r[m] for r in rs]) for m in rs[0]} for n, rs in PER_RUN.items()}
    assert set(agg) == set(PER_RUN)
    for n, rs in PER_RUN.items():
        for r in rs:
            assert set(r) == METRICS
            assert all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in r.values())
        assert set(agg[n]) == METRICS
        assert all(len(pair) == 2 for pair in agg[n].values())


def test_paired_lengths():
    assert len({len(rs) for rs in PER_RUN.values()}) == 1
    unpaired = copy.deepcopy(PER_RUN)
    unpaired["CUSUM ARL0=30"].pop()
    assert len({len(rs) for rs in unpaired.values()}) != 1


def test_ci_on_fixture():
    for n, exp in EXPECTED.items():
        for m, (mean, hw) in exp.items():
            got = ci([r[m] for r in PER_RUN[n]])
            assert got[0] == mean, (n, m)
            assert got[1] == pytest.approx(hw, abs=1e-9), (n, m)


def test_ci_n2_and_zero_variance():
    mean, hw = ci([10, 14])
    assert mean == 12.0
    assert hw == pytest.approx(25.41240947286419, abs=1e-9)
    assert ci([r["PP"] for r in PER_RUN["CUSUM ARL0=30"]])[1] == 0.0


def test_bench_replays_one_trace_per_pass_and_seed():
    src = (ROOT / "bench.py").read_text()
    rec = src.index("tr = record_trace(s)")
    app = src.index("for n, (k, p) in CFG.items(): res[n].append(run(tr, k, p))")
    assert rec < app


def test_metric_keys_match_core():
    assert set(HC.METRIC_KEYS) == METRICS
    assert HC.METRIC_KEYS[:5] == ("HO", "PP", "LATE", "FA", "H0_s")  # the first five keys keep their order


def test_handover_classes_add_up_in_fixture():
    for rs in PER_RUN.values():
        for r in rs:
            assert r["CORRECT"] + r["WRONG"] + r["FA"] == r["HO"]
            assert r["DETECTED"] == r["CORRECT"] + r["WRONG"]


def test_core_mean_ci_matches_oracle():
    for rs in PER_RUN.values():
        for m in METRICS:
            v = [r[m] for r in rs]
            got, exp = HC.mean_ci(v), ci(v)
            assert got[0] == exp[0]
            assert got[1] == pytest.approx(exp[1], abs=1e-12)


def test_core_mean_ci_skips_none():
    assert HC.mean_ci([None, None]) == (None, None)
    assert HC.mean_ci([2.5, None]) == (2.5, None)
    m, hw = HC.mean_ci([1.0, None, 3.0])
    assert m == 2.0 and hw == pytest.approx(ci([1.0, 3.0])[1], abs=1e-12)
