"""Structure of the locked CUSUM threshold table h(N) (a copy of a frozen h_locked.json; never regenerated).

Thresholds are set so ARL0 is the mean time to a false alarm at the worst-case H0 point (neighbour exactly at the
eta boundary). In real passes most H0 epochs are well below that, so ARL0 is a lower bound on the observed time
between false alarms."""

import json

from conftest import ROOT

with open(ROOT / "tests" / "fixtures" / "h_locked.json") as fh:
    H = json.load(fh)

KEYS = ("3", "10", "30", "100", "300", "1000")
N1_N12 = {
    "3": (0.07737820968031883, 0.8010718133300543),
    "10": (0.9530801139771938, 1.74521304666996),
    "30": (1.6157203819602728, 2.803590944968164),
    "100": (2.5663840491324663, 4.125741329044104),
    "300": (3.6035196343436837, 5.38339376449585),
    "1000": (4.743607845157385, 6.751651139929891),
}


def test_key_set():
    assert set(H) == set(KEYS)


def test_twelve_numbers_per_arl0():
    for k, v in H.items():
        assert isinstance(v, list) and len(v) == 12, k
        assert all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v), k


def test_strictly_increasing_in_arl0_at_every_n():
    for i in range(12):
        col = [H[k][i] for k in KEYS]
        assert all(a < b for a, b in zip(col, col[1:])), f"N={i + 1}"


def test_n1_and_n12_exact():
    for k, (h1, h12) in N1_N12.items():
        assert H[k][0] == h1, k
        assert H[k][11] == h12, k
