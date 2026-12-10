"""Shared test setup: package root on sys.path, h_tables disabled, and an independent replay oracle."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import handover_core as HC  # noqa: E402


@pytest.fixture(autouse=True)
def no_h_tables(monkeypatch):
    """The unit tests never compute threshold tables; any call to h_tables fails the test."""

    def _raise(*args, **kwargs):
        raise AssertionError("h_tables must not be called in the unit tests")

    monkeypatch.setattr(HC, "h_tables", _raise)


def replay_trace(d, tr):
    """Step detector d over trace tr and count handovers, late epochs, eligible epochs and false handovers.

    Independent of handover_core.run_metrics (which bench.py run() uses); the tests check that both agree.
    Returns (hos, late, elig, fa)."""
    hos, late, elig, fa = [], 0, 0, 0
    for f, obs in enumerate(tr):
        r = d.step(obs)
        elig += r["eligible"]
        late += r["eligible"] and r["h1"]
        if r["event"] == "HANDOVER":
            assert r["serving_after"] == r["target"]
            fa += not r["h1"]
            hos.append((f, r["serving_before"], r["target"]))
    return hos, late, elig, fa
