"""The unit suite must not import the simulator or any script that runs a campaign at import."""

import sys

FORBIDDEN = (
    "ele6701_project_graphs",
    "system_benchmark",
    "bench",
    "make_figures",
    "handover_visualizer",
    "validate_theory",
)


def test_forbidden_modules_not_imported():
    loaded = [m for m in FORBIDDEN if m in sys.modules]
    assert loaded == []
