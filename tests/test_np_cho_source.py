"""NP-threshold CHO and its wiring, checked on the source text and AST only: the simulator module is not
imported and nothing in it is run."""

import ast

from conftest import ROOT

SIM = ast.parse((ROOT / "ele6701_project_graphs.py").read_text())
SYSB = ast.parse((ROOT / "system_benchmark.py").read_text())


def top_function(tree, name):
    """The module-level function called name."""
    fns = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name]
    assert len(fns) == 1, name
    return fns[0]


def names_read(fn):
    """Every bare name read in fn."""
    return {n.id for n in ast.walk(fn) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}


def test_np_cho_is_the_np_threshold_rule():
    fn = top_function(SIM, "conditional_handover_np")
    assert {
        "cho_gama_lower",
        "cho_gama_upper",
        "cho_lambda",
        "Lambda",
        "prepare_for_next_epoch",
    } <= names_read(fn)
    nested = [n.name for n in fn.body if isinstance(n, ast.FunctionDef)]
    assert nested == ["prepare_for_next_epoch"]
    # hand over when gamma_L < T_max < gamma_U
    cmp = [
        n
        for n in ast.walk(fn)
        if isinstance(n, ast.Compare) and len(n.ops) == 2 and all(isinstance(o, ast.Lt) for o in n.ops)
    ]
    assert [(c.left.id, c.comparators[0].id, c.comparators[1].id) for c in cmp] == [
        ("gamma_L", "T_max", "gamma_U")
    ]
    # preparation keeps the 3 strongest measured neighbours
    prep = next(n for n in fn.body if isinstance(n, ast.FunctionDef))
    slices = [n for n in ast.walk(prep) if isinstance(n, ast.Slice)]
    assert len(slices) == 1 and isinstance(slices[0].upper, ast.Constant) and slices[0].upper.value == 3


def test_live_cho_and_a3_use_shared_core():
    for name, kind in (("conditional_handover", "CHO"), ("a3_offset_handover", "A3")):
        fn = top_function(SIM, name)
        calls = [
            n
            for n in ast.walk(fn)
            if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "live_detector_step"
        ]
        assert len(calls) == 1 and calls[0].args[0].value == kind, name


def test_update_dispatch():
    fn = top_function(SIM, "update")
    called = {n.func.id for n in ast.walk(fn) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
    assert {"a3_offset_handover", "conventional_handover", "conditional_handover"} <= called


def test_system_benchmark_np_cho_wiring():
    src = (ROOT / "system_benchmark.py").read_text()
    assert "M.conditional_handover_np" in src
    fn = top_function(SYSB, "config")
    first = fn.body[1]  # body[0] is the docstring
    assert isinstance(first, ast.Assign) and "_gen" in ast.unparse(
        first
    )  # every setting starts from the defaults
    branch = next(
        n
        for n in ast.walk(fn)
        if isinstance(n, ast.If)
        and isinstance(n.test, ast.Call)
        and n.test.args
        and getattr(n.test.args[0], "value", None) == "NP-CHO"
    )
    assign = branch.body[0]
    assert ast.unparse(assign.targets[0]) == "M.conditional_handover"
    assert ast.unparse(assign.value) == "capture(_cho_np)"
