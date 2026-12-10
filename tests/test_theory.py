"""Fast checks of the analytical model (sr_theory.SRModel) against the Table I / Table II values of the report and
against a small Monte Carlo sample. Never builds the CUSUM threshold tables (h_tables) or the interpolated
LLR table (llr_fast)."""

import numpy as np
import pytest

from sr_theory import SRModel

M = SRModel()
TABLE_I_DB = {1: 9.68, 2: 10.77, 3: 11.31, 4: 11.65, 6: 12.09, 8: 12.37}  # gamma (dB), alpha = 0.05


@pytest.fixture(autouse=True)
def no_llr_table(monkeypatch):
    """The 200001-point interpolation table of llr_fast is too slow for unit tests."""

    def _raise(*args, **kwargs):
        raise AssertionError("llr_fast must not be called in the unit tests")

    monkeypatch.setattr(SRModel, "llr_fast", _raise)


def test_np_threshold_table_i():
    for N, g_db in TABLE_I_DB.items():
        assert 10 * np.log10(M.np_threshold(0.05, N)) == pytest.approx(g_db, abs=0.005), N
    assert 10 * np.log10(M.np_threshold(0.05, 1)) - 10 * np.log10(M.eta) == pytest.approx(7.68, abs=0.005)


def test_np_threshold_has_level_alpha_at_the_boundary():
    for N in (1, 3):
        for alpha in (0.01, 0.05, 0.2):
            assert M.p_trigger(M.np_threshold(alpha, N), M.eta, N) == pytest.approx(alpha, abs=1e-6)


def test_p_trigger_table_ii():
    g1, g3 = M.np_threshold(0.05, 1), M.np_threshold(0.05, 3)
    assert M.p_trigger(g1, M.eta * 10**0.3, 1) == pytest.approx(0.1403, abs=5e-5)
    assert M.p_trigger(g1, M.eta * 10**0.6, 1) == pytest.approx(0.3427, abs=5e-5)
    assert M.p_trigger(g3, M.eta * 10**0.6, 3) == pytest.approx(0.2214, abs=5e-5)


def test_analytic_roc_formula():
    # P_D(rho) = 1 - F_U(gamma / rho) for one neighbour equals the quadrature form used for Table II
    for alpha in (0.01, 0.1, 0.5):
        g = M.np_threshold(alpha, 1)
        for rho in (2 * M.eta, 4 * M.eta):
            assert 1 - M.F_U(g / rho)[0] == pytest.approx(M.p_trigger(g, rho, 1), abs=1e-6)


def test_F_U_against_empirical_ratio():
    rng = np.random.default_rng(20261206)
    u = M.sample_g(20_000, rng) / M.sample_g(20_000, rng)
    q = np.quantile(u, np.linspace(0.02, 0.98, 49))
    emp = np.searchsorted(np.sort(u), q, side="right") / u.size
    assert np.max(np.abs(M.F_U(q) - emp)) < 0.015  # KS 99% critical value ~ 0.0115


def test_F_U_is_a_cdf():
    v = M.F_U(np.array([1e-9, 0.5, 1.0, 2.0, 1e9]))
    assert v[0] == pytest.approx(0, abs=1e-9) and v[-1] == pytest.approx(1, abs=1e-9)
    assert np.all(np.diff(v) > 0)
    assert v[2] == pytest.approx(0.5, abs=1e-9)  # g_j / g_A is symmetric around 1


def test_cusum_arl_table_ii():
    # Brook-Evans ARL with a coarser state grid than the default (same value to 0.01 epochs, faster)
    assert M.arl(1.25, 1.0, n=300) == pytest.approx(70.33, abs=0.02)
