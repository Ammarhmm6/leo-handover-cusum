"""Theory against Monte Carlo at fixed geometry: the NP threshold table, the theory vs Monte Carlo table (Table I of the
paper) and Fig. 2, plus the analytic ROC.

  (a) NP threshold table: gamma (dB) and fading margin gamma_dB - 10 log10(eta) for alpha = 0.05, N neighbours.
  (b) Single-shot NP detector: probability of triggering vs the true margin above the hysteresis boundary
      (theory SRModel.p_trigger against Monte Carlo), N = 1 and 3, alpha = 0.05.
  (c) CUSUM average run length vs threshold h: Brook-Evans theory (SRModel.arl) against Monte Carlo, for
      rho = 1 and rho = eta (mean time to a false alarm) and rho = 2 eta, 4 eta (mean detection delay).
  (d) Analytic per-epoch ROC of the one-neighbour NP detector: P_FA = alpha at rho = eta and
      P_D(rho) = 1 - F_U(gamma / rho) with gamma = eta F_U^-1(1 - alpha).

Usage:  python validate_theory.py           # full run (Monte Carlo sizes of the paper)
        python validate_theory.py --quick   # small Monte Carlo sizes, for a smoke test only
Output: results/theory/table1_np_thresholds.json, validation.json, roc_analytic.json, validation.png|.pdf, console.txt
"""
import argparse
import json
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import plot_style as style  # noqa: E402

import handover_core as HC  # noqa: E402
from sr_theory import SRModel  # noqa: E402

ap = argparse.ArgumentParser(description="Theory vs Monte Carlo at fixed geometry")
ap.add_argument("--quick", action="store_true", help="small Monte Carlo sizes (smoke test, not for the paper)")
A = ap.parse_args()
OUT = os.path.join("results", "theory")
os.makedirs(OUT, exist_ok=True)
stop_console_copy = HC.start_console_copy(os.path.join(OUT, "console.txt"))

M = SRModel()
rng = np.random.default_rng(2026)
N_NP = 40_000 if A.quick else 400_000             # Monte Carlo samples per NP point
R_ARL = 1000 if A.quick else 8000                 # Monte Carlo CUSUM runs per ARL point
H_GRID = (1.25, 2.0) if A.quick else (0.5, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0)
ARL_MC_CAP = 1200                                 # no Monte Carlo above this theoretical ARL (too slow)
HYS_DB = 10 * np.log10(M.eta)

# (a) Table I
table1 = []
for N in (1, 2, 3, 4, 6, 8):
    g_db = 10 * np.log10(M.np_threshold(0.05, N))
    table1.append(dict(N=N, alpha=0.05, gamma_db=float(g_db), fading_margin_db=float(g_db - HYS_DB)))
print("Table I: NP threshold for alpha = 0.05")
print("  N           " + "".join(f"{r['N']:>8d}" for r in table1))
print("  gamma (dB)  " + "".join(f"{r['gamma_db']:8.2f}" for r in table1))
print("  margin (dB) " + "".join(f"{r['fading_margin_db']:8.2f}" for r in table1))
with open(os.path.join(OUT, "table1_np_thresholds.json"), "w") as fh:
    json.dump(table1, fh, indent=1)

# (b) NP single shot: P(trigger) vs true margin above the hysteresis boundary, alpha = 0.05
out = {"quick": A.quick, "np": [], "cusum": []}
for N in (1, 3):
    gam = M.np_threshold(0.05, N)
    gA = M.sample_g(N_NP, rng)
    gj = np.stack([M.sample_g(N_NP, rng) for _ in range(N)], 1)
    for dB in np.arange(0, 10.5, 1.0):
        rho = M.eta * 10 ** (dB / 10)
        T = np.column_stack([rho * gj[:, 0]] + [M.eta * gj[:, i] for i in range(1, N)]) / gA[:, None]
        out["np"].append(dict(N=N, margin_db=float(dB), theory=M.p_trigger(gam, rho, N),
                              mc=float(np.mean(T.max(1) > gam))))


# (c) CUSUM: average run length (epochs) vs threshold h
def mc_arl(h, rho, R, cap=200000):
    """Monte Carlo mean run length (epochs) of a CUSUM started at 0 with true ratio rho, and its 95% half-width."""
    S = np.zeros(R)
    rl = np.full(R, -1)
    act = np.arange(R)
    t = 0
    while act.size and t < cap:
        t += 1
        S[act] = np.maximum(0, S[act] + M.llr_fast(rho * M.sample_g(act.size, rng) / M.sample_g(act.size, rng)))
        hit = S[act] > h
        rl[act[hit]] = t
        act = act[~hit]
    r = rl[rl > 0]
    return float(r.mean()), float(1.96 * r.std() / np.sqrt(len(r)))


cases = {"rho=1": 1.0, "rho=eta": M.eta, "rho=2eta": 2 * M.eta, "rho=4eta": 4 * M.eta}
for h in H_GRID:
    for name, rho in cases.items():
        th = M.arl(h, rho)
        mc, ci = (float("nan"), float("nan")) if th > ARL_MC_CAP else mc_arl(h, rho, R_ARL)
        out["cusum"].append(dict(h=h, case=name, theory=th, mc=mc, ci95=ci))
        print(f"h={h:<4} {name:9s} theory={th:9.2f} MC={mc:9.2f} +-{ci:.2f}", flush=True)
with open(os.path.join(OUT, "validation.json"), "w") as fh:
    json.dump(out, fh, indent=1)

print("\nTable II: theory vs Monte Carlo")
for r in out["np"]:
    if (r["N"], r["margin_db"]) in ((1, 0.0), (1, 3.0), (1, 6.0), (3, 0.0), (3, 6.0)):
        print(f"  NP alpha=0.05, N={r['N']}, +{r['margin_db']:.0f} dB: theory {r['theory']:.4f}  MC {r['mc']:.4f}")
TABLE2_ARL = ((1.25, "rho=1"), (1.25, "rho=eta"), (1.25, "rho=2eta"), (2.0, "rho=1"), (2.0, "rho=2eta"))
for r in out["cusum"]:
    if (r["h"], r["case"]) in TABLE2_ARL:
        print(f"  CUSUM h={r['h']}, {r['case']}: theory {r['theory']:.2f}  MC {r['mc']:.2f} +- {r['ci95']:.2f}")

# (d) analytic ROC of the one-neighbour NP detector (per epoch, fixed geometry)
alphas = np.unique(np.concatenate([np.logspace(-3, np.log10(0.5), 40), [0.01, 0.05, 0.1, 0.2, 0.3, 0.5]]))
roc = {"alpha": alphas.tolist(), "pd": {}}
gammas = [M.np_threshold(a, 1) for a in alphas]
for name, rho in (("rho=2eta", 2 * M.eta), ("rho=4eta", 4 * M.eta)):
    roc["pd"][name] = [float(1 - M.F_U(g / rho)[0]) for g in gammas]
with open(os.path.join(OUT, "roc_analytic.json"), "w") as fh:
    json.dump(roc, fh, indent=1)

style.plot_validation(out, os.path.join(OUT, "validation"))
print(f"saved table1_np_thresholds.json, validation.json, roc_analytic.json, validation.png|.pdf, console.txt in {OUT}/")
stop_console_copy()
