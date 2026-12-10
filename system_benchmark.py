"""System-level benchmark on the live constellation simulator: Event A3, NP conventional HO, NP CHO, CUSUM and
A3 with 10-sample averaging, over fading seeds 1..10 on one 900 s pass of the original channel.

This script produces the NP rows of the results table and the per-epoch ROC (Fig. 3, via make_figures.py).
The A3 / CHO / CUSUM benchmark on recorded traces (several passes, realistic channel) is bench.py.

Usage:  python system_benchmark.py                       # full sweep (about 33 settings x 10 seeds)
        python system_benchmark.py --seeds 2 --only NP    # quick check: 2 seeds, settings whose name contains NP
        python system_benchmark.py --h-locked results/snr-inf_shadow-0_p1_s10/h_locked.json
                                                          # reuse locked thresholds instead of recomputing them
Output: results/system/system.json   per setting and metric: [mean, 95% t half-width] over seeds
        results/system/per_run.json  per setting: the per-seed metric dicts
        results/system/h_locked.json CUSUM thresholds h(N) used
        results/system/console.txt   copy of the terminal output

Settings
  "A3 <off>"         simulator's a3_offset_handover with offset <off> dB, a3_ttt = 1, a3_l3_k = 0 (single-epoch A3)
  "A3 2 K=10"        the same with every measurement the mean of 10 fading samples
  "NP-conv <alpha>"  NP single-sample detector, upper-tail threshold at level alpha (conventional_handover)
  "NP-CHO <alpha>"   NP-threshold CHO (conditional_handover_np) with gamma_lower from alpha and N = 3
  "CUSUM ARL0=<a>"   CUSUM with h(N) locked for the ARL0 target a (epochs), shared core
  "DIAG CUSUM h=1.25" CUSUM with the hand-picked h = 1.25 for every N: diagnostic only, not the method

Metrics: HO, PP (1 s window), LATE, FA, H0_s, CORRECT, WRONG, DELAY_s, DETECTED, MISSED as defined in
handover_core.run_metrics(), with H0/H1 judged for every algorithm from the true large-scale powers of all visible
satellites. PFA and PD are the per-epoch rates of the ROC: PFA = handovers in H0 epochs / H0 epochs and
PD = correct-target handovers in H1 epochs / H1 epochs, counted by the simulator (ho_counts). For NP-CHO the
simulator judges H0/H1 over the prepared candidates only, so its PFA / PD use that labelling.
"""
import argparse
import contextlib
import io
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import handover_core as HC  # noqa: E402
from sr_theory import SRModel  # noqa: E402

# ---- configuration ----
ARL0 = (3, 10, 30, 100, 300, 1000)            # false-alarm targets (epochs) of the CUSUM settings
NAMES = (["A3 1", "A3 3", "A3 6", "NP-conv 0.2", "NP-CHO 0.5", "NP-CHO 0.2"]
         + [f"CUSUM ARL0={a}" for a in ARL0] + ["DIAG CUSUM h=1.25", "A3 2 K=10"]
         + [f"A3 {o}" for o in (-2, -1, 0, 2, 4, 8, 10, 12)]
         + [f"NP-conv {a}" for a in (0.5, 0.3, 0.1, 0.05, 0.01)]
         + [f"NP-CHO {a}" for a in (0.3, 0.1, 0.05, 0.01)])
OUT = os.path.join("results", "system")


ap = argparse.ArgumentParser(description="System-level benchmark (NP rows and per-epoch ROC)")
ap.add_argument("--sim-path", default=HERE, help="folder that holds ele6701_project_graphs.py")
ap.add_argument("--seeds", type=int, default=10, help="fading seeds 1..seeds")
ap.add_argument("--only", default=None, help="run only the settings whose name contains this text")
ap.add_argument("--h-locked", default=None, help="h_locked.json to reuse instead of computing h(N)")
ARGS = ap.parse_args()
os.makedirs(OUT, exist_ok=True)
stop_console_copy = HC.start_console_copy(os.path.join(OUT, "console.txt"))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
sys.path.insert(0, ARGS.sim_path)
with contextlib.redirect_stdout(io.StringIO()):
    import ele6701_project_graphs as M  # noqa: E402
M.plot_results = lambda a: None
SR = SRModel()
LLR = HC.scalar_llr(SR)
DT = float(M.t[1] - M.t[0])
SEEDS = list(range(1, ARGS.seeds + 1))
_thr, _gen = M.calculate_np_threshold, M.shadowed_rician_generator
_a3, _conv, _cho, _cho_np = M.a3_offset_handover, M.conventional_handover, M.conditional_handover, \
    M.conditional_handover_np

if ARGS.h_locked:                                  # thresholds locked earlier (same h_tables call and seed)
    with open(ARGS.h_locked) as fh:
        HT = {int(a): [None] + v for a, v in json.load(fh).items()}
else:
    HT = HC.h_tables(SR, ARL0)                     # h(N) locked BEFORE any system run
with open(os.path.join(OUT, "h_locked.json"), "w") as fh:
    json.dump({str(a): HT[a][1:] for a in ARL0}, fh, indent=1)

H = [None]                                         # thresholds of the current CUSUM setting, indexed by N
OBS = []                                           # per-epoch {sat: (measured, true power)} of the current run
Kv = [1]                                           # number of averaged fading samples per measurement


def cusum(sat_beam_pairs, frame):
    """CUSUM on the live simulator (shared core): S_j <- max(0, S_j + ln Lambda(P_j / P_serving)) on measured
    powers; hand over to argmax S_j when it exceeds h(N), N = number of neighbours. A reselection after the
    serving satellite is lost is not a handover."""
    return M.live_detector_step("CUSUM", sat_beam_pairs, frame, H=H[0], llr=LLR)


def genK(m, omega, b):
    """Shadowed-Rician gain whose power is the mean of Kv[0] independent samples (measurement averaging)."""
    return np.sqrt(np.mean([abs(_gen(m, omega, b)) ** 2 for _ in range(Kv[0])])) + 0j


def capture(fn):
    """Wrap a handover function so the true and measured powers of every epoch are kept in OBS."""
    def wrapped(sat_beam_pairs, frame):
        OBS.append(M.live_observations(sat_beam_pairs))
        return fn(sat_beam_pairs, frame)
    return wrapped


def config(name):
    """Set the simulator up for one setting; returns the algorithm name for run_simulation()."""
    M.shadowed_rician_generator, Kv[0] = _gen, 1
    M.a3_offset_handover, M.conventional_handover = capture(_a3), capture(_conv)
    M.conditional_handover = capture(_cho)
    M.calculate_np_threshold, M.np_alpha = _thr, 0.05
    _thr.cache_clear()
    if name.startswith("A3"):
        M.a3_trehsold_db = float(name.split()[1])
        alg = "a3"
        if "K=10" in name:
            Kv[0], M.shadowed_rician_generator = 10, genK
    elif name.startswith("NP-conv"):
        M.np_alpha = float(name.split()[1])
        _thr.cache_clear()
        M.calculate_np_threshold = lambda N: ("upper_tail", np.nan, _thr(N)[2], np.inf) if N >= 1 else ("none",) * 4
        alg = "conventional_handover"
    elif name.startswith("NP-CHO"):
        M.conditional_handover = capture(_cho_np)                    # NP-threshold CHO
        M.np_alpha = float(name.split()[1])
        _thr.cache_clear()
        M.cho_gama_lower, M.cho_gama_upper = _thr(3)[2], np.inf
        alg = "conditional_handover"
    elif name.startswith("CUSUM ARL0="):
        H[0] = HT[int(name.split("=")[1])]
        M.conventional_handover = capture(cusum)
        alg = "conventional_handover"
    elif name == "DIAG CUSUM h=1.25":                               # diagnostic only: the hand-picked h
        H[0] = [1.25] * 13
        M.conventional_handover = capture(cusum)
        alg = "conventional_handover"
    else:
        raise ValueError(f"unknown setting {name!r}")
    return alg


def one(alg, seed):
    """Run one pass with one seed; returns the per-run metrics (see the module docstring)."""
    OBS.clear()
    with contextlib.redirect_stdout(io.StringIO()):
        M.run_simulation(alg, seed=seed)
    steps = []
    for d, obs in zip(M.decisions_per_frame, OBS):
        eligible, h1, best, _ = HC.label_epoch(obs, d["serving_before"], M.eta)
        steps.append(dict(event="HANDOVER" if d["handover"] else "STAY", serving_before=d["serving_before"],
                          target=d["serving_after"] if d["handover"] else None,
                          eligible=eligible, h1=h1, best=best))
    out = HC.run_metrics(steps, DT, M.pp_window_s)
    c = M.ho_counts
    nH0, nH1 = c["P_00"] + c["P_10"], c["P_01"] + c["P_11"]
    out.update(PFA=c["P_10"] / max(nH0, 1), PD=c["D"] / max(nH1, 1))
    return out


names = [n for n in NAMES if ARGS.only is None or ARGS.only in n]
results, per_run, t0 = {}, {}, time.time()
for nm in names:
    alg = config(nm)
    runs = [one(alg, s) for s in SEEDS]
    per_run[nm] = runs
    results[nm] = {k: HC.mean_ci([r[k] for r in runs]) for k in runs[0]}
    print(f"{nm:<20} HO {results[nm]['HO'][0]:7.1f}  false {results[nm]['FA'][0]:6.1f}  "
          f"wrong {results[nm]['WRONG'][0]:5.1f}  PP {results[nm]['PP'][0]:5.1f}  LATE {results[nm]['LATE'][0]:5.2f}%  "
          f"PFA {results[nm]['PFA'][0]:.4f}  PD {results[nm]['PD'][0]:.4f}  ({time.time() - t0:.0f} s)", flush=True)
    with open(os.path.join(OUT, "system.json"), "w") as fh:
        json.dump(results, fh, indent=1)
    with open(os.path.join(OUT, "per_run.json"), "w") as fh:
        json.dump(per_run, fh)


def pm(v, spec):
    """'mean +- half-width' of a [mean, hw] pair that may hold None."""
    m, hw = v
    if m is None:
        return "-"
    return f"{m:{spec}} +- {hw:{spec}}" if hw is not None else f"{m:{spec}}"


print("\nSelected settings per 900 s pass (mean +- 95% t half-width over seeds)")
print(f"  {'setting':<20}{'HO':>17}{'false':>17}{'wrong':>17}{'PP':>17}{'LATE %':>17}{'delay s':>17}")
for nm in [n for n in NAMES[:14] if n in results]:
    g = results[nm]
    print(f"  {nm:<20}{pm(g['HO'], '.1f'):>17}{pm(g['FA'], '.1f'):>17}{pm(g['WRONG'], '.1f'):>17}"
          f"{pm(g['PP'], '.1f'):>17}{pm(g['LATE'], '.2f'):>17}{pm(g['DELAY_s'], '.2f'):>17}")
print(f"saved system.json, per_run.json, h_locked.json, console.txt in {OUT}/")
stop_console_copy()
