"""bench.py: same-trace benchmark of the CUSUM handover detector against A3 + L3 + TTT and CHO + TTT.

Run from this folder (keep every .py file of the package in it):
  python bench.py                                         # realistic channel (receiver noise + correlated shadowing)
  python bench.py --snr-db inf --shadow-db 0              # original channel (no noise, i.i.d. fading), 4 passes
  python bench.py --snr-db inf --shadow-db 0 --passes 1   # original channel, one 900 s pass (single-pass check)

One measurement trace is recorded per (pass, seed) and replayed through every detector setting, so all
comparisons are paired. The detectors and the per-run metrics are the shared code in handover_core.py (the
simulator's a3_offset_handover / conditional_handover and system_benchmark.py's cusum call the same code).

Campaign: A3 + L3 filter + TTT grid, CHO + TTT grid (0.9 s preparation delay, executes 2 dB earlier), CUSUM with
h(N) locked in advance from ARL0 targets, receiver noise, correlated shadowing, several passes (start times 0,
1500, 3000, 4500 s), held-out seeds, 1 s ping-pong window, Student-t CIs, matched-operating-point table and paired
CUSUM-minus-baseline differences against each family's Pareto frontier.

Outputs, in results/snr-{snr}_shadow-{shadow}_p{passes}_s{seeds}/ (overwritten by a rerun of the same command):
  benchmark_results.json  per setting and metric: [mean, 95% t half-width] over runs
  per_run.json            per setting: the list of per-run metric dicts (same run order for every setting)
  h_locked.json           CUSUM thresholds h(N), N = 1..12, per ARL0 target
  paired.json             paired CUSUM-minus-frontier differences (HO, FA, WRONG) at matched late-HO time
  benchmark.png           handovers vs late-HO time, and handovers vs mean handover delay
  console.txt             copy of everything printed to the terminal
Metric definitions: handover_core.run_metrics().
"""
import argparse
import contextlib
import io
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import handover_core as HC  # noqa: E402
from sr_theory import SRModel  # noqa: E402

# ---------------------------------------------------------------------------------------------------------------
# Campaign configuration. Change the campaign here (or with the command-line flags), never in the simulator.
# ---------------------------------------------------------------------------------------------------------------
SEED0 = 1000                      # held-out seeds 1001.. (seeds 1-10 were used to pick the diagnostic h = 1.25)
SEEDS_STRIDE = 100                # pass p uses seeds SEED0 + 100 p + 1 .. SEED0 + 100 p + seeds
PASS_SPACING_S = 1500.0           # pass p starts PASS_SPACING_S * p seconds along the orbits
A3_OFFSETS, A3_TTTS, A3_KS = (0, 1, 2, 3, 4, 6, 8), (1, 2, 4, 8), (0, 4)     # dB, epochs, L3 filter k
CHO_OFFSETS, CHO_TTTS, CHO_K = (0, 2, 4, 6, 8), (1, 2, 4), 4
SHADOW_SEED_OFFSET = 7_000_000    # noise / shadowing RNG seed = run seed + this offset
SINGLE_PASS_REF = "about 1660 and 96 HO/h"   # earlier single-pass run on seeds 1-10 (plain A3 off=1, h = 1.25)


def parse_args():
    """Command-line flags of the campaign."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sim-path", default=HERE, help="folder that holds ele6701_project_graphs.py")
    ap.add_argument("--passes", type=int, default=4, help="number of 900 s passes")
    ap.add_argument("--seeds", type=int, default=10, help="held-out seeds per pass")
    ap.add_argument("--snr-db", type=float, default=10.0, help="SNR of the strongest link at t = 0 (inf: no noise)")
    ap.add_argument("--shadow-db", type=float, default=4.0, help="shadowing standard deviation (dB)")
    ap.add_argument("--shadow-tau", type=float, default=5.0, help="shadowing decorrelation time (s)")
    ap.add_argument("--pp-window", type=float, default=1.0, help="ping-pong window (s)")
    return ap.parse_args()


A = parse_args()
OUT = os.path.join("results", f"snr-{A.snr_db:g}_shadow-{A.shadow_db:g}_p{A.passes}_s{A.seeds}")
os.makedirs(OUT, exist_ok=True)                                     # every channel setting keeps its own folder
stop_console_copy = HC.start_console_copy(os.path.join(OUT, "console.txt"))

SR = SRModel()
ETA = SR.eta
import matplotlib  # noqa: E402
matplotlib.use("Agg")
sys.path.insert(0, A.sim_path)
with contextlib.redirect_stdout(io.StringIO()):
    import ele6701_project_graphs as M                              # the simulator (orbit, beams, channel)
M.plot_results = lambda a: None
DT = float(M.t[1] - M.t[0])                                         # decision epoch (0.3 s)


def set_start(T0):
    """Another pass: slide the constellation T0 s along its orbits (same orbit code as the simulator)."""
    tt, pos = M.t + T0, np.zeros_like(M.sat_positions_eci)
    u = (M.theta0_sat[None, :] + M.omega * tt[:, None]) % (2 * np.pi)
    for p in range(M.N_orbit):
        pos[:, p, :, 0], pos[:, p, :, 1], pos[:, p, :, 2] = M.sat_pos_xyz(M.raan_orbit[p], M.inc_rad, u)
    M.sat_pos_ecef = M.sat_eci2ecef(pos, tt)
    M.v_sat_ecef = M.sat_velocity(M.sat_pos_ecef, tt)


def record_trace(seed):
    """Run the simulator once and record, per epoch, {sat: (measured power, true large-scale power)}.

    True large-scale power S = mean power x AR(1) shadowing (dB, decorrelation time --shadow-tau). Measured power:
    one sample |sqrt(S) h + sqrt(N0) n|^2 with the simulator's shadowed-Rician gain h and complex Gaussian noise n;
    N0 is set once per run from the strongest link at the first epoch and the --snr-db value."""
    rng = np.random.default_rng(seed + SHADOW_SEED_OFFSET)
    sh, last, tr, N0 = {}, {}, [], [None]

    def rec(pairs, frame):
        """Replaces the simulator's handover function: records one epoch, never hands over."""
        out, tt = {}, float(M.t[frame])
        for key, beams in pairs.items():
            j = int(key[3:])
            d = beams[f"b{j}_0"]
            mp = float(d["mean_power"][0])
            h = complex(d["small-scale gain"][0])
            r = np.exp(-(tt - last.get(j, -1e9)) / A.shadow_tau)         # AR(1) shadowing in dB
            sh[j] = r * sh.get(j, 0.0) + np.sqrt(1 - r * r) * A.shadow_db * rng.standard_normal()
            last[j] = tt
            S = mp * 10 ** (sh[j] / 10)
            if N0[0] is None:
                strongest = max(float(v[f"b{int(q[3:])}_0"]["mean_power"][0]) for q, v in pairs.items())
                N0[0] = strongest / 10 ** (A.snr_db / 10)
            n = (rng.standard_normal() + 1j * rng.standard_normal()) / np.sqrt(2)
            out[j] = (abs(np.sqrt(S) * h + np.sqrt(N0[0]) * n) ** 2, S)  # one noisy power sample per epoch
        tr.append(out)
        return dict(frame=frame, handover=False)

    M.conventional_handover = rec
    with contextlib.redirect_stdout(io.StringIO()):
        M.run_simulation("conventional_handover", seed=seed)
    return tr


LLR = HC.scalar_llr(SR)


def run(tr, kind, p):
    """Replay one detector setting (shared core) over one recorded trace; returns handover_core.run_metrics()."""
    d = HC.Detector(kind, ETA, llr=LLR, **p)
    return HC.run_metrics([d.step(obs) for obs in tr], DT, A.pp_window)


# ---- detector settings: 56 A3 + 15 CHO + 6 CUSUM + 1 diagnostic = 78 ----
CFG = {f"A3 off={o} ttt={t} k={k}": ("A3", dict(off=o, ttt=t, k=k)) for o in A3_OFFSETS for t in A3_TTTS for k in A3_KS}
CFG |= {f"CHO off={o} ttt={t}": ("CHO", dict(off=o, ttt=t, k=CHO_K)) for o in CHO_OFFSETS for t in CHO_TTTS}
ARL0 = (3, 10, 30, 100, 300, 1000)
HT = HC.h_tables(SR, ARL0)                                          # h(N) locked BEFORE any system run
with open(os.path.join(OUT, "h_locked.json"), "w") as fh:
    json.dump({str(a): HT[a][1:] for a in ARL0}, fh, indent=1)
CFG |= {f"CUSUM ARL0={a}": ("CUSUM", dict(H=HT[a])) for a in ARL0}
CFG["DIAG CUSUM h=1.25"] = ("CUSUM", dict(H=[1.25] * 13))          # hand-picked h: diagnostic only, not the method

# ---- campaign: one trace per (pass, seed), replayed through every setting ----
res = {n: [] for n in CFG}
for ps in range(A.passes):
    set_start(PASS_SPACING_S * ps)
    for s in range(SEED0 + SEEDS_STRIDE * ps + 1, SEED0 + SEEDS_STRIDE * ps + A.seeds + 1):   # fresh seeds per pass
        tr = record_trace(s)
        for n, (k, p) in CFG.items(): res[n].append(run(tr, k, p))
    print(f"pass {ps + 1}/{A.passes} done", flush=True)

ci = HC.mean_ci
agg = {n: {m: ci([r[m] for r in rs]) for m in rs[0]} for n, rs in res.items()}
with open(os.path.join(OUT, "benchmark_results.json"), "w") as fh:
    json.dump(agg, fh, indent=1)
with open(os.path.join(OUT, "per_run.json"), "w") as fh:
    json.dump(res, fh)                                              # every run's raw numbers

# ---- pooled false-alarm time: total H0 time / total false handovers over all runs ----
for a in ARL0:
    rs = res[f"CUSUM ARL0={a}"]
    nfa, h0 = sum(r["FA"] for r in rs), sum(r["H0_s"] for r in rs)
    pred = f"CUSUM ARL0={a}: predicted FA time {DT * a:.0f} s (boundary rho=eta), observed"
    print(f"{pred} {h0 / nfa:.0f} s ({nfa} FAs)" if nfa else f"{pred} > {h0:.0f} s (no FA in any run)")
T_h = len(M.t) * DT / 3600
print(f"\nSingle-pass check (per hour): plain A3 off=1 -> {agg['A3 off=1 ttt=1 k=0']['HO'][0] / T_h:.0f} HO/h, "
      f"CUSUM h=1.25 -> {agg['DIAG CUSUM h=1.25']['HO'][0] / T_h:.0f} HO/h "
      f"(earlier single-pass run on the original channel: {SINGLE_PASS_REF}; compare only for --passes 1)")
print("Predicted FA time assumes every neighbour sits exactly at rho=eta, "
      "so treat it as a lower bound on the observed one.")


def frontier(fam):
    """Lower envelope of HO vs LATE for one family (by mean): [(late, HO, name), ...] sorted by late time."""
    pts = sorted((agg[n]["LATE"][0], agg[n]["HO"][0], n) for n in agg if n.startswith(fam))
    out, best = [], np.inf
    for x, y, n in pts:
        if y < best:
            out.append((x, y, n))
            best = y
    return out


def paired(a, fam, metric="HO"):
    """CUSUM ARL0=a minus the family's frontier, interpolated at CUSUM's late time, run by run.

    Returns (mean, 95% t half-width, mean difference in % of the baseline mean or None if that mean is 0),
    or None if CUSUM's late time is outside the frontier's range."""
    L_, fr = agg[f"CUSUM ARL0={a}"]["LATE"][0], frontier(fam)
    if not fr[0][0] <= L_ <= fr[-1][0]:
        return None
    i = max(k for k in range(len(fr)) if fr[k][0] <= L_)
    j = min(i + 1, len(fr) - 1)
    w = 0.0 if j == i else (L_ - fr[i][0]) / (fr[j][0] - fr[i][0])
    base = [(1 - w) * x[metric] + w * y[metric] for x, y in zip(res[fr[i][2]], res[fr[j][2]])]
    d = [c[metric] - b for c, b in zip(res[f"CUSUM ARL0={a}"], base)]
    m, hw = ci(d)
    mb = np.mean(base)
    return m, hw, (100 * m / mb if mb else None)


def cell(r, pct=True):
    """One paired-difference cell of the console tables (percentage of the baseline only if pct)."""
    if r is None:
        return "  out of range"
    hw = r[1] if r[1] is not None else float("nan")
    star = "*" if abs(r[0]) > hw else " "
    if not pct:
        return f"{r[0]:+6.2f} +- {hw:4.2f}{star}"
    p = "   n/a" if r[2] is None else f"{r[2]:+5.1f}%"
    return f"{r[0]:+6.2f} +- {hw:4.2f} ({p}){star}"


print("\nMatched late-HO time: handovers per pass (mean)\n"
      "  CUSUM setting      LATE%   CUSUM HO   A3+L3+TTT HO   CHO+TTT HO")
for a in ARL0:
    L_, H_ = agg[f"CUSUM ARL0={a}"]["LATE"][0], agg[f"CUSUM ARL0={a}"]["HO"][0]
    row = []
    for fam in ("A3", "CHO"):
        fr = np.array([(x, y) for x, y, _ in frontier(fam)])
        inside = fr[0, 0] <= L_ <= fr[-1, 0]
        row.append(f"{np.interp(L_, fr[:, 0], fr[:, 1]):9.1f}" if inside else "  out of range")
    print(f"  ARL0={a:<5}        {L_:5.2f}   {H_:8.1f}   {row[0]:>12}   {row[1]:>10}")

PAIRED = {}
for metric, title in (("HO", "handovers"), ("FA", "false handovers"), ("WRONG", "wrong-target handovers")):
    print(f"\nPaired difference, CUSUM minus baseline ({title} per pass, mean +- 95% t-CI; * = CI excludes 0)")
    for a in ARL0:
        cells = []
        for fam in ("A3", "CHO"):
            r = paired(a, fam, metric)
            PAIRED.setdefault(f"CUSUM ARL0={a}", {}).setdefault(fam, {})[metric] = None if r is None else list(r)
            cells.append(cell(r, pct=metric == "HO"))      # % of a near-zero count is not meaningful
        print(f"  ARL0={a:<5}  vs A3+L3+TTT: {cells[0]}   vs CHO+TTT: {cells[1]}")
with open(os.path.join(OUT, "paired.json"), "w") as fh:
    json.dump(PAIRED, fh, indent=1)


def fmt(v, spec):
    """Format a mean that may be None."""
    return "     -" if v is None else format(v, spec)


print("\nHandover breakdown per pass (mean over runs): CUSUM settings and the A3 / CHO frontier settings")
print(f"  {'setting':<22}{'HO':>8}{'correct':>9}{'wrong':>7}{'false':>8}{'PP':>7}{'LATE%':>7}"
      f"{'delay s':>9}{'missed':>8}")
rows = [f"CUSUM ARL0={a}" for a in ARL0] + ["DIAG CUSUM h=1.25"]
rows += [n for fam in ("A3", "CHO") for _, _, n in frontier(fam)]
for n in rows:
    g = {m: agg[n][m][0] for m in agg[n]}
    print(f"  {n:<22}{g['HO']:8.1f}{g['CORRECT']:9.1f}{g['WRONG']:7.1f}{g['FA']:8.1f}{g['PP']:7.1f}"
          f"{g['LATE']:7.2f}{fmt(g['DELAY_s'], '9.2f')}{g['MISSED']:8.1f}")

import matplotlib.pyplot as plt  # noqa: E402
fig, ax = plt.subplots(1, 2, figsize=(12, 5))
LABEL = {"A3": "A3 + L3 + TTT", "CHO": "CHO + TTT", "CUSUM": "CUSUM, h(N) locked"}
for fam, mk in (("A3", "o"), ("CHO", "s"), ("CUSUM", "^")):
    ns = [n for n in agg if n.startswith(fam)]                     # the DIAG row is left off the plot
    ax[0].errorbar([agg[n]["LATE"][0] for n in ns], [agg[n]["HO"][0] for n in ns],
                   xerr=[agg[n]["LATE"][1] for n in ns], yerr=[agg[n]["HO"][1] for n in ns],
                   fmt=mk, ms=4, alpha=.7, label=LABEL[fam])
    nd = [n for n in ns if agg[n]["DELAY_s"][0] is not None]
    ax[1].plot([agg[n]["DELAY_s"][0] for n in nd], [agg[n]["HO"][0] for n in nd], mk, ms=4, alpha=.7,
               label=LABEL[fam])
ax[0].set(xlabel="Late-handover time (%)", ylabel="Handovers per pass", yscale="log",
          title=f"{A.passes} passes x {A.seeds} held-out seeds, 95% t-CI")
ax[1].set(xlabel="Mean handover delay after H1 onset (s)", ylabel="Handovers per pass", yscale="log",
          title="Handovers vs handover delay")
for a_ in ax:
    a_.grid(alpha=.3)
    a_.legend()
fig.tight_layout()
fig.savefig(os.path.join(OUT, "benchmark.png"), dpi=150)
print(f"saved benchmark_results.json, per_run.json, h_locked.json, paired.json, benchmark.png, console.txt in {OUT}/")
stop_console_copy()
