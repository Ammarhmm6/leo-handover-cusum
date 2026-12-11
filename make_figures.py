"""Paper figures from the saved results (run after the scripts that produce them).

  results/figures/roc.png|.pdf              Fig. 3: per-epoch ROC of the single-sample detectors
                                            (Event A3, NP conventional, NP CHO) from
                                            results/system/system.json, with the analytic
                                            fixed-geometry ROC from results/theory/roc_analytic.json
  results/figures/tradeoff.png|.pdf         Fig. 4: handovers vs late-HO time, original and realistic
                                            channel: every tuned A3 / CHO setting (light dots), the
                                            A3 and CHO Pareto frontiers and CUSUM for all ARL0
                                            targets (bench.py 4-pass folders).
  results/figures/system_results.png|.pdf   supplementary three-panel view of system_benchmark.py
  results/theory/validation.png|.pdf        Fig. 2: regenerated from results/theory/validation.json
                                            (also written by validate_theory.py)

Usage:  python make_figures.py   (missing inputs are skipped with a message)
Every figure is written as a vector PDF and a 300 dpi PNG, same base name. Style: plot_style.py.
"""
import json
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import plot_style as style  # noqa: E402

OUT = os.path.join("results", "figures")
SYSTEM = os.path.join("results", "system", "system.json")
SYSTEM_RUNS = os.path.join("results", "system", "per_run.json")
EPOCH_S = 0.3  # decision epoch (s), used to turn H0 time into H0 epochs
ROC = os.path.join("results", "theory", "roc_analytic.json")
VALIDATION = os.path.join("results", "theory", "validation.json")
BENCH = {
    "Original channel": os.path.join("results", "snr-inf_shadow-0_p4_s10", "benchmark_results.json"),
    "Realistic channel": os.path.join("results", "snr-10_shadow-4_p4_s10", "benchmark_results.json"),
}
THEORY_ROC_LABEL = {
    "rho=2eta": r"theory (fixed geometry), $\rho=2\eta$",
    "rho=4eta": r"theory (fixed geometry), $\rho=4\eta$",
}


def family(S, prefix):
    """Rows of one detector family of system.json, sorted by their sweep parameter.

    The K=10 row and CUSUM ARL0=3 (high false-alarm point) are left out of the plot.
    """
    rows = [(k, v) for k, v in S.items()
            if k.split()[0] == prefix and "K=10" not in k and k not in style.CUSUM_PLOT_SKIP]
    return sorted(rows, key=lambda kv: float(kv[0].split()[1].split("=")[-1]))


def consistent_roc(runs):
    """Per-epoch (PFA, PD) of one setting with H0/H1 judged over ALL visible satellites, mean over runs.

    PFA = false handovers / H0 epochs and PD = correct-target handovers / H1 epochs, from the per-run metrics of
    handover_core.run_metrics(). system.json also holds PFA / PD counted by the simulator, but for NP-CHO the
    simulator judges H0/H1 over the prepared candidates only, which is not comparable with the other detectors.
    """
    pfa, pd = [], []
    for r in runs:
        h0 = r["H0_s"] / EPOCH_S
        h1 = h0 * r["LATE"] / (100.0 - r["LATE"])
        pfa.append(r["FA"] / max(h0, 1e-12))
        pd.append(r["CORRECT"] / max(h1, 1e-12))
    return float(np.mean(pfa)), float(np.mean(pd))


def roc_axes(ax, S, legend=True):
    """Per-epoch ROC (Monte Carlo on the trajectory) plus the analytic fixed-geometry ROC if available.

    Every detector is scored the same way (consistent_roc) when results/system/per_run.json is present."""
    runs = None
    if os.path.exists(SYSTEM_RUNS):
        with open(SYSTEM_RUNS) as fh:
            runs = json.load(fh)
    sys_label = {
        "A3": ("#0072B2", "o", "-", "Event A3 (offset sweep)"),
        "NP-conv": ("#E69F00", "s", "--", r"NP conventional ($\alpha$ sweep)"),
        "NP-CHO": ("#009E73", "^", ":", r"NP CHO ($\alpha$ sweep)"),
    }
    for fam, (c, mk, ls, lab) in sys_label.items():
        rows = family(S, fam)
        if not rows:
            continue
        if runs is not None:
            pts = [consistent_roc(runs[k]) for k, _ in rows]
            pfa, pd = np.array([p[0] for p in pts]), np.array([p[1] for p in pts])
        else:
            pfa = np.array([v["PFA"][0] for _, v in rows])
            pd = np.array([v["PD"][0] for _, v in rows])
        o = np.argsort(pfa)
        ax.plot(pfa[o], pd[o], color=c, marker=mk, ls=ls, ms=4.5, lw=1.15, label=lab)
    if os.path.exists(ROC):
        with open(ROC) as fh:
            R = json.load(fh)
        for (name, curve), ls in zip(R["pd"].items(), ("--", ":")):
            ax.plot(R["alpha"], curve, color="0.15", ls=ls, lw=1.15,
                    label=THEORY_ROC_LABEL.get(name, f"theory (fixed geometry), {name}"))
    ax.set(xlabel=r"$P_{\mathrm{FA}}$ per epoch", ylabel=r"$P_D$ per epoch", xlim=(0, 0.2), ylim=(0, 0.85))
    style.decorate(ax, legend=legend, loc="lower right")


def frontier_names(agg, fam):
    """Names of the Pareto-frontier settings of one family, in increasing late-HO time."""
    pts = sorted((v["LATE"][0], v["HO"][0], n) for n, v in agg.items() if n.startswith(fam))
    out, best = [], np.inf
    for late, ho, n in pts:
        if ho < best:
            out.append(n)
            best = ho
    return out


def cusum_plot_names(agg):
    """CUSUM ARL0 settings drawn on Fig. 4, in increasing ARL0, excluding ARL0=3 and the diagnostic."""
    names = [n for n in agg if n.startswith("CUSUM ARL0=") and n not in style.CUSUM_PLOT_SKIP]
    return sorted(names, key=lambda n: int(n.split("=")[1]))


def plot_roc_and_system(S):
    """Fig. 3 (single column) and the supplementary three-panel system figure (two-column width)."""
    fig, ax = plt.subplots(figsize=(style.COL_W, 2.55))
    roc_axes(ax, S, legend=False)
    style.decorate(ax, legend=False)
    handles, labels = ax.get_legend_handles_labels()
    fig.tight_layout()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.54, -0.05), ncol=1,
               frameon=False, fontsize=8, handlelength=2.6)
    style.save(fig, os.path.join(OUT, "roc"))
    plt.close(fig)

    fig, ax = plt.subplots(1, 3, figsize=(style.DBL_W, 2.6))
    sys_series = (
        ("A3", "#0072B2", "o", "-", "Event A3 (offset sweep)"),
        ("NP-conv", "#E69F00", "s", "--", r"NP conventional ($\alpha$ sweep)"),
        ("NP-CHO", "#009E73", "^", ":", r"NP CHO ($\alpha$ sweep)"),
        ("CUSUM", "#D55E00", "D", "-.", r"CUSUM, $h(N)$ locked (ARL$_0$ sweep)"),
    )
    for fam, c, mk, ls, lab in sys_series:
        rows = family(S, fam)
        if not rows:
            continue
        ho = [v["HO"][0] for _, v in rows]
        ax[0].errorbar(ho, [v["LATE"][0] for _, v in rows],
                       xerr=[v["HO"][1] for _, v in rows], yerr=[v["LATE"][1] for _, v in rows],
                       color=c, marker=mk, ls=ls, ms=4, lw=1.15, capsize=1.5, elinewidth=0.6,
                       label=lab)
        ax[1].errorbar(ho, [v["PP"][0] for _, v in rows],
                       xerr=[v["HO"][1] for _, v in rows], yerr=[v["PP"][1] for _, v in rows],
                       color=c, marker=mk, ls=ls, ms=4, lw=1.15, capsize=1.5, elinewidth=0.6,
                       label=lab)
    for k in [k for k in S if "K=10" in k]:
        ax[0].plot(S[k]["HO"][0], S[k]["LATE"][0], "*", ms=8, color="0.25",
                   label=rf"{k} ($10\times$ measurements)")
    ax[0].set(xscale="log", xlabel="Handovers per 900 s", ylabel="Late-HO time (%)")
    ax[1].set(xscale="log", xlabel="Handovers per 900 s", ylabel="Ping-pongs per 900 s (1 s window)")
    roc_axes(ax[2], S, legend=False)
    style.panel_label(ax[0], "(a) Late-HO time", loc="upper right")
    style.panel_label(ax[1], "(b) Ping-pongs", loc="upper left")
    style.panel_label(ax[2], "(c) Per-epoch ROC", loc="lower right")
    # one shared legend under the three panels
    handles, labels = ax[0].get_legend_handles_labels()
    # add ROC theory handles not shown on (a)
    h2, l2 = ax[2].get_legend_handles_labels()
    for h, lab in zip(h2, l2):
        if lab not in labels:
            handles.append(h)
            labels.append(lab)
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=3,
               frameon=False, fontsize=7, handlelength=2.4)
    for a in ax:
        style.decorate(a, legend=False)
    fig.tight_layout(w_pad=1.2, rect=(0, 0.14, 1, 1))
    style.save(fig, os.path.join(OUT, "system_results"))
    plt.close(fig)
    print(f"wrote {OUT}/roc.png|.pdf and {OUT}/system_results.png|.pdf (supplementary)")


def plot_tradeoff(have):
    """Fig. 4: handovers vs late-HO time on both channels (two panels, each with its own title and legend).

    Every tuned A3 / CHO setting is a light dot; the A3 and CHO Pareto frontiers are lines; CUSUM with h(N)
    locked is drawn for all ARL0 targets (3 to 1000). Means over the 40 paired runs; the 95% intervals are in
    benchmark_results.json and in the console tables."""
    col = {"A3": "#1f77d4", "CHO": "#17b890", "CUSUM": "#d6342c"}
    mk = {"A3": "o", "CHO": "s", "CUSUM": "D"}
    lab = {"A3": "A3 + L3 + TTT", "CHO": "CHO + TTT", "CUSUM": "CUSUM, h(N) locked"}
    with plt.rc_context({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"], "font.size": 8,
                         "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 7}):
        fig, axs = plt.subplots(1, len(have), figsize=(11, 4.2), squeeze=False)
        for ax, (channel, path) in zip(axs[0], have.items()):
            with open(path) as fh:
                agg = json.load(fh)
            for fam in ("A3", "CHO"):                                   # every tuned setting, light
                allf = [n for n in agg if n.startswith(fam)]
                ax.plot([agg[n]["LATE"][0] for n in allf], [agg[n]["HO"][0] for n in allf], ls="none",
                        marker=mk[fam], ms=4, color=col[fam], alpha=0.35, markeredgewidth=0, zorder=1)
            for fam in ("A3", "CHO", "CUSUM"):
                if fam == "CUSUM":
                    names = sorted((n for n in agg if n.startswith("CUSUM ARL0=")),
                                   key=lambda n: int(n.split("=")[1]))
                else:
                    names = frontier_names(agg, fam)
                ax.plot([agg[n]["LATE"][0] for n in names], [agg[n]["HO"][0] for n in names], color=col[fam],
                        marker=mk[fam], ms=3.5, lw=1.4, label=lab[fam], zorder=3 if fam == "CUSUM" else 2)
            ax.set(xlabel="Late-handover time (%)", ylabel="Handovers per 900 s pass", yscale="log", title=channel)
            ax.grid(True, alpha=0.3, linewidth=0.4)
            ax.spines[["top", "right"]].set_visible(False)
            ax.legend(loc="upper right", frameon=False, handlelength=2.2)
        fig.tight_layout(w_pad=2.5)
        fig.savefig(os.path.join(OUT, "tradeoff.pdf"))
        fig.savefig(os.path.join(OUT, "tradeoff.png"), dpi=200)
        plt.close(fig)
    print(f"wrote {OUT}/tradeoff.png|.pdf ({', '.join(have)})")


def main():
    """Build every paper figure that has its input files in results/."""
    style.apply()
    os.makedirs(OUT, exist_ok=True)
    if os.path.exists(SYSTEM):
        with open(SYSTEM) as fh:
            plot_roc_and_system(json.load(fh))
    else:
        print(f"skipped roc and system_results: {SYSTEM} not found (run system_benchmark.py)")
    have = {k: p for k, p in BENCH.items() if os.path.exists(p)}
    if have:
        plot_tradeoff(have)
    else:
        print("skipped tradeoff: no 4-pass bench.py results found")
    if os.path.exists(VALIDATION):
        with open(VALIDATION) as fh:
            style.plot_validation(json.load(fh), os.path.join("results", "theory", "validation"))
        print("wrote results/theory/validation.png|.pdf")
    else:
        print(f"skipped validation: {VALIDATION} not found (run validate_theory.py)")


if __name__ == "__main__":
    main()
