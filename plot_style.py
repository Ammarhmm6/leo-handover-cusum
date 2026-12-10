"""Shared Matplotlib style for the paper figures (IEEE column width, 8-9 pt fonts).

Single-panel figures are 3.4 in wide; two-panel figures are 7.16 in wide (two IEEE columns,
so each panel is about 3.4 in). Colour is supplemented by distinct markers and line styles
so the figures remain readable in black and white. Captions belong in the paper: the figures
themselves have no titles.

Used by make_figures.py and by the plotting block of validate_theory.py.
"""
import os

import matplotlib as mpl
import matplotlib.pyplot as plt

# IEEE column widths (inches)
COL_W = 3.4
DBL_W = 7.16

# Detector families: (color, marker, linestyle, legend label)
FAMILY = {
    "A3": ("#0072B2", "o", "-", "A3 + L3 + TTT"),
    "CHO": ("#009E73", "s", "--", "CHO + TTT"),
    "CUSUM": ("#D55E00", "D", "-.", r"CUSUM, $h(N)$ locked"),
    "NP-conv": ("#E69F00", "s", "--", r"NP conventional ($\alpha$ sweep)"),
    "NP-CHO": ("#009E73", "^", ":", r"NP CHO ($\alpha$ sweep)"),
    "A3-sys": ("#0072B2", "o", "-", "Event A3 (offset sweep)"),
}

# CUSUM ARL0=3 is a high false-alarm point; it is left off the plots (the json is unchanged).
CUSUM_PLOT_SKIP = frozenset({"CUSUM ARL0=3"})


def apply():
    """Set rcParams for IEEE print. Call once before creating figures."""
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman", "Times", "Computer Modern Roman"],
        "mathtext.fontset": "dejavuserif",
        "font.size": 8,
        "axes.labelsize": 9,
        "axes.titlesize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "lines.linewidth": 1.15,
        "lines.markersize": 4.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03,
        "axes.formatter.useoffset": False,
    })


def decorate(ax, legend=False, loc="best"):
    """Grid and spines. Optional in-axes legend (use a figure legend when several panels share one)."""
    ax.grid(True, alpha=0.3, linewidth=0.4)
    ax.spines[["top", "right"]].set_visible(False)
    if legend:
        ax.legend(frameon=False, loc=loc, handlelength=2.4, borderaxespad=0.3)


def save(fig, base):
    """Write base.pdf (vector) and base.png (300 dpi). `base` may include a .png/.pdf suffix."""
    base = os.path.splitext(base)[0]
    fig.savefig(base + ".pdf")
    fig.savefig(base + ".png", dpi=300)


def panel_label(ax, text, loc="upper right"):
    """In-axes panel label, e.g. '(a) Original channel' (not a title)."""
    ha, va, x, y = "right", "top", 0.97, 0.96
    if loc == "upper left":
        ha, va, x, y = "left", "top", 0.04, 0.96
    ax.text(x, y, text, transform=ax.transAxes, ha=ha, va=va, fontsize=9)


def plot_validation(out, base):
    """Fig. 2: theory vs Monte Carlo from the `out` dict written to validation.json.

    `base` is the path without a required extension, typically results/theory/validation.
    """
    apply()
    fig, ax = plt.subplots(1, 2, figsize=(DBL_W, 2.85))
    for N, c, mk in ((1, "#0072B2", "o"), (3, "#D55E00", "s")):
        r = [x for x in out["np"] if x["N"] == N]
        ax[0].plot([x["margin_db"] for x in r], [x["theory"] for x in r], color=c, lw=1.3,
                   label=rf"theory, $N={N}$")
        ax[0].plot([x["margin_db"] for x in r], [x["mc"] for x in r], mk, mfc="white", mec=c,
                   color=c, ms=4.5, label=rf"Monte Carlo, $N={N}$")
    ax[0].set(xlabel="True margin above hysteresis boundary (dB)", ylabel="P(handover triggered)")

    case_style = {
        "rho=1": ("#0072B2", "o", r"theory, $\rho=1$"),
        "rho=eta": ("#D55E00", "s", r"theory, $\rho=\eta$"),
        "rho=2eta": ("#009E73", "D", r"theory, $\rho=2\eta$"),
        "rho=4eta": ("#CC79A7", "^", r"theory, $\rho=4\eta$"),
    }
    for name, (c, mk, lab) in case_style.items():
        r = [x for x in out["cusum"] if x["case"] == name]
        ax[1].semilogy([x["h"] for x in r], [x["theory"] for x in r], color=c, lw=1.3, label=lab)
        ax[1].errorbar([x["h"] for x in r], [x["mc"] for x in r], yerr=[x["ci95"] for x in r],
                       fmt=mk, mfc="white", mec=c, color=c, ms=4.5, capsize=1.8, elinewidth=0.7,
                       lw=0)
    ax[1].plot([], [], "o", mfc="white", mec="0.2", color="0.2", ms=4.5, label="Monte Carlo (95% CI)")
    ax[1].set(xlabel=r"CUSUM threshold $h$", ylabel="Average run length (epochs)")
    for a in ax:
        decorate(a, legend=False)
    ax[0].legend(frameon=False, loc="upper left", handlelength=2.2, borderaxespad=0.3)
    ax[1].legend(frameon=False, loc="lower right", handlelength=2.2, borderaxespad=0.3, fontsize=7)
    fig.tight_layout(w_pad=1.4)
    for a, lab in zip(ax, (r"(a) NP detector, $\alpha=0.05$", "(b) CUSUM average run length")):
        a.text(0.5, -0.28, lab, transform=a.transAxes, ha="center", va="top", fontsize=9)
    save(fig, base)
    plt.close(fig)
