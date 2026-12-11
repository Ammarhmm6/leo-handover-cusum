# Handover in LEO satellite networks as a hypothesis-testing problem: simulation code

ELE6701A term project (Polytechnique Montréal), Phase II.

A ground terminal must hand over between low Earth orbit (LEO) satellites every few minutes, using noisy power
measurements. This repository holds the simulator of an 1800-satellite constellation, the analytical model of the
handover test under shadowed-Rician fading, and every script behind the figures and tables of the report.

![Animated handover demonstration](docs/handover_demo.gif)

*The visualizer (`handover_visualizer.py`): satellites passing over a fixed terminal in Montréal. The same
measurements feed a CUSUM detector (green) and a single-epoch Event A3 rule with a 3 dB offset (blue). The lower
panels show the measured and true power difference, the CUSUM statistic against its threshold, and the handovers
and ping-pongs counted so far. This is a demonstration with an untuned A3 rule; the comparison against tuned
baselines is `bench.py`.*

## How the code fits together

```mermaid
flowchart TD
    T["<b>sr_theory.py</b><br/>analytical model: fading-ratio law,<br/>NP thresholds, CUSUM run lengths"]
    S["<b>ele6701_project_graphs.py</b><br/>simulator: orbits, beams, channel,<br/>NP handover functions"]
    C["<b>handover_core.py</b><br/>one shared implementation of<br/>A3, CHO and CUSUM, and the metrics"]
    B["<b>bench.py</b><br/>CUSUM vs tuned A3 and CHO<br/>on the same recorded traces"]
    Y["<b>system_benchmark.py</b><br/>NP detectors and<br/>per-epoch ROC data"]
    V["<b>validate_theory.py</b><br/>theory vs Monte Carlo"]
    F["<b>make_figures.py</b> + plot_style.py<br/>figures of the report"]
    Z["<b>handover_visualizer.py</b><br/>animated demonstration"]
    R[("results/")]
    T --> C
    T --> V
    T --> Z
    S --> B
    S --> Y
    C --> S
    C --> B
    C --> Y
    C --> Z
    B --> R
    Y --> R
    V --> R
    R --> F
```

| File | What it does |
|---|---|
| `sr_theory.py` | Closed-form model: distribution of the ratio of two shadowed-Rician power gains, Neyman-Pearson (NP) thresholds, exact CUSUM average run lengths |
| `ele6701_project_graphs.py` | Constellation and channel simulator (30 planes x 60 satellites, 550 km, one fixed terminal) |
| `handover_core.py` | The detectors (Event A3 + L3 filter + TTT, conditional handover, CUSUM) and the per-run metrics, shared by every script |
| `bench.py` | Main comparison: CUSUM against tuned A3 and CHO on the same traces, two channels, 40 paired runs |
| `system_benchmark.py` | NP detectors on the live simulator and the data of the per-epoch ROC |
| `validate_theory.py` | Checks the analytical results against Monte Carlo simulation |
| `make_figures.py` | Draws the figures from the saved results |
| `handover_visualizer.py` | The animation above |

## What is in this repository

| Folder or files | Count | What it is |
|---|---|---|
| The `.py` files, `README.md`, `requirements.txt` | 11 | The code itself (see the table above) |
| `docs/` | 1 | The animation shown at the top of this page |
| `tests/` | 14 | Small automatic checks that the detectors and the metrics behave as defined; `pytest` runs them in a few seconds |
| `results/` | 30 | The saved output of every run behind the report: numbers (`.json`), logs (`console.txt`) and figures (`.png`), so a result can be checked without rerunning anything |

## Main results

- Theory and simulation agree: NP trigger probabilities to within 0.0013, and the CUSUM run length inside the 95%
  confidence interval of simulation at every simulated point (`results/theory/console.txt`).
- With one sample per decision, the NP detector is an Event A3 rule with a fading margin, so it lies on the A3
  curve (`results/figures/roc.png`).
- CUSUM with its threshold fixed from theory is on par with tuned A3 on the original channel and needs about
  5-10% fewer handovers on the realistic channel, where it ties CHO; it gives no consistent gain at low
  late-handover time (`results/*/console.txt`, `results/figures/tradeoff.png`).

Every number in `results/` can be reproduced with the commands below; the runs are deterministic.

To make the animation yourself: `python handover_visualizer.py` (live window) or
`python handover_visualizer.py --save demo.mp4` (needs ffmpeg).

## Files

```
README.md
requirements.txt
handover_core.py          shared detectors (A3, CHO, CUSUM), h(N) tables, ping-pong rule, per-run metrics
sr_theory.py              analytical model: SR ratio law, NP thresholds, CUSUM ARL
ele6701_project_graphs.py constellation, beams, channel; live A3 / NP / CHO handover functions
bench.py                  same-trace benchmark: CUSUM vs A3 + L3 + TTT and CHO + TTT (Table III, Fig. 4)
system_benchmark.py       system-level benchmark with the NP detectors (NP rows, per-epoch ROC)
validate_theory.py        NP threshold table, theory vs Monte Carlo table (paper Table I), Fig. 2, analytic ROC
make_figures.py           Fig. 3 (ROC), Fig. 4 (trade-off), supplementary system figure; also redraws Fig. 2
plot_style.py             shared IEEE figure style (fonts, line styles, PDF+PNG export)
handover_visualizer.py    animated demonstration (not used for any number in the report)
docs/handover_demo.gif    the animation shown at the top of this page
tests/                    fast unit tests (a few seconds)
```

Keep every `.py` file in this folder and run every command from this folder.

## Setup

The pinned packages have been used with Python 3.14.0 on macOS (Apple M4 Pro) and Python 3.13 on Linux; any
Python 3.11 or newer should work. `bench.py` and `system_benchmark.py` need about 4 GB of free memory.

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
```

## Tests

```bash
python -m pytest
```

74 tests, a few seconds in total. They check the detector rules, the metric definitions (including the
correct / wrong-target / false classes and the handover delay on small synthetic traces), the result-file schema
and the analytical model against the NP threshold and theory vs Monte Carlo values. The tests never import the simulator or the campaign
scripts and never compute the threshold tables.

## Reproduce every figure and table

Run the steps in this order. Each script writes into its own folder under `results/` and also saves everything it
prints as `console.txt` in that folder, so no `tee` is needed. Runtimes are wall-clock times measured on an
Apple M4 Pro (a slower laptop can take 3-4 times longer).

| Report item | Command | Output (under `results/`) | Runtime |
|---|---|---|---|
| Unit tests | `python -m pytest` | terminal only | a few seconds |
| Table III and Fig. 4, realistic channel (10 dB SNR, 4 dB shadowing, 4 passes x 10 seeds) | `python bench.py` | `snr-10_shadow-4_p4_s10/` | about 4-5 min |
| Table III and Fig. 4, original channel (no noise, no shadowing, 4 passes x 10 seeds) | `python bench.py --snr-db inf --shadow-db 0` | `snr-inf_shadow-0_p4_s10/` | about 4-5 min |
| Single-pass check on the original channel (1 pass x 10 seeds) | `python bench.py --snr-db inf --shadow-db 0 --passes 1` | `snr-inf_shadow-0_p1_s10/` | about 1-4 min |
| NP rows of the results table, per-epoch ROC data | `python system_benchmark.py --h-locked results/snr-inf_shadow-0_p1_s10/h_locked.json` | `system/` | about 7 min |
| NP threshold table, theory vs Monte Carlo table (paper Table I), Fig. 2, analytic ROC | `python validate_theory.py` | `theory/` | about 0.5 min |
| Fig. 3 (ROC), Fig. 4 (both channels), supplementary system figure; redraws Fig. 2 | `python make_figures.py` | `figures/` and `theory/validation.png` | seconds |

The three `bench.py` commands, exactly:

```
python bench.py
python bench.py --snr-db inf --shadow-db 0
python bench.py --snr-db inf --shadow-db 0 --passes 1
```

`--h-locked` makes `system_benchmark.py` reuse the thresholds that `bench.py` locked (same function, same seed,
so the same numbers) instead of computing them again, which saves about a minute. Without the flag it computes
them itself. For a quick smoke test use `python system_benchmark.py --seeds 2 --only NP` and
`python validate_theory.py --quick`; their numbers are not for the report.

Every `bench.py` command overwrites its own folder only. The first `bench.py` lines of the console are the
progress lines (`pass 1/4 done`); the tables follow at the end.

### What each `bench.py` folder holds

| File | Content |
|---|---|
| `benchmark_results.json` | per setting and metric: `[mean, 95% Student-t half-width]` over the runs |
| `per_run.json` | per setting: the list of per-run metric dicts, in the same run order for every setting (paired) |
| `h_locked.json` | CUSUM thresholds h(N), N = 1..12, for each ARL0 target |
| `paired.json` | CUSUM minus the A3 / CHO Pareto frontier at matched late-HO time, run by run, for HO, FA and WRONG: `[mean, half-width, % of baseline]` |
| `benchmark.png` | diagnostic: handovers vs late-HO time, and handovers vs mean handover delay (not a paper figure) |
| `console.txt` | the console: pooled false-alarm times, the single-pass check, the matched table, the paired tables and the handover breakdown |

The 78 settings are A3 (offset 0, 1, 2, 3, 4, 6, 8 dB x TTT 1, 2, 4, 8 epochs x L3 filter k = 0 or 4), CHO (offset
0, 2, 4, 6, 8 dB x TTT 1, 2, 4 epochs, k = 4), CUSUM with h(N) locked for ARL0 = 3, 10, 30, 100, 300 and 1000
epochs, and `DIAG CUSUM h=1.25`.

### Paper figures

`plot_style.py` sets one IEEE style for every paper figure: 8-9 pt serif fonts, a 3.4 in panel width
(7.16 in for two-panel figures), and a distinct marker and line style for each detector so the plots remain
readable in black and white. `make_figures.py` and `validate_theory.py` both use it. Each figure is written as a
300 dpi PNG. The scripts also write a vector PDF with the same base name, but PDF files are not committed to
this repository (`.gitignore`), so only the PNG files are shipped.

| File (under `results/`) | Report item | Notes |
|---|---|---|
| `figures/roc.png` | Fig. 3, per-epoch ROC | Every detector is scored the same way, with H0 / H1 judged over all visible satellites (`make_figures.consistent_roc`, from `system/per_run.json`). Solid/dashed measured curves are from the trajectory; the black dashed and dotted curves are the analytic one-neighbour ROC at fixed geometry, labelled "theory (fixed geometry)" |
| `figures/tradeoff.png` | Fig. 4, handovers vs late-HO time on both channels | Every tuned A3 and CHO setting as a light dot, the A3 and CHO Pareto frontiers as lines, and CUSUM for all six ARL0 targets (means over the 40 paired runs; the 95% intervals are in `benchmark_results.json` and the console tables). Each panel has its channel name as title; the full caption belongs in the paper. This figure keeps the look of the paper figure (sans-serif fonts, 200 dpi) instead of the shared style |
| `theory/validation.png` | Fig. 2, theory vs Monte Carlo | Written by `validate_theory.py` and redrawn by `make_figures.py` from `theory/validation.json` |
| `figures/system_results.png` | supplementary three-panel view of `system_benchmark.py` | Is not included in the paper |

`bench.py` still writes a diagnostic `benchmark.png` in each campaign folder; that figure is not used in the report.

### Checking a rerun

The runs are deterministic. The single-pass command gives 402.5 handovers per pass for plain A3
(`A3 off=1 ttt=1 k=0`) and 24.6 for `DIAG CUSUM h=1.25` (1610 and 98.4 handovers per hour); that is the
quickest check that a new machine reproduces the campaign.

## Metric definitions

All per-run metrics come from `handover_core.run_metrics()`, so `bench.py` and `system_benchmark.py` use one
definition. A decision epoch is 0.3 s and a pass is 900 s (3000 epochs), so HO/h = 4 x HO/pass.

- **Eligible epoch**: the serving satellite and at least one neighbour are visible.
- **H0 / H1 label** of an eligible epoch, from the true large-scale powers (path loss, antenna gain and, on the
  realistic channel, shadowing; never the faded or noisy measurement): H1 if the strongest neighbour by true power
  exceeds the serving satellite's true power by more than the hysteresis, ratio > eta = 10^(2/10); otherwise H0.
- **HO**: executed handovers per pass. Selecting a new satellite after the serving one is lost is a reselection,
  not a handover.
- **Correct (`CORRECT`)**: handover executed in an H1 epoch to the strongest neighbour by true power.
- **Wrong-target (`WRONG`)**: handover executed in an H1 epoch to another neighbour.
- **False (`FA`)**: handover executed in an H0 epoch (unnecessary handover). HO = CORRECT + WRONG + FA.
- **Late-HO time (`LATE`, %)**: share of eligible epochs labelled H1, i.e. time spent on the serving satellite
  although a neighbour is better by more than the hysteresis.
- **Ping-pong (`PP`)**: two consecutive handovers A->B then B->A within 1 s (4 epochs).
- **H1 episode**: a maximal run of consecutive eligible H1 epochs with the same serving satellite. It ends at a
  handover, at the first epoch that is H0, not eligible or has another serving satellite, or at the end of the
  pass. It is detected if a handover is executed in one of its epochs (whatever the target), otherwise missed.
- **Handover delay (`DELAY_s`)**: per run, the mean over detected episodes of (handover epoch - first H1 epoch) x
  0.3 s, so a handover in the first H1 epoch has delay 0. `null` for a run without a detected episode; the
  mean and half-width over runs leave such runs out.
- **`DETECTED` / `MISSED`**: number of detected / missed H1 episodes per pass (an episode cut by the end of the
  pass counts as missed). DETECTED = CORRECT + WRONG.
- **`H0_s`** and pooled false-alarm time: time in eligible H0 epochs; the pooled false-alarm time of a setting is
  the total H0 time over all runs divided by the total number of false handovers.
- **`PFA`, `PD`** (`system_benchmark.py` only, for the ROC): per-epoch rates, PFA = handovers in H0 epochs / H0
  epochs and PD = correct-target handovers in H1 epochs / H1 epochs. For NP CHO the simulator judges H0 / H1 over
  the prepared candidates only.
- Confidence intervals are 95% Student-t intervals over runs.

## Design notes

- **One implementation.** `handover_core.Detector` is the only implementation of A3, CHO and CUSUM. The live
  simulator functions (`a3_offset_handover`, `conditional_handover`) and the CUSUM of `system_benchmark.py` call
  it, and `bench.py` replays it on recorded traces. The NP detectors (`conventional_handover`,
  `conditional_handover_np`) live in the simulator because they are only used by `system_benchmark.py`.
- **Same-trace pairing.** `bench.py` records one measurement trace per pass and seed and replays it through all
  78 settings, so every comparison between detectors is paired run by run.
- **A3 + L3 + TTT.** Layer-3 filter F = (1 - a) F + a x (measured dB), a = 0.5^(k/4) (k = 0: no filtering); a
  neighbour triggers after TTT consecutive epochs with filtered margin above the hysteresis plus the offset; the
  handover goes to the strongest triggered neighbour.
- **CHO + TTT.** Preparation uses the filtered values of 3 epochs (0.9 s) earlier: up to 3 of the strongest of
  those neighbours whose margin exceeded offset - 3 dB are prepared, and prepared cells stay prepared while
  visible. Only a prepared cell may execute, with an execution threshold 2 dB below the A3 threshold. Without a
  handover-failure model CHO behaves like A3 with a shifted offset.
- **CUSUM with h(N) locked from ARL0.** S_j = max(0, S_j + ln Lambda(P_j / P_serving)) per neighbour on the measured
  powers; hand over to the largest S_j when it exceeds h(N), N = number of neighbours. h(N) is computed once,
  before any system run (`handover_core.h_tables`), so that ARL0 is the mean time to a false alarm at the
  worst-case H0 point (every neighbour exactly at the eta boundary). In real passes most H0 epochs are well below
  that boundary, so ARL0 is a lower bound on the observed time between false alarms (the console prints both).
- **`DIAG CUSUM h=1.25`** uses one hand-picked threshold for every N. It is a diagnostic, not the method.
- **Channels.** The original channel has no receiver noise and i.i.d. shadowed-Rician fading per epoch. The
  realistic channel adds receiver noise (10 dB SNR on the strongest link at the start of the pass) and
  correlated log-normal shadowing (4 dB, AR(1) with a 5 s decorrelation time), both applied to one power sample
  per satellite and epoch.
- **Passes and seeds.** `bench.py` slides the constellation by 0, 1500, 3000 and 4500 s along the orbits and uses
  held-out seeds 1001-1010, 1101-1110, ... (seeds 1-10 were used to pick the diagnostic h = 1.25).
  `system_benchmark.py` keeps one pass and seeds 1-10.
- **Configuration.** Campaign parameters (grids, ARL0 targets, seeds, pass starts) are at the top of `bench.py`
  and `system_benchmark.py`; channel and window settings are command-line flags (`python bench.py --help`). The
  simulator itself is not edited to change a campaign.
- **Visualizer.** `handover_visualizer.py` animates a CUSUM detector with a fixed threshold and a single-epoch A3
  on the same samples (`python handover_visualizer.py`, or `--save ho.mp4` with ffmpeg). It is a demonstration
  only.
