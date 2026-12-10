"""Shared handover detector core used by the simulator, the system benchmark and the same-trace benchmark.

One implementation of each detector, called from
  * ele6701_project_graphs.py : a3_offset_handover() and conditional_handover() (live simulator path),
  * system_benchmark.py       : cusum() (live simulator path),
  * bench.py                  : trace replay (same-trace comparison: one recorded trace, every detector).

A detector is stepped once per decision epoch with
    obs = {sat_id: (measured power, true large-scale power)}
Decisions use the measured power only. The true large-scale power is used only to label an epoch:
H1 if the strongest neighbour by true power has true power / serving true power > eta, else H0.

Detectors
  A3    : Layer-3 filter F[j] = (1 - a) F[j] + a * 10 log10(P_j), a = 0.5 ** (k / 4) (k = 0: no filtering);
          per-neighbour time-to-trigger counter C[j] = number of consecutive epochs with
          F[j] - F[serv] > 10 log10(eta) + off; hand over to the largest F[j] among neighbours with C[j] >= ttt.
  CHO   : A3 with preparation. Preparation uses the filtered values of CHO_D epochs earlier (0.9 s at 0.3 s
          epochs): the 3 strongest of those old neighbours with old[j] - old[serv] > off - 3 dB are added to the
          prepared set, which keeps earlier prepared cells while they stay visible. Only a prepared cell may
          execute, and it executes CHO_X dB earlier: threshold 10 log10(eta) + off - CHO_X.
  CUSUM : S[j] = max(0, S[j] + llr(P_j / P_serv)) on measured powers; hand over to argmax S[j] when it exceeds
          h = H[min(N, len(H) - 1)], N = number of neighbours (H[0] is unused). H comes from h_tables(), which is
          computed once, before any system run.

If the serving satellite is not observed, the strongest measured satellite is selected in the same epoch. That
is a reselection, not a handover. Time-to-trigger counters, CUSUM statistics and the prepared set are reset on
every handover and every reselection.

Per-run metrics (run_metrics) are computed here as well, so bench.py and system_benchmark.py share one definition
of handover counts, ping-pongs, late-handover time, the correct / wrong-target / false classification and the
handover delay. See run_metrics() for the exact definitions.
"""
import io
import sys

import numpy as np
from scipy import stats

CHO_D, CHO_X = 3, 2.0        # CHO: preparation delay (epochs, 0.9 s) and execution-offset relief (dB)


class Detector:
    """Stateful A3 / CHO / CUSUM detector. kind: "A3", "CHO" or "CUSUM".

    A3 and CHO use off (dB above the hysteresis boundary 10 log10(eta)), ttt (epochs) and k (L3 filter
    coefficient). CUSUM uses H (list indexed by neighbour count) and llr (scalar log-likelihood ratio of a
    measured power ratio, e.g. scalar_llr(SRModel())).
    """

    def __init__(self, kind, eta, off=0.0, ttt=1, k=0, H=None, llr=None):
        """Check the parameters and start with no serving satellite and empty filter / counter state."""
        if kind not in ("A3", "CHO", "CUSUM"):
            raise ValueError(f"unknown detector kind {kind!r}")
        if kind == "CUSUM" and (H is None or llr is None):
            raise ValueError("CUSUM needs H and llr")
        self.kind, self.eta, self.off, self.ttt, self.H, self.llr = kind, eta, off, ttt, H, llr
        self.a = 0.5 ** (k / 4)
        self.serv, self.F, self.C, self.S, self.prep, self.Fh = None, {}, {}, {}, set(), []

    def step(self, obs):
        """Advance one epoch. Returns a dict with
        event: "NO_COVERAGE", "RESELECT", "NO_CANDIDATE", "STAY" or "HANDOVER"; serving_before, serving_after;
        target (handover target or None); eligible (an epoch with a serving satellite and >= 1 neighbour);
        h1, best (strongest neighbour by true power), true_delta_db; lead, delta_db, threshold_db (detector view)."""
        r = dict(event="STAY", serving_before=self.serv, serving_after=self.serv, target=None, eligible=False,
                 h1=False, best=None, true_delta_db=np.nan, lead=None, delta_db=np.nan, threshold_db=np.nan)
        F = self.F
        for j, (y, _) in obs.items():                                                 # L3 filter (dB)
            ydb = 10 * np.log10(y)
            F[j] = ydb if j not in F else (1 - self.a) * F[j] + self.a * ydb
        for j in list(F):
            if j not in obs: F.pop(j)
        self.Fh.append(dict(F))                                                       # filtered values of the
        self.Fh = self.Fh[-(CHO_D + 1):]                                              # last CHO_D + 1 epochs
        serv = self.serv
        if serv not in obs:                                                            # reselection, not a handover
            self.serv = max(obs, key=lambda j: obs[j][0]) if obs else None
            self.C, self.S, self.prep = {}, {}, set()
            r.update(event="RESELECT" if obs else "NO_COVERAGE", serving_after=self.serv)
            return r
        nb = [j for j in obs if j != serv]
        if not nb:
            r["event"] = "NO_CANDIDATE"
            return r
        _, h1, best, true_delta_db = label_epoch(obs, serv, self.eta)
        r.update(eligible=True, h1=h1, best=best, true_delta_db=true_delta_db)
        if self.kind in ("A3", "CHO"):
            # CHO prepares from the filtered values of CHO_D epochs earlier
            off, old = self.off, self.Fh[0] if len(self.Fh) > CHO_D else {}
            if self.kind == "CHO":
                cand = [j for j in nb if j in old] if serv in old else []
                top3 = sorted(cand, key=old.get)[-3:]                                    # 3 strongest old values
                self.prep = {j for j in self.prep if j in obs} | {j for j in top3 if old[j] - old[serv] > off - 3}
            # trigger threshold (dB); a prepared CHO cell executes CHO_X dB earlier than A3
            thr = 10 * np.log10(self.eta) + off - (CHO_X if self.kind == "CHO" else 0)
            self.C = {j: self.C.get(j, 0) + 1 if F[j] - F[serv] > thr else 0 for j in nb}
            ok = [j for j in nb if self.C[j] >= self.ttt and (self.kind == "A3" or j in self.prep)]
            tgt = max(ok, key=F.get) if ok else None
            lead = max(nb, key=F.get)
            r.update(lead=lead, delta_db=float(F[lead] - F[serv]), threshold_db=float(thr))
        else:
            self.S = {j: max(0.0, self.S.get(j, 0.0) + float(self.llr(obs[j][0] / obs[serv][0])))
                      for j in nb}
            m = max(self.S, key=self.S.get)
            h = self.H[min(len(nb), len(self.H) - 1)]                                 # h(N), N = neighbour count
            tgt = m if self.S[m] > h else None
            r.update(lead=m, delta_db=float(10 * np.log10(obs[m][0] / obs[serv][0])),
                     cusum_stat=float(self.S[m]), cusum_h=float(h))
        if tgt is not None:
            self.serv = tgt
            self.C, self.S, self.prep = {}, {}, set()
            r.update(event="HANDOVER", target=tgt, serving_after=tgt)
        return r


def label_epoch(obs, serv, eta):
    """Ground-truth label of one epoch from the true large-scale powers obs[j][1].

    Returns (eligible, h1, best, true_delta_db). eligible: the serving satellite serv is observed and at least
    one neighbour is observed. best: the neighbour with the largest true power (first in obs order on ties).
    h1: true power of best / true power of serv > eta (strict, so a ratio exactly eta is H0).
    Not eligible: (False, False, None, nan)."""
    if serv not in obs:
        return False, False, None, np.nan
    nb = [j for j in obs if j != serv]
    if not nb:
        return False, False, None, np.nan
    best = max(nb, key=lambda j: obs[j][1])
    ratio = obs[best][1] / obs[serv][1]
    return True, bool(ratio > eta), best, float(10 * np.log10(ratio))


def classify_handover(h1, target, best):
    """Class of an executed handover, judged at its epoch with the true large-scale powers.

    "correct": H1 holds and the target is the strongest neighbour by true power;
    "wrong_target": H1 holds but the target is another neighbour;
    "false": H0 holds (no neighbour exceeds eta times the serving true power), i.e. an unnecessary handover."""
    if not h1:
        return "false"
    return "correct" if target == best else "wrong_target"


METRIC_KEYS = ("HO", "PP", "LATE", "FA", "H0_s", "CORRECT", "WRONG", "DELAY_s", "DETECTED", "MISSED")


def run_metrics(steps, dt, pp_window=1.0):
    """Per-run metrics from the per-epoch outputs of Detector.step() (or dicts with the same keys:
    event, serving_before, target, eligible, h1, best). dt: epoch length (s).

    HO       number of executed handovers (event "HANDOVER"; reselections are not handovers).
    PP       ping-pongs: consecutive handovers A->B then B->A within pp_window_frames(dt, pp_window) epochs.
    LATE     late-handover time (%): eligible epochs labelled H1 (the UE stays although a neighbour is better
             by more than eta), divided by all eligible epochs.
    FA       false (unnecessary) handovers: handovers executed in an H0 epoch.
    H0_s     time spent in eligible H0 epochs (s); pooled FA time = sum(H0_s) / sum(FA).
    CORRECT  handovers executed in an H1 epoch to the strongest neighbour by true power.
    WRONG    wrong-target handovers: executed in an H1 epoch, but not to the strongest neighbour.
             HO = CORRECT + WRONG + FA.
    An H1 episode is a maximal run of consecutive eligible H1 epochs with the same serving satellite. It ends at
    the first epoch that is not eligible, is H0 or has another serving satellite, or at a handover, or at the end
    of the run. An episode is detected if a handover is executed in one of its epochs (that handover ends it,
    whatever its target), otherwise it is missed.
    DETECTED number of detected H1 episodes.
    MISSED   number of missed H1 episodes (ended without a handover, including an episode cut by the end of the run).
    DELAY_s  mean handover delay (s) over the detected episodes of the run: (handover epoch - first H1 epoch) * dt,
             so a handover in the first H1 epoch has delay 0. None if the run has no detected episode."""
    hos, late, elig, fa, correct, wrong = [], 0, 0, 0, 0, 0
    delays, missed, start, ep_serv = [], 0, None, None
    for f, r in enumerate(steps):
        elig += r["eligible"]
        late += r["eligible"] and r["h1"]
        in_h1 = bool(r["eligible"] and r["h1"])
        if start is not None and not (in_h1 and r["serving_before"] == ep_serv):
            missed += 1                                                    # episode ended without a handover
            start = None
        if in_h1 and start is None:
            start, ep_serv = f, r["serving_before"]                         # H1 onset
        if r["event"] == "HANDOVER":
            hos.append((f, r["serving_before"], r["target"]))
            cls = classify_handover(r["h1"], r["target"], r["best"])
            fa += cls == "false"
            correct += cls == "correct"
            wrong += cls == "wrong_target"
            if start is not None:                                          # the handover ends the H1 episode
                delays.append((f - start) * dt)
                start = None
    if start is not None:
        missed += 1                                                        # cut by the end of the run
    return dict(HO=len(hos), PP=count_ping_pongs(hos, pp_window_frames(dt, pp_window)),
                LATE=100 * late / max(elig, 1), FA=fa, H0_s=dt * (elig - late),
                CORRECT=correct, WRONG=wrong, DELAY_s=float(np.mean(delays)) if delays else None,
                DETECTED=len(delays), MISSED=missed)


def mean_ci(v):
    """(mean, 95% Student-t half-width) of a list of per-run values. None values (e.g. DELAY_s of a run with no
    detected episode) are left out; returns (None, None) if no value is left and (mean, None) for one value."""
    v = [x for x in v if x is not None]
    if not v:
        return None, None
    if len(v) == 1:
        return float(v[0]), None
    return float(np.mean(v)), float(stats.t.ppf(0.975, len(v) - 1) * np.std(v, ddof=1) / np.sqrt(len(v)))


def scalar_llr(sr):
    """Scalar log-likelihood ratio of one measured power ratio, from an sr_theory.SRModel."""
    return lambda T: float(sr.llr_fast(np.array([T]))[0])


def h_tables(sr, arl0s, Nmax=12, R=2000, L=5000, seed=12345):
    """CUSUM thresholds h(N), N = 1..Nmax, for each ARL0 target (epochs).

    Returns {arl0: [None, h(1), ..., h(Nmax)]}.

    N CUSUMs share one serving sample; every neighbour sits exactly at the hysteresis boundary
    (T = eta * g_nb / g_serv), the worst case under H0. h is found by bisection so that the mean first
    crossing of max_j S_j over R runs of L epochs equals ARL0. Call once, before any system run."""
    eta, rng, H = sr.eta, np.random.default_rng(seed), {a: [None] for a in arl0s}
    for N in range(1, Nmax + 1):
        S, M_ = np.zeros((R, N)), np.empty((R, L))
        for t in range(L):
            g = sr.sample_g(R * (N + 1), rng).reshape(R, N + 1)
            S = np.maximum(0, S + sr.llr_fast(eta * g[:, 1:] / g[:, :1]))
            M_[:, t] = S.max(1)
        for a in arl0s:
            def arl(h):
                """Mean first crossing of max_j S_j above h over the R runs (censored at L)."""
                return np.where((M_ > h).any(1), (M_ > h).argmax(1) + 1, L).mean()
            lo, hi = 0.0, 15.0
            for _ in range(30):                                      # bisection on h
                mid = (lo + hi) / 2
                lo, hi = (mid, hi) if arl(mid) < a else (lo, mid)
            H[a].append(hi)
    return H


def pp_window_frames(dt, pp_window=1.0):
    """Ping-pong window in epochs: the smallest W with W * dt >= pp_window (1 s at 0.3 s epochs -> 4)."""
    return int(np.ceil(pp_window / dt - 1e-9))


def is_ping_pong(prev, cur, W):
    """prev, cur: consecutive handovers (frame, from, to). Ping-pong: A->B then B->A within W epochs."""
    return cur[0] - prev[0] <= W and cur[2] == prev[1] and cur[1] == prev[2]


def count_ping_pongs(hos, W):
    """Number of ping-pongs in a handover list [(frame, from, to), ...] (reselections are not in the list)."""
    return sum(1 for i in range(1, len(hos)) if is_ping_pong(hos[i - 1], hos[i], W))


class _Tee(io.TextIOBase):
    """Text stream that writes to several streams (terminal and console file)."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            if not st.closed:
                st.write(s)
        return len(s)

    def flush(self):
        for st in self.streams:
            if not st.closed:
                st.flush()


def start_console_copy(path):
    """Copy everything printed from now on to the file at path (console.txt) as well as to the terminal.

    Returns a function that stops the copy and closes the file."""
    fh = open(path, "w")
    sys.stdout = _Tee(sys.__stdout__, fh)

    def stop():
        sys.stdout.flush()
        sys.stdout = sys.__stdout__
        fh.close()
    return stop
