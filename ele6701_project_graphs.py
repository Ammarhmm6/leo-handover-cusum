"""Constellation and channel simulator for LEO handover (Walker-type constellation, one fixed UE in Montreal).

30 orbital planes x 60 satellites at 550 km, 53 deg inclination; one beam per satellite and one cell at the UE;
30 GHz carrier, ITU-R S.1528-type antenna pattern, free-space path loss and shadowed-Rician small-scale fading
(b, m, Omega) = (0.158, 20, 1.29). One 900 s pass is 3000 decision epochs of 0.3 s.

Handover algorithms (update(frame, algorithm)):
  "a3"                    a3_offset_handover(): A3 + L3 filter + TTT (shared core, handover_core.Detector("A3"))
  "conventional_handover" conventional_handover(): NP single-sample detector
  "conditional_handover"  conditional_handover(): CHO + TTT (shared core); conditional_handover_np() is the
                          NP-threshold CHO used by the NP-CHO settings of system_benchmark.py
Run directly (python ele6701_project_graphs.py) to simulate one pass of each algorithm and show diagnostic plots.
"""

import numpy as np
import matplotlib.pyplot as plt
from functools import lru_cache
from scipy.special import gammainc, gammaln, betaln, logsumexp, roots_genlaguerre
from scipy.optimize import brentq, minimize_scalar
from scipy.stats import binom
import handover_core as HC  # shared A3 / CHO / CUSUM decision core and ping-pong rule

N_Ts = 30
N_epoch = 100
N_satellite = 60
f_c = 30e9
v_light = 299792458.0
N_beam = 1
angle_hb = np.deg2rad(1)
N_cell = 1
min_elevation_angle = np.deg2rad(35)
t_Ts = 30
t_epoch = 0.3
N_users = N_beam
N_orbit = 30
raan_orbit = np.linspace(0, 2 * np.pi, N_orbit, endpoint=False)
inc_deg = 53
inc_rad = np.deg2rad(inc_deg)
ts_epoch = np.zeros((N_Ts, N_epoch))
nu_0 = 0
mu = 3.986004418e14
h_sat = 550e3
raan_deg = 0.0
raan_rad = np.deg2rad(raan_deg)
omega_E = 7.2921159e-5
theta_E0 = 0.0
R_E = 6371e3
R_sat = R_E + h_sat
omega = np.sqrt(mu / R_sat**3)
theta0_sat = np.linspace(0, 2 * np.pi, N_satellite, endpoint=False)
orbit_position_deg = np.zeros((N_Ts * N_epoch))
orbit_position_rad = np.zeros((N_Ts * N_epoch))
lat0 = np.deg2rad(45.5)
lon0 = np.deg2rad(-73.6)
R_E = 6371e3
serving_satellite = None
ho_counts = {"P_00": 0, "P_11": 0, "P_10": 0, "P_01": 0, "D": 0, "WT": 0}
handover_events = []
decisions_per_frame = []
hysteresis_db = 2
a3_trehsold_db = 1
np_alpha = 0.05
sr_m = 20
sr_b = 0.158
sr_omega = 1.29
sr_k = np.arange(1, sr_m + 1)
sr_scale = 2 * sr_b + sr_omega / sr_m
eta = 10 ** (hysteresis_db / 10)
rho_ho = 2 * eta
sr_w = binom.pmf(sr_k - 1, sr_m - 1, sr_omega / (2 * sr_b * sr_m + sr_omega))
rv = np.random.default_rng(seed=42)
cho_candidates = ()
cho_prepared_for = None
cho_prepared_frame = -1
cho_gama_lower = 13.518343
cho_gama_upper = 27.238434
cho_lambda = 2.906793
# Live-path settings of the shared detectors (see handover_core.py). Defaults: A3 with a3_ttt = 1 and
# a3_l3_k = 0 is the plain single-epoch A3 rule; CHO uses the 3GPP default L3 coefficient k = 4.
a3_ttt = 1  # A3 time-to-trigger (epochs)
a3_l3_k = 0  # A3 Layer-3 filter coefficient k, a = 0.5 ** (k / 4)
cho_offset_db = 1  # CHO offset above hysteresis_db (dB) before the CHO execution relief
cho_ttt = 1  # CHO time-to-trigger (epochs)
cho_l3_k = 4  # CHO Layer-3 filter coefficient k
pp_window_s = 1.0  # ping-pong window (s): A->B then B->A within this time
live_detector = None  # shared detector state during one run_simulation(); cleared by reset_simulation()


def F_g(x):
    """CDF of one shadowed-Rician power gain (finite gamma mixture, integer m)."""
    x = np.asarray(x, dtype=float)
    return np.sum(sr_w * gammainc(sr_k, np.expand_dims(x, -1) / sr_scale), axis=-1)


def log_f_U(u):
    """Log-density of the fading ratio U = g_j / g_A (mixture of beta-prime laws); -inf for u <= 0."""
    if u <= 0:
        return -np.inf

    K = sr_k[:, None]
    L = sr_k[None, :]

    terms = (
        np.log(sr_w[:, None])
        + np.log(sr_w[None, :])
        + (K - 1) * np.log(u)
        - (K + L) * np.log1p(u)
        - betaln(K, L)
    )
    return float(logsumexp(terms))


def log_Lambda(T):
    """Log-likelihood ratio of a measured power ratio T: H1 (rho = rho_ho) against H0 (rho = eta)."""
    return np.log(eta / rho_ho) + log_f_U(T / rho_ho) - log_f_U(T / eta)


def Lambda(T):
    """Likelihood ratio of a measured power ratio T (exp of log_Lambda)."""
    return float(np.exp(log_Lambda(T)))


@lru_cache(maxsize=None)
def quadrature_nodes(order=64):
    """Generalized Gauss-Laguerre nodes and weights, one rule per gamma-mixture component."""
    nodes = []
    weights = []

    for shape, mix_weight in zip(sr_k, sr_w):
        z, wz = roots_genlaguerre(order, float(shape - 1))
        nodes.append(sr_scale * z)
        weights.append(mix_weight * wz / np.exp(gammaln(shape)))

    return (np.concatenate(nodes), np.concatenate(weights))


def F_Umax(u, N):
    """CDF of the largest of N i.i.d. fading ratios at u (used for the NP threshold)."""
    x, weights = quadrature_nodes()
    values = F_g(u * x) ** N
    return float(np.dot(weights, values))


@lru_cache(maxsize=None)
def calculate_np_threshold(N):
    """NP threshold for N neighbours at level np_alpha.

    Returns (mode, lambda_N, gamma_lower, gamma_upper): "upper_tail" when the LR is monotone over the
    relevant range (hand over if T_max > gamma_lower), "two_sided_LRT" otherwise, ("none", nan, nan, nan) if N < 1.
    """

    if N < 1:
        return ("none", np.nan, np.nan, np.nan)

    u_q = brentq(lambda u: F_Umax(u, N) - (1 - np_alpha), 1e-8, 1e10)
    gamma_L = eta * u_q
    result = minimize_scalar(lambda z: -log_Lambda(np.exp(z)), bounds=(-20, 20), method="bounded")
    T_peak = np.exp(result.x)
    lambda_N = Lambda(gamma_L)

    if gamma_L >= T_peak or lambda_N <= rho_ho / eta:

        return ("upper_tail", np.nan, gamma_L, np.inf)

    gamma_U = np.exp(brentq(lambda z: log_Lambda(np.exp(z)) - np.log(lambda_N), np.log(T_peak), np.log(1e12)))

    return ("two_sided_LRT", lambda_N, gamma_L, gamma_U)


for i in range(N_Ts):
    for j in range(N_epoch):
        ts_epoch[i, j] = i * t_Ts + j * t_epoch


p0_v = np.array([np.cos(lat0) * np.cos(lon0), np.cos(lat0) * np.sin(lon0), np.sin(lat0)])
e_v = np.array([-np.sin(lon0), np.cos(lon0), 0])
n_v = np.array([-np.sin(lat0) * np.cos(lon0), -np.sin(lat0) * np.sin(lon0), np.cos(lat0)])

t = ts_epoch.flatten()
sat_positions_eci = np.zeros((len(t), N_orbit, N_satellite, 3))


def sat_pos_xyz(raan_rad, inc_rad, orbit_position_rad):
    """ECI position of a satellite on a circular orbit (RAAN, inclination, argument of latitude)."""
    x_sat = R_sat * (
        np.cos(raan_rad) * np.cos(orbit_position_rad)
        - np.sin(raan_rad) * np.sin(orbit_position_rad) * np.cos(inc_rad)
    )
    y_sat = R_sat * (
        np.sin(raan_rad) * np.cos(orbit_position_rad)
        + np.cos(raan_rad) * np.sin(orbit_position_rad) * np.cos(inc_rad)
    )
    z_sat = R_sat * (np.sin(orbit_position_rad) * np.sin(inc_rad))
    return x_sat, y_sat, z_sat


for p in range(N_orbit):
    for s in range(N_satellite):

        u = (theta0_sat[s] + omega * t) % (2 * np.pi)
        x, y, z = sat_pos_xyz(raan_orbit[p], inc_rad, u)
        sat_positions_eci[:, p, s, 0] = x
        sat_positions_eci[:, p, s, 1] = y
        sat_positions_eci[:, p, s, 2] = z

print(sat_positions_eci.shape)


def sat_eci2ecef(positions, time):
    """Rotate ECI positions (time, orbit, satellite, 3) to ECEF with the Earth rotation angle."""

    theta = theta_E0 + omega_E * time
    theta = theta[:, None, None]
    x = positions[..., 0]
    y = positions[..., 1]
    z = positions[..., 2]
    return np.stack(
        [np.cos(theta) * x + np.sin(theta) * y, -np.sin(theta) * x + np.cos(theta) * y, z], axis=-1
    )


sat_pos_ecef = sat_eci2ecef(sat_positions_eci, t)


def sat_velocity(sat_pos_ecef, t):
    """ECEF velocity by numerical differentiation of the positions over time."""
    return np.gradient(sat_pos_ecef, t, axis=0, edge_order=2)


v_sat_ecef = sat_velocity(sat_pos_ecef, t)
print("v_sat_ecef.shape:", v_sat_ecef.shape)


def calculate_visibility(position, time):
    """Visibility (elevation >= min_elevation_angle) and distance of every satellite to every cell."""

    sat_ecef = position.reshape(-1, 3)
    cells = np.asarray(cell_center_ecef)
    normal = cells / np.linalg.norm(cells, axis=1, keepdims=True)
    sat_to_cell = cells[None, :, :] - sat_ecef[:, None, :]
    distances = np.linalg.norm(sat_to_cell, axis=2)
    sine_elevation = np.einsum("scd,cd->sc", -sat_to_cell, normal) / distances
    visibility = sine_elevation >= np.sin(min_elevation_angle)
    return visibility, distances


def beam_directions_3gpp_hexagonal_uv(sat_eci2ecef, angle_hb, N_beam):
    """Beam boresights (u, v, theta) on a 3GPP hexagonal grid, ring by ring, for N_beam beams."""
    k = 0
    ABS = np.sqrt(3) * np.sin(angle_hb)
    beam_boresight_angles = []
    while len(beam_boresight_angles) < N_beam:
        for i in range(-k, k + 1):
            for j in range(-k, k + 1):
                layer = max(abs(i), abs(j), abs(i + j))

                if layer != k:
                    continue

                u_ij = ABS * (i + j / 2)
                v_ij = ABS * np.sqrt(3) / 2 * j
                theta_boresight = np.arcsin(np.sqrt(u_ij**2 + v_ij**2))
                if (u_ij) * (u_ij) + v_ij * v_ij <= 1:
                    phi = np.arctan2(v_ij, u_ij) % (2 * np.pi)
                    beam_boresight_angles.append((layer, phi, u_ij, v_ij, theta_boresight))

        k += 1
    beam_boresight_angles.sort(key=lambda x: (x[0], x[1]))
    return np.array(
        [(u, v, theta_boresight) for _, _, u, v, theta_boresight in beam_boresight_angles[:N_beam]]
    )


beam_boresight_uv = beam_directions_3gpp_hexagonal_uv(sat_pos_ecef, angle_hb, N_beam)
print("beam_boresight_uv.shape:", beam_boresight_uv.shape)


def beam_directions(sat_eci2ecef, beam_directions_3gpp_hexagonal_uv, v_sat):
    """Beam direction unit vectors in ECEF from the (u, v) boresights, the nadir and the velocity."""

    beam_boresight_nadir = -sat_eci2ecef / np.linalg.norm(sat_eci2ecef)
    e1 = v_sat - np.dot(v_sat, beam_boresight_nadir) * beam_boresight_nadir
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(beam_boresight_nadir, e1)
    e2 /= np.linalg.norm(e2)
    u = beam_directions_3gpp_hexagonal_uv[:, 0]
    v = beam_directions_3gpp_hexagonal_uv[:, 1]
    w = np.sqrt(1 - u**2 - v**2)
    beam_dirs = u[:, None] * e1 + v[:, None] * e2 + w[:, None] * beam_boresight_nadir

    return beam_dirs


cell_centers = []


def v2xyz(E, N):
    """ECEF position of a ground point E m east and N m north of the UE reference point."""
    d = np.hypot(E, N)
    if d == 0:
        return R_E * p0_v
    else:
        direction = (E * e_v + N * n_v) / d

    return R_E * (np.cos(d / R_E) * p0_v + np.sin(d / R_E) * direction)


cell_centers = [(0, 0)]
cell_center_ecef = np.asarray([v2xyz(E, N) for E, N in cell_centers])


def beam_off_axis_angle(beam_directions_3gpp_hexagonal_uv, cell_center_ecef, sat_eci2ecef):
    """Off-axis angle (deg) between every beam direction and the line of sight to every cell."""
    sat2cell = cell_center_ecef - sat_eci2ecef
    sat2cell_distance = np.linalg.norm(sat2cell, axis=1, keepdims=True)
    los_unit = sat2cell / sat2cell_distance
    beam_dir = beam_directions_3gpp_hexagonal_uv / np.linalg.norm(
        beam_directions_3gpp_hexagonal_uv, axis=1, keepdims=True
    )
    return np.rad2deg(np.arccos(np.clip(beam_dir @ los_unit.T, -1.0, 1.0)))


def calculate_tx_antenna_gain(off_axis_angle):
    """Satellite antenna gain (dBi) at an off-axis angle (ITU-R S.1528-type pattern)."""
    L_N = -25
    L_F = 0.0
    angle_b = 1
    z = 1
    a = 2.58
    b = 6.32
    alpha = 1.5
    G_max = 40
    X = G_max + L_N + 25 * np.log10(b * angle_b)
    Y = b * angle_b * 10 ** (0.04 * (G_max + L_N - L_F))
    L_B = max(15 + L_N + 0.25 * G_max + 5 * np.log10(z), 0)

    match off_axis_angle:

        case psi if 0 <= psi <= a * angle_b:
            return G_max - 3 * (psi / angle_b) ** alpha

        case psi if a * angle_b < psi <= 0.5 * b * angle_b:
            return G_max + L_N + 20 * np.log10(z)

        case psi if 0.5 * b * angle_b < psi <= b * angle_b:
            return G_max + L_N

        case psi if b * angle_b < psi <= Y:
            return X - 25 * np.log10(psi)

        case psi if Y < psi <= 90:
            return L_F

        case psi if 90 < psi <= 180:
            return L_B


def shadowed_rician_generator(m, omega, b):
    """One complex shadowed-Rician small-scale gain sample (parameters m, omega, b)."""
    Z = rv.gamma(shape=m, scale=omega / m)
    exp_term_los = np.exp(1j * rv.uniform(0, 2 * np.pi))
    X = rv.normal()
    Y = rv.normal()
    h = np.sqrt(Z) * exp_term_los + np.sqrt(b) * (X + 1j * Y)
    return h


def total_gain(tx_antenna_gain, sat_cell_distances, f_c, v_light, shadowed_rician_generator):
    """Mean power (antenna gain x free-space path loss) and the faded power = mean power x |h|^2."""
    path_loss_db = 20 * np.log10((4 * np.pi * sat_cell_distances * f_c) / v_light)
    mean_power = 10 ** ((tx_antenna_gain - path_loss_db) / 10)
    abs_h_small = np.abs(shadowed_rician_generator) ** 2
    total_gain_db = mean_power * abs_h_small

    return mean_power, total_gain_db


def live_observations(sat_beam_pairs):
    """{sat_id: (measured power, true large-scale power)} for one epoch of update()."""
    obs = {}
    for sat_id_string, beams in sat_beam_pairs.items():
        sat_id = int(sat_id_string[3:])
        x = beams[f"b{sat_id}_0"]
        obs[sat_id] = (float(x["|h|"][0]), float(x["mean_power"][0]))
    return obs


def live_detector_step(kind, sat_beam_pairs, frame, **params):
    """One epoch of the shared detector (handover_core.Detector) on the live simulator.

    The detector is created on the first epoch of a run with **params (cleared by reset_simulation()).
    Keeps serving_satellite, ho_counts, handover_events and the per-epoch record in the format that
    run_simulation(), calculate_ho_probabilities() and plot_results() expect. H0/H1 labelling: the strongest
    neighbour by mean power against the serving mean power, ratio > eta. A reselection after the serving
    satellite is lost is not a handover and is not counted."""
    global serving_satellite, live_detector
    if live_detector is None or live_detector.kind != kind:
        live_detector = HC.Detector(kind, eta, **params)
    obs = live_observations(sat_beam_pairs)
    r = live_detector.step(obs)
    serving_satellite = r["serving_after"]
    record = dict(
        frame=frame,
        time_s=float(t[frame]),
        serving_before=r["serving_before"],
        serving_after=r["serving_after"],
        n_visible=len(obs),
        n_neighbors=len(obs) - 1 if r["serving_before"] in obs else 0,
        target_sat=r["target"],
        max_mean_power_neighbor=r["best"],
        delta_db=r["delta_db"],
        true_delta_db=r["true_delta_db"],
        threshold_db=r["threshold_db"],
        hypothesis="N/A",
        event_type=r["event"],
        correct_target=False,
        wrong_target=False,
        handover=False,
        T_max=np.nan,
        lambda_N=np.nan,
        gamma_lower=np.nan,
        gamma_upper=np.nan,
        lrt_value=np.nan,
        np_mode="none",
    )
    if r["event"] == "RESELECT" or (r["event"] == "NO_COVERAGE" and r["serving_before"] is not None):
        handover_events.append(
            dict(
                time=float(t[frame]),
                from_sat=r["serving_before"],
                to_sat=r["serving_after"],
                event_type=r["event"],
            )
        )
    if not r["eligible"]:
        return record
    h1 = r["h1"]
    handover = r["event"] == "HANDOVER"
    cls = HC.classify_handover(h1, r["target"], r["best"]) if handover else None
    correct_target = cls == "correct"
    wrong_target = cls == "wrong_target"
    record.update(
        hypothesis="H1" if h1 else "H0",
        handover=handover,
        correct_target=correct_target,
        wrong_target=wrong_target,
    )
    if handover:
        if h1:
            ho_counts["P_11"] += 1
            ho_counts["D" if correct_target else "WT"] += 1
        else:
            ho_counts["P_10"] += 1
        handover_events.append(
            dict(
                time=float(t[frame]),
                from_sat=r["serving_before"],
                to_sat=r["target"],
                event_type="HANDOVER",
                delta_db=record["delta_db"],
                true_delta_db=record["true_delta_db"],
                threshold_db=record["threshold_db"],
                hypothesis=record["hypothesis"],
                correct_target=correct_target,
                wrong_target=wrong_target,
            )
        )
    else:
        ho_counts["P_01" if h1 else "P_00"] += 1
    return record


def a3_offset_handover(sat_beam_pairs, frame):
    """Event A3 with Layer-3 filtering and time-to-trigger (handover_core.Detector("A3")).

    Each neighbour's L3-filtered power (dB, a = 0.5 ** (a3_l3_k / 4)) is compared with the filtered serving power;
    a neighbour triggers after a3_ttt consecutive epochs above hysteresis_db + a3_trehsold_db, and the handover goes
    to the strongest triggered neighbour (filtered). With a3_ttt = 1 and a3_l3_k = 0 this is the plain single-epoch
    A3 rule. If the serving satellite is lost, the strongest measured satellite is selected in the same epoch
    (a reselection, not a handover)."""
    return live_detector_step("A3", sat_beam_pairs, frame, off=a3_trehsold_db, ttt=a3_ttt, k=a3_l3_k)


def conventional_handover(sat_beam_pairs, frame):
    """NP conventional handover (single-sample test on the strongest measured neighbour).

    The threshold comes from calculate_np_threshold(N) for the current neighbour count N. Used by the
    NP-conv settings of system_benchmark.py; bench.py replaces this function with its trace recorder."""
    global serving_satellite

    powers = {}
    mean_power = {}

    for sat_id_string, beams in sat_beam_pairs.items():
        sat_id = int(sat_id_string[3:])
        data = beams[f"b{sat_id}_0"]

        powers[sat_id] = float(data["|h|"][0])
        mean_power[sat_id] = float(data["mean_power"][0])

    old = serving_satellite

    record = dict(
        frame=frame,
        time_s=float(t[frame]),
        serving_before=old,
        serving_after=old,
        n_visible=len(powers),
        n_neighbors=0,
        target_sat=None,
        max_mean_power_neighbor=None,
        delta_db=np.nan,
        true_delta_db=np.nan,
        threshold_db=np.nan,
        hypothesis="N/A",
        event_type="STAY",
        correct_target=False,
        wrong_target=False,
        handover=False,
        T_max=np.nan,
        lambda_N=np.nan,
        gamma_lower=np.nan,
        gamma_upper=np.nan,
        lrt_value=np.nan,
        np_mode="none",
    )

    if not powers:
        if old is not None:
            handover_events.append(
                dict(time=float(t[frame]), from_sat=old, to_sat=None, event_type="NO_COVERAGE")
            )

        serving_satellite = None
        record.update(serving_after=None, event_type="NO_COVERAGE")

        return record

    if old is None:

        serving_satellite = max(powers, key=powers.get)
        record.update(
            serving_after=serving_satellite, target_sat=serving_satellite, event_type="INITIAL_ATTACH"
        )
        handover_events.append(
            dict(time=float(t[frame]), from_sat=None, to_sat=serving_satellite, event_type="INITIAL_ATTACH")
        )

        return record

    if old not in powers:

        handover_events.append(
            dict(time=float(t[frame]), from_sat=old, to_sat=None, event_type="SOURCE_NOT_VISIBLE")
        )
        serving_satellite = None
        record.update(serving_after=None, event_type="SOURCE_NOT_VISIBLE")

        return record

    neighbors = {sid: power for sid, power in powers.items() if sid != old}

    N = len(neighbors)
    record["n_neighbors"] = N

    if N == 0:

        record["event_type"] = "NO_CANDIDATE"

        return record

    target_satellite = max(neighbors, key=neighbors.get)

    P_A = powers[old]
    P_B = powers[target_satellite]

    if P_A <= 0:

        raise ValueError("Serving power must be > 0")

    T_max = P_B / P_A
    delta_db = 10 * np.log10(T_max)
    max_mean_power_neighbor = max(neighbors, key=mean_power.get)
    true_ratio = mean_power[max_mean_power_neighbor] / mean_power[old]
    true_delta_db = 10 * np.log10(true_ratio)
    h1_check = bool(true_ratio > eta)
    mode, lambda_N, gamma_L, gamma_U = calculate_np_threshold(N)
    lrt_value = Lambda(T_max)

    if mode == "two_sided_LRT":
        handover = bool(lrt_value > lambda_N)
    elif mode == "upper_tail":
        handover = bool(T_max > gamma_L)
    else:
        handover = False

    threshold_db = 10 * np.log10(gamma_L)
    correct_target = bool(h1_check and handover and target_satellite == max_mean_power_neighbor)
    wrong_target = bool(h1_check and handover and target_satellite != max_mean_power_neighbor)

    record.update(
        target_sat=target_satellite,
        max_mean_power_neighbor=max_mean_power_neighbor,
        delta_db=float(delta_db),
        true_delta_db=float(true_delta_db),
        threshold_db=float(threshold_db),
        hypothesis="H1" if h1_check else "H0",
        correct_target=correct_target,
        wrong_target=wrong_target,
        handover=handover,
        T_max=float(T_max),
        lambda_N=float(lambda_N),
        gamma_lower=float(gamma_L),
        gamma_upper=float(gamma_U),
        lrt_value=float(lrt_value),
        np_mode=mode,
    )

    if handover:
        if not h1_check:
            ho_counts["P_10"] += 1
        else:
            ho_counts["P_11"] += 1

            if correct_target:
                ho_counts["D"] += 1
            else:
                ho_counts["WT"] += 1

        serving_satellite = target_satellite
        record.update(serving_after=target_satellite, event_type="HANDOVER")

        handover_events.append(
            dict(
                time=float(t[frame]),
                from_sat=old,
                to_sat=target_satellite,
                event_type="HANDOVER",
                delta_db=float(delta_db),
                true_delta_db=float(true_delta_db),
                threshold_db=float(threshold_db),
                hypothesis=record["hypothesis"],
                correct_target=correct_target,
                wrong_target=wrong_target,
                n_neighbors=N,
                lambda_N=float(lambda_N),
                np_mode=mode,
            )
        )

    else:
        if h1_check:
            ho_counts["P_01"] += 1
        else:
            ho_counts["P_00"] += 1
    return record


def conditional_handover_np(sat_beam_pairs, frame):
    """NP-threshold conditional handover (NP-CHO).

    Prepares the 3 strongest measured neighbours of the previous epoch and hands over to the strongest prepared
    neighbour when cho_gama_lower < T_max < cho_gama_upper. H0/H1 is judged over the prepared candidates.
    Used by the NP-CHO settings of system_benchmark.py."""
    global serving_satellite
    global cho_candidates

    powers = {}
    mean_power = {}

    for sat_id_string, beams in sat_beam_pairs.items():
        sat_id = int(sat_id_string[3:])
        data = beams[f"b{sat_id}_0"]

        powers[sat_id] = float(data["|h|"][0])
        mean_power[sat_id] = float(data["mean_power"][0])

    old = serving_satellite

    record = dict(
        frame=frame,
        time_s=float(t[frame]),
        serving_before=old,
        serving_after=old,
        n_visible=len(powers),
        n_neighbors=0,
        target_sat=None,
        max_mean_power_neighbor=None,
        delta_db=np.nan,
        true_delta_db=np.nan,
        threshold_db=np.nan,
        hypothesis="N/A",
        event_type="STAY",
        correct_target=False,
        wrong_target=False,
        handover=False,
        T_max=np.nan,
        lambda_N=np.nan,
        gamma_lower=np.nan,
        gamma_upper=np.nan,
        lrt_value=np.nan,
        np_mode="none",
    )

    def prepare_for_next_epoch(serving_id):
        """Prepare the 3 strongest measured neighbours of serving_id for the next epoch."""

        global cho_candidates, cho_prepared_for, cho_prepared_frame
        candidates = [sid for sid in powers if sid != serving_id]
        candidates.sort(key=lambda sid: powers[sid], reverse=True)
        cho_candidates = tuple(candidates[:3])
        cho_prepared_for = serving_id
        cho_prepared_frame = frame

    if not powers:
        if old is not None:
            handover_events.append(
                dict(time=float(t[frame]), from_sat=old, to_sat=None, event_type="NO_COVERAGE")
            )

        serving_satellite = None
        record.update(serving_after=None, event_type="NO_COVERAGE")

        return record

    if old is None:

        serving_satellite = max(powers, key=powers.get)
        record.update(
            serving_after=serving_satellite, target_sat=serving_satellite, event_type="INITIAL_ATTACH"
        )
        handover_events.append(
            dict(time=float(t[frame]), from_sat=None, to_sat=serving_satellite, event_type="INITIAL_ATTACH")
        )

        return record

    if old not in powers:

        handover_events.append(
            dict(time=float(t[frame]), from_sat=old, to_sat=None, event_type="SOURCE_NOT_VISIBLE")
        )
        serving_satellite = None
        record.update(serving_after=None, event_type="SOURCE_NOT_VISIBLE")

        return record

    if cho_prepared_for == old and cho_prepared_frame == frame - 1:
        prepared = tuple(cho_candidates)
    else:
        prepared = ()

    active = {sid: powers[sid] for sid in prepared if sid in powers and sid != old}
    N_c = len(active)
    record.update(prepared_candidates=prepared, n_prepared=len(prepared), n_neighbors=N_c)

    if N_c == 0:

        record["event_type"] = "NO_PREPARED_CANDIDATE"
        prepare_for_next_epoch(old)

        return record

    target_satellite = max(active, key=active.get)
    P_A = powers[old]

    if P_A <= 0:
        raise ValueError("Serving received power must be positive")

    T_max = active[target_satellite] / P_A
    delta_db = 10 * np.log10(T_max)
    max_neighbor = max(active, key=mean_power.get)
    true_ratio = mean_power[max_neighbor] / mean_power[old]
    true_delta_db = 10 * np.log10(true_ratio)
    h1_check = bool(true_ratio > eta)
    mode = "two_sided_LRT"

    lambda_N = cho_lambda
    gamma_L = cho_gama_lower
    gamma_U = cho_gama_upper

    lrt_value = Lambda(T_max)

    handover = bool(gamma_L < T_max < gamma_U)

    correct_target = bool(h1_check and handover and target_satellite == max_neighbor)
    wrong_target = bool(h1_check and handover and target_satellite != max_neighbor)

    record.update(
        target_sat=target_satellite,
        best_true=max_neighbor,
        delta_db=float(delta_db),
        true_delta_db=float(true_delta_db),
        threshold_db=float(10 * np.log10(gamma_L)),
        hypothesis="H1" if h1_check else "H0",
        correct_target=correct_target,
        wrong_target=wrong_target,
        handover=handover,
        T_max=float(T_max),
        lambda_N=float(lambda_N),
        gamma_lower=float(gamma_L),
        gamma_upper=float(gamma_U),
        lrt_value=float(lrt_value),
        np_mode=mode,
    )

    if handover:
        if h1_check:
            ho_counts["P_11"] += 1
            if correct_target:
                ho_counts["D"] += 1
            else:
                ho_counts["WT"] += 1
        else:
            ho_counts["P_10"] += 1

        serving_satellite = target_satellite
        record.update(serving_after=target_satellite, event_type="HANDOVER")
        handover_events.append(
            dict(
                time=float(t[frame]),
                from_sat=old,
                to_sat=target_satellite,
                event_type="HANDOVER",
                delta_db=float(delta_db),
                true_delta_db=float(true_delta_db),
                threshold_db=float(10 * np.log10(gamma_L)),
                hypothesis=record["hypothesis"],
                correct_target=correct_target,
                wrong_target=wrong_target,
                n_neighbors=N_c,
                lambda_N=float(lambda_N),
                np_mode=mode,
                prepared_candidates=prepared,
            )
        )
    else:
        if h1_check:
            ho_counts["P_01"] += 1
        else:
            ho_counts["P_00"] += 1

    prepare_for_next_epoch(serving_satellite)
    return record


def conditional_handover(sat_beam_pairs, frame):
    """Conditional handover with time-to-trigger, CHO+TTT (handover_core.Detector("CHO")).

    Preparation uses L3-filtered values (a = 0.5 ** (cho_l3_k / 4)) from 3 epochs (0.9 s) earlier: up to 3 of the
    strongest of those neighbours whose filtered margin over the serving cell exceeded cho_offset_db - 3 dB are
    prepared; earlier prepared cells stay prepared while visible. Only a prepared cell may execute, after cho_ttt
    consecutive epochs with filtered margin > hysteresis_db + cho_offset_db - 2 dB (execution 2 dB earlier than A3).
    The NP-threshold CHO is conditional_handover_np()."""
    return live_detector_step("CHO", sat_beam_pairs, frame, off=cho_offset_db, ttt=cho_ttt, k=cho_l3_k)


def calculate_ho_probabilities():
    """Empirical P_FA, P_D, P_MD and P_WT from the epoch counts in ho_counts."""

    N_H0 = ho_counts["P_00"] + ho_counts["P_10"]
    N_H1 = ho_counts["P_01"] + ho_counts["P_11"]

    print("ho_counts:", ho_counts)
    print("N_H0:", N_H0)
    print("N_H1:", N_H1)

    P_FA = ho_counts["P_10"] / N_H0 if N_H0 else np.nan
    P_D = ho_counts["D"] / N_H1 if N_H1 else np.nan
    P_MD = ho_counts["P_01"] / N_H1 if N_H1 else np.nan
    P_WT = ho_counts["WT"] / N_H1 if N_H1 else np.nan

    print("P_FA:", P_FA)
    print("P_D:", P_D)
    print("P_MD:", P_MD)
    print("P_WT:", P_WT)

    if N_H1 > 0:
        print("P_D + P_MD + P_WT =", P_D + P_MD + P_WT)
        assert np.isclose(P_D + P_MD + P_WT, 1.0)
        assert ho_counts["P_11"] == ho_counts["D"] + ho_counts["WT"]

    return P_FA, P_D, P_MD, P_WT


def update(frame, algorithm):
    """Compute the visible satellites and their channel for one epoch and call the selected handover algorithm."""

    sat_pos = sat_pos_ecef[frame].reshape(-1, 3)
    sat_visibility, dist = calculate_visibility(sat_pos, t[frame])
    sat_visibile_idx = np.where(sat_visibility.any(axis=1))[0]
    sat_beam_pairs = {}

    for sat_id in sat_visibile_idx:

        x, y, z = sat_pos[sat_id]
        p = sat_id // N_satellite
        s = sat_id % N_satellite
        r_sat = sat_pos_ecef[frame, p, s]
        v_sat = v_sat_ecef[frame, p, s]

        beam_dir = beam_directions(r_sat, beam_boresight_uv, v_sat)
        off_axis_angles = beam_off_axis_angle(beam_dir, cell_center_ecef, r_sat)
        sat_cell_distance = dist[sat_id, :]
        abs_h_total = np.zeros((N_beam, N_cell))
        mean_power = np.zeros((N_beam, N_cell))
        tx_gains = np.zeros((N_beam, N_cell))
        small_scale_fading_gains = np.zeros((N_beam, N_cell), dtype=complex)
        for b in range(N_beam):
            for c in range(N_cell):
                tx_gains[b, c] = calculate_tx_antenna_gain(off_axis_angles[b, c])
                small_scale_fading_gains[b, c] = shadowed_rician_generator(m=sr_m, omega=sr_omega, b=sr_b)
                mean_power[b, c], abs_h_total[b, c] = total_gain(
                    tx_gains[b, c], sat_cell_distance[c], f_c, v_light, small_scale_fading_gains[b, c]
                )

        sat_beam_pairs[f"sat{sat_id}"] = {
            f"b{sat_id}_{b}": {
                "boresight": beam_dir[b],
                "off_axis": off_axis_angles[b, :],
                "tx_gains": tx_gains[b, :],
                "small-scale gain": small_scale_fading_gains[b, :],
                "|h|": abs_h_total[b, :],
                "mean_power": mean_power[b, :],
            }
            for b in range(N_beam)
        }

    if algorithm == "a3":
        return a3_offset_handover(sat_beam_pairs, frame)
    elif algorithm == "conventional_handover":
        return conventional_handover(sat_beam_pairs, frame)
    elif algorithm == "conditional_handover":
        return conditional_handover(sat_beam_pairs, frame)


def plot_results(algorithm):
    """Diagnostic plots of one run (decision probabilities, power differences, decision matrix, ping-pongs)."""

    tt = np.array([r["time_s"] for r in decisions_per_frame])
    measured_diff = np.array([r["delta_db"] for r in decisions_per_frame])
    true_diff = np.array([r["true_delta_db"] for r in decisions_per_frame])
    is_ho = np.array([r["handover"] for r in decisions_per_frame], dtype=bool)
    eligible = [r for r in decisions_per_frame if r["hypothesis"] in ("H0", "H1")]

    fig, ax = plt.subplots(num=f"{algorithm}|Cumulative probability", figsize=(11, 5))
    for name, label in [
        ("P_FA", r"$P_{FA}$"),
        ("P_D", r"$P_D$"),
        ("P_MD", r"$P_{MD}$"),
        ("P_WT", r"$P_{WT}$"),
    ]:
        ax.plot(tt, [r[name] for r in probability_history], label=label, linewidth=1.8)
    ax.set(
        xlabel="Time (s)",
        ylabel="Cumulative probability",
        title="A3: cumulative decision probabilities",
        ylim=(0, 1),
    )
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()

    fig, ax = plt.subplots(num=f"{algorithm}|Event A3 decision and handover events", figsize=(11, 5))
    ax.plot(tt, measured_diff, lw=0.8, alpha=0.65, label="Measured neighbor - serving (dB)")
    ax.plot(tt, true_diff, lw=1.2, label="Mean-power difference (dB)")
    ax.axhline(hysteresis_db + a3_trehsold_db, ls="--", lw=1.3, label="A3 entering threshold")
    ax.scatter(tt[is_ho], measured_diff[is_ho], marker="x", s=25, label="Executed HO", zorder=3)
    ax.set(xlabel="Time (s)", ylabel="Power difference (dB)", title="Event A3 decision and handover events")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right")
    fig.tight_layout()

    n00, n10 = ho_counts["P_00"], ho_counts["P_10"]
    n01, n11 = ho_counts["P_01"], ho_counts["P_11"]
    matrix = np.array([[n00, n10], [n01, n11]])
    fig, ax = plt.subplots(num=f"{algorithm}|Binary decision matrix", figsize=(6.5, 5))
    im = ax.imshow(matrix, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(
                j,
                i,
                str(matrix[i, j]),
                ha="center",
                va="center",
                fontsize=15,
                color="white" if matrix[i, j] > matrix.max() / 2 else "black",
            )
    ax.set_xticks([0, 1], labels=["STAY", "HANDOVER"])
    ax.set_yticks([0, 1], labels=["Actual H0", "Actual H1"])
    ax.set(
        xlabel="Decision",
        ylabel="True hypothesis",
        title=f"Binary decision matrix (N11 = D {ho_counts['D']} + WT {ho_counts['WT']})",
    )
    fig.colorbar(im, ax=ax, label="Epoch count")
    fig.tight_layout()

    fig, ax = plt.subplots(num=f"{algorithm}|Serving satellite and handover instants", figsize=(11, 4))
    serving_ids = np.array(
        [np.nan if r["serving_after"] is None else r["serving_after"] for r in decisions_per_frame]
    )
    ax.step(tt, serving_ids, where="post", lw=0.9, label="Serving satellite ID")
    for event in handover_events:
        if event["event_type"] == "HANDOVER":
            ax.axvline(event["time"], alpha=0.10, lw=0.8)
    ax.set(xlabel="Time (s)", ylabel="Serving satellite ID", title="Serving satellite and handover instants")
    ax.grid(alpha=0.2)
    fig.tight_layout()

    # Ping-pong: A->B followed by B->A within pp_window_s, counted on the list of executed handovers only
    # (initial attach and reselection after the serving satellite is lost are not handovers).
    W = HC.pp_window_frames(float(t[1] - t[0]), pp_window_s)
    handover_list = []
    pingpong_count = 0
    pingpong_ratio = []
    for record in decisions_per_frame:
        if record["handover"]:
            handover_list.append((record["frame"], record["serving_before"], record["serving_after"]))
            if len(handover_list) > 1 and HC.is_ping_pong(handover_list[-2], handover_list[-1], W):
                pingpong_count += 1
        pingpong_ratio.append(pingpong_count / len(handover_list) if handover_list else 0.0)
    handover_count = len(handover_list)

    fig, ax = plt.subplots(num=f"{algorithm}|Ping-pong failure ratio", figsize=(11, 5))
    ax.plot(
        tt, pingpong_ratio, linewidth=1.8, label=f"Ping-pong ratio ({pingpong_count}/{handover_count} HOs)"
    )
    ax.set(
        xlabel="Time (s)",
        ylabel="Ping-pong failure ratio",
        title=f"{algorithm}: cumulative ping-pong failure ratio",
        ylim=(0, 1),
    )
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()

    fig, ax = plt.subplots(num=f"{algorithm}|ample sizes behind empirical probabilities", figsize=(10, 4))
    ax.plot(tt, [r["N_H0"] for r in probability_history], label="N_H0")
    ax.plot(tt, [r["N_H1"] for r in probability_history], label="N_H1")
    ax.set(
        xlabel="Time (s)",
        ylabel="Number of eligible epochs",
        title="Sample sizes behind empirical probabilities",
    )
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()

    if algorithm == "a3":
        scores = np.array([r["delta_db"] - r["threshold_db"] for r in eligible], dtype=float)

    else:
        scores = []
        for r in eligible:
            if r["np_mode"] == "two_sided_LRT":
                scores.append(np.log(r["lrt_value"]) - np.log(r["lambda_N"]))

            elif r["np_mode"] == "upper_tail":
                scores.append(np.log(r["T_max"]) - np.log(r["gamma_lower"]))

            else:
                scores.append(np.nan)

        scores = np.array(scores, dtype=float)


def reset_simulation(seed=42):
    """Reset the RNG (seed) and every per-run state before a run."""
    global rv, serving_satellite, ho_counts
    global handover_events, decisions_per_frame
    global probability_history
    global cho_candidates, cho_prepared_for, cho_prepared_frame
    global live_detector
    rv = np.random.default_rng(seed)
    cho_candidates = ()
    cho_prepared_for = None
    cho_prepared_frame = -1
    serving_satellite = None
    ho_counts = {"P_00": 0, "P_11": 0, "P_10": 0, "P_01": 0, "D": 0, "WT": 0}

    handover_events = []
    decisions_per_frame = []
    probability_history = []
    live_detector = None


def run_simulation(algorithm, seed=42):
    """Run one full pass (every epoch of t) with the given algorithm and seed."""

    reset_simulation(seed)

    for frame in range(len(t)):

        decision = update(frame, algorithm)
        decisions_per_frame.append(decision)
        P_FA, P_D, P_MD, P_WT = calculate_ho_probabilities()
        probability_history.append(
            dict(
                frame=frame,
                time_s=float(t[frame]),
                P_FA=P_FA,
                P_D=P_D,
                P_MD=P_MD,
                P_WT=P_WT,
                N_H0=ho_counts["P_00"] + ho_counts["P_10"],
                N_H1=ho_counts["P_01"] + ho_counts["P_11"],
            )
        )

        if frame % 500 == 0:
            print(f"[{algorithm}] frame={frame}, " f"HO={ho_counts['P_10'] + ho_counts['P_11']}")

    plot_results(algorithm)
    print(f"{algorithm}")
    print("Counts:", ho_counts)
    print("Probabilities:", calculate_ho_probabilities())


if __name__ == "__main__":

    run_simulation("a3", seed=42)
    run_simulation("conventional_handover", seed=42)
    run_simulation("conditional_handover", seed=42)
    plt.show()
