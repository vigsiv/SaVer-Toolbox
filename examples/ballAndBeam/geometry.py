"""
Sublevel Set Geometry Comparison, Ball and Beam -- manuscript Sections 5.2 and 5.2.1.

Holds the Section 5.2 setting fixed and varies only the sublevel set geometry. The setting is the
ball and beam with its neural network controller, T = 100 time slices, dT = 0.02 with 10 Euler
substeps and base seed 99.

Disturbance:  the initial state and the disturbance are elliptical multivariate Student-t draws
    (mvt_rvs) with df = 5 and the manuscript's shape matrices as the scale matrix. One shared
    chi-square denominator makes the components dependent; the covariance is scale_mat * 5/3.

Accuracy:  both constructions certify 0.85 whole-trajectory accuracy at confidence 0.9.
    Scenario, Delta = 0.15:                  1,079 trajectories.
    DKW, Delta_emp = 0.05, epsilon = 0.1:    3,800,452 trajectories (1 - 0.05 - 0.1 = 0.85).

Initialization:  the centres come from 100 initialization trajectories drawn from their own
    random stream, independent of the certification and test trajectories; ballAndBeam.py fits
    its ball from the same 100.

DKW levels:  equal per-slice allocation, Delta_k = Delta_emp / T. The optimal allocation
    (opt:levelSelectionDKW) is not used: its exact dynamic programme needs T * M^2 = 3.6e12
    operations at M = floor(N * Delta_emp) = 190,022, and its greedy fallback is only provably
    optimal when the per-slice score gaps are non-increasing.

Evaluation:  accuracy and kappa are measured on 20,000 fresh test trajectories drawn after the
    levels are fixed.

Candidates:  four, all fitted from one shared batch of 100 initialization trajectories drawn from
    its own RNG stream.
    norm          per-slice mean, radius 2.0                        closed-form volume
    ellipse       per-slice mean and covariance, unit determinant   closed-form volume
    unionOfBalls  three per-slice k-means centres, radius 2.0       Monte Carlo volume + SE
    interval      per-slice componentwise min and max               closed-form volume

Checks:  two auxiliary candidates carry identity checks, and once the table and figure are saved
    the Ball row is asserted to reproduce the Section 5.2 volumes 34,224.6 / 15,389.2 to within 0.01
    percent, which leaves room for the floating-point differences between machines.
    ball_J1      a one-centre union at the ball's centres, which must reproduce the ball's levels
                 exactly.
    ellipse_I    an ellipsoid with W = I at the ball's centres, likewise.

Every candidate is certified on the same 1,079 scenario trajectories and the same 3,800,452 DKW
trajectories, and the four geometries are evaluated on the same 20,000 held-out test trajectories,
each set from its own random stream of the base seed. Each candidate has its own usingScenario and usingDKW certifier.
The DKW trajectories are too many to hold in memory, so saver.simulateSamples draws them once in
chunks of 100,000 and passes every chunk to all six DKW certifiers, each of which keeps only the
per-slice largest scores the equal-allocation rule reads. Nothing is written to disk. The chunk
size is part of the random stream: changing it changes the trajectories.

Writes Table 1 (geometryTable.csv / .tex) and Figure 5 (geometry.pdf) into this folder.

Run from the repository root:  MPLBACKEND=Agg python examples/ballAndBeam/geometry.py
"""
import csv
import time
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.cluster.vq import kmeans2

import saverToolbox as saver
import saverToolbox.levelSetFunction as lsf
import saverToolbox.tubeUtils as tu

# Global rcParams for paper (examples/linearSystem/linearSystem.py)
mpl.rcParams.update({
    'font.size': 10,
    'axes.titlesize': 10,
    'axes.labelsize': 10,
    'xtick.labelsize': 8,
    'ytick.labelsize': 8,
    'legend.fontsize': 8,
    'lines.linewidth': 1.0,
    'axes.linewidth': 0.5,
    'xtick.major.width': 0.5,
    'ytick.major.width': 0.5,
    'font.family': 'serif',
    'text.usetex': True,
    'pgf.rcfonts': False,
})

fig_width = 390 / 72.27

BASE_SEED = 99

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]


# =============================================================================
# System -- identical to ballAndBeam.py (Section 5.2)
# =============================================================================
def ball_and_beam_vectorized(X, U):
    dxdt = np.zeros_like(X)
    dxdt[:, 0] = X[:, 1]
    dxdt[:, 1] = -9.8 * X[:, 2] + 1.6 * X[:, 2]**3 + X[:, 0] * X[:, 3]**2
    dxdt[:, 2] = X[:, 3]
    dxdt[:, 3] = U
    return dxdt


dT = 0.02
N_SUB = 10
model = saver.utils.MatlabNN(str(HERE / "neuralNetworkController.txt"),
                             offset=10.0, scale_factor=1.0, output_relu=True)

T = 100  # time slices k = 0..99, manuscript horizon T = 99
mu_x0 = np.array([0.5, 0.5, 0.5, 0.5])
mu_w = np.zeros(4)
T_DF = 5
Sigma_x0 = np.diag([0.0015, 0.0015, 0.0015, 0.00024])
Sigma_w = np.diag([6e-5, 6e-4, 6e-5, 6e-4])


def mvt_rvs(mean, scale_mat, df, size, rng):
    """Elliptical multivariate Student-t draws: ``z ~ N(0, scale_mat)``, ``u ~ chi2(df)/df``,
    ``w = mean + z / sqrt(u)``.  Returns ``(size, n)``.  A single chi-square divisor is shared
    across the dimensions, as in the multivariate t."""
    mean = np.asarray(mean, dtype=float)
    L = np.linalg.cholesky(np.asarray(scale_mat, dtype=float))
    z = rng.standard_normal((size, mean.size)) @ L.T
    u = rng.chisquare(df, size=size) / df
    return mean + z / np.sqrt(u)[:, None]


def simulate_trajectories(N_samples, rng, dtype_out=np.float32):
    X = mvt_rvs(mu_x0, Sigma_x0, T_DF, N_samples, rng)
    xTraj = np.empty((4, N_samples, T), dtype=dtype_out)
    xTraj[:, :, 0] = X.T
    dt_sub = dT / N_SUB
    with torch.no_grad():
        for t in range(T - 1):
            U = model(torch.from_numpy(X.astype(np.float32))).numpy().reshape(-1).astype(float)
            X_sub = X.copy()
            for _ in range(N_SUB):
                X_sub = X_sub + ball_and_beam_vectorized(X_sub, U) * dt_sub
            X = X_sub + mvt_rvs(mu_w, Sigma_w, T_DF, N_samples, rng)
            xTraj[:, :, t + 1] = X.T
    return xTraj


# =============================================================================
# Targets -- from Section 5.2
# =============================================================================
beta = 0.1
ACCURACY = 0.85
Delta_scenario = 0.15
Delta_emp = 0.05
epsilon = 0.1
RADIUS = 2.0
J_KMEANS = 3
N_INIT, N_TEST = 100, 20_000
MC_SAMPLES = 200_000
CHUNK = 100_000          # part of the random stream: changing it changes the DKW trajectories

N_scenario = tu.samples_required_scenario(beta, Delta_scenario, T)
N_dkw = tu.samples_required_dkw(epsilon, beta, T)
print(f"Section 5.2.1 geometry comparison: accuracy {ACCURACY} at confidence {1 - beta}")
print(f"  scenario {N_scenario:,} trajectories; DKW {N_dkw:,}")

streams, _ = tu.rng_streams(BASE_SEED, ["init", "cert_scenario", "cert_dkw", "test"])
timings, fit_times = {}, {}


# =============================================================================
# Candidate fits from the initialization batch
# =============================================================================
def fit_cov_per_slice(x_init):
    """Per-slice sample covariance ``(n, n, T)``."""
    n, N, T = x_init.shape
    out = np.empty((n, n, T))
    for t in range(T):
        out[:, :, t] = np.cov(x_init[:, :, t], ddof=1) if N > 1 else np.eye(n)
    return out


def fit_kmeans_per_slice(x_init, J, rng, iters=50):
    """Per-slice k-means (scipy ``kmeans2``, k-means++ init, seeded by ``rng``); returns
    centres ``(J, n, T)``."""
    n, N, T = x_init.shape
    out = np.empty((J, n, T))
    for t in range(T):
        data = np.ascontiguousarray(x_init[:, :, t].T)
        cent, _ = kmeans2(data, J, iter=iters, minit="++", seed=rng)
        out[:, :, t] = cent
    return out


def fit_box_per_slice(x_init):
    """Per-slice min / max of the batch: ``(a (n, T), b (n, T))``."""
    return np.min(x_init, axis=1), np.max(x_init, axis=1)


def unit_det_shape(Sigma):
    """``W = Sigma / det(Sigma)^{1/n}`` -- unit-determinant shape matrix so the ellipse radius is
    comparable with the ball radius."""
    n = Sigma.shape[0]
    sign, logdet = np.linalg.slogdet(Sigma)
    if sign <= 0:
        raise ValueError("covariance is not positive definite")
    return Sigma / np.exp(logdet / n)


# =============================================================================
# Initialization batch (100 trajectories, own stream) and the four geometries
# =============================================================================
t0 = time.perf_counter()
x_init = simulate_trajectories(N_INIT, streams["init"], dtype_out=np.float64)
timings["sim_init_s"] = time.perf_counter() - t0
print(f"initialization batch: {N_INIT} trajectories in {timings['sim_init_s']:.2f} s")

t0 = time.perf_counter()
ball = tu.init_from_samples(x_init, "mean", RADIUS)
fit_times["norm"] = time.perf_counter() - t0
centers = np.stack([g.center for g in ball], axis=1)              # (4, T)

t0 = time.perf_counter()
Sigma_t = fit_cov_per_slice(x_init)
ellipse = [lsf.ellipse(centers[:, t].copy(), unit_det_shape(Sigma_t[:, :, t]), RADIUS)
           for t in range(T)]
fit_times["ellipse"] = time.perf_counter() - t0

t0 = time.perf_counter()
km_centers = fit_kmeans_per_slice(x_init, J_KMEANS, np.random.default_rng(BASE_SEED))
union = [lsf.unionOfBalls(km_centers[:, :, t], RADIUS) for t in range(T)]
fit_times["unionOfBalls"] = time.perf_counter() - t0

t0 = time.perf_counter()
a_box, b_box = fit_box_per_slice(x_init)
interval = [lsf.interval(a_box[:, t], b_box[:, t]) for t in range(T)]
fit_times["interval"] = time.perf_counter() - t0

# ---- auxiliary candidates carrying the identity checks ----
ball_J1 = [lsf.unionOfBalls(centers[:, t][None, :], RADIUS) for t in range(T)]
ellipse_I = [lsf.ellipse(centers[:, t].copy(), np.eye(4), RADIUS) for t in range(T)]

print(f"  initialization batch: slice-0 empirical variances {np.diag(np.cov(x_init[:, :, 0], ddof=1))} "
      f"vs intended {np.diag(Sigma_x0) * T_DF / (T_DF - 2)}")

GEOMS = {"norm": ball, "ellipse": ellipse, "unionOfBalls": union, "interval": interval,
         "ball_J1": ball_J1, "ellipse_I": ellipse_I}
REPORTED = ["norm", "ellipse", "unionOfBalls", "interval"]
for k, v in fit_times.items():
    print(f"  fit {k:>13}: {v * 1e3:.2f} ms")

# pointwise identity checks (independent of any certification data)
_pts = x_init[:, :200, 7]
assert np.array_equal(ball_J1[7].eval(_pts, 0.0), ball[7].eval(_pts, 0.0)), "J=1 union != ball"
assert np.allclose(ellipse_I[7].eval(_pts, 0.0), ball[7].eval(_pts, 0.0)), "ellipse(W=I) != ball"
print("  pointwise checks: unionOfBalls(J=1) and ellipse(W=I) equal the ball")


# =============================================================================
# Scenario certification -- the same 1,079 trajectories as Section 5.2
# =============================================================================
t0 = time.perf_counter()
xSample = simulate_trajectories(N_scenario, streams["cert_scenario"], dtype_out=np.float64)
timings["sim_scenario_s"] = time.perf_counter() - t0

theta_sc, info_sc = {}, {}
for name, ls_ in GEOMS.items():
    sc = saver.usingScenario(beta, Delta_scenario, ls_, 'tube', T=T, verbose=False)
    assert sc.samplesRequired() == N_scenario
    sc.addSamples(xSample)                      # scores the trajectories
    theta_sc[name] = np.array(sc.modifySet(), dtype=float)
    info_sc[name] = sc.info
print(f"scenario: {N_scenario:,} trajectories in {timings['sim_scenario_s']:.2f} s, "
      f"all {len(GEOMS)} candidates certified")


# =============================================================================
# DKW certification -- regenerate the Section 5.2 trajectories once for every candidate
# =============================================================================
dkw = {name: saver.usingDKW(epsilon, beta, Delta_emp, ls_, 'tube', T=T, verbose=False)
       for name, ls_ in GEOMS.items()}
assert all(dk.samplesRequired() == N_dkw for dk in dkw.values())
t0 = time.perf_counter()
saver.simulateSamples(list(dkw.values()), simulate_trajectories, streams["cert_dkw"], chunk=CHUNK)
timings["sim_score_dkw_s"] = time.perf_counter() - t0
print(f"DKW: {N_dkw:,} trajectories simulated and scored for {len(GEOMS)} candidates in "
      f"{timings['sim_score_dkw_s']:.0f} s")

theta_dk, info_dk = {}, {}
for name, dk in dkw.items():
    theta_dk[name] = np.array(dk.modifySet(rule="equal"), dtype=float)
    info_dk[name] = dk.info
    assert info_dk[name]["N_used"] == N_dkw
print(f"  equal allocation excludes {info_dk['norm']['m_k'][0]} per slice "
      f"(kept the largest {info_dk['norm']['timings']['kept_scores']} scores per slice)")

# ---- identity checks on the identical certification data ----
for aux, base in (("ball_J1", "norm"), ("ellipse_I", "norm")):
    assert np.array_equal(theta_sc[aux], theta_sc[base]), f"{aux} scenario theta != {base}"
    assert np.allclose(theta_dk[aux], theta_dk[base], rtol=0, atol=1e-6), f"{aux} DKW theta != {base}"
print("  check: unionOfBalls(J=1) and ellipse(W=I) reproduce the ball's levels")


# =============================================================================
# Volumes
# =============================================================================
mc_rng = np.random.default_rng(BASE_SEED + 7)


def volumes(name, theta):
    """Closed form where one exists; Monte Carlo with SE for a union of balls, which has none.
    The ball also gets a Monte Carlo estimate as a consistency check against its closed form. It draws
    from ``mc_rng`` before the union of balls does, so removing it would change the union's row of
    Table 1."""
    out = {}
    if isinstance(GEOMS[name][0], lsf.unionOfBalls):
        out["volume"], out["volume_se"], _, _ = tu.tube_volume_mc(GEOMS[name], theta, mc_rng, M=MC_SAMPLES)
    else:
        out["volume"], out["volume_se"] = tu.tube_volume(GEOMS[name], theta)[0], None
        if name == "norm":
            mtot, mse, _, _ = tu.tube_volume_mc(GEOMS[name], theta, mc_rng, M=MC_SAMPLES)
            out["volume_mc"], out["volume_mc_se"] = mtot, mse
    return out


# The two identity-check candidates are settled by their levels alone.
vol_sc = {n: volumes(n, theta_sc[n]) for n in REPORTED}
vol_dk = {n: volumes(n, theta_dk[n]) for n in REPORTED}


# =============================================================================
# Held-out evaluation -- the same 20,000 test trajectories as Section 5.2
# =============================================================================
x_test = simulate_trajectories(N_TEST, streams["test"], dtype_out=np.float64)

ev_sc, ev_dk = {}, {}
for name in REPORTED:
    ls_ = GEOMS[name]
    St = tu.scores(ls_, x_test)
    ev_sc[name] = tu.evaluate(ls_, theta_sc[name], S=St)
    ev_dk[name] = tu.evaluate(ls_, theta_dk[name], S=St)

print("\n" + "=" * 76)
print(f"{'geometry':>13} | {'construction':>9} | {'volume':>14} | {'accuracy':>8} | {'kappa':>6}")
print("=" * 76)
rows = []
for name in REPORTED:
    for lab, vo, ev in (("scenario", vol_sc[name], ev_sc[name]), ("DKW", vol_dk[name], ev_dk[name])):
        vs = f"{vo['volume']:.1f}" + (f" +/-{vo['volume_se']:.1f}" if vo["volume_se"] else "")
        print(f"{name:>13} | {lab:>9} | {vs:>14} | {ev['traj_coverage']:8.5f} | {ev['kappa']:6.2f}")
        rows.append({"construction": lab, "accuracy": ev["traj_coverage"]})
print("=" * 76)

ok = all(r["accuracy"] >= ACCURACY for r in rows)
print(f"all {len(rows)} geometry-construction pairs meet {ACCURACY} on test: {ok}")
assert ok, "a geometry-construction pair failed its accuracy target"

print(f"\nball Monte Carlo volume check: scenario {vol_sc['norm']['volume_mc']:.1f} "
      f"+/-{vol_sc['norm']['volume_mc_se']:.1f} vs closed form {vol_sc['norm']['volume']:.1f}; "
      f"DKW {vol_dk['norm']['volume_mc']:.1f} +/-{vol_dk['norm']['volume_mc_se']:.1f} "
      f"vs {vol_dk['norm']['volume']:.1f}")
print(f"ellipsoid / ball volume ratio: scenario "
      f"{vol_sc['ellipse']['volume'] / vol_sc['norm']['volume']:.4f}, "
      f"DKW {vol_dk['ellipse']['volume'] / vol_dk['norm']['volume']:.4f}")
print(f"Section 5.2 ball (Table 1 Ball row, same as ballAndBeam.py): "
      f"scenario {vol_sc['norm']['volume']:.4f}, DKW {vol_dk['norm']['volume']:.4f}")
inf = info_dk["norm"]
print(f"  DKW m_k = {inf['m_k'][0]} per slice, empirical violation "
      f"{inf['empirical_violation_sum']:.6f} <= {Delta_emp}; selection "
      f"scenario {info_sc['norm']['timings']['selection_s'] * 1e3:.2f} ms, "
      f"DKW {inf['timings']['selection_s'] * 1e3:.1f} ms")

acc_sc = [r["accuracy"] for r in rows if r["construction"] == "scenario"]
acc_dk = [r["accuracy"] for r in rows if r["construction"] == "DKW"]
print(f"accuracy range: scenario {min(acc_sc):.5f}-{max(acc_sc):.5f}, "
      f"DKW {min(acc_dk):.5f}-{max(acc_dk):.5f}")
below = {n: int(np.sum(theta_dk[n] < theta_sc[n])) for n in REPORTED}
print("DKW level below the scenario level at " + ", ".join(f"{n} {below[n]}" for n in REPORTED)
      + f" of {T} time steps")
sel_max = max(max(info_sc[n]["timings"]["selection_s"], info_dk[n]["timings"]["selection_s"]) for n in REPORTED)
print(f"level selection at most {sel_max * 1e3:.2f} ms over the {len(REPORTED)} geometries and both constructions")
kap = [ev_dk[n]["kappa"] for n in REPORTED]
print(f"DKW kappa from {min(kap):.2f} to {max(kap):.2f}, a factor of {max(kap) / min(kap):.4f}")


# =============================================================================
# Table 1 -- one row per geometry, scenario and DKW side by side
# =============================================================================
def _fmt(v, fmt):
    if v is None:
        return ""
    if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.integer, np.floating)):
        return str(v)
    if isinstance(v, (float, np.floating)) and np.isnan(v):
        return "nan"
    return fmt.format(v)


def write_table(name, rows, columns, formats, caption=None, label=None, tex_columns=None, header=None):
    """Write ``rows`` (dicts) as ``<name>.csv`` (every column, full precision) and a LaTeX ``tabular``
    fragment ``<name>.tex`` (``tex_columns``, default all) next to this script, with ``formats``
    giving the .tex format per column.  ``header`` replaces the .tex header row with LaTeX lines."""
    csv_path, tex_path = HERE / f"{name}.csv", HERE / f"{name}.tex"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({c: _fmt(r.get(c), "{:.10g}") for c in columns})
    esc = lambda s: str(s).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")
    columns = tex_columns or columns
    lines = ["% generated by examples/ballAndBeam/geometry.py -- do not edit",
             r"\begin{tabular}{" + "l" + "r" * (len(columns) - 1) + "}", r"\hline",
             *(header or [" & ".join(esc(c) for c in columns) + r" \\"]), r"\hline"]
    for r in rows:
        lines.append(" & ".join(esc(_fmt(r.get(c), formats.get(c, "{:g}"))) for c in columns) + r" \\")
    lines += [r"\hline", r"\end{tabular}"]
    if caption:
        lines.insert(0, f"% caption: {caption}")
    if label:
        lines.insert(0, f"% label: {label}")
    tex_path.write_text("\n".join(lines) + "\n")
    return csv_path, tex_path


LABEL = {"norm": "Ball", "ellipse": "Ellipsoid", "unionOfBalls": "Union of balls", "interval": "Box"}
table = []
for name in REPORTED:
    table.append({"geometry": LABEL[name],
                  "scenario_volume": vol_sc[name]["volume"], "scenario_volume_se": vol_sc[name]["volume_se"],
                  "scenario_accuracy": ev_sc[name]["traj_coverage"],
                  "dkw_volume": vol_dk[name]["volume"], "dkw_volume_se": vol_dk[name]["volume_se"],
                  "dkw_accuracy": ev_dk[name]["traj_coverage"],
                  "kappa_dkw": ev_dk[name]["kappa"], "fit_ms": 1e3 * fit_times[name]})
    for key in ("scenario", "dkw"):    # the paper prints a Monte Carlo volume as "value $\pm$ SE"
        v, se = table[-1][f"{key}_volume"], table[-1][f"{key}_volume_se"]
        table[-1][f"{key}_volume_tex"] = f"{v:,.1f}" + ("" if se is None else f" $\\pm$ {se:.1f}")
    table[-1]["fit_ms_tex"] = f"{table[-1]['fit_ms']:#.2g}".rstrip(".")   # two significant figures
csv_path, tex_path = write_table(
    "geometryTable", table,
    columns=["geometry", "scenario_volume", "scenario_volume_se", "scenario_accuracy",
             "dkw_volume", "dkw_volume_se", "dkw_accuracy", "kappa_dkw", "fit_ms"],
    formats={"scenario_accuracy": "{:.3f}", "dkw_accuracy": "{:.3f}", "kappa_dkw": "{:.1f}"},
    caption=f"Tube volume and empirical accuracy on {N_TEST:,} test trajectories for four sublevel set "
            f"geometries on the ball and beam system, at accuracy {ACCURACY} with confidence {1 - beta}",
    label="tab:geometry",
    tex_columns=["geometry", "scenario_volume_tex", "scenario_accuracy", "dkw_volume_tex", "dkw_accuracy",
                 "kappa_dkw", "fit_ms_tex"],
    header=[r" & \multicolumn{2}{c}{Scenario} & \multicolumn{3}{c}{DKW} & \\",
            r"Geometry & Volume & Accuracy & Volume & Accuracy & $\kappa$ & Fit (ms) \\"])
print(f"wrote {csv_path.relative_to(REPO)}, {tex_path.relative_to(REPO)}")


# =============================================================================
# Figure 5 -- 2 time steps (rows) x 4 geometries (columns), projection onto (r, rdot)
# =============================================================================
SLICES = [50, 99]
COLS = [("norm", "ball"), ("ellipse", "ellipsoid"), ("unionOfBalls", "union of balls"),
        ("interval", "box")]
ANG = np.linspace(0, 2 * np.pi, 200)
CIRC = np.stack([np.cos(ANG), np.sin(ANG)])


def draw(ax, name, t, theta, color, lw):
    """Outline of the certified set at slice t, projected onto (r, rdot) = dims (0, 1)."""
    g = GEOMS[name][t]
    th = theta[t]
    if name == "norm":
        R = max(RADIUS + th, 0.0)
        ax.plot(g.center[0] + R * CIRC[0], g.center[1] + R * CIRC[1], color, linewidth=lw)
    elif name == "ellipse":
        # The shadow of {(x-c)^T W^-1 (x-c) <= R^2} on coords (0,1) is the ellipse with shape
        # matrix W[0:2, 0:2], so parametrise with its Cholesky factor.
        R = max(RADIUS + th, 0.0)
        L = np.linalg.cholesky(g.weightMatrix[:2, :2])
        pts = g.center[:2, None] + R * (L @ CIRC)
        ax.plot(pts[0], pts[1], color, linewidth=lw)
    elif name == "unionOfBalls":
        R = max(RADIUS + th, 0.0)
        for c in g.centers:
            ax.plot(c[0] + R * CIRC[0], c[1] + R * CIRC[1], color, linewidth=lw)
    else:
        h = np.maximum(g.half_extents + th, 0.0)
        c = g.center
        xs = [c[0] - h[0], c[0] + h[0], c[0] + h[0], c[0] - h[0], c[0] - h[0]]
        ys = [c[1] - h[1], c[1] - h[1], c[1] + h[1], c[1] + h[1], c[1] - h[1]]
        ax.plot(xs, ys, color, linewidth=lw)


def slice_limits(t, margin=0.06):
    """Axis limits shared by the four geometries at one time step, so the row is directly
    comparable; r and rdot get the same span so a 2-norm ball is drawn as a circle."""
    los, his = [], []
    for name, _ in COLS:
        for theta in (theta_sc[name], theta_dk[name]):
            lo, hi = GEOMS[name][t].bbox(theta[t])
            los.append(np.asarray(lo)[:2])
            his.append(np.asarray(hi)[:2])
    los.append(np.array([x_test[0, :100, t].min(), x_test[1, :100, t].min()]))
    his.append(np.array([x_test[0, :100, t].max(), x_test[1, :100, t].max()]))
    lo = np.min(np.stack(los), axis=0)
    hi = np.max(np.stack(his), axis=0)
    span = float(np.max(hi - lo)) * (1.0 + 2 * margin)
    mid = 0.5 * (lo + hi)
    return mid - span / 2.0, mid + span / 2.0


fig, axes = plt.subplots(len(SLICES), len(COLS), figsize=(fig_width, fig_width * 0.56),
                         constrained_layout=True)
for i, t in enumerate(SLICES):
    lo, hi = slice_limits(t)
    for j, (name, label) in enumerate(COLS):
        ax = axes[i, j]
        ax.scatter(x_test[0, :100, t], x_test[1, :100, t], c='b', s=4, alpha=0.35, zorder=5)
        draw(ax, name, t, theta_sc[name], 'r', 3.0)
        draw(ax, name, t, theta_dk[name], 'g', 1.5)
        ax.set_xlim(lo[0], hi[0])
        ax.set_ylim(lo[1], hi[1])
        ax.set_aspect('equal', adjustable='box')
        ax.grid(True, linestyle=':', linewidth=0.5, alpha=0.7)
        ax.tick_params(labelsize=6)
        if i == 0:
            ax.set_title(label)
        ax.set_xlabel('$r$', labelpad=1)
        if j == 0:
            ax.set_ylabel(f'$k = {t}$\n$\\dot r$')
        else:
            # limits are shared along each row, so the first column's labels serve the row
            ax.set_yticklabels([])
fig.savefig(HERE / 'geometry.pdf', dpi=300)
print(f"wrote {HERE.relative_to(REPO) / 'geometry.pdf'}")

# The Ball row must reproduce Section 5.2. This comes last so that a mismatch never costs the outputs.
for lab, vol, expected in (("scenario", vol_sc["norm"]["volume"], 34224.6),
                           ("DKW", vol_dk["norm"]["volume"], 15389.2)):
    assert np.isclose(vol, expected, rtol=1e-4), f"ball {lab} volume {vol:.1f} is not Table 1's {expected:,}"
