"""
Closed-Loop Neural Network Controller Benchmark: Ball and Beam -- manuscript Section 5.2.

The ball and beam with its neural network controller, T = 100 time slices, dT = 0.02 with 10 Euler
substeps and base seed 99, certified with a ball candidate.

Disturbance:  the initial state and the disturbance are elliptical multivariate Student-t draws
    (mvt_rvs below) with df = 5 and the manuscript's shape matrices as the scale matrix. One
    shared chi-square denominator makes the components dependent; the covariance is
    scale_mat * 5/3.

Accuracy:  both constructions certify 0.85 whole-trajectory accuracy at confidence 0.9.
    Scenario, Delta = 0.15:                  1,079 trajectories.
    DKW, Delta_emp = 0.05, epsilon = 0.1:    3,800,452 trajectories (1 - 0.05 - 0.1 = 0.85).

Candidate:  balls of radius 2 centred on the per-slice mean of 100 initialization trajectories,
    drawn from their own random stream, independent of the certification and test trajectories.

DKW levels:  equal per-slice allocation, Delta_k = Delta_emp / T. The optimal allocation
    (opt:levelSelectionDKW) is not used: its exact dynamic programme needs T * M^2 = 3.6e12
    operations at M = floor(N * Delta_emp) = 190,022, and its greedy fallback is only provably
    optimal when the per-slice score gaps are non-increasing.

Evaluation:  coverage is measured on 20,000 fresh trajectories drawn after the levels are fixed,
    and the volume is computed at the certified levels.

The 3,800,452 DKW trajectories are too many to hold in memory, so usingDKW.simulateSamples draws
them in chunks of 100,000 and keeps only the scores the level selection reads. Nothing is written
to disk. The trajectories are fixed by the base seed and the chunk size, so geometry.py regenerates
exactly the same ones. The Section 5.2 numbers this script prints are the Ball row of Table 1,
which geometry.py produces from the same trajectories.

Writes ballAndBeam.pdf into this folder.

Run from the repository root:  MPLBACKEND=Agg python examples/ballAndBeam/ballAndBeam.py
"""
import time
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import torch

import saverToolbox as saver
import saverToolbox.tubeUtils as tu

# Global rcParams for paper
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
    'text.usetex': True,         # match pdflatex fonts
    'pgf.rcfonts': False,
})

fig_width = 390 / 72.27          # ~5.4in

BASE_SEED = 99

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]


# =============================================================================
# Ball and beam system: dynamics, neural network controller and discretization
# =============================================================================
def ball_and_beam_vectorized(X, U):
    """Vectorized dynamics: X is (N, 4), U is (N,). Returns (N, 4)."""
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
num_layers = len(model.layer_sizes) - 1
num_neurons = sum(model.layer_sizes[1:-1])
print(f"Ball and beam controller - Layers: {num_layers}, Cumulative hidden neurons: {num_neurons}, "
      f"Architecture: {model.layer_sizes}")

T = 100  # time slices k = 0..99, manuscript horizon T = 99
mu_x0 = np.array([0.5, 0.5, 0.5, 0.5])
mu_w = np.zeros(4)

# Manuscript shape matrices, supplied directly as the scale matrix of the elliptical
# multivariate t (df = 5). 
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
    """Euler sub-stepped closed loop with elliptical multivariate-t initial state and
    disturbance.  Returns xTraj of shape (4, N_samples, T)."""
    X = mvt_rvs(mu_x0, Sigma_x0, T_DF, N_samples, rng)             # (N, 4)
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
# Certification parameters -- both constructions certify 0.85 at confidence 0.9
# =============================================================================
beta = 0.1
ACCURACY = 0.85
Delta_scenario = round(1.0 - ACCURACY, 12)      # 0.15
Delta_emp = 0.05                                # DKW empirical violation budget
epsilon = 0.1                                   # DKW CDF error; 1 - Delta_emp - epsilon = 0.85
initZeroLevel = 2.0
N_INIT, N_TEST = 100, 20_000
CHUNK = 100_000          # part of the random stream: geometry.py uses the same value

streams, _ = tu.rng_streams(BASE_SEED, ["init", "cert_scenario", "cert_dkw", "test"])
timings = {}


# =============================================================================
# Initialization (Algorithm alg:intialization_empirical, empirical mean, own stream)
# =============================================================================
t0 = time.perf_counter()
x_init = simulate_trajectories(N_INIT, streams["init"], dtype_out=np.float64)
meanLevelSets = tu.init_from_samples(x_init, "mean", initZeroLevel)
timings["init_s"] = time.perf_counter() - t0
print(f"initialization: {N_INIT} trajectories, mean centres, {timings['init_s']:.2f} s")

# empirical covariance check against the intended values
emp_cov0 = np.cov(x_init[:, :, 0], ddof=1)
print(f"  slice-0 empirical variances {np.diag(emp_cov0)} vs intended "
      f"{np.diag(Sigma_x0) * T_DF / (T_DF - 2)}")


# =============================================================================
# Certifiers -- both certify accuracy 0.85 at confidence 0.9
# =============================================================================
v_scenario = saver.usingScenario(beta, Delta_scenario, meanLevelSets, 'tube', T=T, verbose=False)
v_dkw = saver.usingDKW(epsilon, beta, Delta_emp, meanLevelSets, 'tube', T=T, verbose=False)
N_scenario, N_dkw = v_scenario.samplesRequired(), v_dkw.samplesRequired()
print(f"Certified accuracy {ACCURACY} at confidence {1 - beta}:")
print(f"  scenario Delta={Delta_scenario} -> {N_scenario:,} trajectories")
print(f"  DKW Delta={Delta_emp}, epsilon={epsilon} -> {N_dkw:,} trajectories")


# =============================================================================
# Scenario construction
# =============================================================================
t0 = time.perf_counter()
xSample = simulate_trajectories(N_scenario, streams["cert_scenario"], dtype_out=np.float64)
timings["sim_scenario_s"] = time.perf_counter() - t0
v_scenario.addSamples(xSample)
theta_scenario = v_scenario.modifySet()
timings["sel_scenario_s"] = v_scenario.info["timings"]["selection_s"]
vol_scenario, _ = tu.tube_volume(meanLevelSets, theta_scenario)
print(f"scenario: {N_scenario:,} trajectories in {timings['sim_scenario_s']:.2f} s, "
      f"selection {timings['sel_scenario_s'] * 1e3:.2f} ms, volume {vol_scenario:.4f}")


# =============================================================================
# DKW construction: simulate in chunks, equal per-slice allocation Delta_k = Delta / T
# =============================================================================
v_dkw.simulateSamples(simulate_trajectories, streams["cert_dkw"], chunk=CHUNK)
theta_dkw = v_dkw.modifySet()
info_dkw = v_dkw.info
timings["sim_dkw_s"] = info_dkw["timings"]["simulation_s"]
timings["score_dkw_s"] = info_dkw["timings"]["scoring_s"]
timings["sel_dkw_s"] = info_dkw["timings"]["selection_s"]
vol_dkw, _ = tu.tube_volume(meanLevelSets, theta_dkw)
M_joint = int(np.floor(N_dkw * Delta_emp))
print(f"DKW: {N_dkw:,} trajectories, simulation {timings['sim_dkw_s']:.1f} s, "
      f"scoring {timings['score_dkw_s']:.1f} s")
print(f"  equal allocation Delta_k={Delta_emp / T:g}: volume {vol_dkw:.4f}, "
      f"selection {timings['sel_dkw_s'] * 1e3:.1f} ms, "
      f"m_k={info_dkw['m_k'][0]} per slice, empirical violation "
      f"{info_dkw['empirical_violation_sum']:.6f} <= {Delta_emp}")
print(f"  (opt:levelSelectionDKW not used: exact DP needs {T * M_joint ** 2:.2e} ops at "
      f"M={M_joint:,})")


# =============================================================================
# Held-out evaluation
# =============================================================================
x_test = simulate_trajectories(N_TEST, streams["test"], dtype_out=np.float64)
S_test = tu.scores(meanLevelSets, x_test)

ev_scenario = tu.evaluate(meanLevelSets, theta_scenario, S=S_test)
ev_dkw = tu.evaluate(meanLevelSets, theta_dkw, S=S_test)
for lab, ev in (("scenario", ev_scenario), ("DKW", ev_dkw)):
    print(f"held-out {lab:>10}: accuracy {ev['traj_coverage']:.5f}, kappa {ev['kappa']}")


# =============================================================================
# Figure -- one row, four state projections
# =============================================================================
def plotInterval(center, radius, timestep, ax, color, dim=0, linewidth=1.5, zorder=2):
    ax.plot([timestep, timestep],
            [center[dim] - radius, center[dim] + radius],
            color, linewidth=linewidth, solid_capstyle='butt', zorder=zorder)


fig_height = 1.8
fig, axes = plt.subplots(1, 4, figsize=(fig_width, fig_height))
ax_r, ax_rdot, ax_theta, ax_thetadot = axes

panels = [
    (ax_r,        '$r$',            0, 4),
    (ax_rdot,     '$\\dot r$',      1, -2),
    (ax_theta,    '$\\alpha$',      2, 4),
    (ax_thetadot, '$\\dot\\alpha$', 3, -2),
]

for ax, ylabel, _, pad in panels:
    ax.set_xticks(np.arange(0, T + 1, 50))
    ax.set_xlabel('k')
    ax.set_ylabel(ylabel, labelpad=pad)
    ax.grid(True, linestyle=':', linewidth=0.5, alpha=0.7)

red_lw = 3.0
green_lw = 1.5
n_pts = min(100, x_test.shape[1])

for t in range(T):
    for ax, _, dim, _ in panels:
        ax.scatter(t * np.ones(n_pts), x_test[dim, :n_pts, t],
                   c='b', s=8, alpha=0.2, zorder=10)
        plotInterval(meanLevelSets[t].center, theta_scenario[t] + initZeroLevel, t, ax, 'r',
                     dim=dim, linewidth=red_lw, zorder=2)
        plotInterval(meanLevelSets[t].center, theta_dkw[t] + initZeroLevel, t, ax, 'g',
                     dim=dim, linewidth=green_lw, zorder=4)

fig.subplots_adjust(left=0.09, right=0.99, top=0.95, bottom=0.22, wspace=0.55)
fig.savefig(HERE / 'ballAndBeam.pdf', dpi=300, bbox_inches='tight')
print(f"wrote {HERE.relative_to(REPO) / 'ballAndBeam.pdf'}")
