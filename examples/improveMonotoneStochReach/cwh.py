"""
Stochastic Mixed-Monotonicity: CWH Relative Motion -- manuscript Section 5.4.1, Fig. 7.

The Clohessy-Wiltshire-Hill system of Section 6.A of arXiv:2407.03984, which refers to Lesser, Oishi
and Erwin (CDC 2013) for its numerical values. This script's own choices are a 300 kg deputy with the
chief in GEO (R0 = 42164 km), 4 states, ZOH discretization at Ts = 20 s and an LQR controller with
Q = diag(1, 1, 10, 10) and R = diag(10, 10). T = 6 time slices (5 steps) and seed 99.

Disturbance:  x_0 ~ N((10, -5, 0, 0), diag(0.5, 0.5, 0.01, 0.01)) and additive
    w_k ~ N(0, diag(0.1, 0.1, 0.01, 0.01)) at every step.

Candidate:  the mixed-monotone interval tube (Eq. 19 and Algorithm 1 of arXiv:2407.03984).
    Initial and disturbance intervals are per-component Gaussian quantiles with
    delta_per = 1 - (1 - 0.05)^(1/4), so each box holds probability 0.95. The intervals are
    propagated by the mixed-monotone decomposition and the per-slice bounds by
    delta_{k+1} = 1 - (1 - 2 delta_k)(1 - delta_w), delta_w = 0.05. The script prints the
    per-slice bounds 1 - delta_k and the cumulative bound 1 - sum(delta_k) by Boole's inequality.

Accuracy:  both constructions certify 0.95 at confidence 0.99.
    Scenario, Delta = 0.05:                   336 trajectories.
    DKW, Delta_emp = 0.04, epsilon = 0.01:    1,276,214 trajectories (1 - 0.04 - 0.01 = 0.95).

Volume:  the cumulative tube volume is the sum over slices of the box volume at the certified
    level; it is printed for the mixed-monotone candidate (theta = 0), the scenario tube and the
    DKW tube, together with the per-slice theta of each.

cwhMonotone.pdf replicates Fig. 2 of arXiv:2407.03984: the four state intervals over 200 of 500
simulated trajectories, and the bound 1 - delta_k. cwhRecertified.pdf overlays the
mixed-monotone (black), scenario (red) and DKW (green) intervals on 100 scenario trajectories.

Writes cwhMonotone.pdf and cwhRecertified.pdf into this folder.

Run from the repository root:  MPLBACKEND=Agg python examples/improveMonotoneStochReach/cwh.py
"""
import numpy as np
import scipy.linalg
import matplotlib as mpl
import matplotlib.pyplot as plt
import time
import saverToolbox as saver
import saverToolbox.tubeUtils as tu
from pathlib import Path

HERE = Path(__file__).resolve().parent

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
    'text.usetex': True,
    'pgf.rcfonts': False,
})

fig_width = 390 / 72.27          # ~5.4in

np.random.seed(seed=99)

# =============================================================================
# CWH System Setup (Section 6.A of arXiv:2407.03984)
# =============================================================================
# States: [x, y, x_dot, y_dot] (4D)
# Continuous dynamics: x_dd - 3w^2*x - 2w*y_d = F_x/m
#                      y_dd + 2w*x_d           = F_y/m

mu_grav = 3.986e14       # m^3/s^2
R0 = 42164e3             # m (GEO orbit)
omega = np.sqrt(mu_grav / R0**3)  # orbital rate

# Continuous-time A and B matrices
Ac = np.array([
    [0,      0,      1,        0],
    [0,      0,      0,        1],
    [3*omega**2, 0,  0,    2*omega],
    [0,      0,  -2*omega,    0]
])
Bc = np.array([
    [0, 0],
    [0, 0],
    [1, 0],
    [0, 1]
]) / 300.0  # m_d = 300 kg

# Discretize with ZOH at Ts = 20s
Ts = 20.0
n = 4
m = 2

# Matrix exponential for ZOH discretization
M_top = np.hstack([Ac, Bc])
M_bot = np.zeros((m, n + m))
M = np.vstack([M_top, M_bot]) * Ts
eM = scipy.linalg.expm(M)
Ad = eM[:n, :n]
Bd = eM[:n, n:]

# LQR controller: Q = diag(1,1,10,10), R = diag(10,10)
Q_lqr = np.diag([1.0, 1.0, 10.0, 10.0])
R_lqr = np.diag([10.0, 10.0])
P_lqr = scipy.linalg.solve_discrete_are(Ad, Bd, Q_lqr, R_lqr)
K_lqr = np.linalg.solve(R_lqr + Bd.T @ P_lqr @ Bd, Bd.T @ P_lqr @ Ad)

# Closed-loop dynamics: x_{k+1} = A_hat * x_k + G * w_k
A_hat = Ad - Bd @ K_lqr
G = np.eye(n)  # disturbance enters additively

# =============================================================================
# Stochastic parameters
# =============================================================================
mu_x0 = np.array([10.0, -5.0, 0.0, 0.0])
Sigma_x0 = np.diag([0.5, 0.5, 0.01, 0.01])
mu_w = np.zeros(n)
Sigma_w = np.diag([0.1, 0.1, 0.01, 0.01])

T = 6  # N=5 steps + initial = 6 time points (0,1,...,5)

# =============================================================================
# Mixed-Monotone Decomposition (Eq. 19 of arXiv:2407.03984)
# =============================================================================
A_pos = np.maximum(A_hat, 0)
A_neg = np.minimum(A_hat, 0)
G_pos = np.maximum(G, 0)
G_neg = np.minimum(G, 0)


def monotone_lower(x_lo, x_hi, w_lo, w_hi):
    return A_pos @ x_lo + A_neg @ x_hi + G_pos @ w_lo + G_neg @ w_hi


def monotone_upper(x_lo, x_hi, w_lo, w_hi):
    return A_pos @ x_hi + A_neg @ x_lo + G_pos @ w_hi + G_neg @ w_lo


# =============================================================================
# Compute intervals from Gaussian quantiles (Algorithm 1 of arXiv:2407.03984)
# =============================================================================
delta_0 = 0.05  # 1 - delta_0 = 0.95 initial probability

# Per-component quantile for product of independent intervals
# P(x in [lo, hi]) >= 1 - delta per component => combined >= (1 - delta_per)^p
# We want (1 - delta_per)^p >= 1 - delta_0 => delta_per = 1 - (1-delta_0)^(1/p)
delta_per_x0 = 1 - (1 - delta_0) ** (1.0 / n)
delta_per_w = 1 - (1 - delta_0) ** (1.0 / n)

from scipy.stats import norm as sp_norm

# Initial state intervals
x0_lo = mu_x0 + np.sqrt(np.diag(Sigma_x0)) * sp_norm.ppf(delta_per_x0 / 2)
x0_hi = mu_x0 + np.sqrt(np.diag(Sigma_x0)) * sp_norm.ppf(1 - delta_per_x0 / 2)

# Disturbance intervals
w_lo = mu_w + np.sqrt(np.diag(Sigma_w)) * sp_norm.ppf(delta_per_w / 2)
w_hi = mu_w + np.sqrt(np.diag(Sigma_w)) * sp_norm.ppf(1 - delta_per_w / 2)

# Propagate intervals and probability bounds (Algorithm 1 of arXiv:2407.03984)
x_lo_traj = np.zeros((n, T))
x_hi_traj = np.zeros((n, T))
delta_traj = np.zeros(T)

x_lo_traj[:, 0] = x0_lo
x_hi_traj[:, 0] = x0_hi
delta_traj[0] = delta_0

delta_w = delta_0  # same confidence for disturbance intervals

for k in range(T - 1):
    x_lo_traj[:, k + 1] = monotone_lower(x_lo_traj[:, k], x_hi_traj[:, k], w_lo, w_hi)
    x_hi_traj[:, k + 1] = monotone_upper(x_lo_traj[:, k], x_hi_traj[:, k], w_lo, w_hi)
    delta_traj[k + 1] = 1 - (1 - 2 * delta_traj[k]) * (1 - delta_w)

prob_bounds = np.maximum(1 - delta_traj, 0)
print("Mixed-monotone probability bounds (1 - delta_k):", prob_bounds)
# Cumulative probability via Boole's inequality: 1 - sum(delta_k)
cum_prob = max(1 - np.sum(np.maximum(delta_traj, 0)), 0)
print(f"Cumulative probability 1 - Delta (monotone, Boole's): {cum_prob:.6f}")

# =============================================================================
# Simulate trajectories for plotting
# =============================================================================
def simulate_cwh(N_samples):
    """Simulate N_samples trajectories of the closed-loop CWH system."""
    xTraj = np.zeros((n, N_samples, T))
    # Sample initial conditions
    x_init = np.random.multivariate_normal(mu_x0, Sigma_x0, N_samples)  # (N_samples, n)
    xTraj[:, :, 0] = x_init.T
    for k in range(T - 1):
        X_k = xTraj[:, :, k]  # (n, N_samples)
        W_k = np.random.multivariate_normal(mu_w, Sigma_w, N_samples).T  # (n, N_samples)
        xTraj[:, :, k + 1] = A_hat @ X_k + G @ W_k
    return xTraj

N_sim = 500
xTraj_sim = simulate_cwh(N_sim)

# =============================================================================
# cwhMonotone.pdf: replicate Fig. 2 of arXiv:2407.03984
# =============================================================================
fig_monotone, axes_monotone = plt.subplots(1, 5, figsize=(fig_width * 5/4, fig_width * (1/5)),
                                          constrained_layout=True)
time_steps = np.arange(T)  # time step k
cap = 0.15

monotone_panels = [
    (axes_monotone[0], 0, '$x_1$ (m)'),
    (axes_monotone[1], 1, '$x_2$ (m)'),
    (axes_monotone[2], 2, '$\\dot{x}_1$ (m/s)'),
    (axes_monotone[3], 3, '$\\dot{x}_2$ (m/s)'),
]
for ax, si, ylabel in monotone_panels:
    for i in range(min(N_sim, 200)):
        ax.plot(time_steps, xTraj_sim[si, i, :], 'b-', alpha=0.05, linewidth=0.5)
    for k in range(T):
        t_k = k
        ax.plot([t_k, t_k], [x_lo_traj[si, k], x_hi_traj[si, k]], 'k-', linewidth=1.0)
        ax.plot([t_k - cap, t_k + cap], [x_lo_traj[si, k], x_lo_traj[si, k]], 'k-', linewidth=1.0)
        ax.plot([t_k - cap, t_k + cap], [x_hi_traj[si, k], x_hi_traj[si, k]], 'k-', linewidth=1.0)
    ax.set_xlabel('$k$')
    ax.set_ylabel(ylabel)

# Subplot 5: Probability bound 1 - delta_k (clamped to 0)
ax = axes_monotone[4]
ax.step(time_steps, prob_bounds, 'k-', where='mid', linewidth=1.0)
ax.set_xlabel('$k$')
ax.set_ylabel('$1 - \\delta_k$')
ax.set_ylim([-0.05, 1.05])

fig_monotone.savefig(HERE / 'cwhMonotone.pdf', dpi=300)
plt.show()

# =============================================================================
# Certify the mixed-monotone tube with the scenario and DKW constructions
# =============================================================================
# Convert mixed-monotone intervals to interval level set functions
monotoneLevelSets = []
for k in range(T):
    monotoneLevelSets.append(saver.levelSetFunction.interval(x_lo_traj[:, k], x_hi_traj[:, k]))

# SaVer parameters
beta = 0.01
Delta = 0.05
epsilon = 0.01

v1Scenario = saver.usingScenario(beta, Delta, monotoneLevelSets, 'tube', T=T)
# DKW certifies max(0, 1 - Delta_dkw - epsilon); Delta_dkw = Delta - epsilon keeps it at 1 - Delta = 0.95
Delta_dkw = round(Delta - epsilon, 12)
v1DKW = saver.usingDKW(epsilon, beta, Delta_dkw, monotoneLevelSets, 'tube', T=T)

xSample = simulate_cwh(v1Scenario.samplesRequired())
xSample2 = simulate_cwh(v1DKW.samplesRequired())

v1Scenario.addSamples(xSample)
v1Scenario.probability()
t_start_1 = time.time()
v1Scenario.modifySet()
print(f"modifySet (v1Scenario) took {(time.time() - t_start_1) * 1e3:.3f} ms")
v1Scenario.probability()

v1DKW.addSamples(xSample2)
v1DKW.probability()
t_start_2 = time.time()
v1DKW.modifySet()
print(f"modifySet (v1DKW) took {(time.time() - t_start_2) * 1e3:.3f} ms")
v1DKW.probability()

# Diagnostics: print theta and per-dimension changes
print("\n--- Theta values ---")
for k in range(T):
    h = monotoneLevelSets[k].half_extents
    print(f"  k={k}: theta_scen={v1Scenario.theta[k]:+.6f}, theta_dkw={v1DKW.theta[k]:+.6f}, "
          f"half_extents={h}")

# Cumulative tube volumes: the mixed-monotone intervals are the candidate itself (theta = 0)
v1Scenario_vol, _ = tu.tube_volume(monotoneLevelSets, v1Scenario.theta)
v1DKW_vol, _ = tu.tube_volume(monotoneLevelSets, v1DKW.theta)
monotone_vol, _ = tu.tube_volume(monotoneLevelSets, np.zeros(T))
print(f"\nCumulative tube volume (Monotone):  {monotone_vol:.6e}")
print(f"Cumulative tube volume (Scenario):  {v1Scenario_vol:.6e}")
print(f"Cumulative tube volume (DKW):       {v1DKW_vol:.6e}")

# cwhRecertified.pdf: single row — x1, x2, x1dot, x2dot with both methods overlaid
fig_recertified, axes_recertified = plt.subplots(1, 4, figsize=(fig_width, fig_width * (1/5)),
                                                constrained_layout=True)

recertified_panels = [
    (axes_recertified[0], 0, '$x_1$ (m)'),
    (axes_recertified[1], 1, '$x_2$ (m)'),
    (axes_recertified[2], 2, '$\\dot{x}_1$ (m/s)'),
    (axes_recertified[3], 3, '$\\dot{x}_2$ (m/s)'),
]

for ax, si, ylabel in recertified_panels:
    # Sample trajectories (use scenario samples)
    n_plot = min(100, xSample.shape[1])
    for i in range(n_plot):
        ax.plot(time_steps, xSample[si, i, :], 'b-', alpha=0.05, linewidth=0.5)

    for k in range(T):
        lsf = monotoneLevelSets[k]
        t_k = k
        lo_mono = lsf.center[si] - lsf.half_extents[si]
        hi_mono = lsf.center[si] + lsf.half_extents[si]
        # Monotone interval (black, thickest)
        ax.plot([t_k, t_k], [lo_mono, hi_mono], 'k-', linewidth=2.0)
        ax.plot([t_k - cap, t_k + cap], [lo_mono, lo_mono], 'k-', linewidth=2.0)
        ax.plot([t_k - cap, t_k + cap], [hi_mono, hi_mono], 'k-', linewidth=2.0)
        # Scenario improved interval (red, medium)
        theta_s = v1Scenario.theta[k]
        lo_s = lsf.center[si] - max(lsf.half_extents[si] + theta_s, 0)
        hi_s = lsf.center[si] + max(lsf.half_extents[si] + theta_s, 0)
        ax.plot([t_k, t_k], [lo_s, hi_s], 'r-', linewidth=1.5)
        ax.plot([t_k - cap, t_k + cap], [lo_s, lo_s], 'r-', linewidth=1.5)
        ax.plot([t_k - cap, t_k + cap], [hi_s, hi_s], 'r-', linewidth=1.5)
        # DKW improved interval (green, thinnest)
        theta_d = v1DKW.theta[k]
        lo_d = lsf.center[si] - max(lsf.half_extents[si] + theta_d, 0)
        hi_d = lsf.center[si] + max(lsf.half_extents[si] + theta_d, 0)
        ax.plot([t_k, t_k], [lo_d, hi_d], 'g-', linewidth=1.0)
        ax.plot([t_k - cap, t_k + cap], [lo_d, lo_d], 'g-', linewidth=1.0)
        ax.plot([t_k - cap, t_k + cap], [hi_d, hi_d], 'g-', linewidth=1.0)

    ax.set_xlabel('$k$')
    ax.set_ylabel(ylabel)

plt.show()
fig_recertified.savefig(HERE / 'cwhRecertified.pdf', dpi=300)
