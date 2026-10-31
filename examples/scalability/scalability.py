"""
Scalability: Compute Time of the Scenario and DKW Tubes.

Wall-clock time of modifySet for both constructions on an n-dimensional chain integrator
(x_i' = x_{i+1}, x_n' = 0, Euler at dT = 0.05), seed 42.

Disturbance:  x_0 ~ N(0.5 * ones(n), 0.01 I) and additive w_k ~ N(0, 0.001 I) at every step.

Candidate:  2-norm balls of radius 1 centred on the noise-free mean trajectory.

Defaults:  n = 4, T = 10, beta = 0.1, Delta = 0.1, epsilon = 0.1. Each run builds the candidate,
    draws the number of trajectories its construction requires and times modifySet alone.

Studies:  each varies one parameter and keeps the others at their defaults.
    Time horizon:     T in (5, 10, 20, 50, 100).
    Specification:    13 log-spaced values from 0.5 down to 0.01, used as Delta for the scenario
                      tube and as epsilon for the DKW tube.
    Dimension:        n in (2, 5, 10, 50, 100, 500, 1000).

Prints the time of every run. The figure has one log-scale panel per study, scenario in red
and DKW in green.

Writes scalability.pdf into this folder.

Run from the repository root:  MPLBACKEND=Agg python examples/scalability/scalability.py
"""
from pathlib import Path
import numpy as np
import scipy as sp
import matplotlib as mpl
import matplotlib.pyplot as plt
import time
import saverToolbox as saver

# Global rcParams (match other figure scripts).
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

np.random.seed(42)


# ---------------------------------------------------------------------------
# n-dimensional chain integrator: x_i' = x_{i+1}, x_n' = 0.
# Discretized with Euler at step dT.
# ---------------------------------------------------------------------------
def integrator_dynamics(n, dT=0.05):
    A_cont = np.diag(np.ones(n - 1), k=1)
    return np.eye(n) + dT * A_cont


def sample_trajectories(Ad, mu_x0, cov_x0, mu_w, cov_w, N, T):
    n = Ad.shape[0]
    x = np.zeros((n, N, T))
    x[:, :, 0] = sp.stats.multivariate_normal.rvs(
        mean=mu_x0, cov=cov_x0, size=N
    ).T
    for t in range(T - 1):
        w = sp.stats.multivariate_normal.rvs(
            mean=mu_w, cov=cov_w, size=N
        ).T
        x[:, :, t + 1] = Ad @ x[:, :, t] + w
    return x


def time_modify(method, samples):
    """Wall-clock time of modifySet() in seconds."""
    method.addSamples(samples)
    method.probability()
    t0 = time.perf_counter()
    method.modifySet()
    return time.perf_counter() - t0


def setup_system(n, T, level_radius=1.0):
    """Build dynamics, sampling stats, and level-set tube for an n-dim integrator."""
    Ad     = integrator_dynamics(n)
    mu_x0  = np.full(n, 0.5)
    cov_x0 = 0.01  * np.eye(n)
    mu_w   = np.zeros(n)
    cov_w  = 0.001 * np.eye(n)

    meanTraj = np.zeros((n, T))
    meanTraj[:, 0] = mu_x0
    for t in range(T - 1):
        meanTraj[:, t + 1] = Ad @ meanTraj[:, t]

    levelSets = [
        saver.levelSetFunction.norm(meanTraj[:, t], level_radius)
        for t in range(T)
    ]
    return Ad, mu_x0, cov_x0, mu_w, cov_w, levelSets


def run_scenario(n=4, T=10, beta=0.1, Delta=0.1, level_radius=1.0):
    Ad, mu_x0, cov_x0, mu_w, cov_w, levelSets = setup_system(n, T, level_radius)
    sc = saver.usingScenario(beta, Delta, levelSets, 'tube', T=T)
    xSC = sample_trajectories(Ad, mu_x0, cov_x0, mu_w, cov_w, sc.samplesRequired(), T)
    return time_modify(sc, xSC)


def run_dkw(n=4, T=10, beta=0.1, Delta=0.1, epsilon=0.1, level_radius=1.0):
    Ad, mu_x0, cov_x0, mu_w, cov_w, levelSets = setup_system(n, T, level_radius)
    dkw = saver.usingDKW(epsilon, beta, Delta, levelSets, 'tube', T=T)
    xDKW = sample_trajectories(Ad, mu_x0, cov_x0, mu_w, cov_w, dkw.samplesRequired(), T)
    return time_modify(dkw, xDKW)


# ---------------------------------------------------------------------------
# Study 1: compute time vs time horizon T (fixed n, beta, Delta, epsilon).
# ---------------------------------------------------------------------------
T_vals = [5, 10, 20, 50, 100]
sc_T, dkw_T = [], []
for T in T_vals:
    s = run_scenario(n=4, T=T)
    d = run_dkw(n=4, T=T)
    sc_T.append(s)
    dkw_T.append(d)
    print(f"[Study 1] T={T:4d}: scenario={s:.3f}s, DKW={d:.3f}s")


# ---------------------------------------------------------------------------
# Study 2: compute time vs each method's specification parameter.
#   - Scenario: vary Delta (violation probability bound).
#   - DKW: vary epsilon (DKW additive error).
# ---------------------------------------------------------------------------
prob_param_vals = list(np.logspace(np.log10(0.5), np.log10(0.01), 13))

sc_delta = []
for D in prob_param_vals:
    s = run_scenario(n=4, T=10, Delta=D)
    sc_delta.append(s)
    print(f"[Study 2 Scenario] Delta={D:.3f}: {s:.3f}s")

dkw_eps = []
for e in prob_param_vals:
    d = run_dkw(n=4, T=10, epsilon=e)
    dkw_eps.append(d)
    print(f"[Study 2 DKW] epsilon={e:.3f}: {d:.3f}s")


# ---------------------------------------------------------------------------
# Study 3: compute time vs system dimension n (up to 1000).
# ---------------------------------------------------------------------------
n_vals = [2, 5, 10, 50, 100, 500, 1000]
sc_n, dkw_n = [], []
for n in n_vals:
    s = run_scenario(n=n, T=10)
    d = run_dkw(n=n, T=10)
    sc_n.append(s)
    dkw_n.append(d)
    print(f"[Study 3] n={n:4d}: scenario={s:.3f}s, DKW={d:.3f}s")


# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------
fig_width  = 390 / 72.27
fig_height = 1.8

fig, (ax_T, ax_p, ax_n) = plt.subplots(1, 3, figsize=(fig_width, fig_height))

red_kw   = dict(color='r', marker='o', markersize=3, linewidth=1.5)
green_kw = dict(color='g', marker='s', markersize=3, linewidth=1.5)

# --- Study 1: T ---
ax_T.plot(T_vals, sc_T,  label='Scenario', **red_kw)
ax_T.plot(T_vals, dkw_T, label='DKW',      **green_kw)
ax_T.set_xlabel('Time Horizon, $T$')
ax_T.set_ylabel('Compute Time (s)')
ax_T.set_yscale('log')
ax_T.grid(True, linestyle=':', linewidth=0.5, alpha=0.7, which='both')
ax_T.legend(fontsize=7)

# --- Study 2: specification parameter ---
# Both methods sweep the same numeric range, so share a single bottom axis
# (Scenario uses it as Delta, DKW uses it as epsilon). Inverted so stricter
# specs (smaller values) sit on the right.
ax_p.plot(prob_param_vals, sc_delta, label=r'Scenario', **red_kw)
ax_p.plot(prob_param_vals, dkw_eps,  label=r'DKW', **green_kw)
ax_p.set_xlabel(r'$\Delta$ for Scenario, $\varepsilon$ for DKW')
ax_p.set_xscale('log')
ax_p.set_yscale('log')
ax_p.invert_xaxis()
ax_p.grid(True, linestyle=':', linewidth=0.5, alpha=0.7, which='both')
ax_p.legend(fontsize=7)

# --- Study 3: dimension ---
ax_n.plot(n_vals, sc_n,  label='Scenario', **red_kw)
ax_n.plot(n_vals, dkw_n, label='DKW',      **green_kw)
ax_n.set_xscale('log')
ax_n.set_yscale('log')
ax_n.set_xlabel('System Dimension, $n$')
ax_n.grid(True, linestyle=':', linewidth=0.5, alpha=0.7, which='both')
ax_n.legend(fontsize=7)

fig.subplots_adjust(left=0.11, right=0.99, top=0.95, bottom=0.22, wspace=0.55)
plt.show()
fig.savefig(Path(__file__).resolve().parent / 'scalability.pdf', dpi=300, bbox_inches='tight')
