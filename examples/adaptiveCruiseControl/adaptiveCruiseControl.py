"""
Closed-Loop Neural Network Controller: Adaptive Cruise Control.

The six-state adaptive cruise control system (lead and ego position, velocity and acceleration)
with the neural network controller modifiedController2.txt, T = 50 time slices, dT = 0.1 with
10 Euler substeps and seed 99, certified with a ball candidate.

Disturbance:  x_0 ~ N((90.5, 10.5, 30.1, 30.1, 0.005, 0.005),
    diag(1.0, 1.0, 0.04, 0.04, 0.0001, 0.0001)) and additive process noise
    w_k ~ N(0, diag(1e-4, 1e-4, 1e-3, 1e-3, 1e-4, 1e-4)) at every step.

Candidate:  2-norm balls of radius 2 centred on the per-slice mean of 50 initialization
    trajectories, simulated before the certification trajectories.

Accuracy:  confidence 0.9 for both constructions.
    Scenario, Delta = 0.01:                  8,275 trajectories, accuracy 0.99.
    DKW, Delta_emp = 0.01, epsilon = 0.1:    863,470 trajectories, accuracy 0.89
                                             (1 - 0.01 - 0.1).

Volume:  the total tube volume is the sum over slices of the 6-D ball volume at the certified
    level.

Prints the controller architecture, the modifySet time and the total tube volume of each tube.
The figure shows the per-slice intervals of x_3 to x_6 over 100 scenario trajectories, scenario
in red and DKW in green.

Writes adaptiveCruiseControl.pdf into this folder.

Run from the repository root (the controller weights are loaded by a path relative to it):
    MPLBACKEND=Agg python examples/adaptiveCruiseControl/adaptiveCruiseControl.py
"""
import numpy as np
import scipy as sp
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
    'text.usetex': True,         # match pdflatex fonts
    'pgf.rcfonts': False,
})

np.random.seed(seed=99)

import torch

# Set up adaptive cruise control system:
# States: x1 = position lead, x2 = position ego,
#         x3 = velocity lead (v1), x4 = velocity ego (v2),
#         x5 = acceleration lead, x6 = acceleration ego

def acc_dynamics_vectorized(X, U):
    """Vectorized dynamics: X is (N, 6), U is (N,). Returns (N, 6)."""
    dxdt = np.zeros_like(X)
    dxdt[:, 0] = X[:, 2]
    dxdt[:, 1] = X[:, 3]
    dxdt[:, 2] = X[:, 4]
    dxdt[:, 3] = X[:, 5]
    dxdt[:, 4] = -2 * X[:, 4] - 4 - 0.0001 * X[:, 2]**2
    dxdt[:, 5] = -2 * X[:, 5] + 2 * U - 0.0001 * X[:, 3]**2
    return dxdt

# Setup discretization and load the neural network controller:
dT = 0.1
model = saver.utils.MatlabNN("./examples/adaptiveCruiseControl/modifiedController2.txt", offset=0.0, scale_factor=1.0, output_relu=True)
num_layers = len(model.layer_sizes) - 1
num_neurons = sum(model.layer_sizes[1:-1])
print(f"Cruise control controller - Layers: {num_layers}, Cumulative hidden neurons: {num_neurons}, Architecture: {model.layer_sizes}")

# Setup problem parameters:
T = 50
# Initial conditions from simulation script (normal distributions):
mu_x0 = np.array([90.5, 10.5, 30.1, 30.1, 0.005, 0.005])
cov_x0 = np.diag([1.0, 1.0, 0.04, 0.04, 0.0001, 0.0001])
mu_w = np.zeros(6)
cov_w = np.diag([1e-4, 1e-4, 1e-3, 1e-3, 1e-4, 1e-4])  # per-step process noise

def simulate_trajectories(N_samples):
    """Simulate N_samples trajectories over T steps using Euler with sub-stepping.
    Returns xTraj of shape (6, N_samples, T)."""
    x_init = sp.stats.multivariate_normal.rvs(mean=mu_x0, cov=cov_x0, size=N_samples)
    xTraj = np.zeros((6, N_samples, T))
    xTraj[:, :, 0] = x_init.T
    N_sub = 10
    dt_sub = dT / N_sub
    for t in range(T - 1):
        X_curr = xTraj[:, :, t].T  # (N_samples, 6)
        X_tensor = torch.tensor(X_curr, dtype=torch.float32)
        U = model(X_tensor).detach().numpy().flatten()
        X_sub = X_curr.copy()
        for _ in range(N_sub):
            X_sub = X_sub + acc_dynamics_vectorized(X_sub, U) * dt_sub
        W = sp.stats.multivariate_normal.rvs(mean=mu_w, cov=cov_w, size=N_samples)
        xTraj[:, :, t + 1] = (X_sub + W).T
    return xTraj

N_init = 50
xTraj = simulate_trajectories(N_init)

# Compute empirical mean trajectory and build norm ball level sets:
meanState = np.mean(xTraj, axis=1)  # (6, T)
initZeroLevel = 2.0

meanLevelSets = []
for t in range(T):
    meanLevelSets += [saver.levelSetFunction.norm(meanState[:, t], initZeroLevel)]


# Set up the scenario and DKW certifiers, which determine how many samples each needs for the
# desired error, confidence and probability of satisfaction with a norm-ball:

beta = 0.1
Delta = 0.01
epsilon = 0.1
v1Scenario = saver.usingScenario(beta, Delta, meanLevelSets, 'tube', T=T)
v1DKW = saver.usingDKW(epsilon, beta, Delta, meanLevelSets, 'tube', T=T)

xSample = simulate_trajectories(v1Scenario.samplesRequired())
xSample2 = simulate_trajectories(v1DKW.samplesRequired())

v1Scenario.addSamples(xSample)
v1Scenario.probability()
t_start_1 = time.time()
v1Scenario.modifySet()
print(f"modifySet (v1Scenario) took {time.time() - t_start_1:.4f} s")
v1Scenario.probability()


v1DKW.addSamples(xSample2)
v1DKW.probability()
t_start_2 = time.time()
v1DKW.modifySet()
print(f"modifySet (v1DKW) took {time.time() - t_start_2:.4f} s")
v1DKW.probability()

# Total tube volumes: sum over time steps of the 6-D 2-norm ball volume at the certified level
v1Scenario_vol, _ = tu.tube_volume(meanLevelSets, v1Scenario.theta)
v1DKW_vol, _ = tu.tube_volume(meanLevelSets, v1DKW.theta)
print(f"Total tube volume (v1Scenario): {v1Scenario_vol:.6e}")
print(f"Total tube volume (v1DKW): {v1DKW_vol:.6e}")


def plotInterval(center, radius, timestep, ax, color, dim=0, linewidth=1.5, zorder=2):
    ax.plot([timestep, timestep],
            [center[dim] - radius, center[dim] + radius],
            color, linewidth=linewidth, solid_capstyle='butt', zorder=zorder)


fig_width = 390 / 72.27
fig_height = 1.8

fig, axes = plt.subplots(1, 4, figsize=(fig_width, fig_height))
ax_x3, ax_x4, ax_x5, ax_x6 = axes

panels = [
    (ax_x3, '$x_3$', 2),
    (ax_x4, '$x_4$', 3),
    (ax_x5, '$x_5$', 4),
    (ax_x6, '$x_6$', 5),
]

for ax, ylabel, _ in panels:
    ax.set_xticks(np.arange(0, T + 1, 10))
    ax.set_xlabel('k')
    ax.set_ylabel(ylabel, labelpad=4)
    ax.grid(True, linestyle=':', linewidth=0.5, alpha=0.7)

red_lw = 2.0
green_lw = 3.0

n_pts = min(100, xSample.shape[1])

for t in range(T):
    for ax, _, dim in panels:
        ax.scatter(t * np.ones(n_pts), xSample[dim, :n_pts, t],
                   c='b', s=8, alpha=0.05, zorder=10)
        plotInterval(v1Scenario.levelSetFunction[t].center, v1Scenario.theta[t] + initZeroLevel, t, ax, 'r', dim=dim, linewidth=red_lw,   zorder=2)
        plotInterval(v1DKW.levelSetFunction[t].center,      v1DKW.theta[t]      + initZeroLevel, t, ax, 'g', dim=dim, linewidth=green_lw, zorder=4)

fig.subplots_adjust(left=0.09, right=0.99, top=0.95, bottom=0.22, wspace=0.55)
plt.show()
fig.savefig(HERE / 'adaptiveCruiseControl.pdf', dpi=300, bbox_inches='tight')
