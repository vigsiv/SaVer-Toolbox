"""
Closed-Loop Neural Network Controller: Quadrotor.

The 18-state quadrotor (position, body velocity, attitude quaternion, body rates, four
integrator states and a time state) with the neural network controller trialController3.txt,
T = 11 time slices, dT = 1.0 with 100 Euler substeps and seed 99, certified with a ball
candidate.

Disturbance:  only nine states are random (pn, pe, h, u, v, w, p, q, r). Their initial values are
    uniform on [mu, mu + 0.01] with mu = (-1, -1, 9, -1, -1, -1, -1, -1, -1); the quaternion
    starts at (0, 0, 0, 1) and the integrator and time states at 0. The process noise on the same
    nine states is Gaussian with variance 1e-2 at every step.

Candidate:  2-norm balls of radius 20 centred on the per-slice mean of 50 initialization
    trajectories, simulated before the certification trajectories.

Accuracy:  confidence 0.99 for both constructions.
    Scenario, Delta = 0.001:                  24,688 trajectories, accuracy 0.999.
    DKW, Delta_emp = 0.001, epsilon = 0.05:   186,249 trajectories, accuracy 0.949
                                              (1 - 0.001 - 0.05).

Volume:  the total tube volume is the sum over slices of the 18-D ball volume at the certified
    level.

Prints the controller architecture, the modifySet time and the total tube volume of each tube.
The figure shows h against k and the (pn, pe) projection of the scenario tube (red) and the DKW
tube (green), each over 100 of its own certification trajectories.

Writes quadrotor.pdf into this folder.

Run from the repository root (the controller weights are loaded by a path relative to it):
    MPLBACKEND=Agg python examples/quadrotor/quadrotor.py
"""
import numpy as np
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

# Set up quadrotor system:
# States (18): pn, pe, h, u, v, w, q0, q1, q2, q3, p, q, r, pI, qI, rI, hI, time
# x(18) = time integrator (dxdt = 1)

def quadrotor_dynamics_vectorized(X, U):
    """Vectorized dynamics: X is (N, 18), U is (N,). Returns (N, 18)."""
    dxdt = np.zeros_like(X)

    pn = X[:, 0];  pe = X[:, 1];  h  = X[:, 2]
    u  = X[:, 3];  v  = X[:, 4];  w  = X[:, 5]
    q0 = X[:, 6];  q1 = X[:, 7];  q2 = X[:, 8];  q3 = X[:, 9]
    p  = X[:, 10]; q  = X[:, 11]; r  = X[:, 12]
    pI = X[:, 13]; qI = X[:, 14]; rI = X[:, 15]; hI = X[:, 16]

    dxdt[:, 0]  = 2*u*(q0**2 + q1**2 - 0.5) - 2*v*(q0*q3 - q1*q2) + 2*w*(q0*q2 + q1*q3)
    dxdt[:, 1]  = 2*v*(q0**2 + q2**2 - 0.5) + 2*u*(q0*q3 + q1*q2) - 2*w*(q0*q1 - q2*q3)
    dxdt[:, 2]  = 2*w*(q0**2 + q3**2 - 0.5) - 2*u*(q0*q2 - q1*q3) + 2*v*(q0*q1 + q2*q3)
    dxdt[:, 3]  = r*v - q*w - 11.62*(q0*q2 - q1*q3)
    dxdt[:, 4]  = p*w - r*u + 11.62*(q0*q1 + q2*q3)
    dxdt[:, 5]  = q*u - p*v + U + 11.62*(q0**2 + q3**2 - 0.5)
    dxdt[:, 6]  = -0.5*q1*p - 0.5*q2*q - 0.5*q3*r
    dxdt[:, 7]  = 0.5*q0*p - 0.5*q3*q + 0.5*q2*r
    dxdt[:, 8]  = 0.5*q3*p + 0.5*q0*q - 0.5*q1*r
    dxdt[:, 9]  = 0.5*q1*q - 0.5*q2*p + 0.5*q0*r
    dxdt[:, 10] = (-40.00063258437631*pI - 2.8283979829540325*p) - 1.133407423682400*q*r
    dxdt[:, 11] = (-39.99980452524146*qI - 2.8283752541008109*q) + 1.132078179613602*p*r
    dxdt[:, 12] = (-39.99978909742505*rI - 2.8284134223281210*r) - 0.004695219977601*p*q
    dxdt[:, 13] = p   # pI_ = p - pr, pr=0
    dxdt[:, 14] = q   # qI_ = q - qr, qr=0
    dxdt[:, 15] = r   # rI_ = r - rr, rr=0
    dxdt[:, 16] = h   # hI_ = h - hr, hr=0
    dxdt[:, 17] = 1.0  # time integrator

    return dxdt

# Setup discretization and load the neural network controller:
dT = 1.0
model = saver.utils.MatlabNN("./examples/quadrotor/trialController3.txt", offset=100.0, scale_factor=1.0, output_relu=True)
num_layers = len(model.layer_sizes) - 1
num_neurons = sum(model.layer_sizes[1:-1])
print(f"Quadrotor controller - Layers: {num_layers}, Cumulative hidden neurons: {num_neurons}, Architecture: {model.layer_sizes}")

# Setup problem parameters:
T = 11  # Duration=10, Ts=1 => 10 steps + initial = 11
# Initial conditions: the nine random states are uniform on [mu, mu + radius], with
# mu = -1 for pn, pe, u, v, w, p, q, r and mu = 9 for h.
# Fixed states: q0=0, q1=0, q2=0, q3=1, pI=qI=rI=hI=0, time=0
radius = 0.01
random_indices = [0, 1, 2, 3, 4, 5, 10, 11, 12]  # states with randomness

mu_x0 = np.array([-1.0, -1.0, 9.0, -1.0, -1.0, -1.0,
                    0.0,  0.0, 0.0,  1.0,
                   -1.0, -1.0, -1.0,
                    0.0,  0.0, 0.0, 0.0, 0.0])
cov_w_diag = np.zeros(18)
cov_w_diag[random_indices] = 1e-2  # process noise on random states only

def simulate_trajectories(N_samples):
    """Simulate N_samples trajectories over T steps using Euler with sub-stepping.
    Returns xTraj of shape (18, N_samples, T)."""
    # Sample initial conditions: randomize only the random states
    x_init = np.tile(mu_x0, (N_samples, 1))  # (N_samples, 18)
    for idx in random_indices:
        x_init[:, idx] = mu_x0[idx] + radius * np.random.rand(N_samples)

    xTraj = np.zeros((18, N_samples, T))
    xTraj[:, :, 0] = x_init.T
    N_sub = 100
    dt_sub = dT / N_sub
    for t in range(T - 1):
        X_curr = xTraj[:, :, t].T  # (N_samples, 18)
        X_tensor = torch.tensor(X_curr, dtype=torch.float32)
        U = model(X_tensor).detach().numpy().flatten()
        X_sub = X_curr.copy()
        for _ in range(N_sub):
            X_sub = X_sub + quadrotor_dynamics_vectorized(X_sub, U) * dt_sub
        W = np.zeros((N_samples, 18))
        for idx in random_indices:
            W[:, idx] = np.random.normal(0, np.sqrt(cov_w_diag[idx]), N_samples)
        xTraj[:, :, t + 1] = (X_sub + W).T
    return xTraj

N_init = 50
xTraj = simulate_trajectories(N_init)

# Compute empirical mean trajectory and build norm ball level sets:
meanState = np.mean(xTraj, axis=1)  # (18, T)
initZeroLevel = 20.0

meanLevelSets = []
for t in range(T):
    meanLevelSets += [saver.levelSetFunction.norm(meanState[:, t], initZeroLevel)]


# Set up the scenario and DKW certifiers, which determine how many samples each needs for the
# desired error, confidence and probability of satisfaction with a norm-ball:

beta = 0.01
Delta = 0.001
epsilon = 0.05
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

# Total tube volumes: sum over time steps of the 18-D 2-norm ball volume at the certified level
v1Scenario_vol, _ = tu.tube_volume(meanLevelSets, v1Scenario.theta)
v1DKW_vol, _ = tu.tube_volume(meanLevelSets, v1DKW.theta)
print(f"Total tube volume (v1Scenario): {v1Scenario_vol:.6e}")
print(f"Total tube volume (v1DKW): {v1DKW_vol:.6e}")


def plotCircle(center, radius, timestep, ax, color):
    theta = np.linspace(0, 2 * np.pi, 100)
    x = center[0] + radius * np.cos(theta)
    y = center[1] + radius * np.sin(theta)
    z = timestep * np.ones_like(theta)
    ax.plot(z, x, y, color)

fig_width = 390 / 72.27
fig_height = 1.5

fig = plt.figure(figsize=(fig_width, fig_height))

# ax1/ax2 view the (k, pn, h) points along pn, so they show h against k.
# ax3/ax4 view the (k, pn, pe) points along k, so they show (pn, pe).

ax1 = fig.add_axes([-.25, 0.2, 0.8, 0.8], projection='3d')
ax1.view_init(elev=0, azim=-90)
ax1.set_zlabel('$h$')
ax1.set_xlabel('k')
ax1.set_yticks([])
ax1.set_ylabel('')

ax2 = fig.add_axes([0, 0.2, 0.8, 0.8], projection='3d')
ax2.view_init(elev=0, azim=-90)
ax2.set_zlabel('$h$')
ax2.set_xlabel('k')
ax2.set_yticks([])
ax2.set_ylabel('')

ax3 = fig.add_axes([.25, 0.2, 0.8, 0.8], projection='3d')
ax3.view_init(elev=0, azim=0)
ax3.set_ylabel('$p_n$')
ax3.set_xticks([])
ax3.set_zlabel('$p_e$',labelpad=-2)

ax4 = fig.add_axes([0.5, 0.2, 0.8, 0.8], projection='3d')
ax4.view_init(elev=0, azim=0)
ax4.set_ylabel('$p_n$')
ax4.set_xticks([])
ax4.set_zlabel('$p_e$',labelpad=-2)

# Plot projections: ax1/ax2 show h against k (pn is the hidden depth axis), ax3/ax4 show (pn, pe)
for t in range(T):
    ax1.scatter(t * np.ones(min(100, xSample.shape[1])), xSample[0, :100, t], xSample[2, :100, t], c='b', s=1, alpha=0.01)
    ax2.scatter(t * np.ones(min(100, xSample2.shape[1])), xSample2[0, :100, t], xSample2[2, :100, t], c='b', s=1, alpha=0.01)
    ax3.scatter(t * np.ones(min(100, xSample.shape[1])), xSample[0, :100, t], xSample[1, :100, t], c='b', s=1, alpha=0.1)
    ax4.scatter(t * np.ones(min(100, xSample2.shape[1])), xSample2[0, :100, t], xSample2[1, :100, t], c='b', s=1, alpha=0.1)

    plotCircle(v1Scenario.levelSetFunction[t].center[[0, 2]], v1Scenario.theta[t] + initZeroLevel, t, ax1, 'r')
    plotCircle(v1DKW.levelSetFunction[t].center[[0, 2]], v1DKW.theta[t] + initZeroLevel, t, ax2, 'g')
    plotCircle(v1Scenario.levelSetFunction[t].center[[0, 1]], v1Scenario.theta[t] + initZeroLevel, t, ax3, 'r')
    plotCircle(v1DKW.levelSetFunction[t].center[[0, 1]], v1DKW.theta[t] + initZeroLevel, t, ax4, 'g')

plt.show()
fig.savefig(HERE / 'quadrotor.pdf', dpi=300)
