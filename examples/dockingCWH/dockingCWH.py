"""
Closed-Loop Neural Network Controller: Spacecraft Docking (CWH).

A 12 kg deputy docking with a chief under the Clohessy-Wiltshire dynamics (mean motion
n = 0.001027 rad/s), ZOH discretization at the 1 s control step and the neural network
controller docking/model.onnx, simulated for 600 s from BASE_SEED = 7. The tube is
certified at T = 21 snapshots, one every 30 s, on the x-y position only.

Controller:  the ONNX graph includes the state normalization and the output clipping, so the
    network (two hidden layers of 256 tanh units) maps the raw state (x, y, x_dot, y_dot) to the
    force (Fx, Fy) in [-1, 1] N.

Disturbance:  x_0 ~ N((88, 88, 0, 0), diag(9, 9, 0.14, 0.14)^2), so +/- 2 sigma spans the
    verification box [70, 106]^2 x [-0.28, 0.28]^2, and additive
    w_k ~ N(0, diag(0.5, 0.5, 0.005, 0.005)^2) at every 1 s step.

Accuracy:  confidence 0.95 for both constructions.
    Scenario, Delta = 0.05:                  760 trajectories, accuracy 0.95.
    DKW, Delta_emp = 0.05, epsilon = 0.05:   593,887 trajectories, accuracy 0.90
                                             (1 - 0.05 - 0.05).

Candidate:  2-norm position balls of radius 2 centred on the per-snapshot mean position of 100
    initialization trajectories. These come from their own random stream, so the centres are
    independent of the 593,887 certification trajectories. The scenario tube uses the first 760
    certification trajectories and the DKW tube all of them.

Volume:  the total tube volume is the sum over snapshots of the ball area at the certified
    level.

Prints the simulation time, the modifySet time and the total tube volume of each tube. The
figure shows the x-y balls stacked along k with 100 trajectories, and the distance to the chief
against k with the interval of each tube at every snapshot, scenario in red and DKW in green.

Writes dockingCWH.pdf into this folder.

Run from the repository root (the ONNX model is loaded by a path relative to it):
    MPLBACKEND=Agg python examples/dockingCWH/dockingCWH.py
"""
import numpy as np
import scipy.signal as ss
import matplotlib as mpl
import matplotlib.pyplot as plt
import torch
import time
import onnx
from onnx import numpy_helper
import saverToolbox as saver
import saverToolbox.tubeUtils as tu
from pathlib import Path

HERE = Path(__file__).resolve().parent

# Global rcParams for paper (the same block as examples/linearSystem/linearSystem.py)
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

BASE_SEED = 7

# ----------------------------------------------------------------------------
# Neural network controller (loaded from the provided ONNX file).
#
# The AINNCS model already bakes the input pre-processing (state normalization,
# Table 2 of docking/spacecraftDockingBenchmarkDescription.pdf) and output
# post-processing (mean-action selection + tanh clipping to the [-1, 1] N
# actuator range) into the graph.  So the network maps the raw state
# x = [x, y, x_dot, y_dot] directly to the control u = [Fx, Fy].
#
#   x --(Wpre)--> fc1(256,tanh) --> fc2(256,tanh) --> fc_out(4) --(Wpost)--> tanh --> u
# ----------------------------------------------------------------------------
onnxModel = onnx.load('./examples/dockingCWH/docking/model.onnx')
W = {t.name: numpy_helper.to_array(t) for t in onnxModel.graph.initializer}
get = lambda k: torch.tensor(W[k], dtype=torch.float32)
Wpre = get('model/preprocess_norm_scale/MatMul/ReadVariableOp:0')
W1   = get('model/model/fc_1/MatMul/ReadVariableOp:0'); b1 = get('model/model/fc_1/BiasAdd/ReadVariableOp:0')
W2   = get('model/model/fc_2/MatMul/ReadVariableOp:0'); b2 = get('model/model/fc_2/BiasAdd/ReadVariableOp:0')
Wout = get('model/model/fc_out/MatMul/ReadVariableOp:0'); bout = get('model/model/fc_out/BiasAdd/ReadVariableOp:0')
Wpost = get('model/postprocess_filter_std_clip/MatMul/ReadVariableOp:0')


def controller(x):
    """Batched NN controller. x: (N, 4) torch tensor -> u: (N, 2) in [-1, 1] N."""
    z = x @ Wpre
    z = torch.tanh(z @ W1 + b1)
    z = torch.tanh(z @ W2 + b2)
    z = z @ Wout + bout
    return torch.tanh(z @ Wpost)


# ----------------------------------------------------------------------------
# Clohessy-Wiltshire (CWH) dynamics, discretized to the 1 s control step.
# The controller is polled every 1 s, so we use a ZOH discretization with dT = 1.
# ----------------------------------------------------------------------------
m = 12.0           # deputy mass (kg)
n = 0.001027       # mean motion (rad/s)

Ac = np.array([[0,        0, 1,     0],
               [0,        0, 0,     1],
               [3*n**2,   0, 0,  2*n],
               [0,        0, -2*n,  0]])
Bc = np.array([[0,   0],
               [0,   0],
               [1/m, 0],
               [0, 1/m]])

dT = 1.0  # control / discretization step (1 second, per specification.txt)
Ad, Bd, Cd, Dd, _ = ss.cont2discrete((Ac, Bc, np.eye(4), 0), dT)
Ad_t = torch.tensor(Ad, dtype=torch.float32)
Bd_t = torch.tensor(Bd, dtype=torch.float32)

# ----------------------------------------------------------------------------
# Initial condition: Gaussian whose mean is the center of the verification box
# from specification.txt:
#   x  in [70, 106]  -> mean 88
#   y  in [70, 106]  -> mean 88
#   x_dot in [-0.28, 0.28] -> mean 0
#   y_dot in [-0.28, 0.28] -> mean 0
# Std deviations chosen so +/- 2 sigma spans the specified box.
# ----------------------------------------------------------------------------
mu_x0  = np.array([88.0, 88.0, 0.0, 0.0])
sig_x0 = np.array([9.0, 9.0, 0.14, 0.14])      # 2*sigma = box half-width
cov_x0 = np.diag(sig_x0**2)
chol_x0 = np.linalg.cholesky(cov_x0)

# Process noise: a zero-mean Gaussian disturbance injected at every 1 s step,
#   x_{k+1} = Ad x_k + Bd u_k + w_k,    w_k ~ N(mu_w, cov_w)
# (e.g. unmodeled accelerations / actuation jitter).  Small relative to the
# state scale: ~0.5 m position, ~0.005 m/s velocity per step.
mu_w  = np.zeros(4)
sig_w = np.array([0.5, 0.5, 0.005, 0.005])
cov_w = np.diag(sig_w**2)
chol_w = np.linalg.cholesky(cov_w)

# ----------------------------------------------------------------------------
# Tube set-up.  The deputy docks in roughly 600 s.  We step the dynamics at the
# full 1 s control resolution, but build the SaVer tube over a coarser set of
# snapshots (DKW sample counts grow with the horizon length).
# ----------------------------------------------------------------------------
Tfull  = 600                       # full simulated horizon (seconds / steps)
stride = 30                        # snapshot spacing for the tube
snaps  = np.arange(0, Tfull + 1, stride)
T      = len(snaps)                # number of tube timesteps

initZeroLevel = 2.0                # base zero-radius of the position norm-balls
beta    = 0.05
Delta   = 0.05
epsilon = 0.05

# Placeholder level sets (centers revised below once we have the mean trajectory)
zeroLevelSets = [saver.levelSetFunction.norm(np.zeros(2), initZeroLevel, norm=2)
                 for _ in range(T)]

v1Scenario = saver.usingScenario(beta, Delta, zeroLevelSets, 'tube', T=T)
v1DKW      = saver.usingDKW(epsilon, beta, Delta, zeroLevelSets, 'tube', T=T)

# We need enough samples for whichever method is hungrier.
Nmax = max(v1Scenario.samplesRequired(), v1DKW.samplesRequired())

# ----------------------------------------------------------------------------
# The initialization and certification trajectories come from separate random
# streams, so the centres are fitted on trajectories the certifiers never see.
# ----------------------------------------------------------------------------
N_INIT = 100
streams, _ = tu.rng_streams(BASE_SEED, ["init", "cert"])


def simulate(N, rng):
    """Sample x_0 and roll the closed loop forward (batched), drawing every x_0 and w_k from
    ``rng``. Returns the full-resolution state, shape (4, N, Tfull + 1), in float32."""
    x = torch.tensor(mu_x0 + rng.standard_normal((N, 4)) @ chol_x0.T, dtype=torch.float32)
    traj = np.zeros((4, N, Tfull + 1), dtype=np.float32)
    traj[:, :, 0] = x.numpy().T
    with torch.no_grad():
        for t in range(Tfull):
            u = controller(x)
            # w_k ~ N(mu_w, cov_w)
            w = torch.tensor(mu_w + rng.standard_normal((N, 4)) @ chol_w.T, dtype=torch.float32)
            x = x @ Ad_t.T + u @ Bd_t.T + w
            traj[:, :, t + 1] = x.numpy().T
    return traj


# Empirical mean position of the initialization batch -> recenter the norm-ball level sets.
x_init = simulate(N_INIT, streams["init"])
meanPos = np.mean(x_init[:2][:, :, snaps], axis=1)   # (2, T)
for t in range(T):
    zeroLevelSets[t].reviseCenter(meanPos[:, t])     # both certifiers hold these same level sets

print(f"Simulating {Nmax} closed-loop trajectories over {Tfull} steps...")
t_sim = time.time()
stateTraj = simulate(Nmax, streams["cert"])
print(f"Closed-loop simulation took {time.time() - t_sim:.2f} s")

# Position trajectory at the tube snapshots: shape (2, N, T)
posTube = stateTraj[:2][:, :, snaps]

# ----------------------------------------------------------------------------
# Construct the norm-ball tubes via the scenario and DKW approaches.
# ----------------------------------------------------------------------------
xSample  = posTube[:, :v1Scenario.samplesRequired(), :]
xSample2 = posTube[:, :v1DKW.samplesRequired(), :]

v1Scenario.addSamples(xSample)
v1Scenario.probability()
t_start = time.time()
v1Scenario.modifySet()
print(f"modifySet (v1Scenario) took {time.time() - t_start:.4f} s")
v1Scenario.probability()

v1DKW.addSamples(xSample2)
v1DKW.probability()
t_start = time.time()
v1DKW.modifySet()
print(f"modifySet (v1DKW) took {time.time() - t_start:.4f} s")
v1DKW.probability()

# Tube volumes: sum over time steps of the 2-norm ball area at the certified level
v1Scenario_vol, _ = tu.tube_volume(zeroLevelSets, v1Scenario.theta)
v1DKW_vol, _ = tu.tube_volume(zeroLevelSets, v1DKW.theta)
print(f"Total tube volume (v1Scenario): {v1Scenario_vol:.4f}")
print(f"Total tube volume (v1DKW): {v1DKW_vol:.4f}")


# ----------------------------------------------------------------------------
# Plotting (styled after taxiNetTube/taxiNetTube.py).
# Left:  3D tube -- the x-y norm-balls stacked along the time axis.
# Right: distance-to-chief ||r|| versus time with the tube band.
# ----------------------------------------------------------------------------
def plotCircle3D(center, radius, t_val, ax, color, linewidth=0.5, zorder=2):
    """Draw a norm-ball (circle) at position k = t_val along the time axis.
    Axes are (k, x, y): time is horizontal, x-position is depth, y is vertical."""
    ang = np.linspace(0, 2 * np.pi, 100)
    ax.plot(t_val * np.ones_like(ang),
            center[0] + radius * np.cos(ang),
            center[1] + radius * np.sin(ang),
            color=color, linewidth=linewidth, zorder=zorder)


fig_width = (390 / 72.27) * 1.2     # widened so the 3D vertical axis fits
fig_height = fig_width * (0.46)

fig = plt.figure(figsize=(fig_width, fig_height))
# Manual placement: 3D tube fills the left ~60%, distance panel sits on the
# right (3D axes overlap badly under constrained_layout / subplots).  A small
# left margin keeps the (left-hand) vertical y-axis label from clipping.
axXY = fig.add_axes([0.04, 0.00, 0.62, 0.98], projection='3d')
axR  = fig.add_axes([0.74, 0.20, 0.24, 0.66])

red_lw, green_lw = 2.0, 1.2
n_plot = min(100, xSample.shape[1])
k = snaps

# --- 3D tube: x-y norm-balls stacked over time (k horizontal, x depth) ---
# Blue trajectory samples (markers at each snapshot + connecting line per run).
kfull = np.arange(Tfull + 1)
for i in range(n_plot):
    axXY.plot(kfull, stateTraj[0, i, :], stateTraj[1, i, :],
              c='b', linewidth=0.3, alpha=0.06, zorder=3)
for t in range(T):
    axXY.scatter(k[t] * np.ones(n_plot), posTube[0, :n_plot, t],
                 posTube[1, :n_plot, t], c='b', s=5, alpha=0.10, zorder=4)
for t in range(T):
    plotCircle3D(v1Scenario.levelSetFunction[t].center,
                 v1Scenario.theta[t] + initZeroLevel, k[t], axXY, 'r', red_lw, zorder=2)
for t in range(T):
    plotCircle3D(v1DKW.levelSetFunction[t].center,
                 v1DKW.theta[t] + initZeroLevel, k[t], axXY, 'g', green_lw, zorder=3)

# Mean trajectory and chief axis through the tube
axXY.plot(k, meanPos[0], meanPos[1], 'k--', linewidth=0.7, zorder=5)
axXY.plot([0, Tfull], [0, 0], [0, 0], color='k', linewidth=0.5, alpha=0.5, zorder=1)
axXY.scatter([Tfull], [0], [0], c='k', marker='*', s=30, zorder=7)

# Start / stop annotations along the mean trajectory.
axXY.scatter([k[0]], [meanPos[0, 0]], [meanPos[1, 0]], c='k', s=12, zorder=8)
axXY.text(k[0], meanPos[0, 0], meanPos[1, 0] + 35, 'Start',
          fontsize=8, ha='center', va='bottom', zorder=9)
axXY.text(Tfull + 60, 0, 0, 'Stop\n(dock)',
          fontsize=8, ha='left', va='center', zorder=9)

axXY.set_xlabel('$k$ (s)', labelpad=-2)
axXY.set_ylabel('$x$ (m)', labelpad=-2)
axXY.set_zlabel('$y$ (m)', labelpad=-4)
axXY.set_title('Docking trajectory tube', y=1.0)
# Azimuth chosen so the vertical (y) axis sits on the left, where there is room.
axXY.view_init(elev=22, azim=-135)
axXY.zaxis.set_rotate_label(False)
axXY.tick_params(pad=-1)

# --- distance-to-chief vs time ---
rSample = np.linalg.norm(posTube[:, :n_plot, :], axis=0)   # (n_plot, T)
rCenter = np.linalg.norm(meanPos, axis=0)                   # (T,)

# Blue trajectory samples (small markers at each snapshot + connecting line).
rFull = np.linalg.norm(stateTraj[:2, :n_plot, :], axis=0)   # (n_plot, Tfull+1)
for i in range(n_plot):
    axR.plot(kfull, rFull[i], c='b', linewidth=0.3, alpha=0.08, zorder=4)
for t in range(T):
    axR.scatter(k[t] * np.ones(n_plot), rSample[:, t],
                c='b', s=5, alpha=0.1, zorder=5)
# Discrete interval bars at each tube timestep (not a continuous reach tube):
# center distance +/- ball radius, clipped at 0.
rScHi = rCenter + (v1Scenario.theta + initZeroLevel)
rScLo = np.maximum(rCenter - (v1Scenario.theta + initZeroLevel), 0.0)
rDkHi = rCenter + (v1DKW.theta + initZeroLevel)
rDkLo = np.maximum(rCenter - (v1DKW.theta + initZeroLevel), 0.0)
for t in range(T):
    axR.plot([k[t], k[t]], [rScLo[t], rScHi[t]], color='r', linewidth=3.0,
             solid_capstyle='butt', zorder=2,
             label='Scenario' if t == 0 else None)
    axR.plot([k[t], k[t]], [rDkLo[t], rDkHi[t]], color='g', linewidth=1.5,
             solid_capstyle='butt', zorder=3,
             label='DKW' if t == 0 else None)
axR.scatter(k, rCenter, c='k', s=6, marker='_', linewidths=0.8, zorder=5)
axR.axhline(0.5, color='k', linestyle=':', linewidth=0.8, zorder=2)

axR.set_xlabel('$k$ (s)')
axR.set_ylabel(r'$\|r_H\|$ (m)')
axR.set_title('Distance to chief', pad=12)
axR.set_xlim([0, Tfull])
axR.set_ylim(bottom=0)
axR.grid(True, linestyle=':', linewidth=0.5, alpha=0.7)
axR.legend(loc='upper right')

plt.show()
fig.savefig(HERE / 'dockingCWH.pdf', dpi=300)
print("Saved dockingCWH.pdf")
