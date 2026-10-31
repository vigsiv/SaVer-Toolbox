"""
Linear System: Uninitialized and Initialized Ball Tubes -- manuscript Example 1, Fig. 3.

The autonomous linear system x' = A x with A = [[-0.7, -1.0], [1.0, -0.7]], discretized at
dT = 0.1 with additive Gaussian noise, T = 10 time slices (k = 0..9) and seed 112.

Disturbance:  x_0 ~ N((10, 10), I) and w_k ~ N(0, [[1.0, 0.5], [0.5, 2.0]]) at every step.

Candidate:  two sequences of 2-norm balls of radius 2.
    Uninitialized:  centred on the origin at every slice.
    Initialized:    centred on the mean trajectory, propagated through the discretized
                    dynamics from (10, 10).

Accuracy:  confidence 0.99 for both constructions.
    Scenario, Delta = 0.001:                  23,106 trajectories, accuracy 0.999.
    DKW, Delta_emp = 0.001, epsilon = 0.05:   152,019 trajectories, accuracy 0.949
                                              (1 - 0.001 - 0.05).
    Each construction certifies both candidates on the same trajectories.

Volume:  the total tube volume is the sum over slices of the ball area at the certified level.

Prints the modifySet time and the total tube volume of each of the four tubes. The figure shows
the per-slice x_1 and x_2 intervals of every tube over 100 of the scenario trajectories, scenario
in red and DKW in green.

Writes linearSystem.pdf into this folder.

Run from the repository root:  MPLBACKEND=Agg python examples/linearSystem/linearSystem.py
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

np.random.seed(seed=112)


# Set up autonomous system: 
A = np.array([[-0.7,-1.0],
              [1.0, -0.7]])
B = np.array([[0.0],[0.0]])

# Discretize the autonomous system with a zero-order hold (the cont2discrete default):
dT = 0.1
Ad, Bd, Cd, Dd, dt = sp.signal.cont2discrete((A,B,np.eye(2),0),dT)

# Setup problem parameters:
T = 10  # time slices k = 0..9, manuscript horizon T = 9
mu_x0 = np.array([10,10])
cov_x0 = np.eye(2)
mu_w = np.array([0,0])
cov_w = np.array([[1.0, 0.5],
                  [0.5, 2.0]])


# Set up two level set functions. One is a sequence of zeroed level sets and
# initialized about the mean: 

# Generate the mean trajectory:
meanState = np.zeros((2,T))
meanState[:,0] = mu_x0
centerZero = np.zeros((2,))
initZeroLevel = 2.0

meanLevelSets = [saver.levelSetFunction.norm(meanState[:,0],initZeroLevel)]
zeroedLevelSets = [saver.levelSetFunction.norm(centerZero,initZeroLevel)]



for t in range(T-1):

    # Mean propagation and the two candidate balls at slice t+1:
    meanState[:,t+1] = Ad@meanState[:,t] + mu_w
    meanLevelSets += [saver.levelSetFunction.norm(meanState[:,t+1],initZeroLevel)]
    zeroedLevelSets += [saver.levelSetFunction.norm(centerZero,initZeroLevel)]




# Set up the scenario and DKW certifiers, which determine how many samples each needs for the
# desired error, confidence and probability of satisfaction with a norm-ball:

beta = 0.01
Delta = 0.001
epsilon = 0.05
v1Scenario = saver.usingScenario(beta,Delta,zeroedLevelSets,'tube',T=T)
v1DKW = saver.usingDKW(epsilon,beta,Delta,zeroedLevelSets,'tube',T=T)
v2Scenario = saver.usingScenario(beta,Delta,meanLevelSets,'tube',T=T)
v2DKW = saver.usingDKW(epsilon,beta,Delta,meanLevelSets,'tube',T=T)


# Sample initial state and disturbance:

xSample = np.zeros((2,v1Scenario.samplesRequired(),T))
xSample2 = np.zeros((2,v1DKW.samplesRequired(),T))
xSample[:,:,0] = sp.stats.multivariate_normal.rvs(mean=mu_x0,cov=cov_x0,size=v1Scenario.samplesRequired()).T
xSample2[:,:,0] = sp.stats.multivariate_normal.rvs(mean=mu_x0,cov=cov_x0,size=v1DKW.samplesRequired()).T

for t in range(T-1):

    # sample-based propagation:
    xSample[:,:,t+1] = Ad@xSample[:,:,t] + sp.stats.multivariate_normal.rvs(mean=mu_w,cov=cov_w,size=v1Scenario.samplesRequired()).T
    xSample2[:,:,t+1] = Ad@xSample2[:,:,t] + sp.stats.multivariate_normal.rvs(mean=mu_w,cov=cov_w,size=v1DKW.samplesRequired()).T


# v1Scenario norm encapsulation, aka cover the trajectories using a norm ball:
v1Scenario.addSamples(xSample)
v1Scenario.probability()
t_start_1 = time.time()
v1Scenario.modifySet()
print(f"modifySet (v1Scenario) took {time.time() - t_start_1:.4f} s")
v1Scenario.probability()

v2Scenario.addSamples(xSample)
v2Scenario.probability()
t_start_2 = time.time()
v2Scenario.modifySet()
print(f"modifySet (v2Scenario) took {time.time() - t_start_2:.4f} s")
v2Scenario.probability()

v1DKW.addSamples(xSample2)
v1DKW.probability()
t_start_3 = time.time()
v1DKW.modifySet()
print(f"modifySet (v1DKW) took {time.time() - t_start_3:.4f} s")
v1DKW.probability()

v2DKW.addSamples(xSample2)
v2DKW.probability()
t_start_4 = time.time()
v2DKW.modifySet()
print(f"modifySet (v2DKW) took {time.time() - t_start_4:.4f} s")
v2DKW.probability()

# Total tube volumes: sum over time steps of the 2-norm ball volume at the certified level
v1Scenario_vol, _ = tu.tube_volume(zeroedLevelSets, v1Scenario.theta)
v2Scenario_vol, _ = tu.tube_volume(meanLevelSets, v2Scenario.theta)
v1DKW_vol, _ = tu.tube_volume(zeroedLevelSets, v1DKW.theta)
v2DKW_vol, _ = tu.tube_volume(meanLevelSets, v2DKW.theta)
print(f"Total tube volume (v1Scenario): {v1Scenario_vol:.4f}")
print(f"Total tube volume (v2Scenario): {v2Scenario_vol:.4f}")
print(f"Total tube volume (v1DKW): {v1DKW_vol:.4f}")
print(f"Total tube volume (v2DKW): {v2DKW_vol:.4f}")



def plotInterval(center, radius, timestep, ax, color, dim=0, linewidth=1.5):
    ax.plot([timestep, timestep],
            [center[dim] - radius, center[dim] + radius],
            color, linewidth=linewidth, solid_capstyle='butt')


fig_width = 390 / 72.27
fig_height = 1.8

fig = plt.figure(figsize=(fig_width, fig_height))
gs = fig.add_gridspec(1, 5, width_ratios=[1, 1, 0.6, 1, 1], wspace=0.08)
ax_x1_uninit = fig.add_subplot(gs[0, 0])
ax_x1_init   = fig.add_subplot(gs[0, 1], sharey=ax_x1_uninit)
ax_x2_uninit = fig.add_subplot(gs[0, 3])
ax_x2_init   = fig.add_subplot(gs[0, 4], sharey=ax_x2_uninit)

for ax in (ax_x1_uninit, ax_x1_init, ax_x2_uninit, ax_x2_init):
    ax.set_ylim([-30, 30])
    ax.set_yticks(np.arange(-30, 30 + 1, 10))
    ax.set_xticks(np.arange(0, 12 + 1, 2))
    ax.set_xlabel('k')
    ax.grid(True, linestyle=':', linewidth=0.5, alpha=0.7)

# Hide inner y-tick labels within each pair.
plt.setp(ax_x1_init.get_yticklabels(), visible=False)
plt.setp(ax_x2_init.get_yticklabels(), visible=False)

ax_x1_uninit.set_ylabel('$x_1$')
ax_x2_uninit.set_ylabel('$x_2$')
ax_x1_uninit.set_title('Uninitialized')
ax_x1_init.set_title('Initialized')
ax_x2_uninit.set_title('Uninitialized')
ax_x2_init.set_title('Initialized')

red_lw = 3.0
green_lw = 1.5

for t in range(T):
    # x1
    ax_x1_uninit.scatter(t * np.ones(100), xSample[0, :100, t], c='b', s=20, alpha=0.1, zorder=5)
    ax_x1_init.scatter(  t * np.ones(100), xSample[0, :100, t], c='b', s=20, alpha=0.1, zorder=5)
    plotInterval(v1Scenario.levelSetFunction[t].center, v1Scenario.theta[t] + initZeroLevel, t, ax_x1_uninit, 'r', dim=0, linewidth=red_lw)
    plotInterval(v1DKW.levelSetFunction[t].center,      v1DKW.theta[t]      + initZeroLevel, t, ax_x1_uninit, 'g', dim=0, linewidth=green_lw)
    plotInterval(v2Scenario.levelSetFunction[t].center, v2Scenario.theta[t] + initZeroLevel, t, ax_x1_init,   'r', dim=0, linewidth=red_lw)
    plotInterval(v2DKW.levelSetFunction[t].center,      v2DKW.theta[t]      + initZeroLevel, t, ax_x1_init,   'g', dim=0, linewidth=green_lw)

    # x2
    ax_x2_uninit.scatter(t * np.ones(100), xSample[1, :100, t], c='b', s=20, alpha=0.1, zorder=5)
    ax_x2_init.scatter(  t * np.ones(100), xSample[1, :100, t], c='b', s=20, alpha=0.1, zorder=5)
    plotInterval(v1Scenario.levelSetFunction[t].center, v1Scenario.theta[t] + initZeroLevel, t, ax_x2_uninit, 'r', dim=1, linewidth=red_lw)
    plotInterval(v1DKW.levelSetFunction[t].center,      v1DKW.theta[t]      + initZeroLevel, t, ax_x2_uninit, 'g', dim=1, linewidth=green_lw)
    plotInterval(v2Scenario.levelSetFunction[t].center, v2Scenario.theta[t] + initZeroLevel, t, ax_x2_init,   'r', dim=1, linewidth=red_lw)
    plotInterval(v2DKW.levelSetFunction[t].center,      v2DKW.theta[t]      + initZeroLevel, t, ax_x2_init,   'g', dim=1, linewidth=green_lw)

fig.subplots_adjust(left=0.09, right=0.99, top=0.88, bottom=0.22, wspace=0.08)
plt.show()
fig.savefig(HERE / 'linearSystem.pdf', dpi=300)
