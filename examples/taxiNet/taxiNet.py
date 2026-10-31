"""
TaxiNet Final Cross-Track Error -- HSCC 2025 paper, Section 5.3, Fig. 8.

The final lateral position (cte at the last time step) of 408 precomputed TaxiNet runs,
certified with the interval [-1, 1] m about the runway centerline (a 1-norm ball of radius 1
centred at 0). There are no random draws: the samples are the stored runs, in order.

Accuracy:  both constructions use confidence 1 - beta = 0.999 and Delta = 0.1.
    Scenario, beta = 0.001:                  126 runs (certified accuracy 0.9).
    DKW, beta = 0.001, epsilon = 0.1:        381 runs (1 - 0.1 - 0.1 = 0.8).

Data:  run_1 to run_408 from examples/taxiNet/taxiNetTraj.h5, a path relative to the repository
    root. The scenario level uses the first 126 runs and the DKW level the first 381, so the
    scenario runs are a subset of the DKW runs.

Writes taxiNet.pdf into this folder: all 408 final positions, the candidate interval and the two
modified intervals.

Run from the repository root:  MPLBACKEND=Agg python examples/taxiNet/taxiNet.py
"""
from pathlib import Path

import numpy as np
import h5py
import matplotlib.pyplot as plt
from saverToolbox import levelSetFunction, verify


betaDKW = 0.001
epsilonDKW = 0.1
Delta = 1-0.9
verifDKW = verify.usingDKW(epsilonDKW, betaDKW, Delta, reachType='set')   # a reach set is a tube with one time step (T = 1)
betaScenario = 0.001
verifScenario = verify.usingScenario(betaScenario, Delta, reachType='set')

f = h5py.File('./examples/taxiNet/taxiNetTraj.h5', 'r')
tot_full_runs = 408
y_pos = np.zeros((tot_full_runs,1))

for i in np.arange(0,tot_full_runs):

    run_num = 'run_' + str(i+1)
    group = f.get(run_num)
    y_pos[i] = group.get('cte')[-1]

# Center of the norm-ball
center = np.array(0.0)
zero_radius_fixed = np.array(1.0)
normSDF = levelSetFunction.norm(center,zero_radius_fixed,norm=1)

# Add the sublevel set function:
verifDKW.specification(normSDF)
verifScenario.specification(normSDF)

# The samples are the stored final positions, in run order
samples = y_pos
# Add samples to the verifier
verifDKW.addSamples(samples[0:verifDKW.samplesRequired()].T)          # (N, 1) -> (n = 1, N)
verifScenario.addSamples(samples[0:verifScenario.samplesRequired()].T)

# Check if the samples satisfy the specification: 
verifDKW.probability()
verifScenario.probability()

# Modify the set:
setEnlargementDKW = verifDKW.modifySet()
setEnlargementScenario = verifScenario.modifySet()

# Check if the samples satisfy the specification: 
verifDKW.probability()
verifScenario.probability()
print(f"Levels: DKW {float(setEnlargementDKW):.3f}, scenario {float(setEnlargementScenario):.3f}")

plt.rcParams.update({'font.size': 9, 'font.family': 'serif'})
plt.figure(figsize=(3.3, 3.3))

# Runway centerline
plt.axhline(y=0, color='k', linestyle='--', label='Centerline of Runway')

# Plot the samples
plt.plot(422*np.ones(samples.shape[0]),samples, 'o', label='Samples of Final Position', markersize=10, color='blue')

plt.plot([422, 422], [-1-setEnlargementScenario, 1+setEnlargementScenario], '-', color='green', linewidth=6, label='Modified Scenario Specification')
plt.plot([420.5, 423.5], [1+setEnlargementScenario, 1+setEnlargementScenario], '-', color='green', linewidth=4)
plt.plot([420.5, 423.5], [-1-setEnlargementScenario, -1-setEnlargementScenario], '-', color='green',linewidth=4)
plt.plot([422, 422], [-1-setEnlargementDKW, 1+setEnlargementDKW], '-', color='red', linewidth=4, label='Modified DKW Specification')
plt.plot([421, 423], [1+setEnlargementDKW, 1+setEnlargementDKW], '-', color='red', linewidth=3)
plt.plot([421, 423], [-1-setEnlargementDKW, -1-setEnlargementDKW], '-', color='red',linewidth=3)
# The original candidate interval [-1, 1] at x = 422
plt.plot([422, 422], [-1, 1], '-', color='orange', linewidth=2)
plt.plot([421.5, 422.5], [1, 1], '-', color='orange', linewidth=2)
plt.plot([421.5, 422.5], [-1, -1], '-', color='orange',linewidth=2, label='Original Specification')


# Add labels and legend:
plt.xlabel('Position of Aircraft Down the Runway (m)')
plt.ylabel('Lateral Aircraft Position (m)')
plt.legend(loc='center left', bbox_to_anchor=(1, 0.5))

# Save and show the plot
print('Saving plot...')
plt.savefig(Path(__file__).resolve().parent / 'taxiNet.pdf', bbox_inches='tight', format='pdf', dpi=600)
plt.show()


