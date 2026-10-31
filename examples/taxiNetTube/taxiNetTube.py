"""
Reach Tubes for Non-Differentiable Simulators: TaxiNet -- manuscript Section 5.3.

The TaxiNet tube of sec:simulatorTube (fig:taxinet). TaxiNet has no simulator here:
examples/taxiNet/taxiNetTraj.h5 holds a fixed pool of recorded runs at roughly 20 s per run, and
no new runs are generated. Both constructions run on the same 390 runs.

Data:  all 423 runs whose dtp has 20 entries, in numeric run order (run_0 first). The pool is
    split so the candidate is fixed before the certification runs are seen:
    Centres         the last 23 runs.
    Certification   the first 400 runs, of which 390 are used.

Scenario:  the requirement at Delta = 0.1, beta = 0.01, T = 20 is exactly 390.

DKW levels:  DKW at epsilon = 0.1 needs far more runs than the pool holds, so its levels are
    selected from the same 390 runs with modifySet(degraded=True). The equal rule places them by
    Delta_k = Delta / T = 0.005 alone, so they do not depend on epsilon.

DKW guarantee:  the certifier records the per-time-step band the 390 runs support,
    eps_k = sqrt(ln(2 T / beta) / (2 N)), and the whole-tube accuracy, which is vacuous because
    T * eps_k exceeds one.

Writes taxiNetTube.pdf into this folder.

Run from the repository root:  MPLBACKEND=Agg python examples/taxiNetTube/taxiNetTube.py
"""
import time
from pathlib import Path

import h5py
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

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

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
timings = {}


# =============================================================================
# 1. Pool -- every run with 20 time steps, in numeric run order
# =============================================================================
T = 20
traj_list, run_ids = [], []
with h5py.File(REPO / 'examples/taxiNet/taxiNetTraj.h5', 'r') as f:
    numeric = sorted(int(k.split('_')[1]) for k in f.keys() if k.startswith('run_'))
    for i in numeric:
        run = f.get(f'run_{i}')
        dtp = run.get('dtp')[:]
        cte = run.get('cte')[:]
        if len(dtp) == T:
            traj_list.append(np.stack([dtp, cte], axis=0))   # (2, T): row 0 dtp, row 1 cte
            run_ids.append(i)

xAll = np.stack(traj_list, axis=1)                            # (2, P, T)
P = xAll.shape[1]
assert P == 423, f"expected 423 runs with {T} time steps, found {P}"
print(f"Pool: {P} runs with T={T} (numeric run order)")


# =============================================================================
# 2. Split -- last 23 runs fit the centres, first 400 reserved for certification
# =============================================================================
N_INIT = P - 400                                              # 23
init_pos = list(range(400, P))
cert_pos = list(range(400))
assert len(init_pos) == N_INIT == 23
assert not (set(init_pos) & set(cert_pos)), "initialization and certification sets overlap"
init_run_ids = [run_ids[i] for i in init_pos]
print(f"Split: initialization {N_INIT} runs at positions {init_pos[0]}-{init_pos[-1]} "
      f"(run ids {init_run_ids[0]}-{init_run_ids[-1]}); certification reserve {len(cert_pos)} runs")

x_init = xAll[:, init_pos, :]
meanState = np.mean(x_init, axis=1)                           # (2, T)
initZeroLevel = 2.0
meanLevelSets = [saver.levelSetFunction.norm(meanState[:, t], initZeroLevel, norm=2)
                 for t in range(T)]


# =============================================================================
# 3. Scenario on the first 390 reserved runs
# =============================================================================
beta = 0.01
Delta = 0.1
v1Scenario = saver.usingScenario(beta, Delta, meanLevelSets, 'tube', T=T)
N_req_scenario = int(v1Scenario.samplesRequired())
assert N_req_scenario == 390, f"scenario requirement is {N_req_scenario}, expected 390"
N_USE = 390
xSample = xAll[:, cert_pos[:N_USE], :]

v1Scenario.addSamples(xSample)
v1Scenario.probability()
t0 = time.perf_counter()
v1Scenario.modifySet()
timings['modifySet_scenario_s'] = time.perf_counter() - t0
v1Scenario.probability()
print(f"modifySet (v1Scenario) took {timings['modifySet_scenario_s'] * 1e3:.3f} ms")


# =============================================================================
# 4. DKW on the same 390 runs, equal allocation, with the guarantee the runs support
# =============================================================================
EPSILON = 0.1
Delta_k = Delta / T
v1DKW = saver.usingDKW(EPSILON, beta, Delta, meanLevelSets, 'tube', T=T)
v1DKW.addSamples(xSample)
v1DKW.probability()
t0 = time.perf_counter()
v1DKW.modifySet(degraded=True)
timings['modifySet_dkw_s'] = time.perf_counter() - t0
v1DKW.probability()
print(f"modifySet (v1DKW) took {timings['modifySet_dkw_s'] * 1e3:.3f} ms")

dkw_info = v1DKW.info
assert dkw_info["N_used"] == N_USE < dkw_info["N_required"]
eps_k = dkw_info["eps_k_actual"]
tube_band = dkw_info["epsilon_actual"]
acc_tube = dkw_info["certified_accuracy"]
acc_per_slice = dkw_info["certified_accuracy_per_slice"]
assert np.allclose(acc_per_slice, acc_per_slice[0])            # equal allocation: one value
print(f"DKW at N={N_USE} (epsilon={EPSILON} needs {dkw_info['N_required']:,}): eps_k = {eps_k:.4f}, "
      f"Delta_k = {Delta_k}, per-slice certified accuracy = {acc_per_slice[0]:.4f}")
print(f"  T*eps_k = {tube_band:.4f} exceeds 1, so the tube accuracy max(0, 1 - Delta - T*eps_k) "
      f"= {acc_tube:.1f}")


# =============================================================================
# 5. Volumes, levels and IN-SAMPLE accuracy on the 390 certification runs
# =============================================================================
def per_step_volumes(theta):
    """Volume of the certified ball at each of the T time steps."""
    return [float(v) for v in tu.tube_volume(meanLevelSets, theta)[1]]


def in_sample_accuracy(theta):
    """Fraction of the 390 certification runs inside the set at every time step, and the number
    of runs left outside at some time step.  IN-SAMPLE: these are the runs that selected the
    levels, so this is not a held-out estimate."""
    inside = np.ones(xSample.shape[1], dtype=bool)
    for t in range(T):
        inside &= (meanLevelSets[t].eval(xSample[:, :, t], 0.0) <= theta[t])
    return float(inside.mean()), int((~inside).sum())


report = {}
for name, v in (("scenario", v1Scenario), ("dkw", v1DKW)):
    theta = np.asarray(v.theta, dtype=float)
    vols = per_step_volumes(theta)
    acc, n_out = in_sample_accuracy(theta)
    report[name] = {"volume": float(sum(vols)), "in_sample_accuracy": acc, "runs_outside": n_out}
    print(f"{name}: volume {sum(vols):.4f} m^2, IN-SAMPLE accuracy {acc:.3f} "
          f"({n_out} of {N_USE} runs outside at some time step)")

print("\nComparison with the expected values:")
EXPECTED = {"scenario": (107.0, 1.000, 0), "dkw": (89.7, 0.985, 6)}
for name, (v_exp, a_exp, o_exp) in EXPECTED.items():
    v_got = report[name]["volume"]
    a_got = report[name]["in_sample_accuracy"]
    o_got = report[name]["runs_outside"]
    flag = "" if (abs(v_got - v_exp) < 0.05 and abs(a_got - a_exp) < 5e-4 and o_got == o_exp) \
        else "  <-- DIFFERS from the expected values"
    print(f"  {name}: volume {v_got:.1f} vs {v_exp}, accuracy {a_got:.3f} vs {a_exp}, "
          f"outside {o_got} vs {o_exp}{flag}")


# =============================================================================
# 6. A priori requirements
# =============================================================================
SEC_PER_RUN = 20.0
apriori = {
    "scenario_Delta0.1_beta0.01": tu.samples_required_scenario(0.01, 0.1, T),
    "dkw_eps0.1_beta0.01": tu.samples_required_dkw(0.1, 0.01, T),
}
apriori["days_dkw_beta0.01"] = apriori["dkw_eps0.1_beta0.01"] * SEC_PER_RUN / 86400.0
apriori["hours_390_runs"] = N_USE * SEC_PER_RUN / 3600.0
apriori["check_scaling"] = (tube_band / 0.1) ** 2 * N_USE
print("\nA priori requirements (T = 20 time steps, 20 s per run):")
print(f"  scenario Delta=0.1, beta=0.01 -> {apriori['scenario_Delta0.1_beta0.01']}")
print(f"  DKW epsilon=0.1, beta=0.01 -> {apriori['dkw_eps0.1_beta0.01']:,} "
      f"({apriori['days_dkw_beta0.01']:.1f} days)")
print(f"  390 runs -> {apriori['hours_390_runs']:.1f} hours")
print(f"  check (T*eps_k/0.1)^2 * {N_USE} = {apriori['check_scaling']:,.0f} "
      f"(vs {apriori['dkw_eps0.1_beta0.01']:,})")


# =============================================================================
# 7. Figure
# =============================================================================
def plotCircle(center, radius, ax, color, linewidth=0.5, zorder=2):
    """Plot a 2-norm ball (circle) on a 2D axis."""
    theta = np.linspace(0, 2 * np.pi, 100)
    x = center[0] + radius * np.cos(theta)
    y = center[1] + radius * np.sin(theta)
    ax.plot(x, y, color, linewidth=linewidth, zorder=zorder)


fig_height = fig_width * (1/3)
fig, ax = plt.subplots(1, 1, figsize=(fig_width, fig_height), constrained_layout=True)

# Runway dimensions
runway_half_width = 10.0  # runway half-width in meters
dtp_range = [320, 435]
start_dtp = 327
end_dtp = 427

# Draw runway: centerline (dashed) and edges (solid)
ax.plot(dtp_range, [0, 0], 'k--', linewidth=1.0)
ax.plot(dtp_range, [ runway_half_width,  runway_half_width], 'k-', linewidth=0.8)
ax.plot(dtp_range, [-runway_half_width, -runway_half_width], 'k-', linewidth=0.8)

# Plot every certification run
for t in range(T):
    ax.scatter(xSample[0, :, t], xSample[1, :, t], c='b', s=0.5, alpha=0.1, zorder=4)

# Plot verification tubes (Scenario behind, DKW in front)
red_lw = 3.0
green_lw = 1.8
for t in range(T):
    plotCircle(meanLevelSets[t].center, v1Scenario.theta[t] + initZeroLevel, ax, 'r',
               linewidth=red_lw, zorder=2)
for t in range(T):
    plotCircle(meanLevelSets[t].center, v1DKW.theta[t] + initZeroLevel, ax, 'g',
               linewidth=green_lw, zorder=3)

# Mark startpoint and endpoint
ax.axvline(start_dtp, color='k', linestyle=':', linewidth=0.8, zorder=2)
ax.axvline(end_dtp,   color='k', linestyle=':', linewidth=0.8, zorder=2)
ax.scatter([start_dtp, end_dtp], [0, 0],
           c='k', marker='o', s=20, zorder=6)
ax.annotate('Start', xy=(start_dtp, 0), xytext=( 3, 3),
            textcoords='offset points', ha='left',  va='bottom', fontsize=8)
ax.annotate('End',   xy=(end_dtp,   0), xytext=(-3, 3),
            textcoords='offset points', ha='right', va='bottom', fontsize=8)

ax.set_xlabel('downrange (m)')
ax.set_ylabel('cross track (m)')
ax.set_xlim(dtp_range)
ax.set_aspect('equal')

fig.savefig(HERE / 'taxiNetTube.pdf', dpi=300)
print("wrote taxiNetTube.pdf")
