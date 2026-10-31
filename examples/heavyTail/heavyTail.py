"""
Heavy-Tailed Additive Noise on a Linear System -- manuscript Section 5.1 (sec:heavyTail).

Example 1 (ex:linear) revisited with a multivariate Cauchy disturbance and median-based
initialization (Algorithm alg:intialization_empirical), comparing the scenario and DKW
constructions.

Disturbance:  multivariate Cauchy with the location and scale of Example 1,
        w_k = mu_w + z_k / sqrt(u_k),   z_k ~ N(0, Sigma_w),   u_k ~ chi2_1.
    The system matrix A, the horizon T and the initial distribution P_{x_0} are unchanged.

Accuracy:  both constructions certify the same whole-trajectory accuracy of 0.9 at confidence
    1 - beta = 0.99.
    Scenario, Delta = 0.1:                certifies 1 - Delta = 0.9.
    DKW, Delta_emp = epsilon = 0.05:      certifies 1 - Delta_emp - epsilon = 0.9.
    The DKW guarantee therefore meets the requested accuracy rather than falling epsilon short
    of it.

Gaussian control:  a Gaussian control at the identical setting is run alongside, since the
    Example 1 volumes quoted in the manuscript were obtained at Delta = 0.001 and are not
    comparable with these.

Figure:  two panels.
    (a)  x_1 over k for one dataset with 10^4 initialization trajectories; scenario red, DKW
         green, 100 test trajectories blue.
    (b)  median tube volume against the number of initialization trajectories across 20
         datasets, 25th-75th percentiles shaded, log axes.

Writes heavyTail.pdf (Figure 4) into this folder.

Run from the repository root:  MPLBACKEND=Agg python examples/heavyTail/heavyTail.py
"""
import time
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import scipy as sp

import saverToolbox as saver
import saverToolbox.tubeUtils as tu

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

fig_width = 390 / 72.27          # ~5.4in

BASE_SEED = 112


# =============================================================================
# Example 1 system (ex:linear), unchanged from examples/linearSystem/linearSystem.py
# =============================================================================
A = np.array([[-0.7, -1.0],
              [1.0, -0.7]])
B = np.array([[0.0], [0.0]])

dT = 0.1
Ad, Bd, Cd, Dd, dt = sp.signal.cont2discrete((A, B, np.eye(2), 0), dT)

T = 10  # time slices k = 0..9, manuscript horizon T = 9
mu_x0 = np.array([10.0, 10.0])
cov_x0 = np.eye(2)
mu_w = np.array([0.0, 0.0])
cov_w = np.array([[1.0, 0.5],
                  [0.5, 2.0]])

L_w = np.linalg.cholesky(cov_w)
L_x0 = np.linalg.cholesky(cov_x0)


def draw_disturbance(N, rng, family):
    """Disturbance draws, (2, N).

    'cauchy'   -- multivariate Cauchy w = mu_w + z / sqrt(u), z ~ N(0, cov_w), u ~ chi2_1.  The
                  shared chi-square denominator makes this the elliptical multivariate Cauchy, so
                  the components stay correlated through cov_w.
    'gaussian' -- w ~ N(mu_w, cov_w), the disturbance of Example 1, used as a control at the same
                  certification setting.
    """
    z = rng.standard_normal((N, 2)) @ L_w.T
    if family == 'gaussian':
        return (mu_w + z).T
    u = rng.chisquare(1, size=N)
    return (mu_w + z / np.sqrt(u)[:, None]).T


def simulate_trajectories(N, rng, family='cauchy'):
    """x_{k+1} = Ad x_k + w_k with x_0 ~ N(mu_x0, cov_x0).  Returns (2, N, T)."""
    x = np.empty((2, N, T))
    x[:, :, 0] = (mu_x0 + rng.standard_normal((N, 2)) @ L_x0.T).T
    for t in range(T - 1):
        x[:, :, t + 1] = Ad @ x[:, :, t] + draw_disturbance(N, rng, family)
    return x


# =============================================================================
# Certification parameters
# =============================================================================
# Both constructions are held to the SAME certified whole-trajectory accuracy.
#   scenario : certifies 1 - Delta                        (eq:scenarioSamples)
#   DKW      : certifies max(0, 1 - Delta_emp - epsilon)  (Corollary corr:estimate_tube_prob)
# The total DKW budget Delta_emp + epsilon equals the scenario's Delta, so that
# 1 - Delta_emp - epsilon meets the requested accuracy rather than falling epsilon short of it.
# The split matters.  A larger epsilon costs fewer trajectories (the count goes as 1/epsilon^2) but
# leaves a smaller empirical budget Delta_emp, pushing the per-slice quantile deeper into the tail
# and inflating the levels.  Weighting towards Delta_emp is the opposite trade.  At the even split
# epsilon = Delta_emp = 0.05 used here the requirement is 152,019 trajectories.  (epsilon, Delta_emp) =
# (0.08, 0.02) needs 59,383 but gives a much larger tube (heavyTailSweep.py tabulates the trade-off),
# and (0.02, 0.08) would need 950,113.
ACCURACY = 0.9

beta = 0.01
Delta = round(1.0 - ACCURACY, 12)   # 0.1, scenario violation budget
Delta_emp = 0.05                # DKW empirical violation budget
epsilon = 0.05                  # DKW CDF error;  Delta_emp + epsilon = Delta
initZeroLevel = 2.0

N_INIT_LIST = [10, 100, 1000, 10000]
N_DATASETS = 20
N_TEST = 100_000

ACC_SCENARIO = round(1.0 - Delta, 12)
ACC_DKW_CERTIFIED = round(max(0.0, 1.0 - Delta_emp - epsilon), 12)
assert np.isclose(ACC_SCENARIO, ACCURACY) and np.isclose(ACC_DKW_CERTIFIED, ACCURACY)


def trajectory_coverage(levelSets, theta, x_test):
    """Fraction of test trajectories inside every slice of the certified tube."""
    inside = np.ones(x_test.shape[1], dtype=bool)
    for t in range(T):
        inside &= (levelSets[t].eval(x_test[:, :, t], 0.0) <= theta[t])
    return float(inside.mean())


def run_dataset(N_init, seedseq, keep_tube=False, family='cauchy'):
    """One dataset: independent initialization, certification and test trajectories."""
    s_init, s_scen, s_dkw, s_test = [np.random.default_rng(c) for c in seedseq.spawn(4)]

    # --- initialization (Algorithm alg:intialization_empirical, empirical median) ---
    x_init = simulate_trajectories(N_init, s_init, family)
    centers = np.median(x_init, axis=1)
    levelSets = [saver.levelSetFunction.norm(centers[:, t].copy(), initZeroLevel) for t in range(T)]

    v1Scenario = saver.usingScenario(beta, Delta, levelSets, 'tube', T=T, verbose=False)
    v1DKW = saver.usingDKW(epsilon, beta, Delta_emp, levelSets, 'tube', T=T, verbose=False)
    N_scenario = int(v1Scenario.samplesRequired())
    N_dkw = int(v1DKW.samplesRequired())

    # --- certification trajectories (independent of the initialization batch) ---
    t0 = time.perf_counter()
    xSample = simulate_trajectories(N_scenario, s_scen, family)
    t_sim_scenario = time.perf_counter() - t0

    t0 = time.perf_counter()
    xSample2 = simulate_trajectories(N_dkw, s_dkw, family)
    t_sim_dkw = time.perf_counter() - t0

    # --- level selection ---
    v1Scenario.addSamples(xSample)
    v1Scenario.modifySet()
    t_sel_scenario = v1Scenario.info["timings"]["selection_s"]
    theta_scenario = np.asarray(v1Scenario.theta, dtype=float).copy()

    # Both DKW rules read the same scores of the same trajectories.  Equal allocation gives each
    # slice the budget Delta_emp / T; the joint rule (opt:levelSelectionDKW) minimises sum_k theta_k
    # subject to the shared budget sum_k m_k <= floor(N Delta_emp).
    v1DKW.addSamples(xSample2)
    del xSample2
    v1DKW.modifySet(rule='equal')
    t_sel_dkw_equal = v1DKW.info["timings"]["selection_s"]
    theta_dkw_equal = np.asarray(v1DKW.theta, dtype=float).copy()

    v1DKW.modifySet(rule='joint')
    t_sel_dkw = v1DKW.info["timings"]["selection_s"]
    theta_dkw = np.asarray(v1DKW.theta, dtype=float).copy()
    m_k = v1DKW.info["m_k"]

    # --- held-out evaluation ---
    t0 = time.perf_counter()
    x_test = simulate_trajectories(N_TEST, s_test, family)
    t_sim_test = time.perf_counter() - t0
    cov_scenario = trajectory_coverage(levelSets, theta_scenario, x_test)
    cov_dkw = trajectory_coverage(levelSets, theta_dkw, x_test)
    cov_dkw_equal = trajectory_coverage(levelSets, theta_dkw_equal, x_test)

    out = {
        "N_scenario": N_scenario, "N_dkw": N_dkw,
        "volume_scenario": tu.tube_volume(levelSets, theta_scenario)[0],
        "volume_dkw": tu.tube_volume(levelSets, theta_dkw)[0],
        "volume_dkw_equal": tu.tube_volume(levelSets, theta_dkw_equal)[0],
        "coverage_scenario": cov_scenario, "coverage_dkw": cov_dkw,
        "coverage_dkw_equal": cov_dkw_equal,
        "m_k_joint": [int(v) for v in m_k],
        "t_sim_scenario_s": t_sim_scenario, "t_sim_dkw_s": t_sim_dkw, "t_sim_test_s": t_sim_test,
        "t_sel_scenario_s": t_sel_scenario, "t_sel_dkw_s": t_sel_dkw,
        "t_sel_dkw_equal_s": t_sel_dkw_equal,
    }
    if keep_tube:
        out["_tube"] = {"levelSets": levelSets, "theta_scenario": theta_scenario,
                        "theta_dkw": theta_dkw, "x_test": x_test[:, :100, :].copy()}
    return out


# =============================================================================
# Run the study
# =============================================================================
print("Heavy-tailed additive noise on a linear system (Section 5.1)")
print(f"T = {T}, beta = {beta}, r_k = {initZeroLevel}")
print(f"Certified accuracy {ACCURACY} for both constructions:")
print(f"  scenario: Delta = {Delta}                      -> certifies 1 - Delta       = {ACC_SCENARIO}")
print(f"  DKW:      Delta_emp = {Delta_emp}, epsilon = {epsilon} -> certifies 1 - Delta_emp - eps = {ACC_DKW_CERTIFIED}")

root_seq = np.random.SeedSequence(BASE_SEED)
per_ninit_seqs = dict(zip(N_INIT_LIST, root_seq.spawn(len(N_INIT_LIST))))

results = {n: [] for n in N_INIT_LIST}
tube_for_figure = None
t_wall = time.perf_counter()

for N_init in N_INIT_LIST:
    ds_seqs = per_ninit_seqs[N_init].spawn(N_DATASETS)
    for d, seq in enumerate(ds_seqs):
        keep = (N_init == N_INIT_LIST[-1] and d == 0)
        r = run_dataset(N_init, seq, keep_tube=keep)
        if keep:
            tube_for_figure = r.pop("_tube")
        results[N_init].append(r)
    vols_s = np.array([r["volume_scenario"] for r in results[N_init]])
    vols_d = np.array([r["volume_dkw"] for r in results[N_init]])
    print(f"  N_init = {N_init:>5d}: median volume  scenario {np.median(vols_s):.4g}   "
          f"DKW {np.median(vols_d):.4g}   ratio {np.median(vols_s) / np.median(vols_d):.3g}")

# Gaussian control at the identical certification setting and initialization rule, so that the
# heavy-tailed volumes have a like-for-like comparison.
gauss_seqs = np.random.SeedSequence(BASE_SEED + 1).spawn(N_DATASETS)
gauss = [run_dataset(N_INIT_LIST[-1], sq, family='gaussian') for sq in gauss_seqs]
gv_s = np.median([r["volume_scenario"] for r in gauss])
gv_d = np.median([r["volume_dkw"] for r in gauss])
print(f"  Gaussian control (N_init = {N_INIT_LIST[-1]}): median volume  scenario {gv_s:.6g}   "
      f"DKW {gv_d:.6g}   ratio {gv_s / gv_d:.3g}")

print(f"Total wall clock: {time.perf_counter() - t_wall:.1f} s")


# =============================================================================
# Numbers for Section 5.1
# =============================================================================
def q(vals):
    v = np.asarray(vals, dtype=float)
    return np.median(v), np.percentile(v, 25), np.percentile(v, 75)


N_MAIN = N_INIT_LIST[-1]
main = results[N_MAIN]
one = main[0]                                    # the dataset drawn in panel (a)

med_s, q25_s, q75_s = q([r["volume_scenario"] for r in main])
med_d, q25_d, q75_d = q([r["volume_dkw"] for r in main])

cov_s = np.array([r["coverage_scenario"] for r in main])
cov_d = np.array([r["coverage_dkw"] for r in main])
n_meet_s = int(np.sum(cov_s >= ACC_SCENARIO))
n_meet_d = int(np.sum(cov_d >= ACC_DKW_CERTIFIED))

t_sim_s = np.median([r["t_sim_scenario_s"] for r in main])
t_sim_d = np.median([r["t_sim_dkw_s"] for r in main])
t_sel_s = np.median([r["t_sel_scenario_s"] for r in main])
t_sel_d = np.median([r["t_sel_dkw_s"] for r in main])

med_by_ninit = {n: (q([r["volume_scenario"] for r in results[n]])[0],
                    q([r["volume_dkw"] for r in results[n]])[0]) for n in N_INIT_LIST}

print("\n" + "=" * 78)
print("NUMBERS FOR SECTION 5.1")
print("=" * 78)
print(f"Trajectory counts: scenario {one['N_scenario']:,}   DKW {one['N_dkw']:,}   "
      f"(factor {one['N_dkw'] / one['N_scenario']:.1f}); test {N_TEST:,} per dataset; "
      f"{N_DATASETS} datasets per initialization count.")

print(f"\n[Fig. (a), one dataset with {N_MAIN:,} initialization trajectories]")
print(f"  scenario tube volume  = {one['volume_scenario']:.6g}")
print(f"  DKW tube volume       = {one['volume_dkw']:.6g}")
print(f"  ratio                 = {one['volume_scenario'] / one['volume_dkw']:.4g}")
th_s = np.asarray(tube_for_figure["theta_scenario"], dtype=float)
th_d = np.asarray(tube_for_figure["theta_dkw"], dtype=float)
pos = th_d > 0
print(f"  scenario level below the DKW level at {int(np.sum(th_s < th_d))} of {T} time steps, above it at "
      f"time steps {np.flatnonzero(th_s >= th_d).tolist()}, largest scenario/DKW level ratio "
      f"{np.max(th_s[pos] / th_d[pos], initial=-np.inf):.4g}")

print(f"\n[Across the {N_DATASETS} datasets at {N_MAIN:,} initialization trajectories]")
print(f"  median volume scenario = {med_s:.6g}   (IQR {q25_s:.4g} to {q75_s:.4g}, factor {q75_s / q25_s:.3g})")
print(f"  median volume DKW      = {med_d:.6g}   (IQR {q25_d:.4g} to {q75_d:.4g}, factor {q75_d / q25_d:.3g})")
print(f"  factor scenario/DKW    = {med_s / med_d:.4g}")
cov_gs = np.array([r["coverage_scenario"] for r in gauss])
cov_gd = np.array([r["coverage_dkw"] for r in gauss])
print(f"\n[Gaussian control, same setting, same initialization rule, {N_DATASETS} datasets]")
print(f"  median volume scenario = {gv_s:.6g}   DKW = {gv_d:.6g}   factor {gv_s / gv_d:.4g}")
_, gq25_s, gq75_s = q([r["volume_scenario"] for r in gauss])
_, gq25_d, gq75_d = q([r["volume_dkw"] for r in gauss])
print(f"  IQR factor scenario {gq75_s / gq25_s:.3g}   DKW {gq75_d / gq25_d:.3g}")
print(f"  Cauchy / Gaussian:  scenario {med_s / gv_s:.4g}x   DKW {med_d / gv_d:.4g}x")
print(f"  coverage: scenario {np.median(cov_gs):.6f} ({int(np.sum(cov_gs >= ACC_SCENARIO))}/{N_DATASETS} meet "
      f"{ACC_SCENARIO}), DKW {np.median(cov_gd):.6f} "
      f"({int(np.sum(cov_gd >= ACC_DKW_CERTIFIED))}/{N_DATASETS} meet {ACC_DKW_CERTIFIED})")
print("  NOTE: Example 1's volumes (linearSystem.py) are computed at Delta = 0.001 with mean")
print("        initialization and are NOT comparable with the numbers above.")

print(f"\n[Held-out accuracy, {N_DATASETS} datasets]")
print(f"  scenario: certified 1-Delta = {ACC_SCENARIO}; attained in "
      f"{n_meet_s}/{N_DATASETS} datasets; median coverage {np.median(cov_s):.6f}")
print(f"  DKW:      certified 1-Delta-epsilon = {ACC_DKW_CERTIFIED}; attained in "
      f"{n_meet_d}/{N_DATASETS} datasets; median coverage {np.median(cov_d):.6f}")

med_de, q25_de, q75_de = q([r["volume_dkw_equal"] for r in main])
cov_de = np.array([r["coverage_dkw_equal"] for r in main])
print(f"\n[DKW level-selection rule, same scores, same {one['N_dkw']:,} trajectories]")
print(f"  equal allocation (Delta_k = Delta_emp/T): median volume {med_de:.6g}  "
      f"(IQR {q25_de:.4g} to {q75_de:.4g}), median coverage {np.median(cov_de):.6f}")
print(f"  joint (opt:levelSelectionDKW):            median volume {med_d:.6g}  "
      f"(IQR {q25_d:.4g} to {q75_d:.4g}), median coverage {np.median(cov_d):.6f}")
print(f"  joint improves volume by {med_de / med_d:.3g}x at no extra sample cost; "
      f"selection {np.median([r['t_sel_dkw_equal_s'] for r in main]) * 1e3:.1f} ms -> "
      f"{np.median([r['t_sel_dkw_s'] for r in main]) * 1e3:.0f} ms")
print(f"  joint exclusions m_k (dataset 0): {one['m_k_joint']}")

print("\n[Cost per dataset, median]")
print(f"  simulation: scenario {t_sim_s:.3f} s, DKW {t_sim_d:.3f} s "
      f"(DKW - scenario = {t_sim_d - t_sim_s:.3f} s), test {np.median([r['t_sim_test_s'] for r in main]):.3f} s")
print(f"  level selection: scenario {t_sel_s * 1e3:.2f} ms, DKW {t_sel_d * 1e3:.2f} ms")

print("\n[Fig. (b), median volume against initialization trajectories]")
for n in N_INIT_LIST:
    ms, md = med_by_ninit[n]
    _, a25, a75 = q([r["volume_scenario"] for r in results[n]])
    _, b25, b75 = q([r["volume_dkw"] for r in results[n]])
    print(f"  N_init = {n:>5d}:  scenario {ms:.6g} (IQR factor {a75 / a25:.3g})   "
          f"DKW {md:.6g} (IQR factor {b75 / b25:.3g})")
first, last = N_INIT_LIST[0], N_INIT_LIST[-1]
print(f"  scenario: {med_by_ninit[first][0]:.6g} -> {med_by_ninit[last][0]:.6g}  "
      f"(factor {med_by_ninit[last][0] / med_by_ninit[first][0]:.4g})")
print(f"  DKW:      {med_by_ninit[first][1]:.6g} -> {med_by_ninit[last][1]:.6g}  "
      f"(factor {med_by_ninit[last][1] / med_by_ninit[first][1]:.4g})")
print("  step-to-step change in median volume:")
for i in range(len(N_INIT_LIST) - 1):
    a, b = N_INIT_LIST[i], N_INIT_LIST[i + 1]
    ds = 100 * (med_by_ninit[b][0] - med_by_ninit[a][0]) / med_by_ninit[a][0]
    dd = 100 * (med_by_ninit[b][1] - med_by_ninit[a][1]) / med_by_ninit[a][1]
    print(f"    {a:>5d} -> {b:<6d}: scenario {ds:+7.2f}%   DKW {dd:+7.2f}%")
print("=" * 78)

# =============================================================================
# Figure: (a) x_1 over k for one dataset;  (b) median volume vs initialization count
# =============================================================================
fig, (axA, axB) = plt.subplots(1, 2, figsize=(fig_width, fig_width * (1 / 3)),
                               constrained_layout=True)

# ---- panel (a) ----
# Both constructions are drawn superimposed at each k, scenario behind DKW, in the style of
# examples/linearSystem/linearSystem.py.  The axis is symlog because the levels span several decades.
tube = tube_for_figure
ks = np.arange(T)
for i in range(tube["x_test"].shape[1]):
    axA.plot(ks, tube["x_test"][0, i, :], color='b', alpha=0.15, linewidth=0.4, zorder=5)
for t in range(T):
    c1 = tube["levelSets"][t].center[0]
    r_s = max(initZeroLevel + tube["theta_scenario"][t], 0.0)
    r_d = max(initZeroLevel + tube["theta_dkw"][t], 0.0)
    axA.plot([t, t], [c1 - r_s, c1 + r_s], 'r', linewidth=3.0, solid_capstyle='butt', zorder=2)
    axA.plot([t, t], [c1 - r_d, c1 + r_d], 'g', linewidth=1.5, solid_capstyle='butt', zorder=3)
axA.set_yscale('symlog', linthresh=10)
axA.set_xlim(-0.5, T - 0.5)
axA.set_xlabel('$k$')
axA.set_ylabel('$x_1$')
axA.set_xticks(np.arange(0, T, 2))
axA.grid(True, linestyle=':', linewidth=0.5, alpha=0.7)
axA.set_title('(a)')

# ---- panel (b) ----
ninits = np.array(N_INIT_LIST, dtype=float)
for key, color in (("volume_scenario", 'r'), ("volume_dkw", 'g')):
    med = np.array([q([r[key] for r in results[n]])[0] for n in N_INIT_LIST])
    lo = np.array([q([r[key] for r in results[n]])[1] for n in N_INIT_LIST])
    hi = np.array([q([r[key] for r in results[n]])[2] for n in N_INIT_LIST])
    axB.fill_between(ninits, lo, hi, color=color, alpha=0.2, linewidth=0)
    axB.plot(ninits, med, color=color,
             linewidth=3.0 if color == 'r' else 1.5, marker='o', markersize=3)
axB.set_xscale('log')
axB.set_yscale('log')
axB.set_xlabel(r'set initialization trajectories, $N_{\mathrm{init}}$')
axB.set_ylabel('tube volume')
axB.grid(True, linestyle=':', linewidth=0.5, alpha=0.7)
axB.set_title('(b)')

fig.savefig(HERE / 'heavyTail.pdf', dpi=300)
print(f"wrote {HERE.relative_to(HERE.parents[1]) / 'heavyTail.pdf'}")
