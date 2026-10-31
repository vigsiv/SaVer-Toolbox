"""
DKW Split and Level-Selection Sweep -- companion to manuscript Section 5.1 (not in the paper).

Companion sweep for heavyTail.py in this folder. It maps the two free parameters of the DKW
construction once the certified whole-trajectory accuracy is fixed at 0.9.

Split:  the budget is split between the CDF error epsilon and the empirical violation budget
    Delta_emp, with Delta_emp + epsilon = Delta = 0.1 throughout.

Level selection:  two rules are compared.
    Equal:    per-slice allocation Delta_k = Delta_emp/T, the default rule of usingDKW.modifySet.
    Joint:    the single optimisation opt:levelSelectionDKW, usingDKW.modifySet(rule='joint'), solved
              exactly by dynamic programming at every split (no greedy fallback).

Design:  paired. One certification stream per dataset; each split reads a nested prefix of it
    (a prefix of an i.i.d. stream is i.i.d., so every split keeps its own guarantee), and every
    split/rule pair is evaluated on the same test set.

Writes the trade-off table heavyTailSweepTable.csv and heavyTailSweepTable.tex into this
folder.  The factor 1.6 that Section 5.1 quotes for the joint rule comes from heavyTail.py, and the
0.05/0.05 row here agrees.

Run from the repository root:  MPLBACKEND=Agg python examples/heavyTail/heavyTailSweep.py
"""
import csv
import time
from pathlib import Path

import numpy as np
from scipy.linalg import expm

import saverToolbox as saver
import saverToolbox.tubeUtils as tu

HERE = Path(__file__).resolve().parent

T, beta, ACC = 10, 0.01, 0.9
Delta = round(1 - ACC, 12)
R = 2.0
D = 10                      # datasets
N_INIT, N_TEST = 10_000, 100_000
EPS = [0.09, 0.08, 0.07, 0.06, 0.05, 0.04, 0.03, 0.02]
SPLITS = [(e, round(Delta - e, 12)) for e in EPS]
N_OF = {e: tu.samples_required_dkw(e, beta, T) for e in EPS}
N_MAX = max(N_OF.values())
N_SCEN = tu.samples_required_scenario(beta, Delta, T)
print(f"scenario N={N_SCEN};  DKW N by eps: " + ", ".join(f"{e}:{N_OF[e]:,}" for e in EPS))


# Example 1 (manuscript ex:linear): x_{k+1} = Ad x_k + w_k, zero-order-hold discretisation at dT = 0.1
A_EX1 = np.array([[-0.7, -1.0], [1.0, -0.7]])
DT_EX1 = 0.1
AD_EX1 = expm(A_EX1 * DT_EX1)  # cont2discrete with B = 0 (any hold) gives exactly expm(A dT)
MU_X0_EX1 = np.array([10.0, 10.0])
COV_X0_EX1 = np.eye(2)
COV_W_EX1 = np.array([[1.0, 0.5], [0.5, 2.0]])


def mvt_scale_matrix(cov, df):
    """Scale matrix for ``mvt_rvs`` so that ``df > 2`` is variance-matched (covariance equals
    ``cov``) and ``df <= 2`` (Cauchy is ``df = 1``) is scale-matched (scale matrix equals ``cov``)."""
    cov = np.asarray(cov, dtype=float)
    return cov * (df - 2.0) / df if df > 2 else cov


def mvt_rvs(mean, scale_mat, df, size, rng):
    """Elliptical multivariate Student-t draws: ``z ~ N(0, scale_mat)``, ``u ~ chi2(df)/df``,
    ``w = mean + z / sqrt(u)``.  Returns ``(size, n)``.  A single chi-square divisor is shared
    across the dimensions, as in the multivariate t."""
    mean = np.asarray(mean, dtype=float)
    L = np.linalg.cholesky(np.asarray(scale_mat, dtype=float))
    z = rng.standard_normal((size, mean.size)) @ L.T
    u = rng.chisquare(df, size=size) / df
    return mean + z / np.sqrt(u)[:, None]


def draw_disturbance(disturbance, cov, size, rng, mean=None):
    """Draw ``size`` vectors from a family: ``'gaussian'``, ``('t', df)`` (variance-matched for
    ``df > 2``, scale-matched otherwise) or ``'cauchy'`` (= ``('t', 1)``, scale-matched)."""
    cov = np.asarray(cov, dtype=float)
    n = cov.shape[0]
    mean = np.zeros(n) if mean is None else np.asarray(mean, dtype=float)
    if disturbance == "gaussian":
        L = np.linalg.cholesky(cov)
        return mean + rng.standard_normal((size, n)) @ L.T
    if disturbance == "cauchy":
        disturbance = ("t", 1)
    if isinstance(disturbance, (tuple, list)) and disturbance[0] == "t":
        df = float(disturbance[1])
        return mvt_rvs(mean, mvt_scale_matrix(cov, df), df, size, rng)
    raise ValueError(f"unknown disturbance family {disturbance!r}")


def simulate_linear(N, T, rng, disturbance="gaussian", cov_w=COV_W_EX1, mu_x0=MU_X0_EX1,
                    cov_x0=COV_X0_EX1, Ad=AD_EX1, dtype=np.float64):
    """x_{k+1} = Ad x_k + w_k with x_0 ~ N(mu_x0, cov_x0) (always Gaussian) and ``w_k`` from
    ``disturbance``.  Returns ``(2, N, T)``."""
    n = Ad.shape[0]
    x = np.empty((n, N, T), dtype=dtype)
    x[:, :, 0] = draw_disturbance("gaussian", cov_x0, N, rng, mean=mu_x0).T
    for t in range(T - 1):
        w = draw_disturbance(disturbance, cov_w, N, rng).T
        x[:, :, t + 1] = Ad @ x[:, :, t] + w
    return x


def _fmt(v, fmt):
    if v is None:
        return ""
    if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.integer, np.floating)):
        return str(v)
    if isinstance(v, (float, np.floating)) and np.isnan(v):
        return "nan"
    return fmt.format(v)


def write_table(name, rows, columns, formats, caption=None, label=None, tex_columns=None, header=None):
    """Write ``rows`` (dicts) as ``<name>.csv`` (every column, full precision) and a LaTeX ``tabular``
    fragment ``<name>.tex`` (``tex_columns``, default all) next to this script, with ``formats``
    giving the .tex format per column.  ``header`` replaces the .tex header row with LaTeX lines."""
    csv_path, tex_path = HERE / f"{name}.csv", HERE / f"{name}.tex"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({c: _fmt(r.get(c), "{:.10g}") for c in columns})
    esc = lambda s: str(s).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")
    columns = tex_columns or columns
    lines = ["% generated by examples/heavyTail/heavyTailSweep.py -- do not edit",
             r"\begin{tabular}{" + "l" + "r" * (len(columns) - 1) + "}", r"\hline",
             *(header or [" & ".join(esc(c) for c in columns) + r" \\"]), r"\hline"]
    for r in rows:
        lines.append(" & ".join(esc(_fmt(r.get(c), formats.get(c, "{:g}"))) for c in columns) + r" \\")
    lines += [r"\hline", r"\end{tabular}"]
    if caption:
        lines.insert(0, f"% caption: {caption}")
    if label:
        lines.insert(0, f"% label: {label}")
    tex_path.write_text("\n".join(lines) + "\n")
    return csv_path, tex_path


rows = {}
t_all = time.time()
for d in range(D):
    ss = np.random.SeedSequence(5000 + d).spawn(3)
    g_init, g_cert, g_test = (np.random.default_rng(c) for c in ss)
    xi = simulate_linear(N_INIT, T, g_init, disturbance='cauchy')
    ls = tu.init_from_samples(xi, 'median', R)
    x = simulate_linear(N_MAX, T, g_cert, disturbance='cauchy')
    x_scen = x[:, :N_SCEN, :].copy()          # the scenario certifier reads the first N_SCEN trajectories
    S = tu.scores(ls, x); del x
    xt = simulate_linear(N_TEST, T, g_test, disturbance='cauchy')
    St = tu.scores(ls, xt); del xt

    def cov(theta):
        return float((St <= np.asarray(theta)[None, :]).all(axis=1).mean())

    sc = saver.usingScenario(beta, Delta, ls, 'tube', T=T, verbose=False)
    assert sc.samplesRequired() == N_SCEN
    sc.addSamples(x_scen); del x_scen
    th = sc.modifySet()
    rows.setdefault(('scenario', None), []).append((tu.tube_volume(ls, th)[0], cov(th), N_SCEN))

    for eps, de in SPLITS:
        Ns = N_OF[eps]
        dk = saver.usingDKW(eps, beta, de, ls, 'tube', T=T, verbose=False)
        assert dk.samplesRequired() == Ns
        dk.samples = S[:Ns]                   # a prefix of the one certification stream
        te = dk.modifySet()
        rows.setdefault(('equal', eps), []).append((tu.tube_volume(ls, te)[0], cov(te), Ns))
        tj = dk.modifySet(rule='joint', max_dp_ops=float('inf'))
        rows.setdefault(('joint', eps), []).append((tu.tube_volume(ls, tj)[0], cov(tj), Ns))
    print(f"  dataset {d+1}/{D} done ({time.time()-t_all:.0f}s)", flush=True)

def agg(key):
    v = np.array([r[0] for r in rows[key]]); c = np.array([r[1] for r in rows[key]])
    return np.median(v), np.percentile(v, 75) / np.percentile(v, 25), np.median(c), c.min(), rows[key][0][2]

msc, isc, csc, cmsc, _ = agg(('scenario', None))
print(f"\nscenario: N={N_SCEN}  median vol {msc:.4g}  IQRratio {isc:.2f}  cov {csc:.4f} (min {cmsc:.4f})")
print(f"\n{'eps':>5} {'D_emp':>6} {'N':>9} | {'equal vol':>10} {'IQR':>5} {'sc/eq':>6} | {'joint vol':>10} {'IQR':>5} {'sc/jt':>6} {'jt gain':>7} | {'cov eq':>7} {'cov jt':>7}")
out = []
for eps, de in SPLITS:
    me, ie, ce, cme, N = agg(('equal', eps))
    mj, ij, cj, cmj, _ = agg(('joint', eps))
    print(f"{eps:>5} {de:>6} {N:>9,} | {me:>10.4g} {ie:>5.2f} {msc/me:>6.2f} | {mj:>10.4g} {ij:>5.2f} {msc/mj:>6.2f} {me/mj:>7.2f} | {ce:>7.4f} {cj:>7.4f}")
    out.append(dict(eps=eps, Delta_emp=de, N=N, equal_vol=me, equal_iqr=ie, joint_vol=mj,
                    joint_iqr=ij, joint_gain=me/mj, cov_equal=ce, cov_joint=cj,
                    cov_equal_min=cme, cov_joint_min=cmj))
csv_path, tex_path = write_table(
    "heavyTailSweepTable", out,
    columns=["eps", "Delta_emp", "N", "equal_vol", "equal_iqr", "joint_vol", "joint_iqr", "joint_gain",
             "cov_equal", "cov_joint", "cov_equal_min", "cov_joint_min"],
    formats={"eps": "{:.2f}", "Delta_emp": "{:.2f}", "N": "{:,d}", "equal_vol": "{:.4g}", "equal_iqr": "{:.2f}",
             "joint_vol": "{:.4g}", "joint_iqr": "{:.2f}", "joint_gain": "{:.2f}", "cov_equal": "{:.4f}",
             "cov_joint": "{:.4f}", "cov_equal_min": "{:.4f}", "cov_joint_min": "{:.4f}"},
    caption=f"DKW split and level-selection sweep at accuracy {ACC}, confidence {1 - beta}, {D} datasets; "
            f"scenario N={N_SCEN}, median volume {msc:.4g}, IQR ratio {isc:.2f}, coverage {csc:.4f}",
    label="tab:heavyTailSweep")
print(f"wrote {csv_path.relative_to(HERE.parents[1])}, {tex_path.relative_to(HERE.parents[1])}")
print(f"\ntotal {time.time()-t_all:.0f}s; all coverages >= 0.9: "
      f"{all(r['cov_equal_min']>=0.9 and r['cov_joint_min']>=0.9 for r in out)}")
