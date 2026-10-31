"""
Probabilistically Robustifying a Conformal Reach Tube: DDReach -- manuscript Section 5.4.2.

Takes the reported flowpipe of Hashemi, Lindemann and Deshmukh (TCAD 2024) on their 2-D nonlinear
benchmark at delta = 0.95 over a horizon of 50, represents it as a sequence of sublevel set
functions, and re-certifies it with both SAVER-Tubes constructions.

Comparison:  their method selects one scalar for the whole trajectory; SAVER selects one level per
    time step. Their box is a marginal conformal guarantee; both
    SAVER tubes are confidence-qualified at 1 - beta = 0.99.

Candidate:  for each time step, ScaledBox(c_k, rho_k) with c_k = (hi + lo) / 2 and
    rho_k = (hi - lo) / 2, so g_k(x) = max_j |x_j - c_kj| / rho_kj - 1: theta = 0 is their box
    exactly, and {g_k <= theta} is their box scaled by 1 + theta about its centre. Two
    candidates, q and m, are certified; d_* is drawn for reference only.
    q      from their quantile-trained surrogate (primary), certified.
    m      from their MSE-trained surrogate, certified.
    d_*    the pointwise envelope of their 40,000 test trajectories, drawn for reference only;
           it is never certified.

Accuracy:  both constructions certify whole-trajectory accuracy 0.95 at confidence 0.99.
    Scenario, Delta = 0.05:                   1,760 trajectories.
    DKW, Delta_emp = 0.02, epsilon = 0.03:    13,337,557 trajectories, a factor of 7,578.

The DKW trajectories are drawn in chunks on one stream shared by both candidates, and each
certifier keeps only its per-slice top floor(N Delta_emp / T) + 1 scores, which is exactly what the
equal-allocation level reads, so nothing is approximated and no trajectory is stored.

Writes Table 2 (ddreachTable.csv / .tex) and Figure 8 (ddreach.pdf) into this folder.

Run from the repository root:  MPLBACKEND=Agg python examples/improveConformalReach/ddreach.py
"""
import csv
import hashlib
import time
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

import saverToolbox as saver
import saverToolbox.tubeUtils as tu

# Global rcParams for paper (examples/linearSystem/linearSystem.py)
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

fig_width = 390 / 72.27

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]

SEED = 202609215
STREAMS = ["unused_0", "unused_1", "unused_2", "test", "unused_4", "unused_5",
           "cert_scenario", "cert_dkw"]          # positions fix the spawn keys, so the unused names stay
T_CODE = 51                                       # k = 0..50
N_DIM = 2
COV_M = 0.0025                                    # measurement-noise variance on recorded states
BETA = 0.01
DELTA_SCENARIO = 0.05                             # scenario certifies 1 - Delta = 0.95
DELTA_EMP = 0.02                                  # DKW empirical violation budget
EPSILON = 0.03                                    # 1 - Delta_emp - epsilon = 0.95
N_TEST = 200_000
DKW_CHUNK = 500_000
CSV_SHA256_PREFIX = "a6321ec31fd67bdd"

timings = {}


# =============================================================================
# 1. Input
# =============================================================================
csv_path = HERE / "ddreachPeriodicBounds.csv"
# Git on Windows may check the file out with CRLF line endings, so the checksum ignores them
sha = hashlib.sha256(csv_path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
assert sha.startswith(CSV_SHA256_PREFIX), f"CSV sha256 {sha} does not start with {CSV_SHA256_PREFIX}"

lines = [ln for ln in csv_path.read_text().splitlines() if ln and not ln.startswith("#")]
header = lines[0].split(",")
rows = [ln.split(",") for ln in lines[1:]]
raw = {c: [r[i] for r in rows] for i, c in enumerate(header)}      # keep the strings for the check
val = {c: np.array([float(s) for s in raw[c]], dtype=float) for c in header}
assert len(rows) == T_CODE and [int(s) for s in raw["k"]] == list(range(T_CODE))
print(f"CSV {csv_path.name}: sha256 {sha[:16]}..., k = 0..{T_CODE - 1}")


# =============================================================================
# 2. System: discrete-time port of the DDReach periodic-motion benchmark
# =============================================================================
def simulate_ddreach_periodic(N, T, rng, cov_m=0.0, sigma_eta=1e-2, x0_half=0.5, dtype=np.float64):
    """Discrete-time port of the DDReach periodic-motion benchmark:

        x0 ~ Uniform([-0.5, 0.5]^2),  eta_k ~ N(0, sigma_eta^2 I)  (1e-4 I),
        x1' = 0.985 x2 + sin(0.5 x1) - 0.6 sin(x1 + x2) - 0.07 + eta1
        x2' = 0.985 x1 + cos(0.5 x2) - 0.6 cos(x1 + x2) - 0.07 + eta2

    ``cov_m`` is the (isotropic) variance of measurement noise added to the *recorded* states;
    the dynamics propagate the noise-free state.  Returns ``(2, N, T)``.
    """
    x = np.empty((2, N, T), dtype=dtype)
    s = rng.uniform(-x0_half, x0_half, size=(2, N))
    sig_m = float(np.sqrt(cov_m)) if cov_m > 0 else 0.0
    x[:, :, 0] = s + (sig_m * rng.standard_normal((2, N)) if sig_m > 0 else 0.0)
    for k in range(T - 1):
        x1, x2 = s[0], s[1]
        n1 = 0.985 * x2 + np.sin(0.5 * x1) - 0.6 * np.sin(x1 + x2) - 0.07
        n2 = 0.985 * x1 + np.cos(0.5 * x2) - 0.6 * np.cos(x1 + x2) - 0.07
        s = np.stack([n1, n2]) + sigma_eta * rng.standard_normal((2, N))
        x[:, :, k + 1] = s + (sig_m * rng.standard_normal((2, N)) if sig_m > 0 else 0.0)
    return x


# =============================================================================
# 3. Candidates
# =============================================================================
def build(prefix):
    lo = np.stack([val[f"{prefix}_lo_x1"], val[f"{prefix}_lo_x2"]])       # (2, T)
    hi = np.stack([val[f"{prefix}_hi_x1"], val[f"{prefix}_hi_x2"]])
    c = (hi + lo) / 2.0
    rho = (hi - lo) / 2.0
    boxes = [saver.levelSetFunction.ScaledBox(c[:, k].copy(), rho[:, k].copy())
             for k in range(T_CODE)]
    return boxes, c, rho


cands, centers, halfext = {}, {}, {}
for p in ("q", "m"):
    cands[p], centers[p], halfext[p] = build(p)

# theta = 0 must reproduce the CSV bounds at the precision the file carries
for p in ("q", "m"):
    for k in range(T_CODE):
        lo_b, hi_b = cands[p][k].bbox(0.0)
        for j, ax in enumerate(("x1", "x2")):
            assert f"{lo_b[j]:.6f}" == f"{float(raw[f'{p}_lo_{ax}'][k]):.6f}", (p, k, ax, "lo")
            assert f"{hi_b[j]:.6f}" == f"{float(raw[f'{p}_hi_{ax}'][k]):.6f}", (p, k, ax, "hi")
print("candidate boxes at theta = 0 reproduce the CSV bounds to 6 decimals")


vol_box = {p: tu.tube_volume(cands[p], 0.0)[0] for p in ("q", "m")}
print(f"their box volumes: q {vol_box['q']:.4f}, m {vol_box['m']:.4f}")

rngs, _ = tu.rng_streams(SEED, STREAMS)


# =============================================================================
# 4. Scenario
# =============================================================================
scen = {p: saver.usingScenario(BETA, DELTA_SCENARIO, cands[p], 'tube', T=T_CODE, verbose=False)
        for p in ("q", "m")}
N_SCEN = int(scen["q"].samplesRequired())
assert N_SCEN == 1760, f"scenario requirement is {N_SCEN}, expected 1760"

t0 = time.perf_counter()
x_scen = simulate_ddreach_periodic(N_SCEN, T_CODE, rngs["cert_scenario"], cov_m=COV_M)
timings["scenario_simulation_s"] = time.perf_counter() - t0

theta_scen, t_scen_sel = {}, {}
for p in ("q", "m"):
    scen[p].addSamples(x_scen)
    theta_scen[p] = np.asarray(scen[p].modifySet(), dtype=float).copy()
    t_scen_sel[p] = scen[p].info["timings"]["selection_s"]
print(f"scenario: {N_SCEN:,} trajectories in {timings['scenario_simulation_s']:.4f} s; "
      f"selection q {t_scen_sel['q'] * 1e3:.3f} ms, m {t_scen_sel['m'] * 1e3:.3f} ms")


# =============================================================================
# 5. DKW
# =============================================================================
dkw = {p: saver.usingDKW(EPSILON, BETA, DELTA_EMP, cands[p], 'tube', T=T_CODE, verbose=False)
       for p in ("q", "m")}
N_DKW = int(dkw["q"].samplesRequired())
assert N_DKW == 13337557, f"DKW requirement is {N_DKW}, expected 13337557"

M_PER_SLICE = int(np.floor(N_DKW * DELTA_EMP / T_CODE))          # 5230 scores excluded per slice
K_NEEDED = M_PER_SLICE + 1                                       # the level is the K_NEEDED-th largest
print(f"DKW: streaming {N_DKW:,} trajectories in chunks of {DKW_CHUNK:,} "
      f"(the level at each slice is the {K_NEEDED}-th largest score)", flush=True)

saver.simulateSamples([dkw["q"], dkw["m"]], simulate_ddreach_periodic, rngs["cert_dkw"],
                      chunk=DKW_CHUNK, T=T_CODE, cov_m=COV_M)

theta_dkw, t_dkw_sel, t_dkw_score = {}, {}, {}
for p in ("q", "m"):
    theta_dkw[p] = np.asarray(dkw[p].modifySet(rule="equal"), dtype=float).copy()
    info = dkw[p].info
    assert info["N_used"] == N_DKW, f"{p}: streamed {info['N_used']} of {N_DKW}"
    assert info["timings"]["kept_scores"] == K_NEEDED, (p, info["timings"]["kept_scores"])
    t_dkw_sel[p] = info["timings"]["selection_s"]
    t_dkw_score[p] = info["timings"]["scoring_s"]
timings["dkw_simulation_s"] = dkw["q"].info["timings"]["simulation_s"]       # shared by both candidates
timings["dkw_scoring_s"] = t_dkw_score["q"] + t_dkw_score["m"]
print(f"DKW: simulation {timings['dkw_simulation_s']:.1f} s, "
      f"scoring {timings['dkw_scoring_s']:.1f} s (q {t_dkw_score['q']:.1f} s, m {t_dkw_score['m']:.1f} s), "
      f"selection q {t_dkw_sel['q'] * 1e3:.2f} ms, m {t_dkw_sel['m'] * 1e3:.2f} ms")


# =============================================================================
# 6. Evaluation on 200,000 fresh trajectories
# =============================================================================
x_test = simulate_ddreach_periodic(N_TEST, T_CODE, rngs["test"], cov_m=COV_M)
S_test = {p: tu.scores(cands[p], x_test) for p in ("q", "m")}


def accuracy(p, theta, k_from=0):
    """Fraction of test trajectories inside the tube at every time step from k_from onwards."""
    th = np.broadcast_to(np.asarray(theta, dtype=float), (T_CODE,))
    return float((S_test[p][:, k_from:] <= th[None, k_from:]).all(axis=1).mean())


ROWS = []
for p in ("q", "m"):
    for label, key, theta, N in (
            ("DDReach box (theta = 0)", "their_box", np.zeros(T_CODE), None),
            ("SAVER scenario", "scenario", theta_scen[p], N_SCEN),
            ("SAVER DKW", "dkw", theta_dkw[p], N_DKW)):
        th = np.asarray(theta, dtype=float)
        neg = [int(k) for k in np.nonzero(th < 0)[0]]
        ROWS.append({
            "candidate": p, "construction": key, "construction_label": label,
            "N_samples": N, "volume": tu.tube_volume(cands[p], th)[0],
            "volume_ratio": tu.tube_volume(cands[p], th)[0] / vol_box[p],
            "accuracy_all_51": accuracy(p, th),
            "accuracy_k1_50": accuracy(p, th, k_from=1) if key == "their_box" else None,
            "n_theta_negative": len(neg), "theta_negative_indices": neg,
        })

print(f"\n{'cand':>5} {'construction':>24} {'N':>11} {'volume':>10} {'ratio':>7} "
      f"{'acc(0-50)':>10} {'acc(1-50)':>10} {'theta<0':>8}")
for r in ROWS:
    a1 = f"{r['accuracy_k1_50']:.6f}" if r["accuracy_k1_50"] is not None else "-"
    n_s = "-" if r["N_samples"] is None else f"{r['N_samples']:,}"
    print(f"{r['candidate']:>5} {r['construction_label']:>24} {n_s:>11} "
          f"{r['volume']:>10.4f} {r['volume_ratio']:>7.4f} {r['accuracy_all_51']:>10.5f} "
          f"{a1:>10} {r['n_theta_negative']:>8}")


def step_ranges(idx):
    """Time steps as compact ranges, e.g. [3, 4, 5, 9] -> '3-5, 9'."""
    out, start = [], None
    for i, k in enumerate(idx):
        start = k if start is None else start
        if i + 1 == len(idx) or idx[i + 1] != k + 1:
            out.append(f"{start}" if start == k else f"{start}-{k}")
            start = None
    return ", ".join(out) or "none"


print("\ntime steps where the certified set lies inside their box (theta < 0):")
for r in ROWS:
    if r["construction"] != "their_box":
        print(f"  {r['candidate']} {r['construction']}: {step_ranges(r['theta_negative_indices'])}")

sample_ratio = N_DKW / N_SCEN
print(f"\nDKW-to-scenario sample ratio: {sample_ratio:,.0f}")


# =============================================================================
# 7. Checks against the expected values
# =============================================================================
EXPECT = {
    ("q", "their_box"): dict(volume=4340.5, ratio=1.000, acc=0.891, acc1=0.961, neg=0),
    ("q", "scenario"):  dict(volume=5255.3, ratio=1.211, acc=0.993, neg=18),
    ("q", "dkw"):       dict(volume=4894.5, ratio=1.128, acc=0.990, neg=20),
    ("m", "their_box"): dict(volume=7433.3, ratio=1.000, acc=0.922, acc1=0.9997, neg=0),
    ("m", "scenario"):  dict(volume=5299.7, ratio=0.713, acc=0.992, neg=47),
    ("m", "dkw"):       dict(volume=4925.2, ratio=0.663, acc=0.990, neg=50),
}
problems = []
for r in ROWS:
    e = EXPECT[(r["candidate"], r["construction"])]
    checks = [(f"{r['volume']:.1f}", f"{e['volume']:.1f}", "volume"),
              (f"{r['volume_ratio']:.3f}", f"{e['ratio']:.3f}", "ratio"),
              (f"{r['accuracy_all_51']:.3f}", f"{e['acc']:.3f}", "accuracy"),
              (str(r["n_theta_negative"]), str(e["neg"]), "theta<0 count")]
    if "acc1" in e:
        dec = 4 if e["acc1"] > 0.999 else 3
        checks.append((f"{r['accuracy_k1_50']:.{dec}f}", f"{e['acc1']:.{dec}f}", "accuracy k=1..50"))
    for got, want, what in checks:
        if got != want:
            problems.append(f"{r['candidate']} {r['construction']} {what}: got {got}, expected {want}")
if f"{sample_ratio:,.0f}" != "7,578":
    problems.append(f"sample ratio: got {sample_ratio:,.0f}, expected 7,578")
if problems:
    print("\nDIFFERENCES from the expected values:")
    for p_ in problems:
        print("  " + p_)
else:
    print("\ncheck: every value matches the expected values to the printed precision")


# =============================================================================
# 8. Table 2
# =============================================================================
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
    lines = ["% generated by examples/improveConformalReach/ddreach.py -- do not edit",
             r"\begin{tabular}{" + "l" + "r" * (len(columns) - 1) + "}", r"\hline",
             *(header or [" & ".join(esc(c) for c in columns) + r" \\"]), r"\hline"]
    for r in rows:
        lines.append(" & ".join(esc(_fmt(r.get(c), formats.get(c, "{:g}"))) or "--" for c in columns) + r" \\")
    lines += [r"\hline", r"\end{tabular}"]
    if caption:
        lines.insert(0, f"% caption: {caption}")
    if label:
        lines.insert(0, f"% label: {label}")
    tex_path.write_text("\n".join(lines) + "\n")
    return csv_path, tex_path


CAND = {"q": "Quantile", "m": "MSE"}
CONSTR = {"their_box": "Flowpipe box", "scenario": "Scenario", "dkw": "DKW"}
table = [{"candidate": CAND[r["candidate"]], "construction": CONSTR[r["construction"]],
          "N_samples": r["N_samples"], "volume": r["volume"], "volume_ratio": r["volume_ratio"],
          "accuracy": r["accuracy_all_51"], "accuracy_k1_50": r["accuracy_k1_50"]} for r in ROWS]
csv_path, tex_path = write_table(
    "ddreachTable", table,
    columns=["candidate", "construction", "N_samples", "volume", "volume_ratio", "accuracy", "accuracy_k1_50"],
    formats={"N_samples": "{:,d}", "volume": "{:,.1f}", "accuracy": "{:.3f}"},
    caption=f"Tubes for the DDReach benchmark at accuracy 0.95, with tube volume and empirical accuracy "
            f"on {N_TEST:,} test trajectories over all {T_CODE} time steps",
    label="tab:ddreach",
    tex_columns=["candidate", "construction", "N_samples", "volume", "accuracy"],
    header=[r"Candidate & Construction & Trajectory samples & Volume & Accuracy \\"])
print(f"wrote {csv_path.relative_to(REPO)}, {tex_path.relative_to(REPO)}")


# =============================================================================
# 9. Figure 8 -- quantile-trained candidate, both state dimensions
# =============================================================================
ks = np.arange(T_CODE)
d_lo = np.stack([val["d_lo_x1"], val["d_lo_x2"]])
d_hi = np.stack([val["d_hi_x1"], val["d_hi_x2"]])
N_PLOT = 100                                   # test realizations drawn per panel
p_ = "q"
c_p, rho_p = centers[p_], halfext[p_]

# Drawing order per panel: the d_* envelope, the test realizations, their box, then the two
# certified tubes.
fig, axes = plt.subplots(1, 2, figsize=(fig_width, fig_width * 0.36), constrained_layout=True)
for j in range(N_DIM):
    ax = axes[j]
    ax.fill_between(ks, d_lo[j], d_hi[j], color='0.6', alpha=0.35, linewidth=0, zorder=0)
    for n in range(N_PLOT):
        ax.plot(ks, x_test[j, n, :], 'b-', alpha=0.08, linewidth=0.4, zorder=1)
    ax.plot(ks, c_p[j] - rho_p[j], 'k', linewidth=1.0, zorder=2)
    ax.plot(ks, c_p[j] + rho_p[j], 'k', linewidth=1.0, zorder=2)
    for theta, color, lw, zo in ((theta_scen[p_], 'r', 3.0, 3), (theta_dkw[p_], 'g', 1.5, 4)):
        scale = 1.0 + np.asarray(theta, dtype=float)
        ax.plot(ks, c_p[j] - scale * rho_p[j], color, linewidth=lw, zorder=zo)
        ax.plot(ks, c_p[j] + scale * rho_p[j], color, linewidth=lw, zorder=zo)
    ax.grid(True, linestyle=':', linewidth=0.5, alpha=0.7)
    ax.tick_params(labelsize=7)
    ax.set_ylabel(r'$\mathbf{x}_{k,' + str(j + 1) + r'}$')
    ax.set_xlabel(r'$k$')
    ax.set_xlim(0, T_CODE - 1)
fig.savefig(HERE / 'ddreach.pdf', dpi=300)
print(f"wrote {HERE.relative_to(REPO) / 'ddreach.pdf'}")
