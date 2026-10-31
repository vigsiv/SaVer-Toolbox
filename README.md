# SaVer-Toolbox

**SA**mpling-based **VER**ification of black-box systems with stochastic reach sets and reach tubes.

> [!CAUTION]
> The code is still being cleaned up. A new release will be posted once the cleanup is finished. Please feel free to use/test and report issues!!

SAVER-Tubes takes trajectories sampled from any system you can simulate or have recorded (a closed-loop neural-network controller, a vision-in-the-loop simulator, a set of flight-test runs) and certifies a **reach tube**, one sublevel set per time step $k = 0, \dots, T$,

$$C_{\theta_0^\ast} \times \cdots \times C_{\theta_T^\ast}, \qquad C_{\theta_k} = \lbrace x \in \mathcal{X} : g_k(x) \le \theta_k \rbrace,$$

that contains an entire trajectory with probability at least $1 - \Delta$, with confidence at least $1 - \beta$. The sublevel set functions $g_k$ are yours to choose (balls, boxes, ellipsoids, unions of balls, or a tube produced by another method), and the levels $\theta_k^\ast$ are selected from $N$ sampled trajectories $x^{(i)}$ by one of two constructions:

|                        | Scenario optimization                                                                                       | DKW root finding                                                                                                                     |
|------------------------|-------------------------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------|
| Level at time step $k$ | $\theta_k^\ast = \max_{i=1,\dots,N} g_k(x_k^{(i)})$                                                         | $\theta_k^\ast = \inf\lbrace \theta : \hat\Phi_{g_k(x_k)}(\theta) \ge 1 - \Delta_k \rbrace$, the empirical $(1 - \Delta_k)$-quantile |
| Certified accuracy     | $1 - \Delta$                                                                                                | $\max\lbrace 0, 1 - \Delta - \epsilon \rbrace$, with $\epsilon_k = \epsilon/(T+1)$ and $\beta_k = \beta/(T+1)$                       |
| Trajectories required  | $N \ge \left\lceil \frac{1}{\Delta} \frac{e}{e-1} \left( \log \frac{1}{\beta} + T + 1 \right) \right\rceil$ | $N \ge \left\lceil \frac{(T+1)^2}{2\epsilon^2} \ln \frac{2(T+1)}{\beta} \right\rceil$                                                |
| Prefer it when         | simulation dominates the cost                                                                               | trajectories are cheap, or the state distribution is heavy-tailed                                                                    |

The number of trajectories is known before any simulation, and, for a fixed number of trajectories, level selection costs time linear in the horizon. The formulas follow the paper, where the horizon $T$ covers the $T + 1$ time steps $k = 0, \dots, T$. In the code, the argument `T` counts those time steps, so it is the paper's $T + 1$.

This repository is the code for *SAVER-Tubes: SAmpling-Based VERification of Black-Box Systems With Stochastic Reach Tubes* ([arXiv:2612.31599](https://arxiv.org/abs/2612.31599), under review at Nonlinear Analysis: Hybrid Systems). A reach set is the one-step case, `T = 1`: the single-set verification of the HSCC 2025 tool paper *SAVER* runs through the same objects, and its examples are under [`examples/`](examples/). The code of that paper, with its Docker setup and the repeatability guide `REP.pdf`, is kept at commit [`c634607`](https://github.com/vigsiv/SaVer-Toolbox/tree/c634607ed14f94711bc1eb3487b6f6a27eccf3f4).

## Installation

```bash
git clone https://github.com/vigsiv/SaVer-Toolbox.git
cd SaVer-Toolbox
pip install -e .
```

Python 3.10 or newer with NumPy, SciPy, PyTorch and CVXPY, which `import saverToolbox` loads (PyTorch for `utils.MatlabNN`, CVXPY for the polytope sublevel set). The examples also use Matplotlib for the figures, torchvision for the MNIST classifier, h5py for the TaxiNet runs and ONNX for the spacecraft docking controller. The figure scripts render text with LaTeX (`text.usetex`), so a TeX installation is needed to reproduce the paper's figures.

### Upgrading from release 0.1

Code written for release 0.1 needs these changes:

| Release 0.1 | Now |
|---|---|
| `SaVer_Toolbox` | `saverToolbox`. Run `pip uninstall SaVer_Toolbox`, because the new package does not replace the old one |
| `signedDistanceFunction` | `levelSetFunction` |
| `plotter`, `NNLoader` | removed. Delete them from the import |
| `usingDKW(beta, epsilon, Delta)` | `usingDKW(epsilon, beta, Delta, reachType='set')`. The first two arguments swapped places, and the old order usually raises no error |
| `usingScenario(beta, Delta)` | `usingScenario(beta, Delta, reachType='set')` |
| `samples(x)`, one sample per row, shape `(N, n)` | `addSamples(x.T)`, one sample per column, shape `(n, N)`. Before reach tubes, `addSamples(x)` on `main` took rows too, so it also needs the `.T` |

For DKW, `probability()` is stricter than before. It compares the fraction of samples inside with `1 - Delta`, where release 0.1 also accepted a fraction up to `epsilon` below that.

## Quick start

Certify a tube of 2-norm balls around the mean trajectory of a linear system, with both constructions at accuracy 0.90 and confidence 0.99.

```python
import numpy as np
import saverToolbox as saver

# System: x_{k+1} = A x_k + w_k,  x_0 ~ N(mu0, I),  w_k ~ N(0, Q), with 2 states and T time steps
T = 10
A   = np.array([[1.0, 0.1], [0.0, 1.0]])
mu0 = np.array([10.0, 10.0])
Q   = np.array([[1.0, 0.5], [0.5, 2.0]])

def simulate(N, rng):
    x = np.zeros((2, N, T))                      # toolbox layout: (state dim, samples, time)
    x[:, :, 0] = rng.multivariate_normal(mu0, np.eye(2), N).T
    for k in range(T - 1):
        x[:, :, k + 1] = A @ x[:, :, k] + rng.multivariate_normal(np.zeros(2), Q, N).T
    return x

# Candidate tube: a 2-norm ball of radius 2 around the propagated mean at every step
levelSets, c = [], mu0.copy()
for k in range(T):
    levelSets.append(saver.levelSetFunction.norm(c.copy(), 2.0))   # g_k(x) = ||x - c_k||_2 - 2
    c = A @ c

rng  = np.random.default_rng(0)
beta = 0.01                                      # confidence 1 - beta = 0.99

# Scenario: accuracy 1 - Delta = 0.90
sc = saver.usingScenario(beta, 0.10, levelSets, 'tube', T=T)
sc.addSamples(simulate(sc.samplesRequired(), rng))   # N = 232
sc.modifySet()                                        # θ_k = largest value of g_k at step k

# DKW: accuracy 1 - Delta_emp - eps = 0.90
dk = saver.usingDKW(0.05, beta, 0.05, levelSets, 'tube', T=T)   # (eps, beta, Delta_emp, ...)
dk.addSamples(simulate(dk.samplesRequired(), rng))   # N = 152,019
dk.modifySet()                                        # θ_k = (1 - Delta_emp/T)-quantile of g_k at step k

# Tube volumes: Σ_k π (2 + θ_k)²
vol_sc = np.sum(np.pi * (2.0 + sc.theta) ** 2)
vol_dk = np.sum(np.pi * (2.0 + dk.theta) ** 2)

print(f"scenario: N = {sc.samplesRequired():,}, theta = {np.round(sc.theta, 2)}, tube volume = {vol_sc:.1f}")
print(f"DKW:      N = {dk.samplesRequired():,}, theta = {np.round(dk.theta, 2)}, tube volume = {vol_dk:.1f}")
```

For large sample counts the certifier can draw the trajectories itself, in chunks, keeping only the scores the level selection needs. `saverToolbox.tubeUtils` adds independent random streams, centers from an independent initialization batch (Algorithm 3 of the paper), the tube volume and a check on held-out trajectories:

```python
import saverToolbox.tubeUtils as tu

rngs, _ = tu.rng_streams(0, ["init", "cert", "test"])             # independent streams
levelSets = tu.init_from_samples(simulate(100, rngs["init"]), statistic="mean", radius=2.0)

dk = saver.usingDKW(0.05, beta, 0.05, levelSets, 'tube', T=T, verbose=False)
dk.simulateSamples(simulate, rngs["cert"], chunk=50_000)          # 152,019 trajectories, 50,000 at a time
theta = dk.modifySet()                                            # rule="equal" (default), "profile" or "joint"
print(f"{dk.certifiedAccuracy():.2f}")                            # 1 - Delta - epsilon = 0.90

volume, per_step = tu.tube_volume(levelSets, theta)
held_out = tu.evaluate(levelSets, theta, simulate(100_000, rngs["test"]))
print(volume, held_out["traj_coverage"], held_out["kappa"])
```

### Reach sets (HSCC 2025)

A reach set is a tube with one time step. `reachType='set'` is shorthand for `'tube', T=1`. The samples are `(n, N)` (the time axis is added for you) and `theta` is a scalar. The function can be attached after construction, so the sample count is known before sampling:

```python
v = saver.usingDKW(0.001, 0.001, 0.001, reachType='set')      # (eps, beta, Delta): 3,800,452 samples
y = f(sample_inputs(v.samplesRequired()))                       # (N, n) network outputs
v.specification(saver.levelSetFunction.norm(np.array(0.0), 20000.0))   # ||y|| <= 20,000
v.addSamples(y.T)
v.probability()                                                 # HSCC 2025 Problem 1, checked in-sample against 1 - Delta
theta = v.modifySet()                                           # HSCC 2025 Problem 2: the set grows (theta > 0) or shrinks (theta < 0)
```

## Conventions

- Trajectories are arrays of shape `(n, N, T)`: state dimension, number of trajectories, time steps.
- `T` counts time steps including $k = 0$, so it is the paper's $T + 1$. Example 1's horizon $T = 9$ is `T = 10` in the code.
- `theta` is a level offset per time step: `theta = 0` is the supplied candidate set, negative shrinks it, positive enlarges it. For balls it is a radius offset.
- For DKW, `Delta` is the *empirical* violation budget and the certified accuracy is `1 - Delta - epsilon`. Choose `Delta` and `epsilon` so that this meets the accuracy you want (e.g. `Delta = 0.02`, `epsilon = 0.03` for 0.95).
- A reach set is `T = 1`: `reachType='set'`, samples `(n, N)`, scalar `theta`. There is no separate set machinery.

## API

### Sublevel-set functions ([`saverToolbox.levelSetFunction`](saverToolbox/levelSetFunction.py))

| Class                                              | $g(x)$                                                                                           | Sublevel set $C_\theta = \lbrace x : g(x) \le \theta \rbrace$ |
|----------------------------------------------------|--------------------------------------------------------------------------------------------------|---------------------------------------------------------------|
| `norm(center, fixed_zero_radius, norm=2)`          | $\lVert x - c \rVert_p - r$                                                                      | $p$-norm ball of radius $r + \theta$                          |
| `interval(a, b)`                                   | $\max_j \left( \left\lvert x_j - \frac{a_j + b_j}{2} \right\rvert - \frac{b_j - a_j}{2} \right)$ | box $[a, b]$ padded by $\theta$                               |
| `ellipse(center, weightMatrix, fixed_zero_radius)` | $\sqrt{(x - c)^\top W^{-1} (x - c)} - r$                                                         | ellipsoid, $\theta$ a radius offset                           |
| `unionOfBalls(centers, radius, norm=2)`            | $\min_\ell \lVert x - c_\ell \rVert_p - r$                                                       | union of balls (non-convex)                                   |
| `ScaledBox(center, half_extents)`                  | $\lVert \mathrm{diag}(\rho)^{-1} (x - c) \rVert_\infty - 1$                                      | the supplied box scaled by $1 + \theta$                       |

The five classes above implement `eval(points (n, N), zero_radius) -> (N,)` and `bbox(theta)`. `interval`, `ellipse`, `ScaledBox` and `norm` with the 2-norm have a closed-form `volume(theta)`. For `unionOfBalls` and for `norm` with $p \ne 2$, use `tubeUtils.mc_volume`. In the formulas, $c$ is `center`, $c_\ell$ is row $\ell$ of `centers`, $r$ is `fixed_zero_radius` (`radius` for `unionOfBalls`), $p$ is `norm`, $W$ is `weightMatrix` and $\rho$ is `half_extents`. `levelSetFunction.polytope(W, B)` (CVXPY) implements `eval` only. Any object with `eval`, and `bbox` for Monte Carlo volumes, can be used as a $g_k$.

### Certifiers ([`saverToolbox.verify`](saverToolbox/verify.py))

```python
saver.usingScenario(beta, Delta, levelSets, 'tube', T=T)
saver.usingDKW(epsilon, beta, Delta_emp, levelSets, 'tube', T=T)
```

| Method                                   | Does                                                                                   |
|------------------------------------------|----------------------------------------------------------------------------------------|
| `samplesRequired()`                      | number of trajectories the guarantee needs. Pass it to your simulator                  |
| `addSamples(x)`                          | takes all trajectories in one array `x` of shape `(n, N, T)`. Another call replaces them |
| `simulateSamples(simulate, rng, chunk)`  | draws `samplesRequired()` trajectories from `simulate(m, rng=rng)` in chunks and keeps only the scores the levels need |
| `modifySet()`                            | selects the levels. The result is `.theta`, shape `(T,)`                               |
| `probability()`                          | prints the empirical check of the current levels                                       |
| `certifiedAccuracy()`, `.info`           | the certified accuracy, and the sample counts, exclusions per step and timings          |

`levelSets` is a list with one function per time step, or a single function used at every step (one shared level). It may also be left out and attached later with `specification(g)`. `reachType='set'` is `'tube', T=1`. `modifySet()` returns `theta` as well as storing it. `verbose=False` silences the progress messages.

- **Allocation (DKW).** `modifySet(rule="equal")` gives every time step `Delta / T`, `rule="profile", Delta_k=...` uses your own split (summing to `Delta`), and `rule="joint"` solves the paper's single optimization over the split. The guarantee `1 - Delta - epsilon` holds for every rule, so several can be tried on the same samples. A stream keeps only what its `rule` needs, so pass the rule you intend to use to `simulateSamples`.
- **Too few samples.** `modifySet` raises an error when fewer than `samplesRequired()` trajectories were supplied. `modifySet(degraded=True)` selects the levels anyway and records the weaker guarantee the samples support. For DKW that is the band worked back from `N`, and scenario certifies nothing.
- **Trajectories that diverge.** A state that turns to NaN or infinity lies outside every bounded set, so its trajectory counts as a violation. When more of them diverge than the construction may leave out (for scenario, even one), the level at that time step is infinite and `modifySet` warns that no bounded set is certified. Leave diverged trajectories out of the initialization batch, because a single one makes the mean or median center NaN.
- **Several candidates on one stream.** `saver.simulateSamples([dk1, dk2, ...], simulate, rng, chunk)` certifies several candidate tubes on the same trajectories. Each candidate's guarantee holds on its own. Choosing among the candidates after seeing their levels is not covered, because the chosen sublevel set functions would then depend on the trajectories that selected their levels. To choose among `J` candidates, give each `beta / J`, so that all their guarantees hold together with confidence `1 - beta`.
- The trajectories of a stream depend on the random generator and on `chunk`, so keep both to reproduce a run.

### Functional layer ([`saverToolbox.tubeUtils`](saverToolbox/tubeUtils.py))

- Sample requirements: `samples_required_scenario(beta, Delta, T)`, `samples_required_dkw(epsilon, beta, T)`, `dkw_epsilon_from_samples(N, beta, T)` (the band a fixed budget supports).
- Levels from the score matrix `S = scores(levelSets, x)`, shape `(N, T)`: `select_scenario(S)`, `select_equal(S, Delta, T)`, `select_profile(S, Delta_k)`, `select_joint(S, Delta)`. These are the selection rules the certifiers use. Call the certifiers rather than these directly.
- Initialization: `init_from_samples(x_init, statistic='mean'|'median', radius)` (Algorithm 3).
- Measures: `tube_volume`, `mc_volume`, `tube_volume_mc`, `evaluate(levelSets, theta, x_test)` (held-out accuracy, per-step exit fractions, the Boole factor κ).
- Sampling: `rng_streams` (independent initialization, certification and test streams from one seed).

The paper's systems, noise models, candidate fits and table writers are not part of the toolbox: each example folder under [`examples/`](examples/) is self-contained, and its script writes the paper's figure and table for that section into the same folder. `utils.MatlabNN` loads Sherlock-format ReLU controllers for them.

## Reproducing paper results

Run every script from the repository root with `MPLBACKEND=Agg python <script>`. Each example has its own folder, and its script writes its figures and tables into that folder, named after the script. Figures and tables are ignored by git. Times are for an Apple M4 Max.

### SAVER-Tubes (Nonlinear Analysis: Hybrid Systems)

| Paper section                                               | Script                                                                                   | Writes                                           | Time    |
|-------------------------------------------------------------|------------------------------------------------------------------------------------------|--------------------------------------------------|---------|
| §4 Example 1, Fig. 3                                        | [`examples/linearSystem/linearSystem.py`](examples/linearSystem/linearSystem.py)         | `linearSystem.pdf`                               | seconds |
| §5.1 Heavy-tailed additive noise, Fig. 4                    | [`examples/heavyTail/heavyTail.py`](examples/heavyTail/heavyTail.py)                     | `heavyTail.pdf`                                  | 1 min   |
| §5.1 DKW split and level-selection sweep (not in the paper) | [`examples/heavyTail/heavyTailSweep.py`](examples/heavyTail/heavyTailSweep.py)           | `heavyTailSweepTable.csv/.tex`                   | 7 min   |
| §5.2 Ball and beam (figure not in the paper)                | [`examples/ballAndBeam/ballAndBeam.py`](examples/ballAndBeam/ballAndBeam.py)             | `ballAndBeam.pdf`                                | 2 min   |
| §5.2 and §5.2.1 Sublevel-set geometry, Table 1, Fig. 5      | [`examples/ballAndBeam/geometry.py`](examples/ballAndBeam/geometry.py)                   | `geometryTable.csv/.tex`, `geometry.pdf`         | 3 min   |
| §5.3 TaxiNet, Fig. 6                                        | [`examples/taxiNetTube/taxiNetTube.py`](examples/taxiNetTube/taxiNetTube.py)             | `taxiNetTube.pdf`                                | seconds |
| §5.4.1 Stochastic mixed-monotonicity (CWH), Fig. 7          | [`examples/improveMonotoneStochReach/cwh.py`](examples/improveMonotoneStochReach/cwh.py) | `cwhRecertified.pdf` (Fig. 7), `cwhMonotone.pdf` (not in the paper) | seconds |
| §5.4.2 Conformal prediction (DDReach), Table 2, Fig. 8      | [`examples/improveConformalReach/ddreach.py`](examples/improveConformalReach/ddreach.py) | `ddreachTable.csv/.tex`, `ddreach.pdf`           | 1 min   |

Notes:

- The ball and beam DKW certification needs 3,800,452 trajectories. [`ballAndBeam.py`](examples/ballAndBeam/ballAndBeam.py) and [`geometry.py`](examples/ballAndBeam/geometry.py) each simulate them in chunks and keep only the largest scores per time step. They share the base seed, the 100 initialization trajectories and the chunk size, so the [`ballAndBeam.py`](examples/ballAndBeam/ballAndBeam.py) tube is exactly the Ball row of Table 1.
- TaxiNet needs X-Plane 11, which is not included, so no runs are generated here. The recorder [`runRecordSim.py`](examples/taxiNet/simulatorRun/runRecordSim.py) is provided but untested. [`examples/taxiNet/taxiNetTraj.h5`](examples/taxiNet/taxiNetTraj.h5) holds 429 recorded X-Plane runs. [`taxiNetTube.py`](examples/taxiNetTube/taxiNetTube.py) keeps the 423 with 20 time steps, fits the centers on 23 of them and certifies on 390 of the other 400.
- The DDReach candidate is the published flowpipe bounding box in [`examples/improveConformalReach/ddreachPeriodicBounds.csv`](examples/improveConformalReach/ddreachPeriodicBounds.csv). The DKW certification draws 13,337,557 trajectories and keeps only the largest scores per time step.

The remaining scripts under [`examples/`](examples/) ([`dockingCWH/`](examples/dockingCWH/), [`adaptiveCruiseControl/`](examples/adaptiveCruiseControl/), [`quadrotor/`](examples/quadrotor/), [`scalability/`](examples/scalability/)) are further tube examples. Some example files come from third-party work: the neural network controllers from Sherlock, the docking files from the ARCH-COMP spacecraft docking benchmark, the DDReach flowpipe from its authors' repository, the TaxiNet network and X-Plane helpers from the NASA ULI simulator at Stanford, and the MNIST classifier from the PyTorch FGSM tutorial. [`examples/SOURCES.md`](examples/SOURCES.md) lists each file with a link to its upstream source.

### SAVER (HSCC 2025)

The HSCC 2025 single-set examples run on the same API with `reachType='set'`:

| HSCC paper section | Script | Samples required (DKW / scenario) |
|---|---|---|
| §5.1 feedforward ReLU network, Fig. 5 | [`examples/feedForwardNeuralNetwork/2dNNOutputExample.py`](examples/feedForwardNeuralNetwork/2dNNOutputExample.py) | 3,800,452 / 12,510 |
| §5.2 MNIST image classifier | [`examples/imageClassification/cnnExample.py`](examples/imageClassification/cnnExample.py) | 38,005 / 1,251 |
| §5.3 TaxiNet, Fig. 8 | [`examples/taxiNet/taxiNet.py`](examples/taxiNet/taxiNet.py) | 381 / 126 |
| scalability study | [`examples/scalabilityFfNN/scalabilityFfNN.py`](examples/scalabilityFfNN/scalabilityFfNN.py) | 3,800,452 / 12,510 at every network size (needs about 100 GB of memory) |

The sample counts reproduce exactly. The levels $\theta^\ast$ of the feedforward and MNIST examples depend on the seeded draw. The TaxiNet example draws nothing, and its levels, 1.252 for scenario and 0.632 for DKW, match release 0.1. The `*ExpectedOutput.txt` files next to these scripts were recorded with the old package in November 2024, shortly after release 0.1. The printed text has changed since then, but the levels in them are still the ones these scripts compute. The code listings in the HSCC paper use the interface of release 0.1 (see [Upgrading from release 0.1](#upgrading-from-release-01)), except that their `addSpecification()` is called `specification()` in release 0.1 and in the current code. Tag [`0.1`](https://github.com/vigsiv/SaVer-Toolbox/tree/0.1) runs the HSCC examples as they were first released.

## Tests

```bash
pip install pytest
pytest tests
```

The tests check the sample requirements against the paper's equations, the level-set classes, the selection rules (including that `verify` and `tubeUtils` give the same levels), the volumes, the held-out evaluation and the chunked simulation stream (`tubeUtils.stream_simulate`).

## Citing

Reach tubes:

> V. Sivaramakrishnan, R. Devonport, J. Y. Pilipovsky, K. C. Kalagarla, P. Tsiotras, M. M. K. Oishi, and S. A. Phillips, "SAVER-Tubes: SAmpling-Based VERification of Black-Box Systems With Stochastic Reach Tubes," [arXiv:2612.31599](https://arxiv.org/abs/2612.31599), 2026. Under review, *Nonlinear Analysis: Hybrid Systems*.

```bibtex
@misc{sivaramakrishnan2026savertubes,
  author        = {Sivaramakrishnan, V. and Devonport, R. and Pilipovsky, J. Y. and Kalagarla, K. C. and
                   Tsiotras, P. and Oishi, M. M. K. and Phillips, S. A.},
  title         = {{SAVER-Tubes}: {SA}mpling-Based {VER}ification of Black-Box Systems With Stochastic Reach Tubes},
  year          = {2026},
  eprint        = {2612.31599},
  archivePrefix = {arXiv},
  primaryClass  = {math.OC},
  url           = {https://arxiv.org/abs/2612.31599},
  note          = {Under review, Nonlinear Analysis: Hybrid Systems}
}
```

Reach sets:

> V. Sivaramakrishnan, K. C. Kalagarla, R. Devonport, J. Pilipovsky, P. Tsiotras, and M. Oishi, "SAVER: A Toolbox for SAmpling-Based, Probabilistic VERification of Neural Networks," in *Proc. 28th ACM Int. Conf. Hybrid Systems: Computation and Control (HSCC '25)*, Irvine, CA, May 2025, pp. 1–7, doi: [10.1145/3716863.3718045](https://doi.org/10.1145/3716863.3718045).

```bibtex
@inproceedings{sivaramakrishnan2025saver,
  author    = {Sivaramakrishnan, Vignesh and Kalagarla, Krishna C. and Devonport, Rosalyn and
               Pilipovsky, Joshua and Tsiotras, Panagiotis and Oishi, Meeko},
  title     = {{SAVER}: A Toolbox for {SA}mpling-Based, Probabilistic {VER}ification of Neural Networks},
  booktitle = {Proceedings of the 28th ACM International Conference on Hybrid Systems: Computation and Control},
  series    = {HSCC '25},
  location  = {Irvine, CA, USA},
  publisher = {ACM},
  address   = {New York, NY, USA},
  month     = may,
  year      = {2025},
  pages     = {1--7},
  doi       = {10.1145/3716863.3718045},
  url       = {https://doi.org/10.1145/3716863.3718045}
}
```

## CONTRIBUTING

See [CONTRIBUTING](CONTRIBUTING.md).

## License

See [LICENSE](LICENSE).
