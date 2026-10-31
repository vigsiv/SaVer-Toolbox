"""
tubeUtils -- helpers around the certifiers in ``verify``: sample counts, initialization, the level
selection rules and streamed score retention the certifiers use, volume, held-out evaluation and RNG
streams.  Certification itself is ``verify.usingScenario`` / ``verify.usingDKW``.

Trajectory arrays are ``(n, N, T)``; ``T`` counts time slices including ``k = 0`` (so the horizon is
``T - 1``). ``theta`` is a per-slice level offset (a radius offset for balls): the certified set at slice ``t`` is
``{g_t(x) <= theta[t]}``, and ``theta = 0`` is the supplied candidate.
"""
from __future__ import annotations

import heapq

import numpy as np

from . import levelSetFunction as lsf


# =============================================================================
# Sample requirements
# =============================================================================
def samples_required_scenario(beta, Delta, T):
    """eq:scenarioSamples with ``n_theta = T`` decision variables (one level per slice):

        N >= ceil( (1/Delta) * e/(e-1) * ( ln(1/beta) + T ) ).
    """
    return int(np.ceil(1.0 / Delta * (np.e / (np.e - 1.0)) * (np.log(1.0 / beta) + T)))


def samples_required_dkw(epsilon, beta, T):
    """eq:sampleBoundDKW_Traj under equal allocation, eq:equalAllocSamples:

        eps_k = epsilon / T,  beta_k = beta / T,
        N >= ceil( -ln(beta_k / 2) / (2 eps_k^2) ) = ceil( T^2 / (2 epsilon^2) * ln(2T / beta) ).
    """
    eps_k = epsilon / T
    beta_k = beta / T
    return int(np.ceil(-np.log(beta_k / 2.0) / (2.0 * eps_k ** 2)))


def dkw_epsilon_from_samples(N, beta, T):
    """corr:sample_DKW inverted for a given budget ``N`` under equal confidence allocation
    ``beta_k = beta / T``, as corr:epsFromScenario states it for the scenario budget:

        eps_k = sqrt( ln(2T / beta) / (2N) ),   epsilon = T * eps_k.

    Returns ``(eps_k, epsilon)``.
    """
    eps_k = float(np.sqrt(np.log(2.0 * T / beta) / (2.0 * N)))
    return eps_k, T * eps_k


# =============================================================================
# Streaming simulation (large DKW datasets)
# =============================================================================
def stream_simulate(simulate_fn, N_total, chunk, rng, **kwargs):
    """Yield ``(n, m, T)`` chunks with ``sum(m) == N_total`` from ``simulate_fn(m, rng=rng, **kwargs)``.
    Deterministic given ``rng`` and ``chunk``; record both to make the dataset reproducible."""
    done = 0
    while done < N_total:
        m = min(chunk, N_total - done)
        yield simulate_fn(m, rng=rng, **kwargs)
        done += m


# =============================================================================
# Sample-based initialization (Algorithm alg:intialization_empirical)
# =============================================================================
def init_from_samples(x_init, statistic="mean", radius=2.0):
    """Algorithm alg:intialization_empirical: centres ``c_t`` = per-slice ``mean`` or ``median`` of an
    *independent* batch ``x_init (n, N, T)``; returns ``[norm(c_t, radius)]`` for ``t = 0..T-1``."""
    if statistic == "mean":
        centers = np.mean(x_init, axis=1)
    elif statistic == "median":
        centers = np.median(x_init, axis=1)
    else:
        raise ValueError(statistic)
    return [lsf.norm(centers[:, t].copy(), radius) for t in range(x_init.shape[2])]


# =============================================================================
# Scores and level selection rules
# =============================================================================
def scores(levelSets, x, dtype=np.float64):
    """``S[i, t] = g_t(x^{(i)}_t)``, shape ``(N, T)``.  ``levelSets`` is a list (one per slice) or
    a single level set function used at every slice.  A trajectory that has diverged to NaN lies in no
    sublevel set, so its score is ``inf``."""
    n, N, T = x.shape
    S = np.empty((N, T), dtype=dtype)
    for t in range(T):
        g = levelSets[t] if isinstance(levelSets, (list, tuple)) else levelSets
        S[:, t] = g.eval(x[:, :, t], 0.0)
    S[np.isnan(S)] = np.inf
    return S


class TopKScores:
    """Per-slice retention of the ``K`` largest scores over a stream of ``(m, T)`` score chunks.
    ``top`` is ``(K, T)`` sorted descending; ``N`` is the number of scores seen.  Level selection
    only needs the largest ``floor(N Delta) + 1`` scores per slice, so a DKW dataset of tens of
    millions of trajectories reduces to a few hundred MB."""

    def __init__(self, K, T, dtype=np.float32):
        self.K, self.T, self.N = int(K), int(T), 0
        self._buf = np.full((0, T), -np.inf, dtype=dtype)

    def update(self, S_chunk):
        S_chunk = np.asarray(S_chunk)
        self.N += S_chunk.shape[0]
        if self._buf.shape[0] < self.K:
            cand = np.concatenate([self._buf, S_chunk.astype(self._buf.dtype)], axis=0)
            if cand.shape[0] > self.K:
                idx = np.argpartition(-cand, self.K - 1, axis=0)[:self.K]
                cand = np.take_along_axis(cand, idx, axis=0)
            self._buf = cand
            return self
        # buffer full: only chunk scores above the current K-th largest can enter (per column)
        thr = self._buf.min(axis=0)
        mask = S_chunk > thr[None, :]
        cols = np.nonzero(mask.any(axis=0))[0]
        for t in cols:
            s = S_chunk[mask[:, t], t].astype(self._buf.dtype)
            merged = np.concatenate([self._buf[:, t], s])
            self._buf[:, t] = np.partition(merged, merged.size - self.K)[merged.size - self.K:]
        return self

    @property
    def top(self):
        return -np.sort(-self._buf, axis=0)


def _desc_top(S, K):
    """Largest ``K`` scores per slice, sorted descending, and the total count ``N``.
    ``S`` is a full ``(N, T)`` array or a ``TopKScores``."""
    if isinstance(S, TopKScores):
        if K > S.K:
            raise ValueError(f"need the top {K} scores per slice but only {S.K} were retained")
        return S.top[:K].astype(np.float64), S.N
    S = np.asarray(S)
    N = S.shape[0]
    K = min(K, N)
    part = np.partition(S, N - K, axis=0)[N - K:]
    return -np.sort(-part, axis=0).astype(np.float64), N


def _theta_from_m(S, m):
    """theta_k = (N - m_k)-th smallest score = (m_k + 1)-th largest, for exclusion counts m (T,)."""
    m = np.asarray(m, dtype=int)
    D, N = _desc_top(S, int(m.max()) + 1)
    return D[m, np.arange(D.shape[1])]


def select_scenario(S):
    """Scenario levels: per-slice sample maximum of the scores (opt:levelSetScenarioTube)."""
    D, _ = _desc_top(S, 1)
    return D[0]


def select_equal(S, Delta, T=None):
    """Equal violation allocation ``Delta_k = Delta / T``, the default rule of ``usingDKW.modifySet``:
    per slice ``m_k = floor(N Delta / T)`` scores are excluded and ``theta_k`` is the ``(N - m_k)``-th
    smallest score, so ``hat Phi_k(theta_k) >= 1 - Delta_k`` (eq:root_finding)."""
    N = S.N if isinstance(S, TopKScores) else S.shape[0]
    Tn = S.T if isinstance(S, TopKScores) else S.shape[1]
    T = Tn if T is None else T
    m = np.full(Tn, int(np.floor(N * Delta / T + 1e-12)), dtype=int)
    return _theta_from_m(S, m)


def select_profile(S, Delta_k):
    """Per-slice violation profile ``Delta_k`` (``sum(Delta_k) = Delta``): ``m_k = floor(N Delta_k)``."""
    N = S.N if isinstance(S, TopKScores) else S.shape[0]
    Delta_k = np.asarray(Delta_k, dtype=float)
    m = np.floor(N * Delta_k + 1e-12).astype(int)
    return _theta_from_m(S, m)


def select_joint(S, Delta, max_dp_ops=5e9, allow_greedy=False, return_diag=False):
    """opt:levelSelectionDKW -- minimise ``sum_k theta_k`` subject to
    ``sum_k (1 - hat Phi_k(theta_k)) <= Delta``, i.e. ``sum_k m_k <= M = floor(N Delta)``.

    ``theta_k`` is the ``(N - m_k)``-th smallest score, so excluding one further score lowers
    ``theta_k`` by the gap between consecutive sorted scores.  A greedy pass assigns the ``M``
    exclusions to the largest *consecutive* gaps; the exact dynamic programme (min-plus
    convolution over slices, ``O(T M^2)``) is then run and, when every slice's gaps are
    non-increasing, the greedy objective is asserted to agree with it to ``1e-12`` (relative).
    Returns ``(theta, m_k, objective)`` of the DP solution.  When ``T M^2 > max_dp_ops`` and
    ``allow_greedy=True`` it returns the greedy point instead, which is feasible for
    opt:levelSelectionDKW (so the guarantee holds) and optimal when every slice's gaps are
    non-increasing.  With ``allow_greedy=False`` it raises ``RuntimeError`` instead.
    """
    N = S.N if isinstance(S, TopKScores) else S.shape[0]
    M = int(np.floor(N * Delta + 1e-12))
    D, N = _desc_top(S, M + 1)  # D[m, k] = theta_k when m_k = m
    T = D.shape[1]
    # ---- greedy on consecutive gaps ----
    with np.errstate(invalid="ignore"):
        gaps = D[:-1, :] - D[1:, :]  # gaps[m-1, k] = reduction from the m-th exclusion at slice k
    gaps[np.isnan(gaps)] = np.inf    # inf - inf: an infinite score is still worth excluding
    m_g = np.zeros(T, dtype=int)
    heap = [(-gaps[0, k], k) for k in range(T)] if M > 0 else []
    heapq.heapify(heap)
    for _ in range(M):
        if not heap:
            break
        negg, k = heapq.heappop(heap)
        m_g[k] += 1
        if m_g[k] < M:
            heapq.heappush(heap, (-gaps[m_g[k], k], k))
    obj_g = float(D[m_g, np.arange(T)].sum())
    if M > 1:
        with np.errstate(invalid="ignore"):
            dg = np.diff(gaps, axis=0)
        dg[np.isnan(dg)] = 0.0       # an infinite gap after an infinite gap is no increase
        worst = float(dg.max())
        # rounding tolerance of each difference, so that one huge score cannot hide the other gaps
        tol = 1e-12 * np.maximum(1.0, np.maximum(np.abs(D[:-2]), np.abs(D[2:])))
        monotone = bool(np.all(dg <= tol))
    else:
        worst, monotone = 0.0, True
    diag = {"M": int(M), "N": int(N), "T": int(T), "gaps_monotone": monotone,
            "worst_gap_increase": worst, "greedy_objective": obj_g, "dp_objective": None,
            "method": "greedy", "dp_ops": float(T) * float(M) ** 2, "max_dp_ops": float(max_dp_ops)}
    # ---- exact DP ----
    if T * float(M) ** 2 > max_dp_ops:
        if not allow_greedy:
            raise RuntimeError(f"select_joint DP would need {T * M ** 2:.2e} ops; pass allow_greedy=True")
        # Greedy is a feasible point of opt:levelSelectionDKW either way, so the certification
        # holds; when the per-slice gaps are non-increasing it is also the exact optimum.
        theta_g = D[m_g, np.arange(T)]
        return (theta_g, m_g, obj_g, diag) if return_diag else (theta_g, m_g, obj_g)
    f_prev = D[:, 0].copy()  # slice 0: f_0(b) = c_0(b) (non-increasing in b)
    arg = np.zeros((T, M + 1), dtype=int)
    arg[0] = np.arange(M + 1)
    for k in range(1, T):
        c = D[:, k]
        f_new = np.full(M + 1, np.inf)
        a_new = np.zeros(M + 1, dtype=int)
        for m in range(M + 1):
            cand = c[m] + f_prev[:M + 1 - m]
            better = cand < f_new[m:]
            f_new[m:][better] = cand[better]
            a_new[m:][better] = m
        f_prev, arg[k] = f_new, a_new
    obj_dp = float(f_prev[M])
    m_dp = np.zeros(T, dtype=int)
    b = M
    for k in range(T - 1, -1, -1):
        m_dp[k] = arg[k, b]
        b -= m_dp[k]
    theta = D[m_dp, np.arange(T)]
    if monotone and not np.isclose(obj_g, obj_dp, rtol=1e-12, atol=1e-12):
        raise AssertionError(f"greedy {obj_g!r} != DP {obj_dp!r} although gaps are non-increasing")
    diag.update({"method": "dp", "dp_objective": obj_dp})
    return (theta, m_dp, obj_dp, diag) if return_diag else (theta, m_dp, obj_dp)


# =============================================================================
# Volume
# =============================================================================
def slice_volume(g, theta):
    """Closed-form volume of ``{g <= theta}`` (raises for classes without one)."""
    return g.volume(theta)


def tube_volume(levelSets, theta):
    """Sum over slices of the closed-form slice volume at the certified level (eq:vol_l2 and the
    interval / ellipse / ScaledBox forms).  Returns ``(total, per_slice)``."""
    theta = np.atleast_1d(np.asarray(theta, dtype=float))
    per = np.array([slice_volume(levelSets[t], theta[t] if theta.size > 1 else theta[0])
                    for t in range(len(levelSets))])
    return float(per.sum()), per


def mc_volume(g, theta, rng, M=200_000):
    """Monte Carlo volume of ``{g <= theta}`` by uniform sampling of its bounding box; returns
    ``(estimate, standard_error)``."""
    lo, hi = g.bbox(theta)
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    box_vol = float(np.prod(hi - lo))
    if box_vol <= 0:
        return 0.0, 0.0
    M = int(M)
    pts = lo[:, None] + (hi - lo)[:, None] * rng.random((lo.size, M))
    inside = g.eval(pts, 0.0) <= theta
    p = float(np.mean(inside))
    return box_vol * p, box_vol * float(np.sqrt(max(p * (1 - p), 0.0) / M))


def tube_volume_mc(levelSets, theta, rng, M=200_000):
    """Monte Carlo tube volume: ``(total, total_se, per_slice, per_slice_se)``."""
    theta = np.atleast_1d(np.asarray(theta, dtype=float))
    est, se = [], []
    for t in range(len(levelSets)):
        e, s = mc_volume(levelSets[t], theta[t] if theta.size > 1 else theta[0], rng, M)
        est.append(e)
        se.append(s)
    est, se = np.array(est), np.array(se)
    return float(est.sum()), float(np.sqrt(np.sum(se ** 2))), est, se


# =============================================================================
# Held-out evaluation
# =============================================================================
def evaluate(levelSets, theta, x_test=None, S=None):
    """Held-out evaluation of the certified tube on independent test trajectories.

    Returns a dict with ``exit_frac[t] = P_hat(E_t)``, ``traj_coverage = 1 - P_hat(union E_t)``,
    ``boole_sum = sum_t P_hat(E_t)``, the ``N_ex`` histogram,
    ``kappa = boole_sum / P_hat(union E_t)`` and ``kappa_check = mean(N_ex | N_ex >= 1)``
    (eq:booleFactor; asserted equal to 1e-9 and within ``[1, T]`` whenever ``P_hat(union) > 0``).
    """
    S = scores(levelSets, x_test) if S is None else np.asarray(S)
    theta = np.atleast_1d(np.asarray(theta, dtype=float))
    N, T = S.shape
    exits = ~((S <= theta[None, :]) & (S < np.inf))     # a diverged state is outside, whatever the level
    exit_frac = exits.mean(axis=0)
    N_ex = exits.sum(axis=1)
    n_out = int(np.sum(N_ex >= 1))
    p_union = n_out / N
    boole_sum = float(exit_frac.sum())
    hist = np.bincount(N_ex, minlength=T + 1)
    out = {"N_test": int(N), "T": int(T), "exit_frac": exit_frac.tolist(),
           "traj_coverage": 1.0 - p_union,
           "p_union": p_union, "boole_sum": boole_sum, "N_ex_hist": hist.tolist(),
           "kappa": None, "kappa_check": None}
    if n_out > 0:
        kappa = boole_sum / p_union
        kappa_check = float(np.mean(N_ex[N_ex >= 1]))
        assert abs(kappa - kappa_check) < 1e-9, (kappa, kappa_check)
        assert 1.0 - 1e-12 <= kappa <= T + 1e-12, kappa
        out["kappa"], out["kappa_check"] = float(kappa), kappa_check
    return out


# =============================================================================
# RNG streams
# =============================================================================
def rng_streams(base_seed, names, spawn_key=()):
    """Independent, non-overlapping RNG streams from one base seed via ``SeedSequence.spawn``.
    Returns ``(dict name -> Generator, record)`` where ``record`` lists each stream's spawn key so
    the split is auditable (initialization / certification / test never share a stream).
    ``base_seed`` may also be a ``np.random.SeedSequence`` (e.g. one child per replication), which is
    used as is."""
    if isinstance(base_seed, np.random.SeedSequence):
        ss = base_seed
    else:
        ss = np.random.SeedSequence(base_seed, spawn_key=tuple(spawn_key))
    children = ss.spawn(len(names))
    gens = {n: np.random.default_rng(c) for n, c in zip(names, children)}
    record = {n: {"entropy": int(c.entropy), "spawn_key": [int(v) for v in c.spawn_key]}
              for n, c in zip(names, children)}
    return gens, record
