"""
Unit tests for sample-based initialization and for the scores and DKW level
selection rules in ``saverToolbox.tubeUtils``, plus the streamed top-K retention used by the
large DKW datasets.

Every expected value below is derived from the manuscript equations
(eq:root_finding, eq:empirical_CDF_set, eq:boole_enforcement, opt:levelSelectionDKW,
alg:intialization_empirical, alg:scenarioReach) or the conventions in the README -- never from what
the code happens to return.  Conventions: arrays are ``(n, N, T)``; ``T`` counts slices including
``k = 0``; ``theta`` is a level offset (a radius offset for balls) and ``{g_t(x) <= theta[t]}`` is the
certified set.

Notation used throughout:
    m_k      number of scores excluded (strictly above theta_k) at slice k
    theta_k  the (N - m_k)-th smallest score at slice k (= the (m_k + 1)-th largest), which is the
             infimum in eq:root_finding for Delta_k = m_k / N  and is the level the manuscript's
             opt:levelSelectionDKW discussion assigns to m_k exclusions.
"""
from __future__ import annotations

import itertools

import numpy as np
import pytest

import saverToolbox as saver
import saverToolbox.tubeUtils as tu
from saverToolbox import levelSetFunction as lsf
from saverToolbox.tubeUtils import TopKScores


# =============================================================================
# Independent reference implementations (written from the manuscript, not from tubeUtils)
# =============================================================================
def order_stat_theta(S, m):
    """theta_k = (N - m_k)-th smallest score of slice k (1-indexed), for exclusion counts m (T,)."""
    S = np.asarray(S, dtype=float)
    N, T = S.shape
    return np.array([np.sort(S[:, k])[N - int(m[k]) - 1] for k in range(T)])


def ecdf(s, theta):
    """eq:empirical_CDF_set: hat Phi(theta) = (1/N) sum 1{ s_i <= theta }."""
    return float(np.mean(np.asarray(s) <= theta))


def root_finding_theta(s, Delta_k):
    """eq:root_finding evaluated literally on the finite sample: the smallest score value at
    which the empirical CDF reaches 1 - Delta_k (the infimum is attained at a sample point)."""
    for v in np.sort(np.asarray(s, dtype=float)):
        if ecdf(s, v) >= 1.0 - Delta_k:
            return v
    raise AssertionError("unreachable: the largest score always satisfies hatPhi = 1")


def desc_sorted(S):
    """Per-slice scores sorted descending: D[m, k] is theta_k when m_k = m."""
    return -np.sort(-np.asarray(S, dtype=float), axis=0)


def brute_force_joint(S, M):
    """Exhaustive minimiser of opt:levelSelectionDKW over integer exclusion counts:
    min sum_k D[m_k, k]  s.t.  sum_k m_k <= M.  Returns (best objective, list of optimal m)."""
    D = desc_sorted(S)
    T = D.shape[1]
    best, argbest = np.inf, []
    for m in itertools.product(range(M + 1), repeat=T):
        if sum(m) > M:
            continue
        obj = float(sum(D[m[k], k] for k in range(T)))
        if obj < best - 1e-12:
            best, argbest = obj, [m]
        elif abs(obj - best) <= 1e-12:
            argbest.append(m)
    return best, argbest


def greedy_joint(S, M):
    """The manuscript's greedy rule: assign the M exclusions one at a time to the largest
    *next* consecutive-score gap among the slices.  Returns (m (T,), objective)."""
    D = desc_sorted(S)
    T = D.shape[1]
    m = np.zeros(T, dtype=int)
    for _ in range(M):
        next_gap = np.array([D[m[k], k] - D[m[k] + 1, k] if m[k] + 1 < D.shape[0] else -np.inf
                             for k in range(T)])
        k_star = int(np.argmax(next_gap))
        m[k_star] += 1
    return m, float(sum(D[m[k], k] for k in range(T)))


def gaussian_cloud(rng, n, N, T, spread=1.0):
    """Trajectory-shaped Gaussian cloud (n, N, T) with a distinct centre per slice."""
    centres = rng.normal(size=(n, 1, T)) * 3.0
    return centres + spread * rng.normal(size=(n, N, T))


def chunk_rows(S, sizes):
    """Split the rows of an (N, T) array into consecutive chunks of the given sizes."""
    assert sum(sizes) == S.shape[0]
    out, i = [], 0
    for s in sizes:
        out.append(S[i:i + s])
        i += s
    return out


def chunk_traj(x, sizes):
    """Split the sample axis of an (n, N, T) array into chunks of the given sizes."""
    assert sum(sizes) == x.shape[1]
    out, i = [], 0
    for s in sizes:
        out.append(x[:, i:i + s, :])
        i += s
    return out


# =============================================================================
# Sample-based initialization (Algorithm alg:intialization_empirical)
# =============================================================================
class TestInitFromSamples:
    """``init_from_samples`` centres one norm ball per slice at the mean or median of the init batch."""
    def test_mean_centres_radius_and_zero_level(self):
        """Centres equal the slice means computed by hand, and g is -r at a centre and 0 at distance r."""
        rng = np.random.default_rng(1)
        n, N, T, r = 2, 50, 6, 2.0
        x = gaussian_cloud(rng, n, N, T)
        sets = tu.init_from_samples(x, statistic="mean", radius=r)
        # one norm ball per slice, k = 0..T-1
        assert len(sets) == T
        for t, g in enumerate(sets):
            assert isinstance(g, lsf.norm)
            # Algorithm alg:intialization_empirical: hat c_k = (1/N) sum_i x_k^(i)
            expected = x[:, :, t].sum(axis=1) / N
            assert g.center.shape == (n,)
            np.testing.assert_allclose(g.center, expected, rtol=0, atol=1e-12)
            assert g.fixed_zero_radius == r
            assert g.norm == 2
            # theta = 0 is the supplied candidate: the centre is at level -r and a point at
            # distance r on the boundary is at level exactly 0 (the theta convention in the README)
            c = g.center.reshape(-1, 1)
            assert g.eval(c, 0.0)[0] == pytest.approx(-r)
            boundary = c + np.array([[r], [0.0]])
            assert g.eval(boundary, 0.0)[0] == pytest.approx(0.0, abs=1e-12)
            assert g.eval(boundary, 0.5)[0] == pytest.approx(-0.5, abs=1e-12)

    def test_median_centres(self):
        """Centres equal ``np.median`` of each slice, and every coordinate stays below 1e3 in magnitude
        although one sample is shifted by 1e6."""
        rng = np.random.default_rng(2)
        n, N, T = 3, 51, 4
        x = gaussian_cloud(rng, n, N, T)
        # a heavy outlier per slice must not move the median (why heavy-tailed Example 1 uses median centres)
        x[:, 0, :] += 1e6
        sets = tu.init_from_samples(x, statistic="median", radius=1.5)
        assert len(sets) == T
        for t, g in enumerate(sets):
            expected = np.median(x[:, :, t], axis=1)
            np.testing.assert_allclose(g.center, expected, rtol=0, atol=1e-12)
            assert np.all(np.abs(g.center) < 1e3)
            assert g.fixed_zero_radius == 1.5

    def test_median_differs_from_mean_under_outlier(self):
        """One 1e4 outlier moves the mean centre more than 100 from the median centre at every slice."""
        rng = np.random.default_rng(3)
        x = gaussian_cloud(rng, 2, 30, 3)
        x[:, 0, :] += 1e4
        mean_sets = tu.init_from_samples(x, "mean")
        med_sets = tu.init_from_samples(x, "median")
        for gm, gd in zip(mean_sets, med_sets):
            assert np.linalg.norm(gm.center - gd.center) > 100.0

    def test_default_radius_is_two(self):
        """With only the batch given, every slice's ``fixed_zero_radius`` is 2.0, as the signature states."""
        # signature: init_from_samples(x_init, statistic='mean'|'median', radius=2.0)
        rng = np.random.default_rng(4)
        sets = tu.init_from_samples(gaussian_cloud(rng, 2, 10, 3))
        assert all(g.fixed_zero_radius == 2.0 for g in sets)

    def test_unknown_statistic_rejected(self):
        """A statistic other than ``mean`` or ``median`` (here ``mode``) raises ``ValueError``."""
        rng = np.random.default_rng(5)
        with pytest.raises(ValueError):
            tu.init_from_samples(gaussian_cloud(rng, 2, 10, 3), statistic="mode")

    def test_centres_are_independent_objects(self):
        """Neither ``reviseCenter`` on slice 0 nor zeroing the batch afterwards alters the other centres."""
        rng = np.random.default_rng(6)
        x = gaussian_cloud(rng, 2, 10, 3)
        sets = tu.init_from_samples(x, "mean")
        before = [g.center.copy() for g in sets]
        sets[0].reviseCenter(np.array([99.0, 99.0]))
        x[:] = 0.0  # mutating the init batch afterwards must not alter the fitted centres
        for t in range(1, 3):
            np.testing.assert_array_equal(sets[t].center, before[t])


# =============================================================================
# Scores
# =============================================================================
class TestScores:
    """``scores`` returns S[i, t] = g_t(x_t^(i)) as an (N, T) array, checked against ``eval`` per slice."""
    def test_shape_and_equality_with_per_slice_eval(self):
        """Column t is ``sets[t].eval`` exactly and matches the norm formula ||x - c_t||_2 - r to 1e-12."""
        rng = np.random.default_rng(12)
        n, N, T = 2, 37, 5
        x = gaussian_cloud(rng, n, N, T)
        sets = tu.init_from_samples(x[:, :10, :], "mean", radius=1.0)
        S = tu.scores(sets, x)
        assert S.shape == (N, T)
        for t in range(T):
            np.testing.assert_array_equal(S[:, t], sets[t].eval(x[:, :, t], 0.0))
            # explicit formula of norm.eval: ||x - c||_2 - r
            expected = np.linalg.norm(x[:, :, t] - sets[t].center[:, None], axis=0) - 1.0
            np.testing.assert_allclose(S[:, t], expected, rtol=1e-12, atol=1e-12)

    def test_diverged_states_score_infinity(self):
        """A state with a NaN entry lies in no sublevel set, so its score is ``inf``. The others are unchanged."""
        rng = np.random.default_rng(12)
        x = rng.normal(size=(2, 30, 3))
        sets = tu.init_from_samples(gaussian_cloud(rng, 2, 20, 3), "mean", 1.5)
        clean = tu.scores(sets, x)
        x[0, 4, 1:] = np.nan
        S = tu.scores(sets, x)
        assert np.all(S[4, 1:] == np.inf)
        S[4, 1:] = clean[4, 1:]
        np.testing.assert_array_equal(S, clean)

    def test_single_level_set_used_at_every_slice(self):
        """A bare level set function, not a list, gives columns equal to its ``eval`` on each slice."""
        rng = np.random.default_rng(13)
        x = gaussian_cloud(rng, 2, 20, 4)
        g = lsf.norm(np.zeros(2), 1.0)
        S = tu.scores(g, x)
        for t in range(4):
            np.testing.assert_array_equal(S[:, t], g.eval(x[:, :, t], 0.0))

    def test_dtype_request(self):
        """Scores default to float64, and ``dtype=np.float32`` returns float32 values within 1e-6 of them."""
        rng = np.random.default_rng(14)
        x = gaussian_cloud(rng, 2, 20, 3)
        sets = tu.init_from_samples(x, "mean")
        assert tu.scores(sets, x).dtype == np.float64
        S32 = tu.scores(sets, x, dtype=np.float32)
        assert S32.dtype == np.float32
        np.testing.assert_allclose(S32, tu.scores(sets, x), rtol=1e-6, atol=1e-6)


# =============================================================================
# select_equal (the default rule of usingDKW.modifySet)
# =============================================================================
class TestSelectEqual:
    """``select_equal`` splits Delta equally over the slices and solves eq:root_finding exactly per slice."""
    @pytest.mark.parametrize("seed,N,T,Delta", [(20, 500, 3, 0.1), (21, 1000, 4, 0.05),
                                                (22, 777, 5, 0.2), (23, 333, 7, 0.3)])
    def test_exclusions_order_statistic_and_root_finding(self, seed, N, T, Delta):
        """Every slice excludes exactly floor(N Delta / T) scores, theta_k solves eq:root_finding at
        Delta_k = Delta / T, and the empirical violations sum to at most Delta (eq:boole_enforcement)."""
        rng = np.random.default_rng(seed)
        S = rng.normal(size=(N, T)) + rng.normal(size=(1, T))
        assert len(np.unique(S)) == S.size  # distinct scores -> counts are exact
        theta = tu.select_equal(S, Delta, T)
        assert theta.shape == (T,)
        m_expected = int(np.floor(N * Delta / T))
        assert m_expected >= 1
        # exactly m_k = floor(N Delta / T) scores strictly above theta_k in every slice
        np.testing.assert_array_equal(np.sum(S > theta[None, :], axis=0), np.full(T, m_expected))
        # theta_k is the (N - m_k)-th smallest score
        np.testing.assert_array_equal(theta, order_stat_theta(S, np.full(T, m_expected)))
        Delta_k = Delta / T
        for k in range(T):
            # eq:root_finding with Delta replaced by Delta_k (Algorithm alg:reach_tube_DKW)
            assert theta[k] == root_finding_theta(S[:, k], Delta_k)
            assert ecdf(S[:, k], theta[k]) >= 1.0 - Delta_k
            below = np.sort(S[:, k])[N - m_expected - 2]  # next smaller score value
            assert ecdf(S[:, k], below) < 1.0 - Delta_k
        # eq:boole_enforcement: total empirical violation sum_k (1 - hatPhi_k) <= Delta
        viol = sum(1.0 - ecdf(S[:, k], theta[k]) for k in range(T))
        assert viol <= Delta + 1e-12
        # feasibility for opt:levelSelectionDKW: sum m_k <= floor(N Delta)
        assert T * m_expected <= int(np.floor(N * Delta + 1e-12))

    def test_exact_integer_budget_excludes_all_of_it(self):
        """An integer budget N Delta / T is excluded in full, not one fewer, matching eq:root_finding."""
        # N Delta / T = 50 exactly: eq:root_finding gives the (N - 50)-th smallest score
        rng = np.random.default_rng(24)
        N, T, Delta = 1000, 4, 0.2
        S = rng.normal(size=(N, T))
        theta = tu.select_equal(S, Delta, T)
        np.testing.assert_array_equal(theta, order_stat_theta(S, np.full(T, 50)))
        np.testing.assert_array_equal(np.sum(S > theta, axis=0), np.full(T, 50))
        for k in range(T):
            assert theta[k] == root_finding_theta(S[:, k], Delta / T)

    def test_zero_budget_gives_the_sample_maximum(self):
        """When N Delta / T < 1 nothing is excluded and the levels coincide with ``select_scenario``."""
        # N Delta / T < 1 -> m_k = 0 -> theta_k = max score (the scenario level, alg:scenarioReach)
        rng = np.random.default_rng(25)
        S = rng.normal(size=(50, 4))
        theta = tu.select_equal(S, 0.05, 4)  # 50 * 0.05 / 4 = 0.625
        np.testing.assert_array_equal(theta, S.max(axis=0))
        np.testing.assert_array_equal(theta, tu.select_scenario(S))
        np.testing.assert_array_equal(np.sum(S > theta, axis=0), np.zeros(4, dtype=int))

    def test_T_defaults_to_number_of_slices(self):
        """Omitting ``T`` gives the same levels, bit for bit, as passing T = S.shape[1] = 5 explicitly."""
        rng = np.random.default_rng(26)
        S = rng.normal(size=(400, 5))
        np.testing.assert_array_equal(tu.select_equal(S, 0.1), tu.select_equal(S, 0.1, 5))

    @pytest.mark.parametrize("seed,N,T,Delta_emp", [(30, 1000, 4, 0.05), (31, 777, 3, 0.1),
                                                    (32, 1500, 6, 0.03)])
    def test_matches_usingDKW_levels(self, seed, N, T, Delta_emp):
        """``usingDKW`` in tube mode, which divides Delta by T, gives exactly the ``select_equal`` levels of
        the same scores, on random trajectories."""
        rng = np.random.default_rng(seed)
        x = gaussian_cloud(rng, 2, N, T)
        sets = tu.init_from_samples(gaussian_cloud(rng, 2, 30, T), "mean", radius=2.0)
        v = saver.usingDKW(0.5, 0.1, Delta_emp, sets, "tube", T=T)
        v.addSamples(x)
        v.modifySet()
        theta_dkw = np.asarray(v.theta, dtype=float)
        theta_exact = tu.select_equal(tu.scores(sets, x), Delta_emp, T)
        assert theta_dkw.shape == (T,)
        np.testing.assert_array_equal(theta_dkw, theta_exact)

    def test_certifier_classes_match_exact_order_statistics(self):
        """saver.usingDKW / usingScenario on trajectories give exactly the order statistics of
        select_equal / select_scenario on the scores, with the record of eq:boole_enforcement."""
        rng = np.random.default_rng(33)
        T = 3
        sets = tu.init_from_samples(gaussian_cloud(rng, 2, 30, T), "mean")
        # DKW (Delta is the empirical budget): eps = 0.9, beta = 0.5 -> N_req 14
        beta, Delta, eps = 0.5, 0.1, 0.9
        N_req = tu.samples_required_dkw(eps, beta, T)
        assert N_req == int(np.ceil(T ** 2 / (2 * eps ** 2) * np.log(2 * T / beta)))  # eq:equalAllocSamples
        N = 610  # 610 * 0.1 / 3 = 20.33: not an integer budget
        assert N >= N_req and abs(N * Delta / T - round(N * Delta / T)) > 1e-3
        x = gaussian_cloud(rng, 2, N, T)
        v = saver.usingDKW(eps, beta, Delta, sets, "tube", T=T, verbose=False)
        assert int(v.samplesRequired()) == N_req
        v.addSamples(x)
        th = np.asarray(v.modifySet(), dtype=float)
        np.testing.assert_array_equal(th, tu.select_equal(tu.scores(sets, x), Delta, T))
        np.testing.assert_array_equal(th, [root_finding_theta(tu.scores(sets, x)[:, k], Delta / T)
                                           for k in range(T)])
        assert v.info["Delta"] == Delta
        assert v.info["m_k"] == [int(np.floor(N * Delta / T))] * T
        assert v.info["empirical_violation_sum"] <= Delta + 1e-12  # eq:boole_enforcement
        # DKW at a second setting: Delta = 0.04 with eps = 0.06 certifies 1 - 0.04 - 0.06 = 0.9
        beta, Delta_emp, eps = 0.1, 0.04, 0.06
        N_req = tu.samples_required_dkw(eps, beta, T)
        N = 5200
        assert N >= N_req and abs(N * Delta_emp / T - round(N * Delta_emp / T)) > 1e-3
        x = gaussian_cloud(rng, 2, N, T)
        v = saver.usingDKW(eps, beta, Delta_emp, sets, "tube", T=T, verbose=False)
        v.addSamples(x)
        th = np.asarray(v.modifySet(), dtype=float)
        assert v.info["Delta"] == Delta_emp
        assert v.info["certified_accuracy"] == pytest.approx(1.0 - Delta_emp - eps)
        assert v.certifiedAccuracy() == pytest.approx(1.0 - Delta_emp - eps)
        np.testing.assert_array_equal(th, tu.select_equal(tu.scores(sets, x), Delta_emp, T))
        # scenario: per-slice sample maximum (alg:scenarioReach)
        beta, Delta = 0.5, 0.1
        N = 100
        assert N >= tu.samples_required_scenario(beta, Delta, T)
        x = gaussian_cloud(rng, 2, N, T)
        sc = saver.usingScenario(beta, Delta, sets, "tube", T=T, verbose=False)
        sc.addSamples(x)
        th = np.asarray(sc.modifySet(), dtype=float)
        np.testing.assert_array_equal(th, tu.select_scenario(tu.scores(sets, x)))
        np.testing.assert_array_equal(th, tu.scores(sets, x).max(axis=0))


# =============================================================================
# select_profile
# =============================================================================
class TestSelectProfile:
    """``select_profile`` excludes floor(N Delta_k) scores at slice k for a violation profile Delta_k."""
    @pytest.mark.parametrize("weights", ["early", "late", "random"])
    def test_counts_are_floor_N_Delta_k_and_feasible(self, weights):
        """For profiles summing to Delta, theta_k solves eq:root_finding at its own Delta_k and the empirical
        violations sum to at most Delta (eq:boole_enforcement)."""
        rng = np.random.default_rng(40)
        N, T, Delta = 1000, 5, 0.05
        S = rng.normal(size=(N, T))
        k = np.arange(T)
        w = {"early": (T - k).astype(float), "late": (k + 1).astype(float),
             "random": rng.uniform(0.5, 2.0, size=T)}[weights]
        Delta_k = Delta * w / w.sum()  # violation profiles summing to Delta
        assert Delta_k.sum() == pytest.approx(Delta)
        theta = tu.select_profile(S, Delta_k)
        assert theta.shape == (T,)
        m_expected = np.floor(N * Delta_k + 1e-9).astype(int)
        np.testing.assert_array_equal(np.sum(S > theta, axis=0), m_expected)
        np.testing.assert_array_equal(theta, order_stat_theta(S, m_expected))
        for kk in range(T):
            assert theta[kk] == root_finding_theta(S[:, kk], Delta_k[kk])  # eq:root_finding per slice
        # sum_k floor(N Delta_k) <= floor(N sum Delta_k) = floor(N Delta)
        assert m_expected.sum() <= int(np.floor(N * Delta + 1e-9))
        viol = sum(1.0 - ecdf(S[:, kk], theta[kk]) for kk in range(T))
        assert viol <= Delta + 1e-12  # eq:boole_enforcement

    def test_uniform_profile_equals_select_equal(self):
        """The two rules agree bit for bit at the integer per-slice budget N Delta / T = 16."""
        rng = np.random.default_rng(41)
        N, T, Delta = 640, 4, 0.1
        S = rng.normal(size=(N, T))
        np.testing.assert_array_equal(tu.select_profile(S, np.full(T, Delta / T)),
                                      tu.select_equal(S, Delta, T))

    def test_relabelling_without_reselection_changes_nothing(self):
        """A perturbation of Delta_k that changes no floor(N Delta_k) leaves the levels bit-identical."""
        # the levels depend on Delta_k only through floor(N Delta_k)
        rng = np.random.default_rng(42)
        S = rng.normal(size=(200, 3))
        Delta_k = np.array([0.031, 0.02, 0.05])
        theta1 = tu.select_profile(S, Delta_k)
        theta2 = tu.select_profile(S, Delta_k + 0.001)  # 200 * 0.001 = 0.2 < 1: same floors
        np.testing.assert_array_equal(theta1, theta2)


# =============================================================================
# select_joint (opt:levelSelectionDKW)
# =============================================================================
class TestSelectJoint:
    """``select_joint`` solves opt:levelSelectionDKW exactly, matching brute force on small instances."""
    def test_objective_le_equal_allocation_many_seeds(self):
        """Equal allocation is a feasible point of opt:levelSelectionDKW, as the manuscript notes, so
        the optimum is never worse than select_equal."""
        for seed in range(40):
            rng = np.random.default_rng(100 + seed)
            N = int(rng.integers(50, 400))
            T = int(rng.integers(2, 8))
            Delta = float(rng.uniform(0.02, 0.3))
            # mix of light and heavy-tailed slices so that gap structure varies
            S = rng.standard_t(df=float(rng.uniform(1.5, 30.0)), size=(N, T)) * rng.uniform(0.5, 3, size=(1, T))
            assert len(np.unique(S)) == S.size
            M = int(np.floor(N * Delta + 1e-12))
            theta, m, obj = tu.select_joint(S, Delta)
            theta_eq = tu.select_equal(S, Delta, T)
            assert theta.shape == (T,) and m.shape == (T,)
            assert obj == pytest.approx(float(np.sum(theta)), rel=1e-12, abs=1e-12)
            assert obj <= float(np.sum(theta_eq)) + 1e-12
            # feasibility: sum m_k <= floor(N Delta)
            assert int(m.sum()) <= M
            assert np.all(m >= 0)
            # theta_k is the (N - m_k)-th smallest score and m_k scores lie strictly above it
            np.testing.assert_array_equal(theta, order_stat_theta(S, m))
            np.testing.assert_array_equal(np.sum(S > theta, axis=0), m)
            # the constraint of opt:levelSelectionDKW in its CDF form (eq:boole_enforcement)
            viol = sum(1.0 - ecdf(S[:, k], theta[k]) for k in range(T))
            assert viol <= Delta + 1e-12

    @pytest.mark.parametrize("seed,Delta", [(50, 0.25), (51, 1.0 / 3.0), (52, 0.34), (53, 0.17),
                                            (54, 0.4), (55, 0.09)])
    def test_dp_equals_brute_force_on_tiny_instances(self, seed, Delta):
        """On heavy-tailed scores with unequal column scales (N = 12, T = 3), the DP objective equals the
        exhaustive minimum of opt:levelSelectionDKW and its counts are among the minimisers."""
        rng = np.random.default_rng(seed)
        N, T = 12, 3
        M = int(np.floor(N * Delta + 1e-12))
        assert 1 <= M <= 4
        S = rng.standard_t(df=2.0, size=(N, T)) * np.array([[1.0, 3.0, 0.2]])
        assert len(np.unique(S)) == S.size
        best, argbest = brute_force_joint(S, M)
        theta, m, obj = tu.select_joint(S, Delta)
        assert obj == pytest.approx(best, rel=1e-12, abs=1e-12)
        assert tuple(int(v) for v in m) in argbest
        np.testing.assert_array_equal(theta, order_stat_theta(S, m))

    def test_dp_equals_brute_force_on_random_small_instances(self):
        """On random N in 8..15, T in 2..4 and Delta, the DP optimum agrees with exhaustive search, skipping
        instances with M = 0 or more than 3000 count vectors to enumerate."""
        for seed in range(12):
            rng = np.random.default_rng(200 + seed)
            N, T = int(rng.integers(8, 16)), int(rng.integers(2, 5))
            Delta = float(rng.uniform(0.1, 0.35))
            M = int(np.floor(N * Delta + 1e-12))
            if M < 1 or (M + 1) ** T > 3000:
                continue
            S = rng.normal(size=(N, T)) * rng.uniform(0.2, 3, size=(1, T))
            best, argbest = brute_force_joint(S, M)
            theta, m, obj = tu.select_joint(S, Delta)
            assert obj == pytest.approx(best, rel=1e-12, abs=1e-12)
            assert tuple(int(v) for v in m) in argbest

    @pytest.mark.parametrize("seed", [60, 61, 62, 63])
    def test_greedy_equals_dp_when_gaps_non_increasing(self, seed):
        """With non-increasing consecutive gaps in every slice the reduction from m exclusions is
        concave in m, and the manuscript states the greedy assignment to the largest gaps solves
        opt:levelSelectionDKW.  Build such scores and check greedy == DP to 1e-12."""
        rng = np.random.default_rng(seed)
        N, T = 60, 5
        Delta = 0.25  # M = 15
        S = np.empty((N, T))
        for k in range(T):
            gaps = np.sort(rng.uniform(0.05, 2.0, size=N - 1))[::-1] * rng.uniform(0.5, 2.0)
            desc = rng.normal() * 5 - np.concatenate([[0.0], np.cumsum(gaps)])
            assert np.all(np.diff(desc[:-1] - desc[1:]) <= 0)  # gaps non-increasing
            S[:, k] = desc[rng.permutation(N)]
        M = int(np.floor(N * Delta + 1e-12))
        m_g, obj_g = greedy_joint(S, M)
        theta, m, obj = tu.select_joint(S, Delta)
        assert obj == pytest.approx(obj_g, rel=1e-12, abs=1e-12)
        assert int(m.sum()) <= M
        np.testing.assert_array_equal(theta, order_stat_theta(S, m))
        # and both agree with exhaustive search on a reduced instance (T = 3, M = 4)
        S3 = S[:, :3]
        best, argbest = brute_force_joint(S3, 4)
        _, m3, obj3 = tu.select_joint(S3, 4.0 / N)
        assert obj3 == pytest.approx(best, rel=1e-12, abs=1e-12)
        assert tuple(int(v) for v in m3) in argbest
        assert greedy_joint(S3, 4)[1] == pytest.approx(best, rel=1e-12, abs=1e-12)

    def test_hand_built_counterexample_greedy_suboptimal_dp_optimal(self):
        """Slice 0 gaps [1, 10], slice 1 gaps [5, 0], M = 2 (N = 10, Delta = 0.2).
        Greedy takes the 5 then the 1 (reduction 6); the optimum takes both exclusions at slice 0
        (reduction 11).  select_joint must return the DP optimum."""
        rng = np.random.default_rng(70)
        a, b = 10.0, 20.0
        col0 = np.array([a, a - 1.0, a - 11.0, -2.0, -3.0, -4.0, -5.0, -6.0, -7.0, -8.0])
        col1 = np.array([b, b - 5.0, b - 5.0, 14.0, 13.0, 12.0, 11.0, 10.0, 9.0, 8.0])
        S = np.stack([col0[rng.permutation(10)], col1[rng.permutation(10)]], axis=1)
        N, Delta = 10, 0.2
        M = int(np.floor(N * Delta + 1e-12))
        assert M == 2
        m_g, obj_g = greedy_joint(S, M)
        assert tuple(m_g) == (1, 1) and obj_g == pytest.approx(a - 1.0 + b - 5.0)  # = 24
        theta, m, obj = tu.select_joint(S, Delta)
        assert obj == pytest.approx(a - 11.0 + b)  # = 19  (< greedy's 24)
        assert obj < obj_g - 1.0
        np.testing.assert_array_equal(m, np.array([2, 0]))
        np.testing.assert_array_equal(theta, np.array([a - 11.0, b]))
        assert int(m.sum()) <= M
        best, argbest = brute_force_joint(S, M)
        assert obj == pytest.approx(best) and (2, 0) in argbest

    @pytest.mark.parametrize("big", [1e9, 1e12, 1e16, np.inf])
    def test_one_huge_score_is_left_out(self, big):
        """One trajectory with a huge or infinite score at every slice is excluded everywhere, and the levels
        are still the exhaustive minimum. The greedy fallback excludes it too."""
        rng = np.random.default_rng(73)
        N, T, Delta = 40, 3, 0.2
        M = 8
        S = np.abs(rng.standard_normal((N, T)))
        S[0] = big
        best, argbest = brute_force_joint(S, M)
        theta, m, obj = tu.select_joint(S, Delta)
        assert obj == pytest.approx(best, rel=1e-12) and tuple(int(v) for v in m) in argbest
        assert np.all(m >= 1) and theta.max() < 10
        theta_g, m_g, _ = tu.select_joint(S, Delta, max_dp_ops=1, allow_greedy=True)
        assert np.all(m_g >= 1) and int(m_g.sum()) <= M and theta_g.max() < 10

    def test_several_infinite_scores_in_one_slice(self):
        """Three infinite scores in slice 0 take three of the four exclusions, in the DP and in the greedy
        fallback, although the gaps between them are undefined."""
        S = np.stack([np.r_[[np.inf] * 3, 4.0, 3.0, 2.0, 1.0, 0.0, -1.0, -2.0],
                      [9.0, 5.0, 3.0, 2.0, 1.5, 1.0, 0.5, 0.0, -0.5, -1.0]], axis=1)
        for kw in ({}, {"max_dp_ops": 1, "allow_greedy": True}):
            theta, m, _ = tu.select_joint(S, 0.4, **kw)
            np.testing.assert_array_equal(theta, [4.0, 5.0])
            np.testing.assert_array_equal(m, [3, 1])

    def test_zero_budget_returns_sample_maxima(self):
        """With floor(N Delta) = 0 every m_k is 0 and the objective is the sum of the slice maxima."""
        rng = np.random.default_rng(71)
        S = rng.normal(size=(30, 4))
        theta, m, obj = tu.select_joint(S, 0.02)  # M = floor(0.6) = 0
        np.testing.assert_array_equal(theta, S.max(axis=0))
        np.testing.assert_array_equal(m, np.zeros(4, dtype=int))
        assert obj == pytest.approx(S.max(axis=0).sum())

    def test_dp_budget_guard_raises_instead_of_silently_returning_greedy(self):
        """When the DP would exceed ``max_dp_ops``, ``allow_greedy=True`` returns feasible order-statistic
        levels whose objective is never below the DP optimum."""
        rng = np.random.default_rng(72)
        S = rng.normal(size=(200, 4))
        with pytest.raises(RuntimeError):
            tu.select_joint(S, 0.1, max_dp_ops=1)
        theta_g, m_g, obj_g = tu.select_joint(S, 0.1, max_dp_ops=1, allow_greedy=True)
        _, _, obj_dp = tu.select_joint(S, 0.1)
        assert int(m_g.sum()) <= int(np.floor(200 * 0.1 + 1e-12))
        assert obj_g >= obj_dp - 1e-12
        np.testing.assert_array_equal(theta_g, order_stat_theta(S, m_g))


# =============================================================================
# TopKScores: streamed per-slice retention of the K largest scores
# =============================================================================
class TestTopKScores:
    """``TopKScores`` keeps the K largest scores per slice over a stream, as sorting the full array would."""
    def test_one_update_matches_sorted_top_k(self):
        """``top`` is (K, T) and equals the first K rows of a full descending sort of each slice."""
        rng = np.random.default_rng(80)
        N, T, K = 300, 4, 17
        S = rng.normal(size=(N, T))
        tk = TopKScores(K, T, dtype=S.dtype).update(S)
        assert tk.N == N and tk.K == K and tk.T == T
        top = tk.top
        assert top.shape == (K, T)
        np.testing.assert_array_equal(top, desc_sorted(S)[:K])
        assert np.all(np.diff(top, axis=0) <= 0)  # sorted descending

    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    @pytest.mark.parametrize("sizes", [
        [3, 2, 5, 1, 20, 4, 65],            # chunks smaller than K, then larger
        [7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 30],  # a chunk that exactly fills the buffer
        [100],                               # one chunk (partial-fill path only)
        [1] * 100,                           # single-row chunks
    ])
    def test_update_over_chunks_reproduces_full_top_k(self, dtype, sizes):
        """For every chunking and both dtypes, ``top`` equals the first K rows of a full descending sort."""
        rng = np.random.default_rng(81)
        T, K = 3, 7
        N = sum(sizes)
        S = rng.normal(size=(N, T)).astype(dtype)
        tk = TopKScores(K, T, dtype=dtype)
        for c in chunk_rows(S, sizes):
            ret = tk.update(c)
            assert ret is tk
        assert tk.N == N
        top = tk.top
        assert top.shape == (K, T) and top.dtype == dtype
        np.testing.assert_array_equal(top, desc_sorted(S)[:K].astype(dtype))

    def test_threshold_filtering_path_once_buffer_is_full(self):
        """Scores below or tied with the K-th largest leave ``top`` unchanged while ``N`` grows, and after a
        mixed chunk ``top`` holds the K largest per slice of every score seen."""
        rng = np.random.default_rng(82)
        T, K = 4, 5
        base = rng.normal(size=(40, T))
        tk = TopKScores(K, T, dtype=np.float64).update(base)
        assert tk.top.shape == (K, T)
        thr = tk.top[-1]  # current K-th largest per slice
        # chunk 1: every value below the thresholds -> retained set unchanged, N grows
        low = thr[None, :] - 1.0 - rng.random((6, T))
        tk.update(low)
        np.testing.assert_array_equal(tk.top, desc_sorted(base)[:K])
        assert tk.N == 46
        # chunk 2: ties with the threshold -> the multiset of retained values is unchanged
        tk.update(np.tile(thr, (3, 1)))
        np.testing.assert_array_equal(tk.top, desc_sorted(base)[:K])
        assert tk.N == 49
        # chunk 3: a mixture, with some columns untouched and others receiving several entries
        mix = rng.normal(size=(9, T))
        mix[:, 1] = thr[1] - 5.0                           # column 1 gets nothing
        mix[:4, 2] = tk.top[0, 2] + 1.0 + np.arange(4)     # column 2 gets four new leaders
        tk.update(mix)
        full = np.concatenate([base, low, np.tile(thr, (3, 1)), mix], axis=0)
        np.testing.assert_array_equal(tk.top, desc_sorted(full)[:K])
        assert tk.N == full.shape[0]

    def test_fewer_samples_than_K(self):
        """Until K scores have arrived ``top`` keeps all of them, sorted, and grows with each chunk."""
        rng = np.random.default_rng(83)
        S = rng.normal(size=(4, 3))
        tk = TopKScores(10, 3, dtype=S.dtype).update(S)
        assert tk.N == 4
        np.testing.assert_array_equal(tk.top, desc_sorted(S))
        tk.update(rng.normal(size=(2, 3)))
        assert tk.N == 6 and tk.top.shape == (6, 3)


# =============================================================================
# Selection rules on TopKScores vs on the full score array
# =============================================================================
class TestSelectionOnTopK:
    """Selection rules on a ``TopKScores`` give the full-array levels, or raise when it holds too few."""
    def _scores_and_topk(self, seed, N, T, K, sizes, dtype=np.float64):
        """Heavy-tailed scores ``S`` (N, T) and a ``TopKScores`` of size K streamed from them in chunks."""
        rng = np.random.default_rng(seed)
        S = (rng.standard_t(3.0, size=(N, T)) * rng.uniform(0.5, 2.0, size=(1, T))).astype(dtype)
        tk = TopKScores(K, T, dtype=dtype)
        for c in chunk_rows(S, sizes):
            tk.update(c)
        assert tk.N == N
        return S, tk

    @pytest.mark.parametrize("dtype", [np.float64, np.float32])
    def test_select_equal_and_profile_identical(self, dtype):
        """Once K exceeds every m_k, the equal, profile and scenario rules give bit-identical results on
        the ``TopKScores`` and on the full array."""
        N, T, Delta = 800, 4, 0.1
        # K = floor(N Delta_emp / T) + 1 + margin
        K = int(np.floor(N * Delta / T)) + 1 + 16
        S, tk = self._scores_and_topk(110, N, T, K, [300, 5, 495], dtype)
        np.testing.assert_array_equal(tu.select_equal(tk, Delta, T), tu.select_equal(S, Delta, T))
        Delta_k = Delta * np.array([4.0, 3.0, 2.0, 1.0]) / 10.0
        assert np.all(np.floor(N * Delta_k) + 1 <= K)
        np.testing.assert_array_equal(tu.select_profile(tk, Delta_k), tu.select_profile(S, Delta_k))
        np.testing.assert_array_equal(tu.select_scenario(tk), tu.select_scenario(S))
        np.testing.assert_array_equal(tu.select_scenario(S), S.max(axis=0))

    @pytest.mark.parametrize("dtype", [np.float64, np.float32])
    def test_select_joint_identical(self, dtype):
        """With more than M = floor(N Delta) scores kept per slice, the joint levels, counts and objective
        are bit-identical to those on the full array."""
        N, T, Delta = 500, 4, 0.06
        M = int(np.floor(N * Delta + 1e-12))
        K = M + 1 + 3  # the joint rule needs the top M + 1 scores per slice
        S, tk = self._scores_and_topk(111, N, T, K, [7, 200, 293], dtype)
        th_full, m_full, obj_full = tu.select_joint(S, Delta)
        th_tk, m_tk, obj_tk = tu.select_joint(tk, Delta)
        np.testing.assert_array_equal(th_tk, th_full)
        np.testing.assert_array_equal(m_tk, m_full)
        assert obj_tk == obj_full
        assert int(m_tk.sum()) <= M
        np.testing.assert_array_equal(th_full, order_stat_theta(S, m_full))

    def test_streamed_certifier_matches_trajectories(self):
        """usingDKW.simulateSamples keeps only the top floor(N Delta / T) + 1 scores per slice and
        must give the same levels as addSamples on the same trajectories."""
        rng = np.random.default_rng(112)
        T, beta, Delta, eps = 3, 0.5, 0.1, 0.2      # N = 280, so 9 scores are excluded per slice
        sets = tu.init_from_samples(gaussian_cloud(rng, 2, 30, T), "mean")
        d_x = saver.usingDKW(eps, beta, Delta, sets, "tube", T=T, verbose=False)
        N = int(d_x.samplesRequired())
        assert N == tu.samples_required_dkw(eps, beta, T) == 280
        assert int(np.floor(N * Delta / T)) == 9
        x = gaussian_cloud(rng, 2, N, T)
        chunks = iter(chunk_traj(x, [5] * (N // 5) + ([N % 5] if N % 5 else [])))

        def simulate(m, rng):
            """Return the next chunk of ``x`` (n, m, T) in place of simulated trajectories."""
            c = next(chunks)
            assert c.shape[1] == m
            return c

        d_s = saver.usingDKW(eps, beta, Delta, sets, "tube", T=T, verbose=False)
        d_s.simulateSamples(simulate, np.random.default_rng(0), chunk=5)
        d_x.addSamples(x)
        th_x, th_s = d_x.modifySet(), d_s.modifySet()
        np.testing.assert_array_equal(th_s, th_x)
        np.testing.assert_array_equal(th_x, order_stat_theta(tu.scores(sets, x),
                                                             np.full(T, int(np.floor(N * Delta / T)))))
        assert d_s.info["N_used"] == N == d_x.info["N_used"]
        assert d_s.info["m_k"] == d_x.info["m_k"] == [int(np.floor(N * Delta / T))] * T
        assert d_s.info["timings"]["kept_scores"] == int(np.floor(N * Delta / T)) + 1

    def test_too_few_retained_scores_raises_rather_than_returning_a_wrong_level(self):
        """K one short of what a rule reads (floor(N Delta / T) + 1 for equal, M + 1 for joint) raises
        ``ValueError``, while exactly that many retained scores reproduce the full-array levels."""
        N, T, Delta = 500, 3, 0.1
        M = int(np.floor(N * Delta))
        S, tk = self._scores_and_topk(113, N, T, M, [500])  # K = M, but joint needs M + 1
        with pytest.raises(ValueError):
            tu.select_joint(tk, Delta)
        m_eq = int(np.floor(N * Delta / T))
        _, tk_small = self._scores_and_topk(113, N, T, m_eq, [500])  # K = m_eq, equal needs m_eq + 1
        with pytest.raises(ValueError):
            tu.select_equal(tk_small, Delta, T)
        # K = floor(N Delta / T) + 1 is exactly what the equal rule needs
        _, tk_min = self._scores_and_topk(113, N, T, m_eq + 1, [500])
        np.testing.assert_array_equal(tu.select_equal(tk_min, Delta, T), tu.select_equal(S, Delta, T))
        # and the joint rule needs the top M + 1
        _, tk_min_joint = self._scores_and_topk(113, N, T, M + 1, [500])
        th_j, m_j, obj_j = tu.select_joint(tk_min_joint, Delta)
        th_f, m_f, obj_f = tu.select_joint(S, Delta)
        np.testing.assert_array_equal(th_j, th_f)
        np.testing.assert_array_equal(m_j, m_f)
        assert obj_j == obj_f


# =============================================================================
# The shared exclusion budget
# =============================================================================
class TestExclusionBudget:
    """Every DKW rule leaves out at most floor(N Delta) scores over all slices together."""
    def test_selected_levels_never_exceed_the_budget(self):
        """The equal, joint and uniform-profile levels exclude at most floor(N Delta) scores in total."""
        for seed in range(10):
            rng = np.random.default_rng(300 + seed)
            N, T = int(rng.integers(30, 300)), int(rng.integers(2, 6))
            Delta = float(rng.uniform(0.05, 0.4))
            S = rng.normal(size=(N, T))
            M = int(np.floor(N * Delta + 1e-12))
            for theta in (tu.select_equal(S, Delta, T), tu.select_joint(S, Delta)[0],
                          tu.select_profile(S, np.full(T, Delta / T))):
                assert int(np.sum(S > theta)) <= M
