"""
Unit tests for certification through ``saverToolbox.verify.usingScenario`` / ``usingDKW`` (the
sample-count gate, the degraded guarantee, the certified accuracy, the selection rules, the info
record and streamed samples), the volume helpers and the held-out evaluation in
``saverToolbox.tubeUtils``, plus the level-set ``volume``/``bbox`` methods they rely on.

Every expected value is derived here, independently of the code under test, from
the manuscript equations (eq:scenarioSamples, eq:sampleBoundDKW_Traj,
eq:equalAllocSamples, eq:empirical_CDF_set, eq:root_finding, corr:sample_DKW,
corr:estimate_tube_prob, opt:levelSetScenarioTube, opt:levelSelectionDKW, eq:vol_l2,
eq:booleFactor) or the conventions in the README.  ``T`` in code counts slices including ``k = 0``,
so the manuscript's ``T + 1`` is written ``T`` (``T_code``) throughout; arrays are ``(n, N, T)``;
``theta`` is a level offset (a radius offset for balls) and the certified set at slice ``t`` is
``{g_t(x) <= theta[t]}``.

Run from the repo root:  MPLBACKEND=Agg python -m pytest tests/testCertifyVolumeEvaluate.py -q
"""
from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

import saverToolbox as saver
import saverToolbox.tubeUtils as tu
from saverToolbox import levelSetFunction as lsf

norm, interval, ellipse, unionOfBalls, ScaledBox = (
    lsf.norm, lsf.interval, lsf.ellipse, lsf.unionOfBalls, lsf.ScaledBox)

E = math.e


# =============================================================================
# Independent reference implementations (manuscript formulas, not the package)
# =============================================================================
def ref_scenario_count(beta, Delta, T_code):
    """eq:scenarioSamples with n_theta = T_code decision variables (one level per slice)."""
    return int(math.ceil((1.0 / Delta) * (E / (E - 1.0)) * (math.log(1.0 / beta) + T_code)))


def ref_dkw_count(epsilon, beta, T_code):
    """eq:equalAllocSamples, manuscript T+1 -> T_code: ceil(T^2/(2 eps^2) ln(2T/beta))."""
    return int(math.ceil(T_code ** 2 / (2.0 * epsilon ** 2) * math.log(2.0 * T_code / beta)))


def ref_eps_k_from_N(N, beta, T_code):
    """corr:sample_DKW inverted under beta_k = beta/T_code: 2 exp(-2 N eps_k^2) = beta_k."""
    return math.sqrt(math.log(2.0 * T_code / beta) / (2.0 * N))


def ref_level(scores_k, Delta_k):
    """eq:root_finding on the empirical CDF eq:empirical_CDF_set:
    theta* = inf{theta : (1/N) sum_i 1{s_i <= theta} >= 1 - Delta_k}.
    Scanned directly over the sorted scores (no reliance on floor arithmetic)."""
    s = np.sort(np.asarray(scores_k, dtype=float))
    cdf = np.arange(1, s.size + 1) / s.size  # hat Phi(s_(j)) for distinct scores
    j = np.nonzero(cdf >= 1.0 - Delta_k)[0][0]
    return float(s[j])


def ref_scenario_levels(S):
    """Algorithm alg:scenarioReach / opt:levelSetScenarioTube: theta_k = largest score at k."""
    return np.max(np.asarray(S, dtype=float), axis=0)


def ref_joint_objective_bruteforce(S, Delta_emp):
    """opt:levelSelectionDKW by exhaustive enumeration: min sum_k theta_k over exclusion counts
    m_k with sum_k m_k <= floor(N Delta_emp), theta_k = (N - m_k)-th smallest score."""
    S = np.asarray(S, dtype=float)
    N, T = S.shape
    M = int(math.floor(N * Delta_emp))
    desc = -np.sort(-S, axis=0)  # desc[m, k] = (m + 1)-th largest = (N - m)-th smallest
    best = math.inf
    for m in itertools.product(range(M + 1), repeat=T):
        if sum(m) <= M:
            best = min(best, sum(desc[m[k], k] for k in range(T)))
    return best


def unit_ball_vol(n):
    """V_n = pi^{n/2} / Gamma(n/2 + 1) (eq:vol_l2)."""
    return math.pi ** (n / 2.0) / math.gamma(n / 2.0 + 1.0)


def make_tube(rng, n, N, T, radius=2.0, spread=1.0):
    """Random 2-norm-ball candidate tube and Gaussian trajectories ``(n, N, T)`` around its
    centres.  The scores ||x - c|| - r are continuous, so there are no ties."""
    centers = rng.normal(size=(n, T)) * 3.0
    x = centers[:, None, :] + spread * rng.normal(size=(n, N, T))
    levelSets = [norm(centers[:, t].copy(), radius) for t in range(T)]
    return levelSets, x


def ref_scores(levelSets, x):
    """S[i, t] = g_t(x^{(i)}_t) computed directly from the level-set definition."""
    n, N, T = x.shape
    return np.stack([levelSets[t].eval(x[:, :, t], 0.0) for t in range(T)], axis=1)


def replay(x):
    """A simulator for ``simulateSamples`` that hands out the trajectories of ``x`` in order, so a
    stream sees exactly the trajectories of ``x`` whatever the chunk size."""
    pos = [0]

    def simulate(m, rng):
        """The next ``m`` trajectories of ``x``, an ``(n, m, T)`` array. ``rng`` is not used."""
        out = x[:, pos[0]:pos[0] + m, :]
        pos[0] += m
        return out
    return simulate


# =============================================================================
# The certifiers under test (one level per time step, silent)
# =============================================================================
def scenario_certifier(levelSets, beta, Delta, T):
    """A silent ``usingScenario`` tube certifier for ``levelSets``, one candidate per slice."""
    return saver.usingScenario(beta, Delta, list(levelSets), "tube", T=T, verbose=False)


def dkw_certifier(levelSets, epsilon, beta, Delta, T):
    """A silent ``usingDKW`` tube certifier for ``levelSets``, with ``Delta`` the empirical budget."""
    return saver.usingDKW(epsilon, beta, Delta, list(levelSets), "tube", T=T, verbose=False)


def certify_scenario(levelSets, x, beta, Delta, T, degraded=False):
    """Scenario levels and info record on trajectories ``x (n, N, T)``."""
    v = scenario_certifier(levelSets, beta, Delta, T)
    v.addSamples(x)
    return np.asarray(v.modifySet(degraded=degraded), dtype=float), v.info


def certify_dkw(levelSets, x, epsilon, beta, Delta, T, **modify):
    """DKW levels and info record on trajectories ``x (n, N, T)``; ``modify`` goes to modifySet."""
    v = dkw_certifier(levelSets, epsilon, beta, Delta, T)
    v.addSamples(x)
    return np.asarray(v.modifySet(**modify), dtype=float), v.info


# Small, fast settings whose requirements are unambiguous (N Delta_k far from an integer).
SC = dict(beta=0.1, Delta=0.2, T=3)                   # eq:scenarioSamples -> 42
DK = dict(beta=0.1, Delta=0.2, epsilon=0.3, T=3)      # Delta = empirical budget, certifies 0.5; eq:equalAllocSamples -> 205
N_SC = ref_scenario_count(SC["beta"], SC["Delta"], SC["T"])
N_DK = ref_dkw_count(DK["epsilon"], DK["beta"], DK["T"])


def test_reference_counts_are_the_expected_small_numbers():
    """Sanity of the harness itself: 42 scenario / 205 DKW trajectories (hand-checked)."""
    assert N_SC == 42
    assert N_DK == 205


# =============================================================================
# Sample-count gate: too few trajectories are refused, surplus is never capped
# =============================================================================
class TestSampleCountGate:
    """``samplesRequired`` and its check in ``modifySet``: a shortfall raises, a surplus is used in full."""

    def test_scenario_refuses_fewer_than_required(self):
        """One trajectory short of eq:scenarioSamples (41 of 42), ``modifySet`` raises ``ValueError``."""
        rng = np.random.default_rng(1)
        ls_, x = make_tube(rng, 2, N_SC - 1, SC["T"])
        with pytest.raises(ValueError):
            certify_scenario(ls_, x, **SC)

    def test_scenario_accepts_exactly_the_requirement(self):
        """At exactly 42 trajectories, ``info`` has N_required = N_used = 42, with one level per slice."""
        rng = np.random.default_rng(2)
        ls_, x = make_tube(rng, 2, N_SC, SC["T"])
        theta, info = certify_scenario(ls_, x, **SC)
        assert info["N_required"] == N_SC
        assert info["N_used"] == N_SC
        assert theta.shape == (SC["T"],)

    def test_dkw_refuses_fewer_than_required(self):
        """One trajectory short of eq:equalAllocSamples (204 of 205), ``modifySet`` raises ``ValueError``."""
        rng = np.random.default_rng(3)
        ls_, x = make_tube(rng, 2, N_DK - 1, DK["T"])
        with pytest.raises(ValueError):
            certify_dkw(ls_, x, **DK)

    def test_dkw_accepts_exactly_the_requirement(self):
        """At exactly 205 trajectories, ``info`` has N_required = N_used = 205, with one level per slice."""
        rng = np.random.default_rng(4)
        ls_, x = make_tube(rng, 2, N_DK, DK["T"])
        theta, info = certify_dkw(ls_, x, **DK)
        assert info["N_required"] == N_DK
        assert info["N_used"] == N_DK
        assert theta.shape == (DK["T"],)

    def test_dkw_requirement_is_independent_of_Delta(self):
        """eq:equalAllocSamples involves only epsilon, beta and T -- not Delta."""
        rng = np.random.default_rng(5)
        ls_, x = make_tube(rng, 2, N_DK, DK["T"])
        reqs = set()
        for Delta in (0.05, 0.2, 0.5, 0.9):
            _, info = certify_dkw(ls_, x, **{**DK, "Delta": Delta})
            reqs.add(info["N_required"])
            reqs.add(int(dkw_certifier(ls_, DK["epsilon"], DK["beta"], Delta, DK["T"]).samplesRequired()))
        assert reqs == {N_DK}

    def test_surplus_samples_are_all_used_not_capped(self):
        """Never cap silently: with N_req + 7 trajectories, N_used is N_req + 7 and the levels
        depend on the last trajectory (an outlier planted at index N-1 is the sample maximum)."""
        rng = np.random.default_rng(6)
        N = N_DK + 7
        ls_, x = make_tube(rng, 2, N, DK["T"])
        x[:, -1, :] += 50.0  # the last trajectory is far outside every candidate ball
        S = ref_scores(ls_, x)
        assert np.all(np.argmax(S, axis=0) == N - 1)
        theta_s, info_s = certify_scenario(ls_, x, **SC)
        assert info_s["N_used"] == N
        np.testing.assert_array_equal(theta_s, S[N - 1, :])
        theta_d, info_d = certify_dkw(ls_, x, **DK)
        assert info_d["N_used"] == N
        Delta_k = DK["Delta"] / DK["T"]
        expected = np.array([ref_level(S[:, k], Delta_k) for k in range(DK["T"])])
        np.testing.assert_array_equal(theta_d, expected)
        assert info_d["m_k"] == [int(math.floor(N * Delta_k))] * DK["T"]

    @pytest.mark.parametrize("label, method, beta, Delta, epsilon, T, expected", [
        # examples/linearSystem/linearSystem.py (T = 10 slices)
        ("linearSystem scenario", "scenario", 0.01, 0.001, None, 10, 23_106),
        ("linearSystem DKW", "dkw", 0.01, 0.001, 0.05, 10, 152_019),
        # examples/ballAndBeam/ballAndBeam.py (T = 100): scenario Delta 0.15, DKW Delta_emp 0.05, eps 0.1
        ("ballAndBeam scenario", "scenario", 0.1, 0.15, None, 100, 1_079),
        ("ballAndBeam DKW", "dkw", 0.1, 0.05, 0.1, 100, 3_800_452),
        # examples/taxiNetTube/taxiNetTube.py (T = 20, beta = 0.01)
        ("taxiNetTube scenario", "scenario", 0.01, 0.1, None, 20, 390),
        ("taxiNetTube DKW", "dkw", 0.01, 0.1, 0.1, 20, 165_881),
        # examples/quadrotor/quadrotor.py (T = 11), and DDReach (T_code = 51, DKW Delta 0.02, epsilon 0.03)
        ("quadrotor scenario", "scenario", 0.01, 0.001, None, 11, 24_688),
        ("quadrotor DKW", "dkw", 0.01, 0.001, 0.05, 11, 186_249),
        ("DDReach scenario", "scenario", 0.01, 0.05, None, 51, 1_760),
        ("DDReach DKW", "dkw", 0.01, 0.02, 0.03, 51, 13_337_557),
    ])
    def test_N_required_reproduces_reference_counts(self, label, method, beta, Delta, epsilon, T, expected):
        """``samplesRequired()`` and ``info['N_required']`` equal the manuscript formulas;
        ``degraded=True`` is used only to read the record without supplying the samples."""
        rng = np.random.default_rng(7)
        ls_, x = make_tube(rng, 2, 5, T)
        if method == "scenario":
            v = scenario_certifier(ls_, beta, Delta, T)
            v.addSamples(x)
            v.modifySet(degraded=True)
        else:
            v = dkw_certifier(ls_, epsilon, beta, Delta, T)
            v.addSamples(x)
            v.modifySet(degraded=True)
        assert int(v.samplesRequired()) == expected, label
        assert v.info["N_required"] == expected, label
        ref = (ref_scenario_count(beta, Delta, T) if method == "scenario"
               else ref_dkw_count(epsilon, beta, T))
        assert ref == expected, label


# =============================================================================
# modifySet(degraded=True): guarantee worked backwards (TaxiNet, corr:sample_DKW)
# =============================================================================
class TestDegradedGuarantee:
    """``modifySet(degraded=True)`` certifies only what the supplied samples support (corr:sample_DKW)."""

    @pytest.mark.parametrize("N, beta, Delta, eps_k_rounded, eps_rounded, per_slice_rounded", [
        # TaxiNet scenario budget, T = 20: (N, beta) -> rounded (eps_k, eps = T eps_k, 1 - Delta_k - eps_k)
        (390, 0.01, 0.1, 0.103, 2.06, 0.892),
    ])
    def test_dkw_degraded_records_actual_guarantee_taxinet(self, N, beta, Delta, eps_k_rounded, eps_rounded,
                                                           per_slice_rounded):
        """On the TaxiNet scenario budget (T = 20), the recorded eps_k is corr:sample_DKW inverted at N, the
        certified tube accuracy is 0, and eps_k, T eps_k and 1 - Delta_k - eps_k match the rounded values."""
        T = 20
        rng = np.random.default_rng(8)
        ls_, x = make_tube(rng, 2, N, T)
        theta, info = certify_dkw(ls_, x, epsilon=0.1, beta=beta, Delta=Delta, T=T, degraded=True)
        assert info["degraded"] is True
        assert info["N_used"] == N < info["N_required"]
        eps_k = ref_eps_k_from_N(N, beta, T)
        assert info["eps_k_actual"] == pytest.approx(eps_k, abs=1e-12)
        assert info["epsilon_actual"] == pytest.approx(T * eps_k, abs=1e-12)
        # the rounded values, to half a unit in their last digit
        assert info["eps_k_actual"] == pytest.approx(eps_k_rounded, abs=5e-4)
        assert info["epsilon_actual"] == pytest.approx(eps_rounded, abs=5e-3)
        # corr:estimate_tube_prob with the eps the budget actually supports: vacuous tube guarantee
        assert 1.0 - Delta - T * eps_k < 0.0
        assert info["certified_accuracy"] == 0.0
        # per-slice accuracy 1 - Delta_k - eps_k with Delta_k = Delta / T (equal allocation)
        assert info["certified_accuracy_per_slice"] == pytest.approx([1.0 - Delta / T - eps_k] * T, abs=1e-12)
        assert info["certified_accuracy_per_slice"] == pytest.approx([per_slice_rounded] * T, abs=5e-4)
        assert theta.shape == (T,)

    def test_dkw_degraded_uses_the_epsilon_the_budget_supports(self):
        """The degraded accuracies are max(0, 1 - Delta - T eps_k) and max(0, 1 - Delta/T - eps_k),
        with eps_k from the samples actually supplied."""
        T, N, beta, Delta, epsilon = 5, 100, 0.01, 0.02, 0.03
        rng = np.random.default_rng(9)
        ls_, x = make_tube(rng, 2, N, T)
        v = dkw_certifier(ls_, epsilon, beta, Delta, T)
        v.addSamples(x)
        v.modifySet(degraded=True)
        info = v.info
        assert info["N_required"] == ref_dkw_count(epsilon, beta, T) > N
        eps_k = ref_eps_k_from_N(N, beta, T)
        assert info["Delta"] == pytest.approx(Delta, abs=1e-12)
        assert info["eps_k_actual"] == pytest.approx(eps_k, abs=1e-12)
        assert info["epsilon_actual"] == pytest.approx(T * eps_k, abs=1e-12)
        assert info["certified_accuracy"] == pytest.approx(max(0.0, 1.0 - Delta - T * eps_k), abs=1e-12)
        assert v.certifiedAccuracy() == info["certified_accuracy"]
        assert info["certified_accuracy_per_slice"] == pytest.approx(
            [max(0.0, 1.0 - Delta / T - eps_k)] * T, abs=1e-12)
        # the degraded guarantee is strictly weaker than the full one it replaces
        assert info["certified_accuracy"] < 1.0 - Delta - epsilon

    def test_scenario_degraded_has_no_certified_accuracy(self):
        """eq:scenarioSamples is a precondition of the guarantee; below it nothing is certified,
        but the levels are still the per-slice sample maxima (alg:scenarioReach)."""
        rng = np.random.default_rng(10)
        ls_, x = make_tube(rng, 2, N_SC - 10, SC["T"])
        v = scenario_certifier(ls_, SC["beta"], SC["Delta"], SC["T"])
        v.addSamples(x)
        theta = np.asarray(v.modifySet(degraded=True), dtype=float)
        assert v.info["certified_accuracy"] is None
        assert v.certifiedAccuracy() is None
        assert "eps_k_actual" not in v.info and "epsilon_actual" not in v.info
        np.testing.assert_array_equal(theta, ref_scenario_levels(ref_scores(ls_, x)))

    def test_degraded_flag_with_enough_samples_keeps_full_guarantee(self):
        """With the required 205 trajectories DKW still certifies 1 - Delta - epsilon, and ``info`` holds no
        ``eps_k_actual`` or ``epsilon_actual``."""
        rng = np.random.default_rng(11)
        ls_, x = make_tube(rng, 2, N_DK, DK["T"])
        _, info = certify_dkw(ls_, x, **DK, degraded=True)
        assert info["certified_accuracy"] == pytest.approx(1.0 - DK["Delta"] - DK["epsilon"], abs=1e-12)
        assert "eps_k_actual" not in info and "epsilon_actual" not in info


# =============================================================================
# DKW certified accuracy: max(0, 1 - Delta - epsilon), Delta the empirical budget
# =============================================================================
class TestDKWCertifiedAccuracy:
    """``usingDKW`` certifies max(0, 1 - Delta - epsilon), and both certifiers reject unknown options."""

    def test_dkw_certifies_one_minus_Delta_minus_epsilon(self):
        """corr:estimate_tube_prob: the DKW tube is certified at max(0, 1 - Delta - epsilon), with
        the equal per-slice bands eps_k = epsilon / T and beta_k = beta / T."""
        rng = np.random.default_rng(12)
        ls_, x = make_tube(rng, 2, N_DK, DK["T"])
        v = dkw_certifier(ls_, DK["epsilon"], DK["beta"], DK["Delta"], DK["T"])
        v.addSamples(x)
        v.modifySet()
        info = v.info
        assert info["Delta"] == DK["Delta"]
        assert info["epsilon"] == DK["epsilon"]
        assert info["beta"] == DK["beta"]
        assert info["certified_accuracy"] == pytest.approx(1.0 - DK["Delta"] - DK["epsilon"], abs=1e-12)
        assert v.certifiedAccuracy() == info["certified_accuracy"]
        assert info["certified_accuracy_per_slice"] == pytest.approx(
            [1.0 - DK["Delta"] / DK["T"] - DK["epsilon"] / DK["T"]] * DK["T"], abs=1e-12)
        assert v.epsilon == pytest.approx(DK["epsilon"] / DK["T"], abs=1e-15)
        assert v.beta == pytest.approx(DK["beta"] / DK["T"], abs=1e-15)

    def test_ddreach_setting_at_T2(self):
        """Delta = 0.02 with epsilon = 0.03 certifies 0.95 (T = 2 slices keep the requirement
        small: 13,315 trajectories)."""
        T, beta, Delta, epsilon = 2, 0.01, 0.02, 0.03
        N = ref_dkw_count(epsilon, beta, T)
        assert N == 13_315
        rng = np.random.default_rng(13)
        ls_, x = make_tube(rng, 2, N, T)
        _, info = certify_dkw(ls_, x, epsilon=epsilon, beta=beta, Delta=Delta, T=T)
        assert info["certified_accuracy"] == pytest.approx(0.95, abs=1e-12)

    def test_unknown_keyword_is_rejected(self):
        """``modifySet`` raises ``TypeError`` for a keyword it does not take instead of ignoring it."""
        rng = np.random.default_rng(14)
        ls_, x = make_tube(rng, 2, N_DK, DK["T"])
        with pytest.raises(TypeError):
            certify_dkw(ls_, x, **DK, bogus=1)

    def test_unknown_reach_type_and_rule_raise(self):
        """Either constructor raises ``ValueError`` for an unknown ``reachType``, and ``modifySet`` does so
        for an unknown ``rule``."""
        rng = np.random.default_rng(18)
        ls_, x = make_tube(rng, 2, N_DK, DK["T"])
        with pytest.raises(ValueError):
            saver.usingScenario(SC["beta"], SC["Delta"], ls_, "bogus", T=SC["T"], verbose=False)
        with pytest.raises(ValueError):
            saver.usingDKW(DK["epsilon"], DK["beta"], DK["Delta"], ls_, "bogus", T=DK["T"], verbose=False)
        with pytest.raises(ValueError):
            certify_dkw(ls_, x, **DK, rule="bogus")


# =============================================================================
# Selection rules: scenario maxima and the DKW equal / joint / profile rules
# =============================================================================
class TestSelectionRules:
    """Each ``modifySet`` rule's levels match reference maxima, quantiles or a brute-force optimum."""

    @pytest.fixture(scope="class")
    def data(self):
        """One random tube: level sets, ``N_DK`` trajectories ``x (n, N, T)`` and scores ``S (N, T)``."""
        rng = np.random.default_rng(19)
        ls_, x = make_tube(rng, 2, N_DK, DK["T"])
        return ls_, x, ref_scores(ls_, x)

    def test_scenario_levels_are_sample_maxima(self, data):
        """opt:levelSetScenarioTube decouples across k: theta_k = max_i g_k(x_k^(i))."""
        ls_, x, S = data
        theta, info = certify_scenario(ls_, x, **SC)
        np.testing.assert_array_equal(theta, ref_scenario_levels(S))
        assert info["rule"] == "max"
        assert info["m_k"] == [0] * SC["T"]  # no score is excluded
        assert info["certified_accuracy"] == pytest.approx(1.0 - SC["Delta"], abs=1e-12)
        # every certification trajectory lies in the tube: feasibility of opt:levelSetScenarioTube
        assert np.all(S <= theta[None, :])

    def test_equal_rule_is_root_finding_with_Delta_k_equal_Delta_emp_over_T(self, data):
        """alg:reach_tube_DKW (eq:root_finding with Delta -> Delta_k) at
        Delta_k = Delta_emp / T, and the constraint eq:boole_enforcement."""
        ls_, x, S = data
        T = DK["T"]
        theta, info = certify_dkw(ls_, x, **DK, rule="equal")
        Delta_emp = DK["Delta"]
        Delta_k = Delta_emp / T
        expected = np.array([ref_level(S[:, k], Delta_k) for k in range(T)])
        np.testing.assert_array_equal(theta, expected)
        for k in range(T):
            # theta_k is the infimum: the empirical CDF meets 1 - Delta_k at theta_k ...
            assert np.mean(S[:, k] <= theta[k]) >= 1.0 - Delta_k
            # ... and fails at the next lower score
            below = S[S[:, k] < theta[k], k]
            assert np.mean(S[:, k] <= below.max()) < 1.0 - Delta_k
        m_expected = int(math.floor(N_DK * Delta_k))
        assert info["m_k"] == [m_expected] * T
        assert info["rule"] == "equal"
        # eq:boole_enforcement: 1 - sum_k (1 - hat Phi_k(theta_k)) >= 1 - Delta_emp
        emp_violation = sum(np.mean(S[:, k] > theta[k]) for k in range(T))
        assert emp_violation <= Delta_emp + 1e-12
        assert info["empirical_violation_sum"] == pytest.approx(emp_violation, abs=1e-12)

    def test_joint_rule_solves_opt_levelSelectionDKW(self, data):
        """The joint levels are order statistics that satisfy eq:boole_enforcement, and their sum is at most
        the equal rule's, a feasible point of opt:levelSelectionDKW."""
        ls_, x, S = data
        T = DK["T"]
        Delta_emp = DK["Delta"]
        theta, info = certify_dkw(ls_, x, **DK, rule="joint")
        m = np.asarray(info["m_k"])
        # constraint sum_k m_k <= floor(N Delta_emp)
        assert m.sum() <= math.floor(N_DK * Delta_emp)
        assert np.all(m >= 0)
        # theta_k is the (N - m_k)-th smallest score
        for k in range(T):
            assert theta[k] == np.sort(S[:, k])[N_DK - m[k] - 1]
            assert np.sum(S[:, k] > theta[k]) == m[k]
        assert info["joint_objective"] == pytest.approx(theta.sum(), abs=1e-12)
        # eq:boole_enforcement holds at the joint solution
        assert sum(np.mean(S[:, k] > theta[k]) for k in range(T)) <= Delta_emp + 1e-12
        # equal allocation is a feasible point of opt:levelSelectionDKW, so the optimum is no worse
        theta_eq, _ = certify_dkw(ls_, x, **DK, rule="equal")
        assert theta.sum() <= theta_eq.sum() + 1e-12

    def test_joint_rule_matches_exhaustive_search_on_a_small_instance(self):
        """Brute-force enumeration of every feasible exclusion vector (T = 3, N = 30, M = 6), on
        scores assigned directly to the certifier."""
        rng = np.random.default_rng(20)
        N, T = 30, 3
        S = rng.normal(size=(N, T))
        Delta, epsilon = 0.2, 0.3  # M = floor(30 * 0.2) = 6 (exact in float)
        v = dkw_certifier([norm(np.zeros(2), 1.0) for _ in range(T)], epsilon, 0.1, Delta, T)
        v.samples = S
        theta = np.asarray(v.modifySet(rule="joint", degraded=True), dtype=float)
        assert v.info["joint_objective"] == pytest.approx(ref_joint_objective_bruteforce(S, 0.2), abs=1e-12)
        assert theta.sum() == pytest.approx(v.info["joint_objective"], abs=1e-12)

    def test_profile_rule_uses_per_slice_Delta_k(self, data):
        """alg:reach_tube_DKW with a non-uniform violation profile Delta_k, sum_k Delta_k = Delta_emp
        (early-weighted, Delta_k proportional to T - k)."""
        ls_, x, S = data
        T = DK["T"]
        Delta_emp = DK["Delta"]
        w = np.arange(T, 0, -1, dtype=float)
        Delta_k = Delta_emp * w / w.sum()
        theta, info = certify_dkw(ls_, x, **DK, rule="profile", Delta_k=Delta_k)
        expected = np.array([ref_level(S[:, k], Delta_k[k]) for k in range(T)])
        np.testing.assert_array_equal(theta, expected)
        assert info["m_k"] == [int(math.floor(N_DK * d)) for d in Delta_k]
        assert info["rule"] == "profile"
        np.testing.assert_allclose(info["Delta_k"], Delta_k, atol=1e-15)
        assert sum(np.mean(S[:, k] > theta[k]) for k in range(T)) <= Delta_emp + 1e-12

    def test_profile_must_sum_to_Delta(self, data):
        """A profile that does not sum to Delta is rejected."""
        ls_, x, S = data
        T = DK["T"]
        Delta_k_wrong = np.full(T, (DK["Delta"] + DK["epsilon"]) / T)  # sums to 0.5, not Delta = 0.2
        with pytest.raises(ValueError):
            certify_dkw(ls_, x, **DK, rule="profile", Delta_k=Delta_k_wrong)
        Delta_k_ok = np.full(T, DK["Delta"] / T)
        certify_dkw(ls_, x, **DK, rule="profile", Delta_k=Delta_k_ok)

    def test_uniform_profile_equals_equal_rule(self, data):
        """With Delta_k = Delta / T at every slice, ``profile`` and ``equal`` select identical levels."""
        ls_, x, S = data
        T = DK["T"]
        Delta_k = np.full(T, DK["Delta"] / T)
        th_p, _ = certify_dkw(ls_, x, **DK, rule="profile", Delta_k=Delta_k)
        th_e, _ = certify_dkw(ls_, x, **DK, rule="equal")
        np.testing.assert_array_equal(th_p, th_e)

    def test_uniform_profile_levels(self, data):
        """With Delta_k = Delta / T each profile level is the eq:root_finding quantile from ``ref_level``."""
        ls_, x, S = data
        T = DK["T"]
        Delta_k = np.full(T, DK["Delta"] / T)
        theta, info = certify_dkw(ls_, x, **DK, rule="profile", Delta_k=Delta_k)
        expected = np.array([ref_level(S[:, k], Delta_k[k]) for k in range(T)])
        np.testing.assert_array_equal(theta, expected)


# =============================================================================
# Info record, score inputs and streamed samples
# =============================================================================
class TestInfoAndSampleInputs:
    """The ``info`` record and the sample inputs: scores, trajectories and streams yield the same levels."""

    @pytest.mark.parametrize("method", ["scenario", "dkw"])
    def test_info_has_required_fields(self, method):
        """Both methods also record the right values: N_used, N_required, integer ``m_k`` summing to N times
        ``empirical_violation_sum``, and only a ``selection_s`` timing for trajectories in memory."""
        rng = np.random.default_rng(22)
        ls_, x = make_tube(rng, 2, N_DK, DK["T"])
        if method == "scenario":
            theta, info = certify_scenario(ls_, x, beta=DK["beta"], Delta=DK["Delta"], T=DK["T"])
            keys = ()
        else:
            theta, info = certify_dkw(ls_, x, **DK)
            keys = ("epsilon", "certified_accuracy_per_slice")
        for key in ("method", "rule", "beta", "Delta", "T", "N_used", "N_required", "degraded",
                    "certified_accuracy", "timings", "m_k", "empirical_violation_sum") + keys:
            assert key in info, key
        assert info["method"] == method
        assert info["T"] == DK["T"]
        assert info["N_used"] == N_DK
        assert info["N_required"] == (N_DK if method == "dkw" else ref_scenario_count(DK["beta"], DK["Delta"], DK["T"]))
        assert info["degraded"] is False
        # trajectories held in memory: only the selection is timed (no simulation or streaming)
        assert set(info["timings"]) == {"selection_s"}
        assert info["timings"]["selection_s"] >= 0.0
        assert isinstance(info["m_k"], list) and len(info["m_k"]) == DK["T"]
        assert all(isinstance(v, int) for v in info["m_k"])
        assert info["empirical_violation_sum"] == pytest.approx(sum(info["m_k"]) / N_DK, abs=1e-15)
        if method == "dkw":
            assert isinstance(info["certified_accuracy_per_slice"], list)
            assert len(info["certified_accuracy_per_slice"]) == DK["T"]
        assert theta.dtype == float and theta.shape == (DK["T"],)

    @pytest.mark.parametrize("rule", ["equal", "profile", "joint"])
    def test_precomputed_scores_give_the_same_levels(self, rule):
        """Scores assigned to ``usingDKW.samples`` give the levels of ``addSamples`` on the trajectories."""
        rng = np.random.default_rng(23)
        ls_, x = make_tube(rng, 2, N_DK, DK["T"])
        S = ref_scores(ls_, x)
        Delta_k = DK["Delta"] * np.array([0.5, 0.3, 0.2]) if rule == "profile" else None
        d_x = dkw_certifier(ls_, DK["epsilon"], DK["beta"], DK["Delta"], DK["T"])
        d_x.addSamples(x)
        d_S = dkw_certifier(ls_, DK["epsilon"], DK["beta"], DK["Delta"], DK["T"])
        d_S.samples = S
        np.testing.assert_array_equal(d_x.modifySet(rule=rule, Delta_k=Delta_k),
                                      d_S.modifySet(rule=rule, Delta_k=Delta_k))
        assert d_S.info["N_used"] == d_x.info["N_used"] == N_DK
        assert d_S.info["m_k"] == d_x.info["m_k"]

    @pytest.mark.parametrize("rule", ["equal", "profile", "joint"])
    def test_streamed_levels_equal_levels_from_full_scores(self, rule):
        """Streamed top-K retention: ``simulateSamples`` keeps only the largest scores per slice the
        rule reads (floor(N Delta / T) + 1 for equal, floor(N max Delta_k) + 1 for profile,
        floor(N Delta) + 1 for joint) and gives exactly the levels of the full score array."""
        rng = np.random.default_rng(24)
        ls_, x = make_tube(rng, 2, N_DK, DK["T"])
        S = ref_scores(ls_, x)
        Delta_k = DK["Delta"] * np.array([0.5, 0.3, 0.2]) if rule == "profile" else None
        K_expected = {"equal": math.floor(N_DK * DK["Delta"] / DK["T"]) + 1,
                      "profile": math.floor(N_DK * DK["Delta"] * 0.5) + 1,
                      "joint": math.floor(N_DK * DK["Delta"]) + 1}[rule]
        assert K_expected < N_DK  # the stream really discards scores
        d_full = dkw_certifier(ls_, DK["epsilon"], DK["beta"], DK["Delta"], DK["T"])
        d_full.samples = S
        th_full = d_full.modifySet(rule=rule, Delta_k=Delta_k)
        d_str = dkw_certifier(ls_, DK["epsilon"], DK["beta"], DK["Delta"], DK["T"])
        d_str.simulateSamples(replay(x), np.random.default_rng(0), chunk=17, rule=rule, Delta_k=Delta_k)
        th_str = d_str.modifySet(rule=rule, Delta_k=Delta_k)
        np.testing.assert_array_equal(th_str, th_full)
        assert d_str.info["N_used"] == d_full.info["N_used"] == N_DK
        assert d_str.info["m_k"] == d_full.info["m_k"]
        assert d_str.info["timings"]["kept_scores"] == K_expected
        assert d_str.info["timings"]["chunk"] == 17
        if rule == "equal":
            expected = np.array([ref_level(S[:, k], DK["Delta"] / DK["T"]) for k in range(DK["T"])])
            np.testing.assert_array_equal(th_str, expected)

    def test_streamed_scenario_levels_are_sample_maxima(self):
        """The scenario stream keeps one score per slice, the running maximum."""
        rng = np.random.default_rng(38)
        ls_, x = make_tube(rng, 2, N_SC, SC["T"])
        v = scenario_certifier(ls_, SC["beta"], SC["Delta"], SC["T"])
        v.simulateSamples(replay(x), np.random.default_rng(0), chunk=5)
        np.testing.assert_array_equal(v.modifySet(), ref_scenario_levels(ref_scores(ls_, x)))
        assert v.info["N_used"] == N_SC
        assert v.info["timings"]["kept_scores"] == 1

    def test_time_axis_must_match_T(self):
        """Trajectories whose time axis disagrees with the certifier's T are rejected."""
        rng = np.random.default_rng(25)
        ls_, x = make_tube(rng, 2, N_SC, SC["T"])
        v = scenario_certifier(ls_, SC["beta"], SC["Delta"], SC["T"])
        with pytest.raises(ValueError):
            v.addSamples(x[:, :, :-1])
        d = dkw_certifier(ls_, DK["epsilon"], DK["beta"], DK["Delta"], DK["T"])
        with pytest.raises(ValueError):
            d.samples = ref_scores(ls_, x)[:, :-1]

    def test_selecting_levels_without_samples_raises(self):
        """``modifySet`` called before any samples are added raises ``ValueError`` in both certifiers."""
        ls_ = [norm(np.zeros(2), 2.0)]
        with pytest.raises(ValueError):
            scenario_certifier(ls_, 0.1, 0.2, 1).modifySet()
        with pytest.raises(ValueError):
            dkw_certifier(ls_, 0.3, 0.1, 0.2, 1).modifySet()


# =============================================================================
# closed-form volumes (eq:vol_l2 and the interval / ellipse / ScaledBox forms)
# =============================================================================
class TestClosedFormVolumes:
    """``volume(theta)`` and ``tube_volume`` at the certified level, against hand-computed closed forms."""

    def test_norm_2d_r2_theta_half(self):
        """eq:vol_l2: V_2 (r + theta)^2 = pi 2.5^2."""
        g = norm(np.array([1.0, -3.0]), 2.0)
        assert g.volume(0.5) == pytest.approx(math.pi * 2.5 ** 2, rel=1e-12)
        assert tu.slice_volume(g, 0.5) == pytest.approx(math.pi * 2.5 ** 2, rel=1e-12)
        total, per = tu.tube_volume([g], np.array([0.5]))
        assert total == pytest.approx(math.pi * 2.5 ** 2, rel=1e-12)
        assert per.shape == (1,)

    def test_norm_volume_is_independent_of_centre_and_clamps_at_zero(self):
        """V_3 2.3^3 at theta = 0.3 for both centres, and 0, never negative, once r + theta <= 0."""
        g0 = norm(np.zeros(3), 2.0)
        g1 = norm(np.array([100.0, -7.0, 3.0]), 2.0)
        assert g0.volume(0.3) == g1.volume(0.3) == pytest.approx(unit_ball_vol(3) * 2.3 ** 3, rel=1e-12)
        assert g0.volume(-2.0) == 0.0
        assert g0.volume(-5.0) == 0.0  # empty set, never negative

    def test_norm_volume_4d(self):
        """eq:vol_l2 with n = 4, r = 1.5 and theta = 0 gives (pi^2 / 2) 1.5^4."""
        g = norm(np.zeros(4), 1.5)
        assert g.volume(0.0) == pytest.approx(math.pi ** 2 / 2.0 * 1.5 ** 4, rel=1e-12)

    def test_norm_closed_form_is_for_the_2_norm_only(self):
        """The closed form exists for the 2-norm ball only."""
        with pytest.raises(NotImplementedError):
            norm(np.zeros(2), 1.0, norm=1).volume(0.0)

    def test_interval_volume_prod_2_max_h_plus_theta_0(self):
        """Hand-computed 2-D and 3-D volumes, and 0 once some half-width h_i + theta is zero or negative."""
        g = interval(np.array([0.0, 0.0]), np.array([2.0, 4.0]))  # h = [1, 2]
        assert g.volume(0.0) == pytest.approx(8.0, rel=1e-12)
        assert g.volume(0.5) == pytest.approx(2 * 1.5 * 2 * 2.5, rel=1e-12)  # 15
        assert g.volume(-1.0) == 0.0  # first side collapses exactly
        # without clamping this would be 2(-0.5) * 2(0.5) = -1; the set is empty so the volume is 0
        assert g.volume(-1.5) == 0.0
        g3 = interval(np.array([-1.0, 0.0, 2.0]), np.array([1.0, 3.0, 2.5]))  # h = [1, 1.5, 0.25]
        assert g3.volume(0.25) == pytest.approx(2 * 1.25 * 2 * 1.75 * 2 * 0.5, rel=1e-12)

    def test_ellipse_volume_with_non_identity_W(self):
        """V_n sqrt(det W) (r + theta)^n with W = [[4, 1], [1, 2]] (det 7), r = 1, theta = 0.5."""
        W = np.array([[4.0, 1.0], [1.0, 2.0]])
        g = ellipse(np.array([0.5, -0.5]), W, 1.0)
        assert g.volume(0.5) == pytest.approx(math.pi * math.sqrt(7.0) * 1.5 ** 2, rel=1e-12)
        # {dx^T W^{-1} dx <= 1} with W = diag(a^2, b^2) is the ellipse with semi-axes a, b: area pi a b
        a, b = 3.0, 0.5
        ge = ellipse(np.zeros(2), np.diag([a ** 2, b ** 2]), 1.0)
        assert ge.volume(0.0) == pytest.approx(math.pi * a * b, rel=1e-12)
        # its boundary points evaluate to 0 (theta = 0 is the supplied ellipse)
        pts = np.array([[a, 0.0, -a], [0.0, b, 0.0]])
        np.testing.assert_allclose(ge.eval(pts, 0.0), 0.0, atol=1e-12)

    def test_ellipse_W_identity_recovers_the_ball(self):
        """ellipse volume at theta = 0, W = I, r = 2, n = 4 equals V_4 2^4."""
        ge = ellipse(np.zeros(4), np.eye(4), 2.0)
        assert ge.volume(0.0) == pytest.approx(unit_ball_vol(4) * 2 ** 4, rel=1e-12)
        assert ge.volume(0.0) == pytest.approx(norm(np.zeros(4), 2.0).volume(0.0), rel=1e-12)
        assert ge.volume(-2.0) == 0.0

    def test_scaledbox_volume(self):
        """prod(2 rho) (1 + theta)^n: theta = 0 is the supplied box, theta scales it by 1 + theta."""
        g = ScaledBox(np.array([1.0, 2.0]), np.array([1.0, 2.0]))
        assert g.volume(0.0) == pytest.approx(8.0, rel=1e-12)
        assert g.volume(0.5) == pytest.approx(8.0 * 1.5 ** 2, rel=1e-12)
        assert g.volume(-1.0) == 0.0
        assert g.volume(-1.5) == 0.0
        g3 = ScaledBox(np.zeros(3), np.ones(3))
        assert g3.volume(1.0) == pytest.approx(8.0 * 2 ** 3, rel=1e-12)
        # corners of the supplied box evaluate to exactly 0
        corners = np.array([[0.0, 2.0, 0.0, 2.0], [0.0, 0.0, 4.0, 4.0]])
        np.testing.assert_array_equal(g.eval(corners, 0.0), 0.0)

    def test_tube_volume_sums_per_slice_over_mixed_classes(self):
        """A ball, a box, an ellipse and a ScaledBox, each at its own level, match hand-computed volumes,
        including slices whose level collapses the set to volume 0."""
        ls_ = [norm(np.zeros(2), 2.0),
               interval(np.array([0.0, 0.0]), np.array([2.0, 4.0])),
               ellipse(np.zeros(2), np.array([[4.0, 1.0], [1.0, 2.0]]), 1.0),
               ScaledBox(np.zeros(2), np.array([1.0, 2.0]))]
        theta = np.array([0.5, 0.5, 0.5, 0.5])
        expected = np.array([math.pi * 2.5 ** 2, 15.0, math.pi * math.sqrt(7.0) * 2.25, 18.0])
        total, per = tu.tube_volume(ls_, theta)
        np.testing.assert_allclose(per, expected, rtol=1e-12)
        assert total == pytest.approx(expected.sum(), rel=1e-12)
        assert total == pytest.approx(per.sum(), rel=1e-15)
        # per-slice levels are applied slice by slice
        theta2 = np.array([0.0, -1.0, 0.5, -1.0])
        total2, per2 = tu.tube_volume(ls_, theta2)
        np.testing.assert_allclose(per2, [math.pi * 4.0, 0.0, expected[2], 0.0], rtol=1e-12, atol=0.0)
        assert total2 == pytest.approx(per2.sum(), rel=1e-15)

    def test_tube_volume_scalar_theta_broadcasts(self):
        """Three unit balls at the scalar level theta = 1 give 4 pi each and 12 pi in total."""
        ls_ = [norm(np.zeros(2), 1.0) for _ in range(3)]
        total, per = tu.tube_volume(ls_, 1.0)
        np.testing.assert_allclose(per, [math.pi * 4.0] * 3, rtol=1e-12)
        assert total == pytest.approx(3 * math.pi * 4.0, rel=1e-12)

    def test_tube_volume_raises_for_union_of_balls(self):
        """No closed form exists for a union of balls, so ``tube_volume`` raises ``NotImplementedError``."""
        ls_ = [unionOfBalls(np.array([[0.0, 0.0], [3.0, 0.0]]), 1.0)]
        with pytest.raises(NotImplementedError):
            tu.tube_volume(ls_, np.array([0.0]))


# =============================================================================
# Monte Carlo volumes
# =============================================================================
def _assert_mc_matches(est, se, truth, box_vol, M):
    """Checks that ``est`` is within 2 ``se`` of ``truth`` and ``se`` is the hit-or-miss standard error."""
    assert se > 0.0
    assert abs(est - truth) <= 2.0 * se, (est, se, truth)
    # hit-or-miss standard error: box * sqrt(p (1-p) / M) = sqrt(est (box - est) / M)
    assert se == pytest.approx(math.sqrt(est * (box_vol - est) / M), rel=1e-9)


class TestMonteCarloVolumes:
    """``mc_volume`` and ``tube_volume_mc`` estimates fall within 2 standard errors of the exact volume."""

    def test_mc_volume_ball_2d(self):
        """An off-centre disc of radius 1.5 from 200,000 points: the estimate is within 2 SE of pi 1.5^2."""
        rng = np.random.default_rng(26)
        r = 1.5
        g = norm(np.array([0.3, -0.7]), r)
        M = 200_000
        est, se = tu.mc_volume(g, 0.0, rng, M=M)
        _assert_mc_matches(est, se, unit_ball_vol(2) * r ** 2, (2 * r) ** 2, M)

    def test_mc_volume_ball_4d(self):
        """The unit 4-ball from 200,000 points: the estimate is within 2 SE of V_4 = pi^2 / 2."""
        rng = np.random.default_rng(27)
        r = 1.0
        g = norm(np.zeros(4), r)
        M = 200_000
        est, se = tu.mc_volume(g, 0.0, rng, M=M)
        _assert_mc_matches(est, se, unit_ball_vol(4) * r ** 4, (2 * r) ** 4, M)

    def test_mc_volume_ball_at_certified_level(self):
        """The certified set is {g <= theta}: a ball of radius r + theta."""
        rng = np.random.default_rng(28)
        g = norm(np.zeros(2), 1.0)
        M = 200_000
        est, se = tu.mc_volume(g, 0.5, rng, M=M)
        _assert_mc_matches(est, se, unit_ball_vol(2) * 1.5 ** 2, 3.0 ** 2, M)
        assert abs(est - g.volume(0.5)) <= 2.0 * se

    def test_mc_volume_ellipse_within_2se_of_closed_form(self):
        """W = [[4, 1], [1, 2]] at theta = 0.3, sampled in its ``bbox``, against pi sqrt(7) 1.3^2."""
        rng = np.random.default_rng(29)
        W = np.array([[4.0, 1.0], [1.0, 2.0]])
        g = ellipse(np.array([1.0, 1.0]), W, 1.0)
        theta = 0.3
        M = 200_000
        est, se = tu.mc_volume(g, theta, rng, M=M)
        truth = math.pi * math.sqrt(7.0) * (1.0 + theta) ** 2
        lo, hi = g.bbox(theta)
        _assert_mc_matches(est, se, truth, float(np.prod(hi - lo)), M)
        assert abs(est - g.volume(theta)) <= 2.0 * se

    def test_mc_volume_of_empty_set_is_zero(self):
        """At theta = -r the bounding box is a point, so the estimate and its standard error are both 0."""
        rng = np.random.default_rng(30)
        est, se = tu.mc_volume(norm(np.zeros(2), 1.0), -1.0, rng)
        assert est == 0.0 and se == 0.0

    def test_union_of_balls_has_no_closed_form(self):
        """``unionOfBalls.volume`` raises ``NotImplementedError``, leaving the volume to ``mc_volume``."""
        g = unionOfBalls(np.array([[0.0, 0.0], [10.0, 0.0]]), 1.0)
        with pytest.raises(NotImplementedError):
            g.volume(0.0)

    def test_union_of_balls_J1_equals_norm_exactly(self):
        """With a single centre (J = 1) the union scores 500 random points bit for bit as ``norm`` does."""
        rng = np.random.default_rng(31)
        c = np.array([0.4, -1.2])
        pts = rng.normal(size=(2, 500))
        gu = unionOfBalls(c[None, :], 2.0)
        gn = norm(c, 2.0)
        np.testing.assert_array_equal(gu.eval(pts, 0.3), gn.eval(pts, 0.3))
        np.testing.assert_array_equal(gu.center, c)

    def test_mc_volume_two_disjoint_balls(self):
        """Two balls of radius r + theta = 1.5 with centres 10 apart: volume 2 V_2 1.5^2."""
        rng = np.random.default_rng(32)
        r, theta = 1.0, 0.5
        g = unionOfBalls(np.array([[0.0, 0.0], [10.0, 0.0]]), r)
        M = 200_000
        est, se = tu.mc_volume(g, theta, rng, M=M)
        R = r + theta
        lo, hi = g.bbox(theta)
        np.testing.assert_allclose(lo, [-R, -R])
        np.testing.assert_allclose(hi, [10.0 + R, R])
        _assert_mc_matches(est, se, 2.0 * unit_ball_vol(2) * R ** 2, float(np.prod(hi - lo)), M)

    def test_mc_volume_two_disjoint_balls_4d(self):
        """Two unit 4-balls with centres 6 apart: the estimate in their ``bbox`` is within 2 SE of 2 V_4."""
        rng = np.random.default_rng(33)
        centers = np.array([[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 6.0]])
        g = unionOfBalls(centers, 1.0)
        M = 200_000
        est, se = tu.mc_volume(g, 0.0, rng, M=M)
        lo, hi = g.bbox(0.0)
        _assert_mc_matches(est, se, 2.0 * unit_ball_vol(4), float(np.prod(hi - lo)), M)

    def test_tube_volume_mc(self):
        """Ball, ellipse and union slices are each within 2 SE of the truth, and the total sums the volumes
        and combines the standard errors in quadrature."""
        rng = np.random.default_rng(34)
        ls_ = [norm(np.zeros(2), 1.0), ellipse(np.zeros(2), np.diag([4.0, 1.0]), 1.0),
               unionOfBalls(np.array([[0.0, 0.0], [10.0, 0.0]]), 1.0)]
        theta = np.array([0.5, 0.0, 0.5])
        M = 100_000
        total, total_se, per, per_se = tu.tube_volume_mc(ls_, theta, rng, M=M)
        assert per.shape == per_se.shape == (3,)
        assert total == pytest.approx(per.sum(), rel=1e-15)
        assert total_se == pytest.approx(math.sqrt(np.sum(per_se ** 2)), rel=1e-12)
        truth = np.array([math.pi * 1.5 ** 2, math.pi * 2.0 * 1.0, 2.0 * math.pi * 1.5 ** 2])
        assert np.all(np.abs(per - truth) <= 2.0 * per_se)
        assert abs(total - truth.sum()) <= 2.0 * total_se
        # consistency with the closed form where one exists
        closed, _ = tu.tube_volume(ls_[:2], theta[:2])
        assert abs(per[:2].sum() - closed) <= 2.0 * math.sqrt(np.sum(per_se[:2] ** 2))


# =============================================================================
# held-out evaluation (eq:booleFactor)
# =============================================================================
class TestEvaluate:
    """``tu.evaluate`` on held-out data: exit fractions, coverage and kappa (eq:booleFactor)."""

    @staticmethod
    def _handcrafted():
        """T = 3, N = 10, unit ball at the origin, theta = 0.
        exits: traj 0 at every slice, traj 1 at t=0, traj 2 at t=1,2; traj 3 sits ON the boundary
        at t=0 (score = theta, inside); trajs 3..9 otherwise inside."""
        T, N = 3, 10
        x = np.zeros((2, N, T))
        for t in range(T):
            x[0, 0, t] = 2.0
        x[0, 1, 0] = 2.0
        x[0, 2, 1] = 2.0
        x[0, 2, 2] = 2.0
        x[0, 3, 0] = 1.0  # boundary: ||x|| - 1 = 0 == theta
        ls_ = [norm(np.zeros(2), 1.0) for _ in range(T)]
        return ls_, np.zeros(T), x

    def test_handcrafted_case(self):
        """Every output matches a count by hand: exit fractions 0.2, P(union) 0.3, coverage 0.7, N_ex
        histogram [7, 1, 1, 1] and kappa 2 (eq:booleFactor)."""
        ls_, theta, x = self._handcrafted()
        out = tu.evaluate(ls_, theta, x)
        assert out["N_test"] == 10 and out["T"] == 3
        np.testing.assert_allclose(out["exit_frac"], [0.2, 0.2, 0.2], atol=1e-15)
        assert out["boole_sum"] == pytest.approx(0.6, abs=1e-15)
        assert out["p_union"] == pytest.approx(0.3, abs=1e-15)
        assert out["traj_coverage"] == pytest.approx(0.7, abs=1e-15)
        assert out["N_ex_hist"] == [7, 1, 1, 1]
        assert sum(out["N_ex_hist"]) == 10 and len(out["N_ex_hist"]) == 3 + 1
        # eq:booleFactor: sum_k P(E_k) / P(union E_k) = E[N_ex | N_ex >= 1] = (3 + 1 + 2) / 3 = 2
        assert out["kappa"] == pytest.approx(2.0, abs=1e-12)
        assert out["kappa_check"] == pytest.approx(2.0, abs=1e-12)

    def test_boundary_score_counts_as_inside(self):
        """The certified set is {g_t(x) <= theta_t}: a score equal to theta is not an exit."""
        ls_, theta, x = self._handcrafted()
        S = tu.scores(ls_, x)
        assert S[3, 0] == 0.0 == theta[0]
        out = tu.evaluate(ls_, theta, x)
        assert out["N_ex_hist"][0] == 7  # trajectory 3 is inside everywhere

    def test_from_scores_equals_from_trajectories(self):
        """For 3,000 random trajectories, passing their scores as ``S`` instead gives an identical record."""
        rng = np.random.default_rng(35)
        ls_, x = make_tube(rng, 2, 3000, 4)
        theta = rng.normal(size=4) * 0.3
        a = tu.evaluate(ls_, theta, x)
        b = tu.evaluate(None, theta, S=ref_scores(ls_, x))
        assert a == b

    def test_random_scores_identities(self):
        """Each output matches a direct NumPy count on random scores, and kappa from both sides of
        eq:booleFactor agrees and lies in [1, T]."""
        rng = np.random.default_rng(36)
        N, T = 2000, 5
        S = rng.normal(size=(N, T))
        theta = rng.normal(size=T) * 0.5
        out = tu.evaluate(None, theta, S=S)
        exits = S > theta[None, :]
        np.testing.assert_allclose(out["exit_frac"], exits.mean(axis=0), atol=1e-15)
        assert out["boole_sum"] == pytest.approx(float(np.sum(out["exit_frac"])), abs=1e-12)
        N_ex = exits.sum(axis=1)
        p_union = float(np.mean(N_ex >= 1))
        assert out["p_union"] == pytest.approx(p_union, abs=1e-15)
        assert out["traj_coverage"] == pytest.approx(1.0 - p_union, abs=1e-15)
        assert out["p_union"] + out["traj_coverage"] == pytest.approx(1.0, abs=1e-15)
        assert out["N_ex_hist"] == np.bincount(N_ex, minlength=T + 1).tolist()
        assert sum(out["N_ex_hist"]) == N and len(out["N_ex_hist"]) == T + 1
        # eq:booleFactor
        assert out["kappa"] == pytest.approx(out["boole_sum"] / p_union, abs=1e-12)
        assert out["kappa_check"] == pytest.approx(float(np.mean(N_ex[N_ex >= 1])), abs=1e-12)
        assert abs(out["kappa"] - out["kappa_check"]) < 1e-9
        assert 1.0 <= out["kappa"] <= T
        assert out["traj_coverage"] == pytest.approx(1.0 - int(np.sum(N_ex >= 1)) / N, abs=1e-15)

    def test_kappa_is_none_when_nothing_exits(self):
        """With theta = 1e6 nothing exits, so kappa = boole_sum / p_union = 0 / 0 is reported as ``None``."""
        rng = np.random.default_rng(37)
        ls_, x = make_tube(rng, 2, 500, 4)
        theta = np.full(4, 1e6)
        out = tu.evaluate(ls_, theta, x)
        assert out["exit_frac"] == [0.0] * 4
        assert out["boole_sum"] == 0.0
        assert out["p_union"] == 0.0 and out["traj_coverage"] == 1.0
        assert out["kappa"] is None and out["kappa_check"] is None
        assert out["N_ex_hist"] == [500, 0, 0, 0, 0]

    def test_kappa_extremes(self):
        """eq:booleFactor: kappa = 1 when the exit events are disjoint and kappa = T (manuscript
        T + 1) when they coincide."""
        T, N = 4, 8
        theta = np.zeros(T)
        S = -np.ones((N, T))
        for k in range(T):  # trajectory k exits only at slice k
            S[k, k] = 1.0
        out = tu.evaluate(None, theta, S=S)
        assert out["kappa"] == pytest.approx(1.0, abs=1e-12)
        assert out["boole_sum"] == pytest.approx(T / N, abs=1e-15) and out["p_union"] == pytest.approx(T / N, abs=1e-15)
        S = -np.ones((N, T))
        S[:2, :] = 1.0  # trajectories 0 and 1 exit at every slice
        out = tu.evaluate(None, theta, S=S)
        assert out["kappa"] == pytest.approx(float(T), abs=1e-12)
        assert out["N_ex_hist"] == [N - 2, 0, 0, 0, 2]

    def test_certified_tube_is_evaluated_consistently_on_held_out_data(self):
        """End to end: certify on one stream, evaluate on an independent stream;
        the scenario tube contains every certification trajectory, and all reported quantities obey
        their identities on the test set."""
        gens, record = tu.rng_streams(2026, ["init", "cert_scenario", "cert_dkw", "test"])
        assert set(record) == {"init", "cert_scenario", "cert_dkw", "test"}
        keys = {tuple(v["spawn_key"]) for v in record.values()}
        assert len(keys) == 4  # disjoint streams
        T = DK["T"]
        centers = np.zeros((2, T))
        ls_ = [norm(centers[:, t].copy(), 2.0) for t in range(T)]
        x_cert = centers[:, None, :] + gens["cert_scenario"].normal(size=(2, N_SC, T))
        x_test = centers[:, None, :] + gens["test"].normal(size=(2, 5000, T))
        theta, info = certify_scenario(ls_, x_cert, beta=SC["beta"], Delta=SC["Delta"], T=T)
        assert np.all(ref_scores(ls_, x_cert) <= theta[None, :])
        out = tu.evaluate(ls_, theta, x_test)
        assert out["N_test"] == 5000
        assert 0.0 <= out["traj_coverage"] <= 1.0
        if out["kappa"] is not None:
            assert 1.0 <= out["kappa"] <= T
        total, per = tu.tube_volume(ls_, theta)
        np.testing.assert_allclose(per, [math.pi * (2.0 + th) ** 2 for th in theta], rtol=1e-12)
