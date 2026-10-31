"""
Sample requirements (``saverToolbox.tubeUtils``, ``saverToolbox.verify``).

Every expected value below is derived from the manuscript equations, or from the stated
conventions -- never from what the code returns:

  eq:scenarioSamples       N >= ceil( (1/Delta) (e/(e-1)) (ln(1/beta) + n_theta) ),  n_theta = T_code
  eq:sampleBoundDKW        N >= ceil( -ln(beta/2) / (2 eps^2) )                        (single set)
  eq:sampleBoundDKW_Traj   N >= max_k ceil( -ln(beta_k/2) / (2 eps_k^2) )
  eq:equalAllocSamples     eps_k = eps/(T+1), beta_k = beta/(T+1)
                           -> N >= ceil( (T+1)^2 / (2 eps^2) ln(2 (T+1) / beta) )   (manuscript horizon T)
  corr:sample_DKW inverted eps_k = sqrt( ln(2 T_code / beta) / (2 N) ),  eps = T_code eps_k
  corr:estimate_tube_prob  DKW certifies max(0, 1 - Delta_emp - eps); scenario certifies 1 - Delta.

Convention (as in the README): ``T`` in code counts slices including ``k = 0``, so
``T_code = T_manuscript + 1`` and every ``(T+1)`` of the manuscript is ``T_code`` here.  The
reference implementations evaluate the equations with 60-digit decimal arithmetic so that the
ceilings are independent of numpy's floating point.
"""
import math
import numbers
from decimal import ROUND_CEILING, Decimal, getcontext

import numpy as np
import pytest

import saverToolbox as saver
import saverToolbox.tubeUtils as tu
from saverToolbox import verify



# =============================================================================================
# Reference implementations of the manuscript equations (60-digit decimal, exact binary inputs)
# =============================================================================================
getcontext().prec = 60
_E = Decimal(1).exp()


def _D(x):
    """Exact decimal value of the binary float the code receives."""
    return Decimal(float(x))


def _ceil(v):
    """Ceiling of the decimal ``v`` as an int."""
    return int(v.to_integral_value(rounding=ROUND_CEILING))


def ref_scenario(beta, Delta, T_code):
    """eq:scenarioSamples with n_theta = T_code (opt:levelSetScenarioTube: theta in R^{T+1})."""
    v = (Decimal(1) / _D(Delta)) * (_E / (_E - 1)) * ((Decimal(1) / _D(beta)).ln() + T_code)
    return _ceil(v)


def ref_dkw_set(eps, beta):
    """eq:sampleBoundDKW -- a single reach set."""
    return _ceil(-(_D(beta) / 2).ln() / (2 * _D(eps) ** 2))


def ref_dkw_traj(eps_ks, beta_ks):
    """eq:sampleBoundDKW_Traj -- max over the per-slice requirements of an arbitrary allocation."""
    return max(_ceil(-(_D(b) / 2).ln() / (2 * _D(e) ** 2)) for e, b in zip(eps_ks, beta_ks))


def ref_dkw_equal(eps, beta, T_code):
    """eq:equalAllocSamples written with the manuscript horizon T_m = T_code - 1:
    N >= ceil( (T_m+1)^2 / (2 eps^2) ln( 2 (T_m+1) / beta ) )."""
    T_m = T_code - 1
    v = Decimal((T_m + 1) ** 2) / (2 * _D(eps) ** 2) * (2 * (T_m + 1) / _D(beta)).ln()
    return _ceil(v)


def ref_eps_from_samples(N, beta, T_code):
    """corr:sample_DKW inverted under equal allocation: 2 T e^{-2 N eps_k^2} = beta."""
    ek = ((2 * T_code / _D(beta)).ln() / (2 * N)).sqrt()
    return float(ek), float(T_code * ek)


def _decimals(quoted):
    """Number of digits after the decimal point in the numeric string ``quoted``."""
    return len(quoted.split(".")[1]) if "." in quoted else 0


def assert_quoted(value, quoted):
    """``value`` agrees with the quoted literal ``quoted`` (a string) to the precision it is quoted
    at, i.e. within half a unit in its last decimal place."""
    tol = 0.5 * 10.0 ** (-_decimals(quoted))
    assert abs(value - float(quoted)) < tol, f"{value!r} does not agree with quoted {quoted} (tol {tol})"


def _dummy_levelsets(T_code, n=2):
    """Placeholder tube: ``T_code`` unit 2-norm balls at the origin of R^n, one per slice."""
    return [saver.levelSetFunction.norm(np.zeros(n), 1.0) for _ in range(T_code)]


# =============================================================================================
# Reference sample counts: name, beta, Delta, epsilon, T_code, N_scenario, N_dkw
# =============================================================================================
EXAMPLE_COUNTS = [
    ("linearSystem_T10", 0.01, 0.001, 0.05, 10, 23_106, 152_019),
    ("quadrotor", 0.01, 0.001, 0.05, 11, 24_688, 186_249),
    ("ballAndBeam", 0.1, 0.15, 0.1, 100, 1_079, 3_800_452),   # scenario Delta = 0.15, DKW Delta_emp = 0.05
    ("CWH", 0.01, 0.05, 0.01, 6, 336, 1_276_214),
    ("DDReach", 0.01, 0.05, 0.03, 51, 1_760, 13_337_557),      # DKW: Delta_emp=0.02, eps=0.03
    ("taxiNetTube_beta0.01", 0.01, 0.1, 0.1, 20, 390, 165_881),   # the setting taxiNetTube.py uses
]
EXAMPLE_IDS = [r[0] for r in EXAMPLE_COUNTS]


# =============================================================================================
# samples_required_scenario -- eq:scenarioSamples
# =============================================================================================
class TestScenarioRequirement:
    """``samples_required_scenario`` evaluates eq:scenarioSamples with one decision variable per slice."""

    @pytest.mark.parametrize("name,beta,Delta,eps,T,N_scen,N_dkw", EXAMPLE_COUNTS, ids=EXAMPLE_IDS)
    def test_example_counts(self, name, beta, Delta, eps, T, N_scen, N_dkw):
        """Each example's scenario count is what both the code and eq:scenarioSamples give."""
        assert tu.samples_required_scenario(beta, Delta, T) == N_scen
        assert ref_scenario(beta, Delta, T) == N_scen  # the example's count is the equation's value

    def test_matches_equation_on_random_parameters(self):
        """On 300 random (beta, Delta, T) the count equals the decimal evaluation of eq:scenarioSamples."""
        rng = np.random.default_rng(20260921)
        for _ in range(300):
            beta = float(10 ** rng.uniform(-4, np.log10(0.5)))
            Delta = float(10 ** rng.uniform(-4, np.log10(0.5)))
            T = int(rng.integers(1, 200))
            assert tu.samples_required_scenario(beta, Delta, T) == ref_scenario(beta, Delta, T)

    def test_returns_an_integer(self):
        """The scenario count is an integer type, not a float or a bool."""
        N = tu.samples_required_scenario(0.01, 0.05, 10)
        assert isinstance(N, numbers.Integral) and not isinstance(N, bool)

    def test_n_theta_is_the_number_of_slices(self):
        """Adding a slice adds e/((e-1) Delta) to the pre-ceiling value: ceil(a + d) - ceil(a) is
        floor(d) or ceil(d)."""
        for beta, Delta in [(0.01, 0.001), (0.1, 0.05), (0.001, 0.1)]:
            for T in [2, 6, 11, 51, 100]:
                d = (T - 1) * math.e / ((math.e - 1) * Delta)
                diff = tu.samples_required_scenario(beta, Delta, T) - tu.samples_required_scenario(beta, Delta, 1)
                assert diff in (math.floor(d), math.ceil(d)), (T, diff, d)

    def test_monotone(self):
        """The scenario count falls as Delta grows, rises with T and does not rise as beta grows."""
        f = tu.samples_required_scenario
        assert f(0.01, 0.001, 10) > f(0.01, 0.01, 10) > f(0.01, 0.1, 10)   # decreasing in Delta
        assert f(0.01, 0.05, 6) < f(0.01, 0.05, 20) < f(0.01, 0.05, 100)  # increasing in T
        assert f(0.001, 0.1, 20) >= f(0.01, 0.1, 20) >= f(0.1, 0.1, 20)   # non-increasing in beta

    def test_set_mode_is_one_decision_variable(self):
        """n_theta = 1 for a reach set, which is opt:levelSetScenarioTube with a single time step."""
        # 20 * e/(e-1) * (ln 100 + 1) = 177.34 -> 178
        assert tu.samples_required_scenario(0.01, 0.05, 1) == ref_scenario(0.01, 0.05, 1) == 178


# =============================================================================================
# samples_required_dkw -- eq:sampleBoundDKW_Traj under equal allocation (eq:equalAllocSamples)
# =============================================================================================
class TestDKWRequirement:
    """``samples_required_dkw`` is eq:sampleBoundDKW_Traj under equal allocation (eq:equalAllocSamples)."""

    @pytest.mark.parametrize("name,beta,Delta,eps,T,N_scen,N_dkw", EXAMPLE_COUNTS, ids=EXAMPLE_IDS)
    def test_example_counts(self, name, beta, Delta, eps, T, N_scen, N_dkw):
        """Each example's DKW count is what both the code and eq:equalAllocSamples give."""
        assert tu.samples_required_dkw(eps, beta, T) == N_dkw
        assert ref_dkw_equal(eps, beta, T) == N_dkw

    @pytest.mark.parametrize("name,beta,Delta,eps,T,N_scen,N_dkw", EXAMPLE_COUNTS, ids=EXAMPLE_IDS)
    def test_slice_count_convention(self, name, beta, Delta, eps, T, N_scen, N_dkw):
        """The examples' sample counts are reproduced only when the (T+1) of eq:equalAllocSamples is T_code;
        plugging T_code in as the manuscript horizon (i.e. (T_code+1)^2) does not."""
        assert tu.samples_required_dkw(eps, beta, T + 1) != N_dkw
        assert tu.samples_required_dkw(eps, beta, T - 1) != N_dkw

    def test_matches_eq_sampleBoundDKW_Traj_with_equal_allocation(self):
        """On 300 random settings the count equals eq:sampleBoundDKW_Traj with eps_k = eps/T_code and
        beta_k = beta/T_code, and the closed form of eq:equalAllocSamples."""
        rng = np.random.default_rng(1)
        for _ in range(300):
            eps = float(10 ** rng.uniform(-3, 0))
            beta = float(10 ** rng.uniform(-4, np.log10(0.5)))
            T = int(rng.integers(1, 200))
            N = tu.samples_required_dkw(eps, beta, T)
            assert N == ref_dkw_traj([eps / T] * T, [beta / T] * T)
            assert N == ref_dkw_equal(eps, beta, T)

    def test_T_equal_one_reduces_to_eq_sampleBoundDKW(self):
        """With a single slice the count is the reach-set count of eq:sampleBoundDKW."""
        for eps, beta in [(0.05, 0.01), (0.1, 0.001), (0.01, 0.1), (0.3, 0.5)]:
            assert tu.samples_required_dkw(eps, beta, 1) == ref_dkw_set(eps, beta)

    def test_equal_allocation_needs_the_fewest_samples(self):
        """sec:allocation: among allocations with sum eps_k = eps and sum beta_k = beta, the equal
        split minimises max_k ceil(-ln(beta_k/2)/(2 eps_k^2))."""
        rng = np.random.default_rng(2)
        for _ in range(200):
            T = int(rng.integers(2, 30))
            eps = float(10 ** rng.uniform(-2, 0))
            beta = float(10 ** rng.uniform(-3, np.log10(0.5)))
            w_eps = rng.dirichlet(np.full(T, 1.0))
            w_beta = rng.dirichlet(np.full(T, 1.0))
            N_alloc = max(math.ceil(-math.log(beta * wb / 2) / (2 * (eps * we) ** 2))
                          for we, wb in zip(w_eps, w_beta))
            assert N_alloc >= tu.samples_required_dkw(eps, beta, T)

    def test_quadratic_horizon_scaling(self):
        """eq:equalAllocSamples grows as T^2 up to the log factor: N(2T)/N(T) = 4 ln(4T/b)/ln(2T/b)."""
        for eps, beta, T in [(0.05, 0.01, 10), (0.1, 0.1, 100), (0.03, 0.01, 51)]:
            ratio = tu.samples_required_dkw(eps, beta, 2 * T) / tu.samples_required_dkw(eps, beta, T)
            expected = 4 * math.log(4 * T / beta) / math.log(2 * T / beta)
            assert abs(ratio - expected) < 1e-4 * expected

    def test_returns_an_integer(self):
        """The DKW count is an integer type, not a float or a bool."""
        N = tu.samples_required_dkw(0.05, 0.01, 10)
        assert isinstance(N, numbers.Integral) and not isinstance(N, bool)

    def test_monotone(self):
        """The DKW count falls as epsilon grows, rises with T and does not rise as beta grows."""
        f = tu.samples_required_dkw
        assert f(0.01, 0.01, 6) > f(0.05, 0.01, 6) > f(0.1, 0.01, 6)        # decreasing in epsilon
        assert f(0.1, 0.01, 6) < f(0.1, 0.01, 20) < f(0.1, 0.01, 100)       # increasing in T
        assert f(0.1, 0.001, 20) >= f(0.1, 0.01, 20) >= f(0.1, 0.1, 20)    # non-increasing in beta

    def test_ddreach_dkw_to_scenario_ratio(self):
        """On the 51-slice DDReach horizon DKW needs between 7,000 and 8,000 times the scenario count
        (examples/improveConformalReach/ddreach.py prints 7,578)."""
        ratio = tu.samples_required_dkw(0.03, 0.01, 51) / tu.samples_required_scenario(0.01, 0.05, 51)
        assert 7_000 < ratio < 8_000


# =============================================================================================
# dkw_epsilon_from_samples -- corr:sample_DKW inverted
# =============================================================================================
class TestDKWEpsilonFromSamples:
    """``dkw_epsilon_from_samples`` inverts corr:sample_DKW to give the band that N trajectories support."""

    @pytest.mark.parametrize("N,beta,T,q_eps_k,q_eps", [
        (390, 0.01, 20, "0.103", "2.06"),     # eps quoted to 2 decimals
    ])
    def test_taxinet_band_at_quoted_precision(self, N, beta, T, q_eps_k, q_eps):
        """eps_k and eps for the TaxiNet scenario budget, 390 runs at beta = 0.01, round to the given
        values, each at the number of decimals it is written with."""
        eps_k, eps = tu.dkw_epsilon_from_samples(N, beta, T)
        assert_quoted(eps_k, q_eps_k)
        assert_quoted(eps, q_eps)

    def test_taxinet_band_to_three_decimals(self):
        """For 390 runs at beta = 0.01 and T = 20, eps_k is within 5e-4 of 0.103 and eps = T eps_k."""
        T = 20
        eps_k, eps = tu.dkw_epsilon_from_samples(390, 0.01, T)
        assert abs(eps_k - 0.103) < 5e-4
        assert abs(eps - T * eps_k) < 1e-12

    def test_matches_reference(self):
        """On 200 random (N, beta, T), eps_k and eps match the decimal inversion of corr:sample_DKW."""
        rng = np.random.default_rng(3)
        for _ in range(200):
            N = int(rng.integers(1, 10 ** 7))
            beta = float(10 ** rng.uniform(-4, np.log10(0.5)))
            T = int(rng.integers(1, 200))
            eps_k, eps = tu.dkw_epsilon_from_samples(N, beta, T)
            rk, r = ref_eps_from_samples(N, beta, T)
            assert abs(eps_k - rk) < 1e-12 * max(1.0, rk) and abs(eps - r) < 1e-12 * max(1.0, r)

    def test_solves_the_corollary_equality(self):
        """At the returned eps_k the Boole sum in corr:sample_DKW is tight: sum_k 2 e^{-2 N eps_k^2} = beta."""
        for N, beta, T in [(390, 0.01, 20), (1000, 0.05, 7), (5, 0.5, 1)]:
            eps_k, eps = tu.dkw_epsilon_from_samples(N, beta, T)
            assert abs(T * 2 * math.exp(-2 * N * eps_k ** 2) - beta) < 1e-12 * beta
            assert abs(eps - T * eps_k) < 1e-12

    def test_round_trip_with_samples_required_dkw(self):
        """N = samples_required_dkw(eps) is the smallest budget whose supported error is <= eps."""
        for eps, beta, T in [(0.05, 0.01, 10), (0.1, 0.001, 20), (0.03, 0.01, 51), (0.1, 0.1, 100), (0.5, 0.5, 1)]:
            N = tu.samples_required_dkw(eps, beta, T)
            assert tu.dkw_epsilon_from_samples(N, beta, T)[1] <= eps + 1e-15
            if N > 1:
                assert tu.dkw_epsilon_from_samples(N - 1, beta, T)[1] > eps

    def test_decreasing_in_N_and_beta(self):
        """The supported eps shrinks as the budget N grows and as beta grows."""
        f = tu.dkw_epsilon_from_samples
        assert f(100, 0.01, 20)[1] > f(390, 0.01, 20)[1] > f(500, 0.01, 20)[1]
        assert f(390, 0.001, 20)[1] > f(390, 0.01, 20)[1] > f(390, 0.1, 20)[1]

    @pytest.mark.parametrize("N,beta,q_eps_k,q_eps,q_slice", [
        (390, 0.01, "0.103", "2.06", "0.892"),
    ])
    def test_taxinet_degraded_guarantee(self, N, beta, q_eps_k, q_eps, q_slice):
        """per-slice certified accuracy 1 - Delta_k - eps_k with Delta = 0.1 over
        T = 20, and a vacuous whole-trajectory guarantee max(0, 1 - Delta - eps) = 0."""
        Delta, T = 0.1, 20
        eps_k, eps = tu.dkw_epsilon_from_samples(N, beta, T)
        assert_quoted(eps_k, q_eps_k)
        assert_quoted(eps, q_eps)
        assert_quoted(1 - Delta / T - eps_k, q_slice)
        assert dkw_accuracy(Delta, eps) == 0.0

    def test_taxinet_horizon_supported_by_the_budget(self):
        """with 390 runs at beta = 0.01 only T = 1 keeps eps <= 0.1; T = 2 already exceeds it.
        (The corollary gives 0.0824 and 0.1753.)"""
        assert tu.dkw_epsilon_from_samples(390, 0.01, 1)[1] < 0.1
        assert tu.dkw_epsilon_from_samples(390, 0.01, 2)[1] > 0.1
        assert_quoted(tu.dkw_epsilon_from_samples(390, 0.01, 1)[1], "0.082")
        assert_quoted(tu.dkw_epsilon_from_samples(390, 0.01, 2)[1], "0.175")

    def test_taxinet_dkw_requirement_in_runs_and_days(self):
        """165,881 runs for eps = 0.1 and beta = 0.01, which take 38 days at 20 s per run."""
        N = tu.samples_required_dkw(0.1, 0.01, 20)
        assert N == 165_881
        assert math.floor(N * 20 / 86400) == 38


# =============================================================================================
# The counts equal what verify.usingScenario / verify.usingDKW compute
# =============================================================================================
class TestVerifyConsistency:
    """The certifiers ``verify.usingScenario`` and ``verify.usingDKW`` require the ``tubeUtils`` counts."""

    @pytest.mark.parametrize("name,beta,Delta,eps,T,N_scen,N_dkw", EXAMPLE_COUNTS, ids=EXAMPLE_IDS)
    def test_tube_mode(self, name, beta, Delta, eps, T, N_scen, N_dkw):
        """Both tube certifiers require each example's counts and hold one level per slice."""
        lsfs = _dummy_levelsets(T)
        v_s = verify.usingScenario(beta, Delta, lsfs, "tube", T=T)
        v_d = verify.usingDKW(eps, beta, Delta, lsfs, "tube", T=T)
        assert int(v_s.samplesRequired()) == tu.samples_required_scenario(beta, Delta, T) == N_scen
        assert int(v_d.samplesRequired()) == tu.samples_required_dkw(eps, beta, T) == N_dkw
        assert v_s.theta.shape == (T,) and v_d.theta.shape == (T,)

    def test_tube_mode_random_parameters(self):
        """On 25 random settings both tube certifiers require exactly the ``tubeUtils`` counts."""
        rng = np.random.default_rng(4)
        for _ in range(25):
            beta = float(10 ** rng.uniform(-3, np.log10(0.5)))
            Delta = float(10 ** rng.uniform(-3, np.log10(0.5)))
            eps = float(10 ** rng.uniform(-2, 0))
            T = int(rng.integers(1, 40))
            lsfs = _dummy_levelsets(T)
            assert int(verify.usingScenario(beta, Delta, lsfs, "tube", T=T).samplesRequired()) \
                == tu.samples_required_scenario(beta, Delta, T)
            assert int(verify.usingDKW(eps, beta, Delta, lsfs, "tube", T=T).samplesRequired()) \
                == tu.samples_required_dkw(eps, beta, T)

    def test_set_mode_is_the_T_equal_one_case(self):
        """A reach set has n_theta = 1 (eq:scenarioSamples) and no allocation (eq:sampleBoundDKW)."""
        g = saver.levelSetFunction.norm(np.zeros(2), 1.0)
        for beta, Delta, eps in [(0.01, 0.05, 0.05), (0.001, 0.1, 0.1), (0.1, 0.05, 0.01)]:
            assert int(verify.usingScenario(beta, Delta, g, "set").samplesRequired()) \
                == tu.samples_required_scenario(beta, Delta, 1) == ref_scenario(beta, Delta, 1)
            assert int(verify.usingDKW(eps, beta, Delta, g, "set").samplesRequired()) \
                == tu.samples_required_dkw(eps, beta, 1) == ref_dkw_set(eps, beta)

    def test_verify_dkw_divides_all_three_budgets_by_T(self):
        """Tube DKW allocation convention: verify.py divides epsilon, beta and Delta by T."""
        T = 20
        v = verify.usingDKW(0.1, 0.001, 0.1, _dummy_levelsets(T), "tube", T=T)
        assert v.T == T
        assert abs(v.epsilon - 0.1 / T) < 1e-15 and abs(v.beta - 0.001 / T) < 1e-15 and abs(v.Delta - 0.1 / T) < 1e-15


# =============================================================================================
# certifiedAccuracy -- eq:scenarioSamples (1 - Delta) and corr:estimate_tube_prob
# =============================================================================================
def dkw_accuracy(Delta, eps):
    """Accuracy ``usingDKW`` certifies for the empirical budget ``Delta`` and the band ``eps``."""
    return verify.usingDKW(eps, 0.01, Delta, reachType="set", verbose=False).certifiedAccuracy()


class TestCertifiedAccuracy:
    """``certifiedAccuracy`` gives 1 - Delta for scenario and max(0, 1 - Delta - eps) for DKW."""

    @pytest.mark.parametrize("Delta", [0.001, 0.05, 0.1, 0.5])
    def test_scenario(self, Delta):
        """Scenario certifies 1 - Delta."""
        v = verify.usingScenario(0.01, Delta, reachType="set", verbose=False)
        assert v.certifiedAccuracy() == 1.0 - Delta

    @pytest.mark.parametrize("Delta,eps,expected", [
        (0.001, 0.05, 0.949),  # Example 1 (linearSystem.py)
        (0.05, 0.1, 0.85),     # ball and beam (ballAndBeam.py) and Table 1 (geometry.py)
        (0.1, 0.1, 0.8),       # TaxiNet tube (taxiNetTube.py)
        (0.04, 0.01, 0.95),    # CWH (cwh.py passes Delta_emp = Delta - epsilon)
    ])
    def test_dkw_nominal(self, Delta, eps, expected):
        """DKW certifies 1 - Delta - eps, matching values computed by hand at four (Delta, eps) pairs."""
        assert abs(dkw_accuracy(Delta, eps) - expected) < 1e-12

    def test_dkw_ddreach_setting(self):
        """The DDReach DKW setting certifies the same 0.95 as scenario does with Delta = 0.05."""
        # Delta = 0.02 with epsilon = 0.03 certifies 0.95 (Table 2)
        assert abs(dkw_accuracy(0.02, 0.03) - 0.95) < 1e-12

    @pytest.mark.parametrize("Delta,eps", [(0.1, 2.06), (0.5, 0.5), (0.05, 0.95)])
    def test_dkw_vacuous_is_clipped_at_zero(self, Delta, eps):
        """An eps at or above 1 - Delta, such as the TaxiNet band 2.06, gives an accuracy of
        exactly 0.0, never a negative one."""
        assert dkw_accuracy(Delta, eps) == 0.0

    def test_dkw_within_unit_interval(self):
        """On 200 random (Delta, eps) the DKW accuracy is max(0, 1 - Delta - eps) and lies in [0, 1]."""
        rng = np.random.default_rng(6)
        for _ in range(200):
            Delta = float(rng.uniform(0, 1))
            eps = float(rng.uniform(0, 3))
            acc = dkw_accuracy(Delta, eps)
            assert 0.0 <= acc <= 1.0
            assert abs(acc - max(0.0, 1.0 - Delta - eps)) < 1e-12


# =============================================================================================
# The certifiers use the same requirement and never cap silently (sample-count gate only)
# =============================================================================================
class TestCertifierRequirementGate:
    """Both certifiers refuse fewer trajectories than they require, unless ``degraded=True`` is passed."""

    T = 2

    def _lsfs(self):
        """Placeholder tube with one unit ball per slice."""
        return _dummy_levelsets(self.T)

    def _scenario(self, x, beta, Delta, **modify):
        """Quiet scenario certifier given the trajectories ``x``, after ``modifySet(**modify)``."""
        v = verify.usingScenario(beta, Delta, self._lsfs(), "tube", T=self.T, verbose=False)
        v.addSamples(x)
        v.modifySet(**modify)
        return v

    def _dkw(self, x, eps, beta, Delta, **modify):
        """Quiet DKW certifier given the trajectories ``x``, after ``modifySet(**modify)``."""
        v = verify.usingDKW(eps, beta, Delta, self._lsfs(), "tube", T=self.T, verbose=False)
        v.addSamples(x)
        v.modifySet(**modify)
        return v

    def test_scenario_gate(self):
        """Scenario accepts exactly its 9 required trajectories and records 1 - Delta, but refuses 8."""
        rng = np.random.default_rng(7)
        beta, Delta = 0.5, 0.5
        N_req = tu.samples_required_scenario(beta, Delta, self.T)
        assert N_req == ref_scenario(beta, Delta, self.T) == 9  # ceil(2 e/(e-1) (ln 2 + 2)) = ceil(8.52)
        x = rng.standard_normal((2, N_req, self.T))
        v = self._scenario(x, beta, Delta)
        assert v.info["N_required"] == N_req and v.info["N_used"] == N_req
        assert v.info["certified_accuracy"] == 1.0 - Delta
        with pytest.raises(ValueError):
            self._scenario(x[:, : N_req - 1], beta, Delta)

    def test_dkw_nominal_gate(self):
        """DKW accepts exactly its 67 required trajectories and records 1 - Delta - eps, but refuses 66."""
        rng = np.random.default_rng(8)
        beta, Delta, eps = 0.5, 0.5, 0.25
        N_req = tu.samples_required_dkw(eps, beta, self.T)
        assert N_req == ref_dkw_equal(eps, beta, self.T) == 67  # ceil(4/(2 0.0625) ln 8) = ceil(66.54)
        x = rng.standard_normal((2, N_req, self.T))
        v = self._dkw(x, eps, beta, Delta)
        assert v.info["N_required"] == N_req and v.info["N_used"] == N_req
        assert v.info["Delta"] == Delta
        assert abs(v.info["certified_accuracy"] - (1 - Delta - eps)) < 1e-12
        with pytest.raises(ValueError):
            self._dkw(x[:, : N_req - 1], eps, beta, Delta)

    def test_dkw_gate_and_degraded_record(self):
        """DKW certifies 1 - Delta - eps on its 47 required trajectories and refuses 30. With
        ``degraded=True`` it records the corr:sample_DKW band for 30 and the tube and slice accuracies."""
        rng = np.random.default_rng(9)
        beta, Delta, eps = 0.5, 0.2, 0.3
        N_req = tu.samples_required_dkw(eps, beta, self.T)
        assert N_req == ref_dkw_equal(eps, beta, self.T) == 47  # ceil(4/(2 0.0225) ln 8) = ceil(46.21)
        x = rng.standard_normal((2, N_req, self.T))
        v = self._dkw(x, eps, beta, Delta)
        assert v.info["N_required"] == N_req and v.info["Delta"] == Delta
        assert abs(v.info["certified_accuracy"] - (1 - Delta - eps)) < 1e-12
        with pytest.raises(ValueError):
            self._dkw(x[:, :30], eps, beta, Delta)
        # degraded=True (TaxiNet only) bypasses the gate and records the guarantee the budget supports
        v = self._dkw(x[:, :30], eps, beta, Delta, degraded=True)
        info = v.info
        eps_k_act, eps_act = tu.dkw_epsilon_from_samples(30, beta, self.T)
        assert info["degraded"] is True and info["N_used"] == 30 and info["N_required"] == N_req
        assert abs(info["epsilon_actual"] - eps_act) < 1e-15 and abs(info["eps_k_actual"] - eps_k_act) < 1e-15
        assert abs(info["certified_accuracy"] - max(0.0, 1 - Delta - eps_act)) < 1e-12
        assert abs(v.certifiedAccuracy() - info["certified_accuracy"]) < 1e-15
        assert len(info["certified_accuracy_per_slice"]) == self.T
        for acc in info["certified_accuracy_per_slice"]:
            assert abs(acc - max(0.0, 1 - Delta / self.T - eps_k_act)) < 1e-12
