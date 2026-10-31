"""
Unit tests for the certifier classes ``saverToolbox.verify.usingScenario`` / ``usingDKW``: exact level
selection, the allocation rules, streamed samples, several candidates on one stream, diverged
trajectories, invalid settings, the sample-count check and the degraded opt-out, verbosity and the
reach-set case.

Expected levels come from the order statistics of eq:root_finding computed here with numpy (the
(m + 1)-th largest score at a time step with m exclusions), not from the code under test.
"""
import contextlib
import io
import itertools
import math
import warnings

import numpy as np
import pytest

import saverToolbox as saver
import saverToolbox.levelSetFunction as lsf
import saverToolbox.tubeUtils as tu


T = 4
EPS, BETA, DELTA = 0.8, 0.2, 0.2     # DKW requirement: ceil(T^2/(2 eps^2) ln(2T/beta)) = 47 trajectories


def make_sets(T=T, n=2):
    """One unit 2-norm ball per time step t, centred at 0.1 t in every coordinate of R^n."""
    return [lsf.norm(np.full(n, 0.1 * t), 1.0) for t in range(T)]


def simulate(m, rng, T=T, n=2):
    """Toy black box: Gaussian random walk, (n, m, T)."""
    x = np.empty((n, m, T))
    x[:, :, 0] = rng.standard_normal((n, m))
    for k in range(T - 1):
        x[:, :, k + 1] = 0.9 * x[:, :, k] + 0.5 * rng.standard_normal((n, m))
    return x


def scores(sets, x):
    """Score matrix ``S[i, t] = g_t(x_t^(i))`` of shape ``(N, T)``, evaluated directly on the sets."""
    return np.stack([sets[t].eval(x[:, :, t], 0.0) for t in range(x.shape[2])], axis=1)


def level(col, m):
    """(m + 1)-th largest value of a column."""
    return np.sort(col)[::-1][m]


def quiet(fn, *a, **k):
    """``fn(*a, **k)`` with standard output suppressed."""
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **k)


def dkw(sets=None, **kw):
    """A quiet tube ``usingDKW`` at ``EPS, BETA, DELTA`` on ``sets``, ``make_sets()`` by default."""
    return saver.usingDKW(EPS, BETA, DELTA, make_sets() if sets is None else sets, 'tube', T=T, verbose=False, **kw)


def test_requirement_is_the_manuscript_formula():
    """``samplesRequired`` and ``samples_required_dkw`` both equal eq:equalAllocSamples computed by hand."""
    N = int(math.ceil(T ** 2 / (2 * EPS ** 2) * math.log(2 * T / BETA)))
    assert dkw().samplesRequired() == N == tu.samples_required_dkw(EPS, BETA, T)


# ---------------------------------------------------------------------------- exact levels
class TestExactLevels:
    """Certifier levels are exactly the order statistics, or for scenario the maxima, of the scores."""

    def test_equal_rule_is_the_order_statistic(self):
        """The equal rule gives the (m + 1)-th largest score per step with m = floor(N Delta / T), and
        records m_k and the accuracy 1 - Delta - eps."""
        rng = np.random.default_rng(0)
        d = dkw()
        x = simulate(500, rng)
        d.addSamples(x)
        theta = d.modifySet()
        S = scores(make_sets(), x)
        m = math.floor(500 * DELTA / T + 1e-12)
        np.testing.assert_array_equal(theta, [level(S[:, t], m) for t in range(T)])
        assert d.info["m_k"] == [m] * T
        assert d.info["certified_accuracy"] == pytest.approx(1 - DELTA - EPS)
        assert d.certifiedAccuracy() == pytest.approx(1 - DELTA - EPS)

    def test_scores_tied_with_the_level_are_inside(self):
        """m_k counts the scores strictly above the level: the tie at 2 in the first column leaves one score
        out although the budget there allows two."""
        d = saver.usingDKW(0.1, 0.1, 0.75, make_sets(T=2), 'tube', T=2, verbose=False)
        d.samples = np.array([[1.0, 5.0], [2.0, 5.0], [2.0, 6.0], [3.0, 7.0]])
        theta = d.modifySet(rule="profile", Delta_k=[0.5, 0.25], degraded=True)
        np.testing.assert_array_equal(theta, [2.0, 6.0])
        assert d.info["m_k"] == [1, 1]

    def test_profile_and_joint_rules(self):
        """The profile rule gives the order statistic for each Delta_k, the joint rule a level sum no larger
        than the equal rule's, and a profile not summing to Delta or an unknown rule raises ``ValueError``."""
        rng = np.random.default_rng(1)
        d = dkw()
        x = simulate(400, rng)
        d.addSamples(x)
        S = scores(make_sets(), x)
        Dk = np.array([0.02, 0.03, 0.05, 0.10])
        th_p = d.modifySet(rule="profile", Delta_k=Dk)
        np.testing.assert_array_equal(th_p, [level(S[:, t], math.floor(400 * Dk[t] + 1e-12)) for t in range(T)])
        th_j = d.modifySet(rule="joint")
        th_e = d.modifySet(rule="equal")
        assert th_j.sum() <= th_e.sum() + 1e-12  # equal is a feasible point of opt:levelSelectionDKW
        assert d.info["rule"] == "equal"
        with pytest.raises(ValueError):
            d.modifySet(rule="profile", Delta_k=np.full(T, 0.1))  # sums to 0.4, not Delta = 0.2
        with pytest.raises(ValueError):
            d.modifySet(rule="bogus")

    def test_shared_function_takes_the_largest_step_level(self):
        """With one function shared by every step the level is the largest per-step equal-rule level, and
        the joint rule is refused."""
        rng = np.random.default_rng(2)
        g = lsf.norm(np.zeros(2), 1.0)
        d = saver.usingDKW(EPS, BETA, DELTA, g, 'tube', T=T, verbose=False)
        x = simulate(300, rng)
        d.addSamples(x)
        S = scores([g] * T, x)
        m = math.floor(300 * DELTA / T + 1e-12)
        assert d.modifySet() == max(level(S[:, t], m) for t in range(T))
        with pytest.raises(ValueError):
            d.modifySet(rule="joint")

    def test_scenario_levels_are_sample_maxima(self):
        """Scenario levels are the per-step score maxima, which contain every sample (the candidate does not)
        and certify 1 - Delta, and the trajectories are kept."""
        rng = np.random.default_rng(3)
        sets = make_sets()
        sc = saver.usingScenario(0.2, 0.3, sets, 'tube', T=T, verbose=False)
        x = simulate(sc.samplesRequired() + 5, rng)
        sc.addSamples(x)
        assert sc.probability() is False
        np.testing.assert_array_equal(sc.modifySet(), scores(sets, x).max(axis=0))
        assert sc.certifiedAccuracy() == pytest.approx(0.7)
        assert sc.probability() is True
        assert sc.samples.shape == x.shape                        # trajectories are kept


# ---------------------------------------------------------------------------- streaming
class TestStreaming:
    """Streamed certification with ``simulateSamples`` gives the levels of the same samples in memory."""

    def test_streamed_levels_equal_in_memory_levels(self):
        """Streamed DKW levels equal those of ``addSamples`` on the same draws, and the timings record the
        chunk and the floor(N Delta / T) + 1 scores kept per step."""
        d_mem, d_str = dkw(), dkw()
        N = d_mem.samplesRequired()
        # the stream draws N trajectories in chunks of 10; replay the same draws in memory
        rng_a, rng_b = np.random.default_rng(4), np.random.default_rng(4)
        d_str.simulateSamples(simulate, rng_a, chunk=10)
        x = np.concatenate([simulate(min(10, N - i), rng_b) for i in range(0, N, 10)], axis=1)
        d_mem.addSamples(x)
        np.testing.assert_array_equal(d_str.modifySet(), d_mem.modifySet())
        assert d_str.info["N_used"] == N
        assert d_str.info["timings"]["chunk"] == 10
        assert d_str.info["timings"]["kept_scores"] == math.floor(N * DELTA / T + 1e-12) + 1
        assert {"simulation_s", "scoring_s", "selection_s"} <= set(d_str.info["timings"])

    def test_several_candidates_on_one_stream(self):
        """Two candidates certified together on one stream get the levels each gets when certified alone on
        the same seed and chunk."""
        sets_a, sets_b = make_sets(), [lsf.norm(np.full(2, -0.2), 0.5) for _ in range(T)]
        a1, b1 = dkw(sets_a), dkw(sets_b)
        saver.simulateSamples([a1, b1], simulate, np.random.default_rng(5), chunk=7)
        a2, b2 = dkw(sets_a), dkw(sets_b)
        a2.simulateSamples(simulate, np.random.default_rng(5), chunk=7)
        b2.simulateSamples(simulate, np.random.default_rng(5), chunk=7)
        np.testing.assert_array_equal(a1.modifySet(), a2.modifySet())
        np.testing.assert_array_equal(b1.modifySet(), b2.modifySet())

    def test_stream_kept_for_equal_refuses_joint(self):
        """A stream kept for the equal rule refuses the joint rule. One kept for the joint rule serves both
        rules, and joint gives a level sum no larger than equal."""
        d = dkw()
        d.simulateSamples(simulate, np.random.default_rng(6), chunk=20)
        with pytest.raises(ValueError):
            d.modifySet(rule="joint")
        d2 = dkw()
        d2.simulateSamples(simulate, np.random.default_rng(6), chunk=20, rule="joint")
        d3 = dkw()
        d3.simulateSamples(simulate, np.random.default_rng(6), chunk=20, rule="joint")
        assert d2.modifySet(rule="joint").sum() <= d3.modifySet(rule="equal").sum() + 1e-6

    def test_scenario_stream_matches_memory(self):
        """A scenario stream of a single chunk gives the levels of ``addSamples`` on the same draws."""
        sets = make_sets()
        s1 = saver.usingScenario(0.2, 0.3, sets, 'tube', T=T, verbose=False)
        s2 = saver.usingScenario(0.2, 0.3, sets, 'tube', T=T, verbose=False)
        N = s1.samplesRequired()
        s1.simulateSamples(simulate, np.random.default_rng(7), chunk=N)   # one chunk: the same draws
        s2.addSamples(simulate(N, np.random.default_rng(7)))
        np.testing.assert_array_equal(s1.modifySet(), s2.modifySet())

    def test_mismatched_requirements_cannot_share_a_stream(self):
        """DKW and scenario certifiers requiring 47 and 30 trajectories raise ``ValueError`` on one stream."""
        sc = saver.usingScenario(0.2, 0.3, make_sets(), 'tube', T=T, verbose=False)
        with pytest.raises(ValueError):
            saver.simulateSamples([dkw(), sc], simulate, np.random.default_rng(8), chunk=10)


# ---------------------------------------------------------------------------- diverged trajectories
def replay(x):
    """A simulator that hands out the trajectories of ``x`` in order."""
    done = [0]

    def sim(m, rng):
        """The next ``m`` trajectories of ``x``, shape (n, m, T)."""
        done[0] += m
        return x[:, done[0] - m:done[0], :]
    return sim


class TestDivergedTrajectories:
    """A trajectory that turns to NaN or infinity lies outside every bounded set, in memory and in a stream."""

    N = 47                                       # what dkw() requires: 2 exclusions per step, or 9 shared

    def _data(self, n_bad, bad, seed=0):
        """``N`` trajectories of which ``n_bad`` diverge to ``bad`` at step 2."""
        x = simulate(self.N, np.random.default_rng(seed))
        x[:, 5:5 + n_bad, 2:] = bad
        return x

    def _both(self, make, x, **rule):
        """The same certifier fed with ``addSamples`` and with a stream of the same trajectories."""
        a, b = make(), make()
        a.addSamples(x)
        b.simulateSamples(replay(x), np.random.default_rng(0), chunk=10, **rule)
        return a, b

    @pytest.mark.parametrize("bad", [np.nan, np.inf])
    @pytest.mark.parametrize("rule", ["equal", "joint"])
    def test_more_than_the_budget_gives_an_infinite_level_and_a_warning(self, rule, bad):
        """With 12 of 47 trajectories diverged at step 2, no finite level meets the budget at steps 2 and 3."""
        levels = []
        for d in self._both(dkw, self._data(12, bad), rule=rule):
            with pytest.warns(UserWarning, match=r"DKW: the level is infinite at time step\(s\) \[2, 3\]"):
                levels.append(d.modifySet(rule=rule))
        np.testing.assert_array_equal(np.isinf(levels[0]), [False, False, True, True])
        np.testing.assert_array_equal(levels[0], levels[1])

    @pytest.mark.parametrize("bad", [np.nan, np.inf])
    @pytest.mark.parametrize("rule", ["equal", "joint"])
    def test_a_few_are_left_out_first(self, rule, bad):
        """Two diverged trajectories fit in the budget: the levels stay finite, equal the best levels with
        those two excluded at steps 2 and 3, and m_k counts them. Nothing is warned about."""
        x = self._data(2, bad)
        S = scores(make_sets(), x)
        S[np.isnan(S)] = np.inf
        D = -np.sort(-S, axis=0)
        for d in self._both(dkw, x, rule=rule):
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                theta = d.modifySet(rule=rule)
            assert np.all(np.isfinite(theta))
            if rule == "equal":
                np.testing.assert_array_equal(theta, D[2])
            else:
                best = min(D[m, range(T)].sum() for m in itertools.product(range(10), repeat=T) if sum(m) <= 9)
                assert theta.sum() == pytest.approx(best, rel=1e-12)
            assert d.info["m_k"] == [int(np.sum(S[:, t] > theta[t])) for t in range(T)]
            assert min(d.info["m_k"][2:]) >= 2

    def test_scenario_level_is_infinite_after_one(self):
        """The scenario level is the sample maximum, so a single diverged trajectory makes it infinite."""
        def scenario():
            """A quiet scenario certifier that requires 47 trajectories or fewer."""
            return saver.usingScenario(0.2, 0.5, make_sets(), 'tube', T=T, verbose=False)
        n = int(scenario().samplesRequired())
        assert 6 < n <= self.N
        for v in self._both(scenario, self._data(1, np.nan)[:, :n]):
            with pytest.warns(UserWarning, match=r"Scenario: the level is infinite at time step\(s\) \[2, 3\]"):
                theta = v.modifySet()
            np.testing.assert_array_equal(np.isinf(theta), [False, False, True, True])

    def test_checks_agree_with_an_infinite_level(self):
        """After ``modifySet`` returned an infinite level, ``empiricalCDF``, m_k and ``probability`` count every
        score as within it."""
        x = self._data(12, np.nan)
        d = dkw()
        d.addSamples(x)
        with pytest.warns(UserWarning, match="infinite"):
            d.modifySet()
        assert d.info["m_k"][2] == 0 and d.empiricalCDF(0.0, t=2) == 1.0
        sc = saver.usingScenario(0.2, 0.5, make_sets(), 'tube', T=T, verbose=False)
        sc.addSamples(x)
        with pytest.warns(UserWarning, match="infinite"):
            sc.modifySet()
        assert sc.probability() is True

    @pytest.mark.parametrize("make", [
        lambda g: saver.usingScenario(0.1, 0.2, g, reachType='set', verbose=False),
        lambda g: saver.usingDKW(0.3, 0.1, 0.1, g, reachType='set', verbose=False)])
    def test_reach_set(self, make):
        """A reach set has one level, so the warning names no time step."""
        v = make(lsf.norm(np.zeros(2), 1.0))
        x = np.random.default_rng(1).normal(size=(2, int(v.samplesRequired())))
        x[:, :10] = np.nan
        v.addSamples(x)
        with pytest.warns(UserWarning) as caught:
            assert v.modifySet() == np.inf
        assert "infinite" in str(caught[0].message) and "time step" not in str(caught[0].message)

    @pytest.mark.parametrize("top", [50.0, np.inf])
    def test_held_out_accuracy_counts_them_as_outside(self, top):
        """At a level that contains every finite state, even an infinite one, the held-out accuracy is the share
        that did not diverge, whether ``evaluate`` gets the trajectories or a score matrix with NaN."""
        x = self._data(12, np.nan)
        S = scores(make_sets(), x)
        assert np.isnan(S).any()
        for ev in (tu.evaluate(make_sets(), np.full(T, top), x), tu.evaluate(make_sets(), np.full(T, top), S=S)):
            assert ev["traj_coverage"] == pytest.approx(1 - 12 / self.N)

    def test_assigned_scores_with_nan_give_the_same_levels(self):
        """Scores that contain NaN, assigned to ``samples``, give the finite levels of ``addSamples``."""
        x = self._data(2, np.nan)
        a, b = dkw(), dkw()
        a.addSamples(x)
        b.samples = scores(make_sets(), x)
        levels = a.modifySet(rule="joint")
        assert np.all(np.isfinite(levels))
        np.testing.assert_array_equal(levels, b.modifySet(rule="joint"))


# ---------------------------------------------------------------------------- invalid settings
class TestInvalidSettings:
    """Settings that cannot give a guarantee are refused at construction (alg:reach_tube_DKW, step 1)."""

    @pytest.mark.parametrize("epsilon,beta,Delta", [
        (-0.01, 0.01, 0.06), (0.0, 0.1, 0.1), (math.nan, 0.1, 0.1),
        (0.3, 0.0, 0.1), (0.3, 1.0, 0.1), (0.3, 10, 0.1), (0.3, math.nan, 0.1),
        (0.3, 0.1, -0.1), (0.3, 0.1, 1.0), (0.3, 0.1, math.nan)])
    def test_dkw(self, epsilon, beta, Delta):
        """DKW needs epsilon > 0, 0 < beta < 1 and 0 <= Delta < 1."""
        with pytest.raises(ValueError, match="usingDKW needs"):
            saver.usingDKW(epsilon, beta, Delta, reachType='set', verbose=False)

    @pytest.mark.parametrize("beta,Delta", [
        (0.0, 0.1), (1.0, 0.1), (0.1, 0.0), (0.1, -0.1), (0.1, 1.0), (0.1, math.nan)])
    def test_scenario(self, beta, Delta):
        """Scenario needs 0 < beta < 1 and 0 < Delta < 1."""
        with pytest.raises(ValueError, match="usingScenario needs"):
            saver.usingScenario(beta, Delta, reachType='set', verbose=False)

    def test_dkw_accepts_an_empty_violation_budget(self):
        """Delta = 0 is allowed: nothing is excluded, so the levels are the sample maxima."""
        x = simulate(47, np.random.default_rng(3))
        d = saver.usingDKW(EPS, BETA, 0.0, make_sets(), 'tube', T=T, verbose=False)
        d.addSamples(x)
        np.testing.assert_array_equal(d.modifySet(), scores(make_sets(), x).max(axis=0))
        assert d.certifiedAccuracy() == pytest.approx(1 - EPS)

    @pytest.mark.parametrize("kw", [{}, {"T": 0}, {"T": -1}, {"T": None}])
    def test_a_tube_needs_its_number_of_time_steps(self, kw):
        """Leaving out ``T``, or passing no time steps, says what is missing."""
        with pytest.raises(ValueError, match="needs T >= 1"):
            saver.usingScenario(0.1, 0.1, make_sets(), **kw)
        with pytest.raises(ValueError, match="needs T >= 1"):
            saver.usingDKW(0.1, 0.1, 0.1, make_sets(), 'tube', **kw)


# ---------------------------------------------------------------------------- sample count
class TestSampleCount:
    """``modifySet`` refuses fewer trajectories than required unless ``degraded=True``."""

    def test_dkw_refuses_too_few_unless_degraded(self):
        """DKW refuses 30 trajectories where it requires 47. With ``degraded=True`` it records the band
        ``dkw_epsilon_from_samples`` gives for 30 and its accuracy, per step and for the tube."""
        d = dkw()
        d.addSamples(simulate(30, np.random.default_rng(9)))
        with pytest.raises(ValueError):
            d.modifySet()
        d.modifySet(degraded=True)
        eps_k, eps = tu.dkw_epsilon_from_samples(30, BETA, T)
        assert d.info["epsilon_actual"] == pytest.approx(eps)
        assert d.certifiedAccuracy() == pytest.approx(max(0.0, 1 - DELTA - eps))
        assert d.info["certified_accuracy_per_slice"] == pytest.approx([max(0.0, 1 - DELTA / T - eps_k)] * T)

    def test_scenario_refuses_too_few_unless_degraded(self):
        """Scenario refuses 29 trajectories where it requires 30. With ``degraded=True`` it selects the
        levels but certifies nothing."""
        sc = saver.usingScenario(0.2, 0.3, make_sets(), 'tube', T=T, verbose=False)
        sc.addSamples(simulate(sc.samplesRequired() - 1, np.random.default_rng(10)))
        with pytest.raises(ValueError):
            sc.modifySet()
        sc.modifySet(degraded=True)
        assert sc.certifiedAccuracy() is None


# ---------------------------------------------------------------------------- verbosity and sets
def test_verbose_false_prints_nothing():
    """With ``verbose=False`` neither certifier prints anything, from construction to ``probability``."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        d = dkw()
        d.addSamples(simulate(d.samplesRequired(), np.random.default_rng(11)))
        d.probability()
        d.modifySet()
        d.probability()
        sc = saver.usingScenario(0.2, 0.3, make_sets(), 'tube', T=T, verbose=False)
        sc.addSamples(simulate(sc.samplesRequired(), np.random.default_rng(12)))
        sc.modifySet()
        sc.probability()
    assert buf.getvalue() == ""


def test_verbose_default_prints_banners():
    """By default the ``usingDKW`` constructor prints its banner with the sample requirement."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        saver.usingDKW(EPS, BETA, DELTA, make_sets(), 'tube', T=T)
    assert "Approach requires" in buf.getvalue()


def test_reach_set_is_one_time_step():
    """``reachType='set'`` takes ``(n, N)`` samples and gives a scalar level, the order statistic with
    m = floor(N Delta), at which the empirical CDF reaches 1 - Delta."""
    rng = np.random.default_rng(13)
    g = lsf.norm(np.zeros(3), 1.0)
    d = quiet(saver.usingDKW, 0.1, 0.05, 0.05, g, reachType='set')
    x = rng.standard_normal((3, d.samplesRequired()))
    d.addSamples(x)
    theta = d.modifySet()
    S = g.eval(x, 0.0)
    assert isinstance(theta, float)
    assert theta == level(S, math.floor(x.shape[1] * 0.05 + 1e-12))
    assert d.empiricalCDF(0.0) >= 1 - 0.05 - 1e-12


# ---------------------------------------------------------------------------- regression tests
def test_streamed_level_never_excludes_a_fixed_initial_state():
    """A deterministic initial state scores exactly -0.8 at k = 0 for every trajectory; the streamed level
    must contain it, which holds because streamed scores are kept in float64, not rounded to float32."""
    sets = [lsf.norm(np.zeros(2), 1.0)] * 3

    def sim(m, rng):
        """Gaussian trajectories ``(2, m, 3)`` that all start at the fixed state (0.2, 0)."""
        x = rng.normal(size=(2, m, 3))
        x[:, :, 0] = np.array([[0.2], [0.0]])
        return x

    d = saver.usingDKW(0.3, 0.05, 0.1, sets, 'tube', T=3, verbose=False)
    d.simulateSamples(sim, np.random.default_rng(1), chunk=1000)
    theta = d.modifySet()
    assert sets[0].eval(np.array([[0.2], [0.0]]), 0.0)[0] <= theta[0]
    d2 = saver.usingDKW(0.3, 0.05, 0.1, sets, 'tube', T=3, verbose=False)
    d2.addSamples(sim(d2.samplesRequired(), np.random.default_rng(1)))
    np.testing.assert_array_equal(theta, d2.modifySet())


def test_specification_after_samples_never_certifies_the_old_candidate():
    """After ``specification`` swaps the candidate, scenario re-scores its kept trajectories and DKW,
    which keeps only scores, refuses until samples are added again."""
    rng = np.random.default_rng(14)
    x = rng.normal(size=(2, 200, 2))
    g1, g2 = [lsf.norm(np.zeros(2), 1.0)] * 2, [lsf.norm(np.array([5.0, 5.0]), 1.0)] * 2
    sc = saver.usingScenario(0.01, 0.1, g1, 'tube', T=2, verbose=False)
    sc.addSamples(x)
    sc.specification(g2, verbose=False)            # scenario keeps the trajectories: re-scored
    np.testing.assert_array_equal(sc.modifySet(), scores(g2, x).max(axis=0))
    d = saver.usingDKW(0.5, 0.2, 0.2, g1, 'tube', T=2, verbose=False)
    d.addSamples(x)
    d.specification(g2, verbose=False)             # DKW keeps only scores: samples must be added again
    with pytest.raises(ValueError):
        d.modifySet()


def test_profile_and_chunk_and_empty_inputs_are_rejected():
    """A profile with a negative entry, a chunk that is not a positive integer, and an empty sample even
    with ``degraded=True`` all raise ``ValueError``."""
    d = dkw()
    d.addSamples(simulate(d.samplesRequired(), np.random.default_rng(15)))
    with pytest.raises(ValueError):
        d.modifySet(rule="profile", Delta_k=np.array([0.3, -0.1, 0.0, 0.0]))   # sums to Delta, negative entry
    for bad in (0, -5, 2.5):
        with pytest.raises(ValueError):
            dkw().simulateSamples(simulate, np.random.default_rng(16), chunk=bad)
    e = dkw()
    e.addSamples(np.zeros((2, 0, T)))
    with pytest.raises(ValueError):
        e.modifySet(degraded=True)


def test_per_slice_accuracy_follows_the_allocation():
    """The per-step accuracy is 1 - Delta_k - eps/T with the profile's Delta_k, and with Delta_k = m_k / N
    for the joint rule."""
    d = dkw()
    d.addSamples(simulate(400, np.random.default_rng(17)))
    Dk = np.array([0.02, 0.03, 0.05, 0.10])
    d.modifySet(rule="profile", Delta_k=Dk)
    assert d.info["certified_accuracy_per_slice"] == pytest.approx([max(0.0, 1 - b - EPS / T) for b in Dk])
    d.modifySet(rule="joint")
    m = np.array(d.info["m_k"])
    assert d.info["certified_accuracy_per_slice"] == pytest.approx([max(0.0, 1 - mk / 400 - EPS / T) for mk in m])


def test_add_samples_replaces_the_previous_samples():
    """A second ``addSamples`` discards the first batch instead of extending it."""
    x1, x2 = (simulate(47, np.random.default_rng(seed)) for seed in (19, 20))
    d = dkw()
    d.addSamples(x1)
    d.addSamples(x2)
    np.testing.assert_array_equal(d.samples, scores(make_sets(), x2))


def test_dkw_scores_can_be_assigned_to_samples():
    """A score matrix assigned to ``usingDKW.samples`` is used as is: the levels are its order statistics."""
    d = dkw()
    S = np.random.default_rng(18).normal(size=(d.samplesRequired(), T))
    d.samples = S
    m = math.floor(S.shape[0] * DELTA / T + 1e-12)
    np.testing.assert_array_equal(d.modifySet(), [level(S[:, t], m) for t in range(T)])
