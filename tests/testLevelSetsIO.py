"""
Unit tests for the level set classes and the RNG-stream helpers.

Every expected value is derived from the manuscript equations
(eq:vol_l2, eq:intervalLevel, eq:boxLevel, eq:sublevelset) or the conventions in the README, never from what
the code happens to return.  The ``norm`` formula of the former ``signedDistanceFunction`` module
and the ``interval`` formula of eq:boxLevel are copied inline, so both classes are checked
against fixed formulas, not against themselves.

Conventions checked throughout (see the README):
  * ``eval(point, zero_radius)`` takes ``point.shape == (n, N)`` and returns ``(N,)``;
  * ``theta`` is a radius *offset*: the certified set is ``{g(x) <= theta}`` and ``theta = 0`` is
    the supplied candidate;  ``zero_radius`` is the same offset applied inside ``eval``;
  * ``bbox(theta)`` is an axis-aligned box containing ``{g <= theta}``.
"""
import itertools
import json

import numpy as np
import pytest
from scipy.special import gamma as _gamma

import saverToolbox as saver
import saverToolbox.tubeUtils as tu
from saverToolbox import levelSetFunction as L

# --------------------------------------------------------------------------------------------
# Reference formulas (independent of the package)
# --------------------------------------------------------------------------------------------


def V_unit_ball(n):
    """eq:vol_l2 prefactor pi^{n/2} / Gamma(n/2 + 1)."""
    return np.pi ** (n / 2.0) / _gamma(n / 2.0 + 1.0)


def norm_eval_pre_refactor(center, fixed_zero_radius, p, point, zero_radius):
    """The pre-refactor ``signedDistanceFunction.norm.eval`` formula, rewritten for points of shape (n, N)."""
    return (np.linalg.vector_norm(point - center.reshape((-1, 1)), axis=0, ord=p)
            - fixed_zero_radius - zero_radius)


def interval_eval_reference(a, b, point, zero_radius):
    """Reference formula for ``interval.eval``:
    max_i(|x_i - (a_i+b_i)/2| - (b_i-a_i)/2) - zero_radius (eq:boxLevel)."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    center = (a + b) / 2.0
    half = (b - a) / 2.0
    d = np.abs(point - center.reshape((-1, 1))) - half.reshape((-1, 1))
    return np.max(d, axis=0) - zero_radius


def mahalanobis(point, center, W):
    """sqrt(dx^T W^{-1} dx) per column, using ``np.linalg.solve`` (independent of Cholesky)."""
    dx = point - center.reshape((-1, 1))
    return np.sqrt(np.sum(dx * np.linalg.solve(W, dx), axis=0))


def random_spd(rng, n, cond=10.0):
    """Random symmetric positive definite matrix with eigenvalues in [1, cond]."""
    Q, _ = np.linalg.qr(rng.normal(size=(n, n)))
    lam = rng.uniform(1.0, cond, size=n)
    return (Q * lam) @ Q.T


def box_corners(center, half):
    """All 2^n corners c +- half, as an (n, 2^n) array."""
    n = center.size
    return np.array([center + np.asarray(s) * half
                     for s in itertools.product([-1.0, 1.0], repeat=n)]).T


# =============================================================================================
# polytope (Euclidean signed distance)
# =============================================================================================
class TestPolytope:
    """``polytope`` gives the signed distance to {x : w_i^T x + b_i >= 0}, here the box [-1, 1]^2."""

    W, B = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]]), np.ones(4)

    def test_inside_and_outside(self):
        """Minus the distance to the nearest face inside, the Euclidean distance to the box outside."""
        X = np.array([[0.0, 0.8, 3.0, 2.0], [0.0, 0.0, 0.0, 2.0]])
        np.testing.assert_allclose(L.polytope(self.W, self.B).eval(X, 0.0), [-1.0, -0.2, 2.0, np.sqrt(2.0)], atol=1e-4)
        np.testing.assert_allclose(L.polytope(self.W, self.B).eval(X, 0.5), [-1.5, -0.7, 1.5, np.sqrt(2.0) - 0.5],
                                   atol=1e-4)

    def test_diverged_states_are_outside(self):
        """NaN and infinite states score ``inf`` without a call to the solver, unless an infinite state does lie in
        an unbounded polytope."""
        X = np.array([[np.nan, np.inf, 0.0], [0.0, 0.0, -np.inf]])
        np.testing.assert_array_equal(tu.scores(L.polytope(self.W, self.B), X[:, :, None])[:, 0], np.inf)
        half_space = L.polytope(np.array([[1.0, 0.0]]), np.zeros(1))
        np.testing.assert_array_equal(half_space.eval(np.array([[np.inf, -np.inf], [1.0, 1.0]]), 0.0), [-np.inf, np.inf])

    def test_certified_with_one_diverged_sample(self):
        """One diverged sample is left out like any other violation, and the level stays finite."""
        x = np.random.default_rng(30).uniform(-0.9, 0.9, size=(2, 60))
        x[:, 7] = np.nan
        d = saver.usingDKW(0.3, 0.1, 0.1, L.polytope(self.W, self.B), reachType='set', verbose=False)
        d.addSamples(x)
        assert -1.0 < d.modifySet() < 0.0
        assert d.info["m_k"][0] >= 1


# =============================================================================================
# ellipse (radial form, factor computed once, reviseCenter, theta as a radius offset)
# =============================================================================================
class TestEllipse:
    """``ellipse`` gives sqrt(dx^T W^{-1} dx) - r - zero_radius, the closed-form volume and a tight bbox."""
    def test_eval_matches_direct_radial_formula_random_spd(self):
        """``eval`` has shape (N,) and equals ``mahalanobis`` - r - zero_radius for n = 2, 3, 4 and 6."""
        rng = np.random.default_rng(2026_09_21)
        for n in (2, 3, 4, 6):
            c = rng.normal(size=n)
            W = random_spd(rng, n)
            r, z = 2.0, 0.37
            X = c[:, None] + rng.normal(size=(n, 3000)) * 3.0
            e = L.ellipse(c, W, r)
            expected = mahalanobis(X, c, W) - r - z
            got = e.eval(X, z)
            assert got.shape == (3000,)
            np.testing.assert_allclose(got, expected, rtol=1e-10, atol=1e-10)

    def test_eval_uses_fixed_zero_radius(self):
        """At the centre the radial term is 0, so ``eval`` must reduce to -r - zero_radius."""
        # eval must not ignore fixed_zero_radius: at the centre it must be -r - zero_radius.
        c = np.array([1.0, -2.0, 0.5])
        e = L.ellipse(c, np.diag([1.0, 4.0, 9.0]), 2.0)
        assert e.eval(c[:, None], 0.0) == pytest.approx(-2.0)
        assert e.eval(c[:, None], 0.25) == pytest.approx(-2.25)

    def test_equals_norm_when_W_is_identity(self):
        """``ellipse(c, I, r)`` and ``norm(c, r)`` agree to 1e-12 in 1, 2 and 4 dimensions."""
        rng = np.random.default_rng(7)
        for n in (1, 2, 4):
            c = rng.normal(size=n)
            X = rng.normal(size=(n, 2000)) * 2.0
            np.testing.assert_allclose(L.ellipse(c, np.eye(n), 2.0).eval(X, 0.1),
                                       L.norm(c, 2.0).eval(X, 0.1), rtol=1e-12, atol=1e-12)

    def test_scaled_identity_is_radial(self):
        """W = s I gives ||dx|| / sqrt(s) - r, the radial form, not the quadratic ||dx||^2 / s."""
        # W = s I  ->  sqrt(dx^T W^{-1} dx) = ||dx|| / sqrt(s)
        rng = np.random.default_rng(8)
        c = rng.normal(size=3)
        X = rng.normal(size=(3, 500))
        s = 6.25
        expected = np.linalg.norm(X - c[:, None], axis=0) / np.sqrt(s) - 2.0
        np.testing.assert_allclose(L.ellipse(c, s * np.eye(3), 2.0).eval(X, 0.0), expected,
                                   rtol=1e-12, atol=1e-12)

    def test_eval_reuses_the_factor_computed_at_construction(self, monkeypatch):
        """W is factorized once: ``eval`` still matches ``mahalanobis`` with ``np.linalg.inv`` and
        ``np.linalg.cholesky`` patched to raise."""
        rng = np.random.default_rng(3)
        W = random_spd(rng, 4)
        e = L.ellipse(np.zeros(4), W, 2.0)
        X = rng.normal(size=(4, 50))
        expected = mahalanobis(X, np.zeros(4), W) - 2.0

        def _boom(*a, **k):
            """Stand-in that fails the test if ``eval`` inverts or factorizes W again."""
            raise AssertionError("W inverted or factorized inside ellipse.eval")
        monkeypatch.setattr(np.linalg, "inv", _boom)
        monkeypatch.setattr(np.linalg, "cholesky", _boom)
        np.testing.assert_allclose(e.eval(X, 0.0), expected, rtol=1e-10)

    def test_revise_center_and_revise(self):
        """``reviseCenter`` moves only the centre and ``revise`` also replaces W, both checked against
        ``mahalanobis``."""
        rng = np.random.default_rng(4)
        n = 3
        c1, c2 = rng.normal(size=n), rng.normal(size=n) + 5.0
        W1, W2 = random_spd(rng, n), random_spd(rng, n)
        e = L.ellipse(c1, W1, 2.0)
        X = rng.normal(size=(n, 400))

        e.reviseCenter(c2)
        np.testing.assert_array_equal(e.center, c2)
        np.testing.assert_allclose(e.eval(X, 0.0), mahalanobis(X, c2, W1) - 2.0, rtol=1e-10)
        assert e.eval(c2[:, None], 0.0) == pytest.approx(-2.0)

        e.revise(c1, W2)
        np.testing.assert_array_equal(e.center, c1)
        np.testing.assert_allclose(e.eval(X, 0.0), mahalanobis(X, c1, W2) - 2.0, rtol=1e-10)

    @pytest.mark.parametrize("theta", [-0.75, 0.0, 1.3])
    def test_theta_is_a_radius_offset(self, theta):
        """{eval <= theta} contains exactly the samples with Mahalanobis radius at most r + theta."""
        # {eval <= theta} == {sqrt(dx^T W^{-1} dx) <= r + theta}   (same meaning as for norm)
        rng = np.random.default_rng(5)
        n = 3
        c = rng.normal(size=n)
        W = random_spd(rng, n)
        r = 2.0
        X = c[:, None] + rng.normal(size=(n, 5000)) * 2.5
        e = L.ellipse(c, W, r)
        inside_eval = e.eval(X, 0.0) <= theta
        inside_geom = mahalanobis(X, c, W) <= r + theta
        assert inside_eval.sum() > 0 and (~inside_eval).sum() > 0  # both sides populated
        np.testing.assert_array_equal(inside_eval, inside_geom)

    def test_volume_identity_n4_r2(self):
        """With W = I in R^4 the volume is the eq:vol_l2 ball volume, V_4 2^4 = 8 pi^2 by hand."""
        # ellipse volume at theta=0, W=I equals V_4 2^4 = (pi^2/2) 16
        e = L.ellipse(np.zeros(4), np.eye(4), 2.0)
        assert e.volume(0.0) == pytest.approx(np.pi ** 2 / 2.0 * 16.0, rel=1e-12)
        assert e.volume(0.0) == pytest.approx(V_unit_ball(4) * 2.0 ** 4, rel=1e-12)

    def test_volume_closed_form_random_spd(self):
        """``volume`` matches V_n sqrt(det W) (r + theta)^n with det W from ``np.linalg.det``, not the
        Cholesky log-determinant the class uses, and is 0 once r + theta < 0."""
        # V_n sqrt(det W) (r + theta)^n
        rng = np.random.default_rng(6)
        for n in (2, 3, 5):
            W = random_spd(rng, n)
            e = L.ellipse(rng.normal(size=n), W, 2.0)
            for theta in (-0.5, 0.0, 0.8):
                expected = V_unit_ball(n) * np.sqrt(np.linalg.det(W)) * (2.0 + theta) ** n
                assert e.volume(theta) == pytest.approx(expected, rel=1e-10)
        # empty set when r + theta < 0 (no point has a non-negative Mahalanobis radius below it)
        assert L.ellipse(np.zeros(2), 3.0 * np.eye(2), 2.0).volume(-2.5) == 0.0

    def test_unit_determinant_shape_matches_ball_volume(self):
        """A unit-determinant W, as in the ball and beam geometry comparison, gives the same volume as
        ``norm(c, r)`` at theta = 0 and 0.4."""
        # W_t = Sigma_t / det(Sigma_t)^{1/n} has unit determinant so r is comparable
        rng = np.random.default_rng(9)
        n = 4
        Sigma = random_spd(rng, n, cond=50.0)
        W = Sigma / np.linalg.det(Sigma) ** (1.0 / n)   # unit-determinant shape, as the geometry comparison builds it
        assert np.linalg.det(W) == pytest.approx(1.0, rel=1e-10)
        c = rng.normal(size=n)
        for theta in (0.0, 0.4):
            assert L.ellipse(c, W, 2.0).volume(theta) == pytest.approx(
                L.norm(c, 2.0).volume(theta), rel=1e-10)

    def test_bbox_is_tight_and_contains_set(self):
        """``bbox`` is c +- (r + theta) sqrt(diag W), each upper face touches a boundary point of the set, and
        sampled set points stay inside."""
        # Support of {dx^T W^{-1} dx <= R^2} in direction e_i is R sqrt(W_ii); the extreme point
        # dx* = R W e_i / sqrt(W_ii) lies on the boundary and touches the box face.
        rng = np.random.default_rng(10)
        n = 3
        c = rng.normal(size=n)
        W = random_spd(rng, n)
        r, theta = 2.0, 0.6
        R = r + theta
        e = L.ellipse(c, W, r)
        lo, hi = e.bbox(theta)
        np.testing.assert_allclose(hi - c, R * np.sqrt(np.diag(W)), rtol=1e-12)
        np.testing.assert_allclose(c - lo, R * np.sqrt(np.diag(W)), rtol=1e-12)
        for i in range(n):
            x_star = c + R * W[:, i] / np.sqrt(W[i, i])
            assert e.eval(x_star[:, None], 0.0)[0] == pytest.approx(theta, abs=1e-10)
            assert x_star[i] == pytest.approx(hi[i], rel=1e-12)
        # containment on random points
        X = c[:, None] + rng.uniform(-1.0, 1.0, size=(n, 5000)) * (hi - lo)[:, None]
        inside = e.eval(X, 0.0) <= theta
        assert inside.sum() > 0
        assert np.all(X[:, inside] >= lo[:, None] - 1e-12) and np.all(X[:, inside] <= hi[:, None] + 1e-12)


# =============================================================================================
# unionOfBalls (min over J, J=1 equals norm exactly, centroid, bbox envelope)
# =============================================================================================
class TestUnionOfBalls:
    """``unionOfBalls`` is the minimum over its J balls, equal to ``norm`` at J = 1 and non-convex."""
    @pytest.mark.parametrize("n", [1, 2, 3, 4, 7])
    def test_J1_equals_norm_exactly(self, n):
        """One centre matches ``norm.eval`` bitwise, for positive, zero and negative zero_radius."""
        rng = np.random.default_rng(100 + n)
        c = rng.normal(size=n)
        X = rng.normal(size=(n, 4000)) * 3.0
        for z in (0.0, 0.3, -1.1):
            a = L.norm(c, 2.0).eval(X, z)
            b = L.unionOfBalls(c[None, :], 2.0).eval(X, z)
            assert b.shape == (4000,)
            assert np.array_equal(a, b), "at J=1 unionOfBalls must equal norm exactly"

    @pytest.mark.parametrize("p", [1, 2, np.inf])
    def test_J1_equals_norm_exactly_other_norms(self, p):
        """The bitwise J = 1 agreement with ``norm`` holds whichever p-norm is passed as ``norm``."""
        rng = np.random.default_rng(11)
        c = rng.normal(size=3)
        X = rng.normal(size=(3, 2000))
        assert np.array_equal(L.norm(c, 1.5, norm=p).eval(X, 0.2),
                              L.unionOfBalls(c[None, :], 1.5, norm=p).eval(X, 0.2))

    def test_min_over_J(self):
        """``eval`` matches min_j (||x - c_j|| - r) - zero_radius computed directly and, bitwise, the minimum
        of the J ``norm`` evaluations."""
        # eval = min_j (||x - c_j|| - r) - zero_radius
        rng = np.random.default_rng(12)
        J, n = 4, 3
        C = rng.normal(size=(J, n)) * 4.0
        X = rng.normal(size=(n, 3000)) * 4.0
        r, z = 2.0, 0.15
        u = L.unionOfBalls(C, r)
        assert u.J == J and u.centers.shape == (J, n)
        per_ball = np.stack([np.linalg.norm(X - C[j][:, None], axis=0) - r for j in range(J)])
        expected = per_ball.min(axis=0) - z
        np.testing.assert_allclose(u.eval(X, z), expected, rtol=1e-12, atol=1e-12)
        # also equals the pointwise minimum of the individual norm objects
        per_norm = np.stack([L.norm(C[j], r).eval(X, z) for j in range(J)])
        np.testing.assert_array_equal(u.eval(X, z), per_norm.min(axis=0))

    def test_sublevel_set_is_union_of_enlarged_balls(self):
        """Membership in {eval <= theta} matches a direct test against each ball B(c_j, r + theta)."""
        # {eval <= theta} = U_j B(c_j, r + theta)
        rng = np.random.default_rng(13)
        C = np.array([[0.0, 0.0], [5.0, 0.0], [2.5, 4.0]])
        X = rng.uniform(-4.0, 9.0, size=(2, 6000))
        u = L.unionOfBalls(C, 2.0)
        for theta in (-0.5, 0.0, 0.9):
            in_union = np.any(np.stack([np.linalg.norm(X - C[j][:, None], axis=0) <= 2.0 + theta
                                        for j in range(3)]), axis=0)
            np.testing.assert_array_equal(u.eval(X, 0.0) <= theta, in_union)

    def test_non_convex(self):
        """Hand values for two balls 10 apart with r = 2: the centres score -2 and their midpoint scores 3."""
        # Two far-apart balls: both centres are inside, the midpoint (in the convex hull) is not.
        C = np.array([[0.0, 0.0], [10.0, 0.0]])
        u = L.unionOfBalls(C, 2.0)
        pts = np.array([[0.0, 10.0, 5.0], [0.0, 0.0, 0.0]])
        v = u.eval(pts, 0.0)
        assert v[0] == pytest.approx(-2.0) and v[1] == pytest.approx(-2.0)
        assert v[2] == pytest.approx(3.0)  # 5 - 2 > 0: outside the union

    def test_center_is_centroid(self):
        """``center`` has shape (n,) and stays the mean of the centres after ``reviseCenters`` changes J."""
        rng = np.random.default_rng(14)
        C = rng.normal(size=(5, 3))
        u = L.unionOfBalls(C, 1.0)
        np.testing.assert_allclose(u.center, C.mean(axis=0), rtol=1e-12)
        assert u.center.shape == (3,)
        C2 = rng.normal(size=(2, 3))
        u.reviseCenters(C2)
        np.testing.assert_allclose(u.center, C2.mean(axis=0), rtol=1e-12)
        assert u.J == 2

    @pytest.mark.parametrize("theta", [-0.4, 0.0, 1.2])
    def test_bbox_envelopes_every_ball(self, theta):
        """The box equals the min and max over the J ball boxes, and sampled set points lie inside it."""
        rng = np.random.default_rng(15)
        J, n, r = 4, 3, 2.0
        C = rng.normal(size=(J, n)) * 3.0
        u = L.unionOfBalls(C, r)
        lo, hi = u.bbox(theta)
        assert lo.shape == (n,) and hi.shape == (n,)
        ball_lo = np.stack([L.norm(C[j], r).bbox(theta)[0] for j in range(J)])
        ball_hi = np.stack([L.norm(C[j], r).bbox(theta)[1] for j in range(J)])
        assert np.all(lo <= ball_lo + 1e-12) and np.all(hi >= ball_hi - 1e-12)
        # the envelope is tight: it is exactly the elementwise min/max of the ball boxes
        np.testing.assert_allclose(lo, ball_lo.min(axis=0), rtol=1e-12)
        np.testing.assert_allclose(hi, ball_hi.max(axis=0), rtol=1e-12)
        # and it contains the sublevel set
        X = lo[:, None] + (hi - lo)[:, None] * rng.uniform(-0.2, 1.2, size=(n, 5000))
        inside = u.eval(X, 0.0) <= theta
        assert inside.sum() > 0
        assert np.all(X[:, inside] >= lo[:, None]) and np.all(X[:, inside] <= hi[:, None])

    def test_no_closed_form_volume(self):
        """``volume`` raises ``NotImplementedError`` instead of returning a value for the non-convex union."""
        # unionOfBalls has no closed form; volume must go through mc_volume.
        with pytest.raises(NotImplementedError):
            L.unionOfBalls(np.zeros((2, 2)), 1.0).volume(0.0)


# =============================================================================================
# ScaledBox (corners at exactly 0, theta scales the box by 1 + theta)
# =============================================================================================
class TestScaledBox:
    """``ScaledBox`` scores exactly 0 at the supplied box's corners, and theta scales it by 1 + theta."""
    # Exactly representable inputs: c +- rho and (c +- rho) - c are exact in binary floating point,
    # so the formula max_i |x_i - c_i| / rho_i - 1 must give exactly 0 at every corner.
    C_DYADIC = np.array([0.5, -1.25, 3.0, 0.0])
    RHO_DYADIC = np.array([0.25, 2.0, 0.5, 1.0])

    def test_corners_evaluate_to_exactly_zero(self):
        """With dyadic centre and half-widths all 16 corners give 0.0 bitwise, not merely within rounding."""
        sb = L.ScaledBox(self.C_DYADIC, self.RHO_DYADIC)
        corners = box_corners(self.C_DYADIC, self.RHO_DYADIC)
        v = sb.eval(corners, 0.0)
        assert v.shape == (16,)
        assert np.array_equal(v, np.zeros(16))

    def test_corners_from_lo_hi_bounds_exactly_zero(self):
        """A box built from bounds lo and hi, as for DDReach, scores exactly 0 at lo, hi and every corner."""
        # DDReach construction: c = (q_hi + q_lo)/2, rho = (q_hi - q_lo)/2; the box corners are the
        # published bounds themselves and theta = 0 is their box.
        lo = np.array([-0.5, 1.0, -3.75])
        hi = np.array([0.5, 2.5, -1.25])
        sb = L.ScaledBox((hi + lo) / 2.0, (hi - lo) / 2.0)
        corners = box_corners((hi + lo) / 2.0, (hi - lo) / 2.0)
        assert np.array_equal(sb.eval(corners, 0.0), np.zeros(8))
        assert np.array_equal(sb.eval(np.stack([lo, hi], axis=1), 0.0), np.zeros(2))

    def test_corners_random_floats_within_rounding(self):
        """For random non-dyadic floats the corner values stay within 8 machine epsilons of 0."""
        # With arbitrary floats (c + rho) - c can differ from rho by one ulp; the corner value is
        # then 0 up to a few machine epsilons, never more.
        rng = np.random.default_rng(16)
        c = rng.normal(size=4) * 10.0
        rho = rng.uniform(0.05, 3.0, size=4)
        v = L.ScaledBox(c, rho).eval(box_corners(c, rho), 0.0)
        assert np.max(np.abs(v)) <= 8 * np.finfo(float).eps

    def test_centre_evaluates_to_minus_one(self):
        """The centre scores exactly -1 - zero_radius, for dyadic and for random centres and half-widths."""
        sb = L.ScaledBox(self.C_DYADIC, self.RHO_DYADIC)
        assert sb.eval(self.C_DYADIC[:, None], 0.0)[0] == -1.0
        assert sb.eval(self.C_DYADIC[:, None], 0.5)[0] == -1.5
        rng = np.random.default_rng(17)
        c, rho = rng.normal(size=3), rng.uniform(0.1, 2.0, size=3)
        assert L.ScaledBox(c, rho).eval(c[:, None], 0.0)[0] == -1.0

    def test_eval_direct_formula(self):
        """``eval`` equals max_i |x_i - c_i| / rho_i - 1 - zero_radius written out in NumPy, to 1e-12."""
        rng = np.random.default_rng(18)
        c, rho = rng.normal(size=3), rng.uniform(0.1, 2.0, size=3)
        X = rng.normal(size=(3, 2000)) * 3.0
        z = 0.2
        expected = np.max(np.abs(X - c[:, None]) / rho[:, None], axis=0) - 1.0 - z
        np.testing.assert_allclose(L.ScaledBox(c, rho).eval(X, z), expected, rtol=1e-12, atol=1e-12)

    @pytest.mark.parametrize("theta", [-0.5, 0.0, 0.7, 2.0])
    def test_theta_scales_box(self, theta):
        """{eval <= theta} is the box of half-widths (1 + theta) rho, whose corners lie on level theta."""
        # {eval <= theta} == { x : |x_i - c_i| <= (1 + theta) rho_i  for all i }
        rng = np.random.default_rng(19)
        c, rho = rng.normal(size=3), rng.uniform(0.2, 2.0, size=3)
        sb = L.ScaledBox(c, rho)
        X = c[:, None] + rng.uniform(-3.5, 3.5, size=(3, 6000)) * rho[:, None]
        in_scaled_box = np.all(np.abs(X - c[:, None]) <= (1.0 + theta) * rho[:, None], axis=0)
        inside = sb.eval(X, 0.0) <= theta
        assert inside.sum() > 0 and (~inside).sum() > 0
        np.testing.assert_array_equal(inside, in_scaled_box)
        # corners of the scaled box sit on the level theta; slightly inside / outside straddle it
        corners = box_corners(c, (1.0 + theta) * rho)
        np.testing.assert_allclose(sb.eval(corners, 0.0), theta, atol=1e-12)
        assert np.all(sb.eval(box_corners(c, 0.99 * (1.0 + theta) * rho), 0.0) < theta)
        assert np.all(sb.eval(box_corners(c, 1.01 * (1.0 + theta) * rho), 0.0) > theta)

    def test_bbox(self):
        """``bbox`` is exactly c +- (1 + theta) rho, and theta = -1 collapses it to the centre."""
        c, rho = self.C_DYADIC, self.RHO_DYADIC
        sb = L.ScaledBox(c, rho)
        for theta in (-0.5, 0.0, 0.7):
            lo, hi = sb.bbox(theta)
            np.testing.assert_array_equal(lo, c - (1.0 + theta) * rho)
            np.testing.assert_array_equal(hi, c + (1.0 + theta) * rho)
        # theta <= -1 collapses the box to its centre (empty interior)
        lo, hi = sb.bbox(-1.0)
        np.testing.assert_array_equal(lo, c)
        np.testing.assert_array_equal(hi, c)

    def test_volume(self):
        """``volume`` matches hand values of prod(2 rho) max(1 + theta, 0)^n and the bbox side product."""
        # volume of {eval <= theta} = prod_i 2 (1+theta) rho_i = prod(2 rho) (1+theta)^n
        sb = L.ScaledBox(np.array([0.3, -1.0, 2.0]), np.array([1.0, 2.0, 3.0]))
        assert sb.volume(0.0) == pytest.approx(48.0, rel=1e-12)
        assert sb.volume(1.0) == pytest.approx(48.0 * 8.0, rel=1e-12)
        assert sb.volume(-0.5) == pytest.approx(48.0 * 0.125, rel=1e-12)
        assert sb.volume(-1.0) == 0.0
        assert sb.volume(-2.0) == 0.0
        # cross-check against the axis-aligned bounding box (the box is its own bbox)
        lo, hi = sb.bbox(0.7)
        assert sb.volume(0.7) == pytest.approx(float(np.prod(hi - lo)), rel=1e-12)

    def test_half_extents_must_be_positive(self):
        """A zero or a negative half-width raises ``ValueError`` at construction."""
        with pytest.raises(ValueError):
            L.ScaledBox(np.zeros(2), np.array([1.0, 0.0]))
        with pytest.raises(ValueError):
            L.ScaledBox(np.zeros(2), np.array([1.0, -0.5]))

    def test_reviseCenter(self):
        """After ``reviseCenter`` the new centre scores -1 and the shifted box's corners score exactly 0."""
        sb = L.ScaledBox(self.C_DYADIC, self.RHO_DYADIC)
        c2 = np.array([1.0, 1.0, 1.0, 1.0])
        sb.reviseCenter(c2)
        np.testing.assert_array_equal(sb.center, c2)
        assert sb.eval(c2[:, None], 0.0)[0] == -1.0
        assert np.array_equal(sb.eval(box_corners(c2, self.RHO_DYADIC), 0.0), np.zeros(16))


# =============================================================================================
# norm (the signedDistanceFunction.norm formula, on (n, N) points) and interval, against the formulas above
# =============================================================================================
class TestNormUnchanged:
    """``norm`` matches the pre-refactor formula bit for bit and keeps theta as a radius offset."""
    @pytest.mark.parametrize("p", [1, 2, np.inf])
    def test_eval_matches_pre_refactor_formula(self, p):
        """``eval`` has shape (N,) and is bitwise equal to ``norm_eval_pre_refactor`` for each p."""
        rng = np.random.default_rng(20)
        for n in (1, 2, 4):
            c = rng.normal(size=n)
            X = rng.normal(size=(n, 3000)) * 3.0
            for z in (0.0, 0.45, -0.7):
                got = L.norm(c, 2.0, norm=p).eval(X, z)
                assert got.shape == (3000,)
                assert np.array_equal(got, norm_eval_pre_refactor(c, 2.0, p, X, z))

    def test_center_and_reviseCenter(self):
        """The constructor stores centre, radius and the default p = 2, and the revised centre scores -r."""
        c1, c2 = np.array([1.0, 2.0]), np.array([-3.0, 0.5])
        g = L.norm(c1, 2.0)
        np.testing.assert_array_equal(g.center, c1)
        assert g.fixed_zero_radius == 2.0 and g.norm == 2
        g.reviseCenter(c2)
        np.testing.assert_array_equal(g.center, c2)
        assert g.eval(c2[:, None], 0.0)[0] == -2.0

    @pytest.mark.parametrize("theta", [-1.0, 0.0, 0.8])
    def test_theta_is_a_radius_offset(self, theta):
        """{eval <= theta} contains exactly the samples with ||x - c|| <= r + theta."""
        rng = np.random.default_rng(21)
        c = rng.normal(size=2)
        X = c[:, None] + rng.uniform(-4.0, 4.0, size=(2, 5000))
        g = L.norm(c, 2.0)
        np.testing.assert_array_equal(g.eval(X, 0.0) <= theta,
                                      np.linalg.norm(X - c[:, None], axis=0) <= 2.0 + theta)

    def test_volume_eq_vol_l2(self):
        """``volume`` matches hand values for n = 1 to 4, is 0 when empty and raises for p other than 2."""
        # eq:vol_l2: V = pi^{n/2} / Gamma(n/2+1) (r + theta)^n
        assert L.norm(np.zeros(2), 1.0).volume(0.0) == pytest.approx(np.pi, rel=1e-12)
        assert L.norm(np.zeros(3), 2.0).volume(1.0) == pytest.approx(4.0 / 3.0 * np.pi * 27.0, rel=1e-12)
        assert L.norm(np.zeros(4), 2.0).volume(0.0) == pytest.approx(8.0 * np.pi ** 2, rel=1e-12)
        assert L.norm(np.zeros(1), 2.0).volume(0.5) == pytest.approx(5.0, rel=1e-12)  # 2 (r+theta)
        # empty set when r + theta < 0 (even n would otherwise give a positive number)
        assert L.norm(np.zeros(2), 2.0).volume(-3.0) == 0.0
        # closed form is for the 2-norm only; other norms must not silently use it
        with pytest.raises(NotImplementedError):
            L.norm(np.zeros(2), 2.0, norm=np.inf).volume(0.0)

    def test_unit_ball_volume(self):
        """V_1 to V_4 are 2, pi, 4 pi/3 and pi^2/2."""
        assert L.unit_ball_volume(1) == pytest.approx(2.0, rel=1e-12)
        assert L.unit_ball_volume(2) == pytest.approx(np.pi, rel=1e-12)
        assert L.unit_ball_volume(3) == pytest.approx(4.0 * np.pi / 3.0, rel=1e-12)
        assert L.unit_ball_volume(4) == pytest.approx(np.pi ** 2 / 2.0, rel=1e-12)

    def test_bbox(self):
        """``bbox`` is c +- (r + theta), and an empty ball gives the degenerate box at the centre."""
        c = np.array([1.0, -2.0])
        g = L.norm(c, 2.0)
        lo, hi = g.bbox(0.5)
        np.testing.assert_array_equal(lo, c - 2.5)
        np.testing.assert_array_equal(hi, c + 2.5)
        lo, hi = g.bbox(-3.0)  # empty set -> degenerate box at the centre
        np.testing.assert_array_equal(lo, c)
        np.testing.assert_array_equal(hi, c)


class TestInterval:
    """``interval`` matches its reference formula bit for bit and theta is added to every half-width."""
    def test_eval_matches_reference_formula(self):
        """``eval`` has shape (N,) and is bitwise equal to ``interval_eval_reference`` for random boxes."""
        rng = np.random.default_rng(22)
        for n in (1, 2, 4):
            a = rng.normal(size=n)
            b = a + rng.uniform(0.5, 3.0, size=n)
            X = rng.normal(size=(n, 3000)) * 3.0
            for z in (0.0, 0.45, -0.7):
                got = L.interval(a, b).eval(X, z)
                assert got.shape == (3000,)
                assert np.array_equal(got, interval_eval_reference(a, b, X, z))

    def test_center_half_extents_and_reviseCenter(self):
        """Centre and half-widths match hand values, and ``reviseCenter`` moves a and b together."""
        a, b = np.array([0.0, -2.0]), np.array([2.0, 4.0])
        g = L.interval(a, b)
        np.testing.assert_array_equal(g.center, [1.0, 1.0])
        np.testing.assert_array_equal(g.half_extents, [1.0, 3.0])
        g.reviseCenter(np.array([5.0, 5.0]))
        np.testing.assert_array_equal(g.a, [4.0, 2.0])
        np.testing.assert_array_equal(g.b, [6.0, 8.0])
        assert g.eval(np.array([[5.0], [5.0]]), 0.0)[0] == -1.0  # max_i(0 - h_i) = -min h

    def test_boundary_and_theta_semantics(self):
        """Corners of [a, b] score exactly 0, and {eval <= theta} is the box with half-widths h + theta."""
        # eq:boxLevel: zero on the boundary; {eval <= theta} is the box grown by theta
        a, b = np.array([0.0, -2.0]), np.array([2.0, 4.0])
        g = L.interval(a, b)
        corners = box_corners((a + b) / 2.0, (b - a) / 2.0)
        assert np.array_equal(g.eval(corners, 0.0), np.zeros(4))
        rng = np.random.default_rng(23)
        X = rng.uniform(-5.0, 7.0, size=(2, 5000))
        for theta in (-0.5, 0.0, 1.0):
            in_grown = np.all(np.abs(X - g.center[:, None]) <= (g.half_extents + theta)[:, None], axis=0)
            np.testing.assert_array_equal(g.eval(X, 0.0) <= theta, in_grown)

    def test_volume(self):
        """``volume`` matches hand values for theta below, at and above 0, and is b - a in one dimension."""
        # prod_i 2 max(h_i + theta, 0); manuscript: V = b - a in one dimension
        g = L.interval(np.array([0.0, 0.0]), np.array([2.0, 4.0]))
        assert g.volume(0.0) == pytest.approx(8.0, rel=1e-12)
        assert g.volume(1.0) == pytest.approx(4.0 * 6.0, rel=1e-12)
        assert g.volume(-0.5) == pytest.approx(1.0 * 3.0, rel=1e-12)
        assert g.volume(-3.0) == 0.0
        g1 = L.interval(np.array([-1.5]), np.array([2.0]))
        assert g1.volume(0.0) == pytest.approx(3.5, rel=1e-12)

    def test_bbox(self):
        """``bbox`` pads [a, b] by theta and clips each half-width at 0 separately, checked by hand."""
        g = L.interval(np.array([0.0, 0.0]), np.array([2.0, 4.0]))
        lo, hi = g.bbox(0.5)
        np.testing.assert_array_equal(lo, [-0.5, -0.5])
        np.testing.assert_array_equal(hi, [2.5, 4.5])
        # h = [1, 2], theta = -1.5 -> max(h + theta, 0) = [0, 0.5]: first coordinate collapses to
        # the centre (1.0), second shrinks to [2 - 0.5, 2 + 0.5]
        lo, hi = g.bbox(-1.5)
        np.testing.assert_array_equal(lo, [1.0, 1.5])
        np.testing.assert_array_equal(hi, [1.0, 2.5])


# =============================================================================================
# Common interface of the exported level set classes: eval (n,N)->(N,), .center, .bbox(theta)
# =============================================================================================
def _make_level_sets(n, rng):
    """One level set of each kind in ``CLASS_NAMES``, keyed by name, around a random centre in R^n."""
    c = rng.normal(size=n)
    return {
        "norm": L.norm(c, 2.0),
        "norm_inf": L.norm(c, 1.5, norm=np.inf),
        "ellipse": L.ellipse(c, random_spd(rng, n), 2.0),
        "interval": L.interval(c - rng.uniform(0.5, 2.0, size=n), c + rng.uniform(0.5, 2.0, size=n)),
        "unionOfBalls": L.unionOfBalls(c[None, :] + rng.normal(size=(3, n)) * 2.0, 2.0),
        "ScaledBox": L.ScaledBox(c, rng.uniform(0.3, 2.0, size=n)),
    }


CLASS_NAMES = ["norm", "norm_inf", "ellipse", "interval", "unionOfBalls", "ScaledBox"]


class TestCommonInterface:
    """Each exported level set class has ``eval`` (n, N) -> (N,), ``center`` and a containing ``bbox``."""
    def test_package_exports(self):
        """``saverToolbox`` re-exports the five classes and the ``levelSetFunction`` module itself."""
        for name in ("norm", "interval", "ellipse", "unionOfBalls", "ScaledBox"):
            assert getattr(saver, name) is getattr(L, name)
        assert saver.levelSetFunction is L

    @pytest.mark.parametrize("name", CLASS_NAMES)
    @pytest.mark.parametrize("n", [1, 2, 3])
    def test_eval_shape_and_dtype(self, name, n):
        """``eval`` returns a finite float64 ``ndarray`` of shape (N,), including for a single point."""
        rng = np.random.default_rng(30 + n)
        g = _make_level_sets(n, rng)[name]
        for N in (1, 7, 500):
            X = rng.normal(size=(n, N))
            v = g.eval(X, 0.0)
            assert isinstance(v, np.ndarray) and v.shape == (N,) and v.dtype == np.float64
            assert np.all(np.isfinite(v))

    @pytest.mark.parametrize("name", CLASS_NAMES)
    def test_center_attribute(self, name):
        """``center`` converts to a float array of shape (n,) for every class."""
        rng = np.random.default_rng(31)
        n = 3
        g = _make_level_sets(n, rng)[name]
        c = np.asarray(g.center, dtype=float)
        assert c.shape == (n,)

    @pytest.mark.parametrize("name", CLASS_NAMES)
    def test_zero_radius_is_a_pure_offset(self, name):
        """``eval(x, z)`` equals ``eval(x, 0) - z`` to 1e-12 for positive and negative z."""
        # eval(x, z) = eval(x, 0) - z : zero_radius and theta carry the same radius-offset meaning
        rng = np.random.default_rng(32)
        n = 3
        g = _make_level_sets(n, rng)[name]
        X = rng.normal(size=(n, 800)) * 3.0
        base = g.eval(X, 0.0)
        for z in (0.3, -1.2, 2.5):
            np.testing.assert_allclose(g.eval(X, z), base - z, rtol=1e-12, atol=1e-12)

    @pytest.mark.parametrize("name", CLASS_NAMES)
    @pytest.mark.parametrize("theta", [-0.3, 0.0, 0.8])
    def test_bbox_contains_sublevel_set(self, name, theta):
        """Of points drawn uniformly from ``bbox(theta)`` widened by 40% of its width on every side, only
        those inside the box lie in the set."""
        rng = np.random.default_rng(33)
        n = 3
        g = _make_level_sets(n, rng)[name]
        lo, hi = g.bbox(theta)
        lo, hi = np.asarray(lo, float), np.asarray(hi, float)
        assert lo.shape == (n,) and hi.shape == (n,)
        assert np.all(lo <= hi)
        # sample a box 40% wider than bbox on every side; every point with eval <= theta must be inside
        width = hi - lo
        X = lo[:, None] + width[:, None] * rng.uniform(-0.4, 1.4, size=(n, 8000))
        inside = g.eval(X, 0.0) <= theta
        assert inside.sum() > 0, "sublevel set must be non-empty for this theta"
        assert np.all(X[:, inside] >= lo[:, None] - 1e-12)
        assert np.all(X[:, inside] <= hi[:, None] + 1e-12)
        # and some sampled points outside the bbox exist and are (as they must be) outside the set
        outside_box = np.any((X < lo[:, None]) | (X > hi[:, None]), axis=0)
        assert outside_box.sum() > 0
        assert np.all(g.eval(X[:, outside_box], 0.0) > theta)

    @pytest.mark.parametrize("name", CLASS_NAMES)
    def test_bbox_monotone_in_theta(self, name):
        """As theta grows the boxes are nested: lo does not increase and hi does not decrease."""
        rng = np.random.default_rng(34)
        g = _make_level_sets(3, rng)[name]
        lo1, hi1 = g.bbox(-0.2)
        lo2, hi2 = g.bbox(0.0)
        lo3, hi3 = g.bbox(0.9)
        assert np.all(lo1 >= lo2) and np.all(lo2 >= lo3)
        assert np.all(hi1 <= hi2) and np.all(hi2 <= hi3)

    @pytest.mark.parametrize("name", CLASS_NAMES)
    def test_candidate_is_theta_zero(self, name):
        """The centre, or each ball centre of ``unionOfBalls``, scores below 0, inside the theta = 0 set."""
        # theta = 0 is the supplied candidate: points at the boundary of the supplied set have
        # eval == 0 and the centre (or every ball centre) has eval < 0
        rng = np.random.default_rng(35)
        g = _make_level_sets(3, rng)[name]
        if name == "unionOfBalls":
            assert np.all(g.eval(g.centers.T, 0.0) < 0)
        else:
            assert g.eval(np.asarray(g.center, float)[:, None], 0.0)[0] < 0


# =============================================================================================
# RNG streams
# =============================================================================================
NAMES = ["init", "cert_scenario", "cert_dkw", "test"]


class TestRngStreams:
    """``tubeUtils.rng_streams`` spawns one ``SeedSequence`` child per name and records its spawn key."""
    def test_distinct_generators_and_spawn_keys(self):
        """Stream i has spawn key (i,) and the base entropy, and no two streams give the same draws."""
        gens, record = tu.rng_streams(12345, NAMES)
        assert list(gens) == NAMES and list(record) == NAMES
        assert all(isinstance(g, np.random.Generator) for g in gens.values())
        assert len({id(g) for g in gens.values()}) == len(NAMES)
        keys = [tuple(record[n]["spawn_key"]) for n in NAMES]
        assert len(set(keys)) == len(NAMES)
        assert keys == [(i,) for i in range(len(NAMES))]
        assert all(record[n]["entropy"] == 12345 for n in NAMES)
        # the streams really differ
        draws = np.stack([gens[n].random(8) for n in NAMES])
        for i in range(len(NAMES)):
            for j in range(i + 1, len(NAMES)):
                assert not np.array_equal(draws[i], draws[j])

    def test_matches_numpy_seedsequence_spawn(self):
        """Stream i equals child i of ``SeedSequence(base).spawn`` in spawn key and in its first 16 draws."""
        # streams are SeedSequence(base).spawn(len(names)) children, in order
        gens, record = tu.rng_streams(999, NAMES)
        children = np.random.SeedSequence(999).spawn(len(NAMES))
        for n, child in zip(NAMES, children):
            assert tuple(record[n]["spawn_key"]) == child.spawn_key
            np.testing.assert_array_equal(gens[n].random(16), np.random.default_rng(child).random(16))

    def test_deterministic_and_seed_sensitive(self):
        """Repeating a base seed reproduces the record and the draws, and changing it by one changes both."""
        g1, r1 = tu.rng_streams(42, NAMES)
        g2, r2 = tu.rng_streams(42, NAMES)
        assert r1 == r2
        for n in NAMES:
            np.testing.assert_array_equal(g1[n].normal(size=32), g2[n].normal(size=32))
        g3, r3 = tu.rng_streams(43, NAMES)
        assert r3 != r1
        assert not np.array_equal(g1["init"].normal(size=32), g3["init"].normal(size=32))

    def test_spawn_key_prefix_from_replication_child(self):
        """Stream i of replication j gets spawn key (j, i) and the base entropy, so replications differ."""
        # inside replication i the streams must be descendants of that replication's child key
        base, n_rep = 2026, 5
        children = np.random.SeedSequence(base).spawn(n_rep)
        child = children[3]
        gens, record = tu.rng_streams(child.entropy, NAMES, spawn_key=child.spawn_key)
        for i, n in enumerate(NAMES):
            assert tuple(record[n]["spawn_key"]) == child.spawn_key + (i,)
            assert record[n]["entropy"] == base
        # different replications give different streams for the same name
        gens2, record2 = tu.rng_streams(children[4].entropy, NAMES, spawn_key=children[4].spawn_key)
        assert record2["init"]["spawn_key"] != record["init"]["spawn_key"]
        assert not np.array_equal(gens["init"].random(8), gens2["init"].random(8))

    def test_accepts_replication_child_seedsequence(self):
        """A ``SeedSequence`` passed as ``base_seed`` is used as is, matching a rebuild from its spawn key."""
        child = np.random.SeedSequence(2026).spawn(4)[2]
        gens, record = tu.rng_streams(child, NAMES)
        assert list(gens) == NAMES
        for i, n in enumerate(NAMES):
            assert tuple(record[n]["spawn_key"]) == child.spawn_key + (i,)
            assert record[n]["entropy"] == 2026
        # spawn() advances the parent's counter, so rebuild the first child from its key instead
        ref = np.random.default_rng(np.random.SeedSequence(child.entropy, spawn_key=child.spawn_key + (0,)))
        np.testing.assert_array_equal(gens["init"].random(8), ref.random(8))

    def test_record_is_json_serialisable(self):
        """The record survives a ``json`` round trip unchanged, with spawn keys stored as lists of ints."""
        _, record = tu.rng_streams(5, NAMES, spawn_key=(2,))
        text = json.dumps(record)
        back = json.loads(text)
        assert back == record
        assert back["cert_dkw"]["spawn_key"] == [2, 2]
