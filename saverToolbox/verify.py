"""
SAVER-Tubes certifiers: scenario optimization (Algorithm alg:scenarioReach) and root finding on the
empirical CDF via the Dvoretzky-Kiefer-Wolfowitz inequality (Algorithm alg:reach_tube_DKW), for
reach sets and reach tubes of black-box systems.

    dk = usingDKW(epsilon, beta, Delta, levelSets, 'tube', T=T)   # one function per time step
    dk.addSamples(x)                       # trajectories (n, N, T), N >= dk.samplesRequired()
    dk.modifySet()                         # levels theta, one per time step
    dk.certifiedAccuracy()                 # max(0, 1 - Delta - epsilon)

When the required number of trajectories is too large to hold in memory, ``simulateSamples``
draws them in chunks from a simulator and keeps only the scores the level selection reads (in float64),
so the levels are the same as with ``addSamples`` on the same trajectories.  ``simulateSamples([c1, c2, ...], ...)`` certifies
several candidates on one stream of trajectories. Each candidate's guarantee holds on its own. To choose
among candidates after seeing their levels, construct each with its share of beta (beta / J for J
candidates), so that all guarantees hold together with confidence 1 - beta.

A reach set is the case of one time step: ``reachType='set'`` is shorthand for ``reachType='tube',
T=1`` with a single sublevel set function, samples of shape ``(n, N)`` and a scalar ``theta``.
"""
import time
import warnings

import numpy as np

from . import tubeUtils as tu


def _is_list(levelSetFunction):
    """True when one sublevel set function is supplied per time step."""
    return isinstance(levelSetFunction, (list, tuple)) and len(levelSetFunction) >= 1


def _with_time_axis(samples, T):
    """Trajectories are (n, N, T). A single time step may be supplied as (n, N); the time axis is added."""
    samples = np.asarray(samples, dtype=float)
    if samples.ndim == 2:
        samples = samples[:, :, None]
    if samples.ndim != 3 or samples.shape[2] != T:
        raise ValueError(f"samples must have shape (n, N, T={T}); got {samples.shape}")
    return samples


def _kept_scores(N, Delta, T, rule="equal", Delta_k=None):
    """How many of the largest scores per time step the DKW level selection reads: the level at a
    time step with ``m`` exclusions is its ``(m + 1)``-th largest score.  ``equal`` excludes
    ``floor(N Delta / T)`` per step, ``profile`` excludes ``floor(N Delta_k)``, and ``joint`` may give
    any one step the whole budget ``floor(N Delta)``."""
    if rule == "equal":
        return int(np.floor(N * Delta / T + 1e-12)) + 1
    if rule == "profile":
        if Delta_k is None:
            raise ValueError("rule='profile' needs Delta_k")
        return int(np.floor(N * float(np.max(Delta_k)) + 1e-12)) + 1
    if rule == "joint":
        return int(np.floor(N * Delta + 1e-12)) + 1
    raise ValueError(f"unknown rule {rule!r}; use 'equal', 'profile' or 'joint'")


def simulateSamples(certifiers, simulate, rng, chunk, rule="equal", Delta_k=None, **simulate_kwargs):
    """Draw the required trajectories from ``simulate(m, rng=rng, **simulate_kwargs)``, which returns
    ``(n, m, T)``, in chunks of ``chunk`` and pass every chunk to each certifier, which keeps only the
    scores its level selection reads.  ``certifiers`` is one certifier or a list of certifiers with the
    same ``samplesRequired()``, so several candidates are certified on one stream of trajectories. Each
    candidate's guarantee holds on its own. To choose among them after seeing their levels, construct each
    with its share of beta (beta / J for J candidates), so that all guarantees hold together with confidence
    1 - beta.

    The trajectories depend on the random generator and on ``chunk`` (a generator consumes its
    variates batch by batch), so reproducing a run needs both.  ``rule`` and ``Delta_k`` size what
    the DKW certifiers keep; ``modifySet`` must then use a rule that needs no more.  Simulation and
    scoring time are recorded separately in each certifier's ``info['timings']``.
    """
    certs = list(certifiers) if isinstance(certifiers, (list, tuple)) else [certifiers]
    if not certs:
        raise ValueError("no certifiers given")
    if int(chunk) != chunk or chunk < 1:
        raise ValueError(f"chunk must be a positive integer; got {chunk!r}")
    chunk = int(chunk)
    counts = {int(c.samplesRequired()) for c in certs}
    if len(counts) != 1:
        raise ValueError(f"certifiers sharing one stream must require the same number of samples; got {sorted(counts)}")
    N = counts.pop()
    for c in certs:
        c._begin_stream(N, rule, Delta_k)
    t_sim, done = 0.0, 0
    stream = tu.stream_simulate(simulate, N, chunk, rng, **simulate_kwargs)
    while True:
        t0 = time.perf_counter()
        try:
            x = next(stream)
        except StopIteration:
            break
        t_sim += time.perf_counter() - t0
        for c in certs:
            c._absorb(x)
        done += x.shape[1]
    for c in certs:
        c._end_stream(done, chunk, t_sim)


class _Certifier:
    """Shared machinery: sublevel set functions, scores, the sample-count check and streaming."""

    _name = "certifier"

    def _setup_reach_type(self, reachType, kwargs):
        if reachType == 'set':
            self.T = 1
        elif reachType == 'tube':
            if int(kwargs.get("T") or 0) < 1:
                raise ValueError("reachType='tube' needs T >= 1, the number of time steps including k = 0. "
                                 "For a reach set, use reachType='set'.")
            self.T = int(kwargs["T"])
        else:
            raise ValueError("reachType must be 'tube' or 'set'")
        self.reachType = reachType

    def _say(self, *lines):
        if self.verbose:
            for line in lines:
                print(line)

    def _score_array(self, samples, dtype=np.float64):
        """S[i, t] = g_t(x_t^(i)), shape (N, T)."""
        return tu.scores(self.levelSetFunction, samples, dtype=dtype)

    def _theta_vector(self):
        return np.asarray(self.theta, dtype=float) if _is_list(self.levelSetFunction) \
            else np.full(self.T, float(self.theta))

    def _require_spec(self):
        if self.levelSetFunction is None:
            raise ValueError(f"Specification not added. Call '{self.__class__.__name__}.specification()' first.")

    def _require_scores(self):
        if getattr(self, "_scores", None) is None:
            raise ValueError(f"Samples not added. Call '{self.__class__.__name__}.addSamples()' or "
                             f"'{self.__class__.__name__}.simulateSamples()' first.")

    def _check_count(self, degraded):
        N, N_req = self._N, int(self.samplesRequired())
        if N < 1:
            raise ValueError("at least one trajectory is needed to select the levels")
        if N < N_req and not degraded:
            raise ValueError(f"{N} trajectories supplied but {N_req} are required for the stated guarantee. "
                             f"Supply at least {N_req}, or call modifySet(degraded=True) to select the levels "
                             f"anyway and report the weaker guarantee these samples support.")

    def _warn_unbounded(self):
        """Warn when a level is infinite. That happens when more trajectories have an infinite score than the
        construction may leave out, because they diverged (NaN or infinity) or because the sublevel set
        function itself is not finite."""
        steps = np.flatnonzero(np.isinf(np.atleast_1d(self.theta))).tolist()
        if steps:
            where = f" at time step(s) {steps}" if np.ndim(self.theta) else ""
            warnings.warn(f"{self._name}: the level is infinite{where}, so no bounded set is certified. Too many "
                          "trajectories diverged to NaN or infinity, or the sublevel set function is not finite, for "
                          "example because its center was averaged over a diverged trajectory.", stacklevel=3)

    def addSamples(self, samples):
        """Supply the trajectories, shape (n, N, T) (or (n, N) for a reach set), and store the sublevel set
        function values S[i, t] = g_t(x_t^(i)), shape (N, T). Each call replaces the previous samples, so
        pass all trajectories in one array, or use simulateSamples to draw them in chunks."""
        self._require_spec()
        samples = _with_time_axis(samples, self.T)
        self._keep_trajectories(samples)
        self._scores = self._score_array(samples)
        self._N = samples.shape[1]
        self._stream = None
        self.info = {}          # results belong to the previous samples; run modifySet again

    def simulateSamples(self, simulate, rng, chunk, rule="equal", Delta_k=None, **simulate_kwargs):
        """Draw ``samplesRequired()`` trajectories from ``simulate`` in chunks; see the module function
        ``simulateSamples``."""
        simulateSamples([self], simulate, rng, chunk, rule=rule, Delta_k=Delta_k, **simulate_kwargs)

    def _keep_trajectories(self, samples):
        pass

    # ---- streaming ----
    def _begin_stream(self, N, rule, Delta_k):
        self._require_spec()
        self._keep_trajectories(None)
        K = self._stream_keep(N, rule, Delta_k)
        self._scores = tu.TopKScores(K, self.T, dtype=self._stream_dtype)
        self._N = 0
        self.info = {}
        self._stream = {"K": int(K), "t_score": 0.0}

    def _absorb(self, x):
        t0 = time.perf_counter()
        x = _with_time_axis(x, self.T)
        self._scores.update(self._score_array(x, dtype=self._stream_dtype))
        self._N += x.shape[1]
        self._stream["t_score"] += time.perf_counter() - t0

    def _end_stream(self, N, chunk, t_sim):
        self._stream.update({"chunk": int(chunk), "simulation_s": float(t_sim),
                             "scoring_s": float(self._stream["t_score"])})
        self._say(f"{self._name}: simulated {N:,} trajectories in chunks of {chunk:,} "
                  f"({t_sim:.1f} s simulation, {self._stream['t_score']:.1f} s scoring); "
                  f"kept the largest {self._stream['K']:,} scores per time step.")

    def _stream_timings(self):
        s = getattr(self, "_stream", None)
        return {} if not s else {"simulation_s": s["simulation_s"], "scoring_s": s["scoring_s"],
                                 "chunk": s["chunk"], "kept_scores": s["K"]}

    def _exceedances(self, theta_vec):
        """Per time step, the number of scores strictly above ``theta_vec``; None where the kept scores of a
        stream cannot tell (the level lies below every kept score)."""
        S = self._scores
        if isinstance(S, tu.TopKScores):
            top = S.top
            counts = np.sum(top > theta_vec[None, :], axis=0)
            if top.shape[0] < S.N and np.any(counts >= top.shape[0]):
                return None
            return counts
        return np.sum(S > theta_vec[None, :], axis=0)


class usingDKW(_Certifier):
    """
    Reach tube certification by root finding on the empirical CDF (Dvoretzky-Kiefer-Wolfowitz inequality).

    A reach set is the case of one time step: ``reachType='set'`` is shorthand for ``reachType='tube', T=1``
    with a single sublevel set function, samples of shape ``(n, N)`` and a scalar ``theta``.
    """

    _name = "DKW"
    _stream_dtype = np.float64

    def __init__(self, epsilon, beta, Delta, levelSetFunction=None, reachType='tube', verbose=True, **kwargs):
        """
        Parameters:
        epsilon (float): DKW band on the whole tube; split equally over the time steps (eps_k = epsilon / T).
        beta (float): confidence budget; the guarantee holds with confidence 1 - beta (beta_k = beta / T).
        Delta (float): empirical violation budget, shared by the time steps as modifySet's rule decides. The
                       tube is certified at accuracy max(0, 1 - Delta - epsilon); choose Delta and epsilon so
                       that this meets the desired accuracy.
        levelSetFunction: a list [g_0, ..., g_{T-1}] (one level per time step), a single function (one level
                          shared by every time step), or None to attach one later with specification().
        reachType (str): 'tube' (give T as a keyword) or 'set' (a tube with T = 1).
        verbose (bool): print progress messages.
        T (int, keyword): number of time steps including k = 0.
        """
        # Algorithm alg:reach_tube_DKW, step 1
        if not (epsilon > 0 and 0 < beta < 1 and 0 <= Delta < 1):
            raise ValueError("usingDKW needs epsilon > 0, 0 < beta < 1 and 0 <= Delta < 1; "
                             f"got epsilon = {epsilon}, beta = {beta}, Delta = {Delta}")
        self._setup_reach_type(reachType, kwargs)
        self.verbose = verbose
        self.epsilonTotal, self.betaTotal, self.DeltaTotal = float(epsilon), float(beta), float(Delta)
        self.epsilon = epsilon / self.T
        self.beta = beta / self.T
        self.Delta = Delta / self.T
        self.numSamples = np.ceil(-np.log(self.beta / 2) / (2 * self.epsilon**2)).astype(int)
        self.info = {}
        self._scores = None
        self.specification(levelSetFunction, verbose=False)

        if self.reachType == 'set':
            self._say("DKW--------------------------------------------------------------",
                      f"Error between true and empirical CDF (i.e. \\sup_x(|cdfTrue(x) - cdfEmpirical(x)|) <= \\epsilon): epsilon = {self.epsilon}",
                      f"Confidence level (i.e. P(\\sup_x(|cdfTrue(x) - cdfEmpirical(x)|) <= \\epsilon) >= 1-\\beta): 1-beta = {1 - self.beta}",
                      f"We require cdfEmpirical(x) >= 1 - \\Delta: 1-\\Delta = {1 - self.Delta}")
        else:
            self._say("DKW--------------------------------------------------------------",
                      f"Error between true and empirical CDF summed over the time steps k = 0..{self.T - 1} (i.e. \\sup_\\theta(|\\sum_k (cdfTrue_k(\\theta_k) - cdfEmpirical_k(\\theta_k))|) <= \\epsilon = \\sum_k \\epsilon_k): \\epsilon_k = {self.epsilon}, \\epsilon = {self.epsilonTotal}",
                      f"Confidence level (i.e. P(\\sup_\\theta(|\\sum_k (cdfTrue_k(\\theta_k) - cdfEmpirical_k(\\theta_k))|) <= \\epsilon) >= 1 - \\sum_k \\beta_k): 1-\\beta_k = {1 - self.beta}, 1-\\beta = {1 - self.betaTotal}",
                      f"We require 1 - \\sum_k (1 - cdfEmpirical_k(\\theta_k)) >= 1 - \\Delta: 1-\\Delta = {1 - self.DeltaTotal}. modifySet(rule='equal') meets it with cdfEmpirical_k(\\theta_k) >= 1-\\Delta_k = {1 - self.Delta} at every time step.")
        self._say(f"Approach requires {self.samplesRequired()} samples.")
        if self.levelSetFunction is None:
            self._say("Add the sublevel set function by calling \"usingDKW.specification()\", then the samples by calling \"usingDKW.addSamples()\".")
        else:
            self._say("Add samples by calling \"usingDKW.addSamples()\" function.")
        self._say("-----------------------------------------------------------------")

    def specification(self, levelSetFunction, verbose=True):
        """
        Attach (or replace) the sublevel set function(s): a list with one function per time step, or a single
        function used at every time step. Resets theta to the supplied candidate (theta = 0).
        """
        self.levelSetFunction = levelSetFunction
        if _is_list(levelSetFunction):
            if len(levelSetFunction) != self.T:
                raise ValueError(f"expected {self.T} sublevel set functions, got {len(levelSetFunction)}")
            self.theta = np.zeros(self.T)
        else:
            self.theta = 0.0
        # Only scores are stored, and they belong to the previous functions: samples must be added again.
        self._scores, self._stream, self.info = None, None, {}
        if verbose and self.verbose and levelSetFunction is not None:
            print("-----------------------------------------------------------------")
            print("Specification updated in DKW approach. Please add samples by calling 'usingDKW.addSamples()' function.")
            print("-----------------------------------------------------------------")

    def samplesRequired(self):
        """Number of samples required by the DKW approach (eq:equalAllocSamples, which is eq:sampleBoundDKW for a set)."""
        return self.numSamples

    @property
    def samples(self):
        """The stored sublevel set function values S[i, t] (an (N, T) array after addSamples)."""
        return self._scores

    @samples.setter
    def samples(self, S):
        S = np.asarray(S, dtype=float)
        if S.ndim == 1:
            S = S[:, None]
        if S.ndim != 2 or S.shape[1] != self.T:
            raise ValueError(f"scores must have shape (N, T={self.T}); got {S.shape}")
        if np.isnan(S).any():
            S = np.where(np.isnan(S), np.inf, S)       # as in tubeUtils.scores
        self._scores, self._N, self._stream = S, S.shape[0], None

    def _stream_keep(self, N, rule, Delta_k):
        return _kept_scores(N, self.DeltaTotal, self.T, rule, Delta_k)

    def _theta_at(self, t):
        return self.theta[t] if _is_list(self.levelSetFunction) else self.theta

    def empiricalCDF(self, eval, t=0):
        """Empirical CDF of the sublevel set function values at time step t, relative to the current theta."""
        self._require_scores()
        level = self._theta_at(t) + eval
        if isinstance(self._scores, tu.TopKScores):
            top = self._scores.top[:, t]
            above = int(np.sum(top > level))
            if top.shape[0] < self._scores.N and above >= top.shape[0]:
                raise ValueError("this level lies below every score kept from the stream")
            return 1.0 - above / self._scores.N
        return np.sum(self._scores[:, t] <= level) / self._scores.shape[0]

    def probability(self):
        """
        Check the current levels against the empirical condition of corr:estimate_tube_prob: the Boole lower
        bound 1 - sum_t (1 - F_t(0)) on the empirical trajectory-level probability against 1 - Delta. This is an
        in-sample condition, not the certified accuracy (see certifiedAccuracy). Prints and returns the bound,
        or None when the levels lie below every score kept from a stream.
        """
        self._require_scores()
        excl = self._exceedances(self._theta_vector())
        target = 1 - self.T * self.Delta
        self._say("DKW--------------------------------------------------------------")
        if excl is None:
            self._say("The current levels lie below the scores kept from the stream; run \"usingDKW.modifySet()\" first.",
                      "-----------------------------------------------------------------")
            return None
        probabilityEval = float(np.maximum(1 - excl.sum() / self._N, 0.0))
        if probabilityEval >= target - 1e-12:
            self._say(f"Empirical condition met: 1 - sum_k (1 - cdfEmpirical_k(theta_k)) = {probabilityEval:.5f} "
                      f">= 1 - Delta = {target:.5g} (in-sample, see certifiedAccuracy for the guarantee)")
        else:
            self._say(f"Empirical condition not met: 1 - sum_k (1 - cdfEmpirical_k(theta_k)) = {probabilityEval:.5f} "
                      f"< 1 - Delta = {target:.5g}",
                      "Run \"usingDKW.modifySet()\" to select the levels.")
        self._say("-----------------------------------------------------------------")
        return probabilityEval

    def modifySet(self, rule="equal", Delta_k=None, degraded=False, allow_greedy=False, max_dp_ops=5e9):
        """
        Select the levels (Algorithm alg:reach_tube_DKW) as exact empirical quantiles and set ``theta``.

        rule: 'equal'   -- Delta_k = Delta / T at every time step (the default);
              'profile' -- your own split Delta_k (one per time step, summing to Delta);
              'joint'   -- the single optimization opt:levelSelectionDKW over the shared budget Delta, solved
                           exactly by dynamic programming.  When T M^2 exceeds max_dp_ops (M = floor(N Delta)),
                           allow_greedy=True returns the greedy point instead: it is feasible, so the guarantee
                           holds, and it is optimal when the per-step score gaps are non-increasing. With
                           allow_greedy=False it raises RuntimeError instead.
        The guarantee max(0, 1 - Delta - epsilon) holds for every rule, so several rules may be tried on the
        same samples.  A single shared function takes the largest of the per-step levels (equal rule only).

        Fewer samples than samplesRequired() raise ValueError unless degraded=True, which selects the levels
        anyway and records the guarantee the samples support (epsilon worked back from N, corr:epsFromScenario).
        Returns theta.
        """
        self._require_spec()
        self._require_scores()
        self._check_count(degraded)
        S, N, T = self._scores, self._N, self.T
        if isinstance(S, tu.TopKScores):
            need = _kept_scores(N, self.DeltaTotal, T, rule, Delta_k)
            if need > S.K:
                raise ValueError(f"rule {rule!r} needs the largest {need:,} scores per time step but the stream kept "
                                 f"{S.K:,}; pass the same rule to simulateSamples()")
        info = {"method": "dkw", "rule": rule, "epsilon": self.epsilonTotal, "beta": self.betaTotal,
                "Delta": self.DeltaTotal, "T": T, "N_used": int(N), "N_required": int(self.samplesRequired()),
                "degraded": bool(degraded)}
        t0 = time.perf_counter()
        if not _is_list(self.levelSetFunction):
            if rule != "equal":
                raise ValueError("a single shared sublevel set function supports only rule='equal'")
            levels = tu.select_equal(S, self.DeltaTotal, T)
            theta = float(np.max(levels))
        elif rule == "equal":
            theta = tu.select_equal(S, self.DeltaTotal, T)
        elif rule == "profile":
            Delta_k = np.asarray(Delta_k, dtype=float)
            if (Delta_k.shape != (T,) or np.any(Delta_k < 0)
                    or not np.isclose(Delta_k.sum(), self.DeltaTotal, rtol=1e-9, atol=1e-12)):
                raise ValueError(f"Delta_k must have {T} non-negative entries summing to Delta = {self.DeltaTotal}")
            theta = tu.select_profile(S, Delta_k)
            info["Delta_k"] = Delta_k.tolist()
        elif rule == "joint":
            theta, _, obj, diag = tu.select_joint(S, self.DeltaTotal, max_dp_ops=max_dp_ops,
                                                  allow_greedy=allow_greedy, return_diag=True)
            info["joint_objective"], info["joint_diagnostics"] = float(obj), diag
        else:
            raise ValueError(f"unknown rule {rule!r}; use 'equal', 'profile' or 'joint'")
        info["timings"] = {"selection_s": time.perf_counter() - t0, **self._stream_timings()}
        self.theta = np.asarray(theta, dtype=float) if _is_list(self.levelSetFunction) else float(theta)
        self._warn_unbounded()
        m_k = self._exceedances(self._theta_vector())
        info["m_k"] = None if m_k is None else [int(v) for v in m_k]
        info["empirical_violation_sum"] = None if m_k is None else float(np.sum(m_k) / N)
        eps, eps_k = self.epsilonTotal, self.epsilon
        if N < info["N_required"]:
            eps_k, eps = tu.dkw_epsilon_from_samples(N, self.betaTotal, T)
            info.update({"eps_k_actual": eps_k, "epsilon_actual": eps})
        info["certified_accuracy"] = max(0.0, 1.0 - self.DeltaTotal - eps)
        # Per time step, 1 - Delta_k - eps_k with the Delta_k this rule used (joint: the realized m_k / N).
        if rule == "profile":
            slice_budget = np.asarray(Delta_k, dtype=float)
        elif rule == "joint" and m_k is not None:
            slice_budget = np.asarray(m_k, dtype=float) / N
        else:
            slice_budget = np.full(T, self.DeltaTotal / T)
        info["certified_accuracy_per_slice"] = [max(0.0, 1.0 - float(b) - eps_k) for b in slice_budget]
        self.info = info
        self._say("DKW--------------------------------------------------------------",
                  f"DKW-based theta is modified. Call '{self.__class__.__name__}.theta' to see values.",
                  f"Certified accuracy {info['certified_accuracy']:.4f} with confidence {1 - self.betaTotal:.4f}.",
                  "Rerun \"usingDKW.probability()\" to check the empirical condition at the new levels.",
                  "-----------------------------------------------------------------")
        return self.theta

    def certifiedAccuracy(self):
        """Certified accuracy of the tube: max(0, 1 - Delta - epsilon), with epsilon worked back from the
        samples after modifySet(degraded=True) on fewer samples than required."""
        if "certified_accuracy" in self.info:
            return self.info["certified_accuracy"]
        return max(0.0, 1.0 - self.DeltaTotal - self.epsilonTotal)


class usingScenario(_Certifier):
    """
    Reach tube certification by scenario optimization: the level at each time step is the largest sublevel set
    function value over the sampled trajectories.

    A reach set is the case of one time step: ``reachType='set'`` is shorthand for ``reachType='tube', T=1``
    with a single sublevel set function, samples of shape ``(n, N)`` and a scalar ``theta``.
    """

    _name = "Scenario"
    _stream_dtype = np.float64

    def __init__(self, beta, Delta, levelSetFunction=None, reachType='tube', verbose=True, **kwargs):
        """
        Parameters:
        beta (float): confidence parameter; the guarantee holds with confidence 1 - beta.
        Delta (float): the tube is certified at accuracy 1 - Delta.
        levelSetFunction: a list [g_0, ..., g_{T-1}] (one level per time step, n_theta = T), a single function
                          (one level shared by every time step, n_theta = 1), or None to attach one later with
                          specification().
        reachType (str): 'tube' (give T as a keyword) or 'set' (a tube with T = 1).
        verbose (bool): print progress messages.
        T (int, keyword): number of time steps including k = 0.
        """
        if not (0 < beta < 1 and 0 < Delta < 1):
            raise ValueError("usingScenario needs 0 < beta < 1 and 0 < Delta < 1; "
                             f"got beta = {beta}, Delta = {Delta}")
        self._setup_reach_type(reachType, kwargs)
        self.verbose = verbose
        self.beta = beta
        self.Delta = Delta
        self.info = {}
        self._scores = None
        self.specification(levelSetFunction, verbose=False)

        if self.reachType == 'set':
            self._say("Scenario-----------------------------------------------------------",
                      f"Confidence level for the set (i.e. P(P(g(x) <= \\theta) >= 1-Δ) >= 1-\\beta): 1-β = {1 - self.beta}, 1-Δ = {1 - self.Delta}")
        else:
            self._say("Scenario" + "-" * 94,
                      f"Confidence level for the tube (i.e. P(P(∩_{{k=0}}^{{{self.T - 1}}} {{g_k(x_k) ≤ θ_k}}) ≥ 1-Δ) ≥ 1-β): 1-β = {1 - self.beta}, 1-Δ = {1 - self.Delta}")
        self._say(f"Approach requires {self.samplesRequired()} samples.")
        if self.levelSetFunction is None:
            self._say("Add the sublevel set function by calling \"usingScenario.specification()\", then the samples by calling \"usingScenario.addSamples()\".")
        else:
            self._say("Add samples by calling \"usingScenario.addSamples()\" function.")
        self._say("-----------------------------------------------------------------")

    def specification(self, levelSetFunction, verbose=True):
        """
        Attach (or replace) the sublevel set function(s). The number of decision variables n_theta is T for a list
        (one level per time step) and 1 for a single shared function; the sample requirement follows
        eq:scenarioSamples. Resets theta to the supplied candidate (theta = 0).
        """
        self.levelSetFunction = levelSetFunction
        if _is_list(levelSetFunction):
            if len(levelSetFunction) != self.T:
                raise ValueError(f"expected {self.T} sublevel set functions, got {len(levelSetFunction)}")
            nTheta = self.T
            self.theta = np.zeros(self.T)
        elif levelSetFunction is None:
            nTheta = self.T            # one level per time step unless a single function is attached later
            self.theta = np.zeros(self.T) if self.T > 1 else 0.0
        else:
            nTheta = 1
            self.theta = 0.0
        self.nTheta = nTheta
        # Scores belong to the functions: re-score kept trajectories, otherwise samples must be added again.
        if getattr(self, "samples", None) is not None and levelSetFunction is not None:
            self._scores, self._N = self._score_array(self.samples), self.samples.shape[1]
        else:
            self._scores = None
        self._stream, self.info = None, {}
        numSamples = np.ceil(1 / self.Delta * (np.e / (np.e - 1)) * (np.log(1 / self.beta) + nTheta)).astype(int)
        changed = hasattr(self, 'numSamples') and numSamples != self.numSamples
        self.numSamples = numSamples
        if verbose and self.verbose and levelSetFunction is not None:
            print("-----------------------------------------------------------------")
            print("Specification updated in scenario approach. Please add samples by calling 'usingScenario.addSamples()' function.")
            if changed:
                print(f"The number of decision variables is now {nTheta}; the approach requires {self.numSamples} samples.")
            print("-----------------------------------------------------------------")

    def samplesRequired(self):
        """Number of samples required by the scenario approach (eq:scenarioSamples with n_theta decision variables)."""
        return self.numSamples

    def _keep_trajectories(self, samples):
        self.samples = samples

    def _stream_keep(self, N, rule, Delta_k):
        return 1

    def solveScenario(self):
        """
        The scenario levels (Algorithm alg:scenarioReach): theta_t = max_i g_t(x_t^(i)) for a list of functions, and
        the maximum over all time steps for a single shared function. Returns the absolute levels, independent of
        the current theta.
        """
        self._require_spec()
        self._require_scores()
        levels = tu.select_scenario(self._scores)
        if _is_list(self.levelSetFunction):
            return np.asarray(levels, dtype=float)
        return float(np.max(levels))

    def probability(self):
        """Check whether the current levels contain every sampled trajectory. Prints and returns the verdict."""
        satisfied = bool(np.all(np.asarray(self.solveScenario()) <= np.asarray(self.theta) + 1e-12))
        self._say("Scenario----------------------------------------------------------")
        if satisfied:
            self._say("All sampled trajectories lie within the current levels (max_i g_k(x_k^(i)) <= theta_k at every time step).")
        else:
            self._say("Some sampled trajectory lies outside the current levels.",
                      "Run \"usingScenario.modifySet()\" to select the levels (the sample maxima).")
        self._say("-----------------------------------------------------------------")
        return satisfied

    def modifySet(self, degraded=False):
        """
        Select the scenario levels and set ``theta``. Fewer samples than samplesRequired() raise ValueError unless
        degraded=True, which selects the levels anyway but certifies nothing (certifiedAccuracy() is None).
        Returns theta.
        """
        self._require_spec()
        self._require_scores()
        self._check_count(degraded)
        t0 = time.perf_counter()
        self.theta = self.solveScenario()
        self._warn_unbounded()
        N, N_req = self._N, int(self.samplesRequired())
        self.info = {"method": "scenario", "rule": "max", "beta": self.beta, "Delta": self.Delta, "T": self.T,
                     "N_used": int(N), "N_required": N_req, "degraded": bool(degraded),
                     "m_k": [0] * self.T, "empirical_violation_sum": 0.0,
                     "certified_accuracy": None if N < N_req else 1.0 - self.Delta,
                     "timings": {"selection_s": time.perf_counter() - t0, **self._stream_timings()}}
        self._say("Scenario-----------------------------------------------------------",
                  f"Scenario-based theta is modified. Call '{self.__class__.__name__}.theta' to see values.",
                  "Rerun \"usingScenario.probability()\" to check that every sample lies within the new levels.",
                  "-----------------------------------------------------------------")
        return self.theta

    def certifiedAccuracy(self):
        """Certified accuracy of the tube: 1 - Delta, or None after modifySet(degraded=True) on fewer samples."""
        if "certified_accuracy" in self.info:
            return self.info["certified_accuracy"]
        return 1.0 - self.Delta
