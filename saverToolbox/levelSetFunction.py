import numpy as np
import cvxpy as cp
from scipy.linalg import solve_triangular
from scipy.special import gamma as _gamma


def unit_ball_volume(n):
    """Volume of the unit 2-norm ball in R^n, V_n = pi^{n/2} / Gamma(n/2 + 1) (eq:vol_l2)."""
    return np.pi ** (n / 2.0) / _gamma(n / 2.0 + 1.0)


class norm:
    def __init__(self,center, fixed_zero_radius,norm=2):
        """
        Level set function of a p-norm ball:

            g(x) = ||x - c||_p - r - zero_radius,

        so that {g <= theta} = { x : ||x - c||_p <= r + theta } is the ball of radius r + theta and
        ``theta`` is a radius offset (``theta = 0`` is the supplied ball). For p = 2 this is the
        exact signed distance to the ball.

        Parameters:
            center (np.ndarray): center c, shape (n,).
            fixed_zero_radius (float): radius r at which g = 0 for zero_radius = 0.
            norm (float, optional): p of the p-norm, e.g. 1, 2 or ``np.inf`` (default 2).
        """
        
        self.center = center
        self.norm = norm
        self.fixed_zero_radius = fixed_zero_radius

    def reviseCenter(self, center):
        """
        Update the center attribute of the norm.
        Parameters:
        center (np.ndarray): The new center coordinates to be assigned to the object.
        """

        self.center = center

    def eval(self, point, zero_radius):
        """
        Evaluate the level set function ||x - c||_p - r - zero_radius.
        Parameters:
        point (np.ndarray): Points of shape (n, N) -- state dimension first, one column per point.
        zero_radius (float): Additional radius offset to subtract.
        Returns:
        np.ndarray: shape (N,); negative inside the ball of radius r + zero_radius, positive outside.
        """
        point = np.asarray(point, dtype=float)
        return (np.linalg.vector_norm(point - self.center.reshape((-1, 1)), axis=0, ord=self.norm)
                - self.fixed_zero_radius - zero_radius)

    def bbox(self, theta=0.0):
        """Axis-aligned bounding box (lo, hi) of the sublevel set {eval <= theta}."""
        R = max(self.fixed_zero_radius + theta, 0.0)
        c = np.asarray(self.center, dtype=float)
        return c - R, c + R

    def volume(self, theta=0.0):
        """Closed-form volume V_n (r + theta)^n of {eval <= theta}; 2-norm only (eq:vol_l2)."""
        if self.norm != 2:
            raise NotImplementedError("closed-form volume implemented for the 2-norm only")
        n = np.asarray(self.center).size
        R = max(self.fixed_zero_radius + theta, 0.0)
        return unit_ball_volume(n) * R ** n
    
class ellipse:
    def __init__(self, center, weightMatrix, fixed_zero_radius):
        """
        Level set function of an ellipsoid in radial form:

            g(x) = sqrt( (x-c)^T W^{-1} (x-c) ) - r - zero_radius,

        so that {g <= theta} = { x : (x-c)^T W^{-1} (x-c) <= (r+theta)^2 } and ``theta`` is a
        radius offset with the same meaning as for ``norm`` (W = I recovers the 2-norm ball).

        Parameters:
            center (np.ndarray): centre c, shape (n,).
            weightMatrix (np.ndarray): symmetric positive definite W, shape (n, n).
            fixed_zero_radius (float): radius r at which g = 0 for zero_radius = 0.
        """
        self.fixed_zero_radius = float(fixed_zero_radius)
        self.revise(center, weightMatrix)

    def _set_weight(self, weightMatrix):
        W = np.asarray(weightMatrix, dtype=float)
        if W.ndim != 2 or W.shape[0] != W.shape[1]:
            raise ValueError("weightMatrix must be square")
        W = 0.5 * (W + W.T)
        self.weightMatrix = W
        # Cholesky factor, computed once, for a stable radial evaluation.
        self._chol_lower = np.linalg.cholesky(W)  # W = L L^T  ->  dx^T W^{-1} dx = ||L^{-1} dx||^2
        self._logdet = 2.0 * np.sum(np.log(np.diag(self._chol_lower)))

    def revise(self, center, weightMatrix):
        self.center = np.asarray(center, dtype=float)
        self._set_weight(weightMatrix)

    def reviseCenter(self, center):
        self.center = np.asarray(center, dtype=float)

    def eval(self, point, zero_radius):
        """
        Evaluate the radial ellipsoid level set function.
        Parameters:
            point (np.ndarray): Points of shape (n, N).
            zero_radius (float): Additional radius offset to subtract.
        Returns:
            np.ndarray: shape (N,).
        """
        point = np.asarray(point, dtype=float)
        dx = point - self.center.reshape((-1, 1))
        y = solve_triangular(self._chol_lower, dx, lower=True, check_finite=False)
        mahal = np.sqrt(np.maximum(np.sum(y * y, axis=0), 0.0))
        return mahal - self.fixed_zero_radius - zero_radius

    def bbox(self, theta=0.0):
        """Axis-aligned bounding box of {eval <= theta}: c +- (r+theta) sqrt(diag W)."""
        R = max(self.fixed_zero_radius + theta, 0.0)
        half = R * np.sqrt(np.diag(self.weightMatrix))
        return self.center - half, self.center + half

    def volume(self, theta=0.0):
        """Closed-form volume V_n sqrt(det W) (r + theta)^n of {eval <= theta}."""
        n = self.center.size
        R = max(self.fixed_zero_radius + theta, 0.0)
        return unit_ball_volume(n) * np.exp(0.5 * self._logdet) * R ** n


class interval:
    def __init__(self, a, b):
        """
        Initializes the level set function for an axis-aligned interval (hyperrectangle).

        The level set function is:
            l(x) = max_i( |x_i - (a_i+b_i)/2| - (b_i-a_i)/2 ) - zero_radius

        Negative inside [a, b], zero on the boundary, positive outside.

        The sublevel set {l <= theta} is [a, b] with every half-width grown by ``theta`` (square
        corners), so ``theta = 0`` is the supplied interval. ``ScaledBox`` scales by 1 + ``theta``
        instead.

        Parameters:
            a (np.ndarray): Lower bounds of the interval (shape (n,)).
            b (np.ndarray): Upper bounds of the interval (shape (n,)).
        """
        self.a = np.asarray(a, dtype=float)
        self.b = np.asarray(b, dtype=float)
        self.center = (self.a + self.b) / 2.0
        self.half_extents = (self.b - self.a) / 2.0

    def reviseCenter(self, center):
        self.center = np.asarray(center, dtype=float)
        self.a = self.center - self.half_extents
        self.b = self.center + self.half_extents

    def eval(self, point, zero_radius):
        """
        Evaluate the interval level set function.

        Parameters:
            point (np.ndarray): Points of shape (n, n_points).
            zero_radius (float): Additional radius to subtract (expands the interval).
        Returns:
            np.ndarray: The level set value for each point (shape (n_points,)).
        """
        # |x_i - c_i| - h_i for each component, then max over components
        point = np.asarray(point, dtype=float)
        d = np.abs(point - self.center.reshape((-1, 1))) - self.half_extents.reshape((-1, 1))
        return np.max(d, axis=0) - zero_radius

    def bbox(self, theta=0.0):
        """Axis-aligned bounding box of {eval <= theta} = the box itself grown by theta."""
        half = np.maximum(self.half_extents + theta, 0.0)
        return self.center - half, self.center + half

    def volume(self, theta=0.0):
        """Closed-form volume prod_i 2 max(h_i + theta, 0) of {eval <= theta}."""
        return float(np.prod(2.0 * np.maximum(self.half_extents + theta, 0.0)))


class unionOfBalls:
    def __init__(self, centers, radius, norm=2):
        """
        Level set function of a union of J norm balls with a common radius (non-convex):

            g(x) = min_j ( ||x - c_j||_p - r ) - zero_radius,

        whose sublevel set {g <= theta} is the union of the balls B(c_j, r + theta).

        Parameters:
            centers (np.ndarray): shape (J, n).
            radius (float): common radius r.
            norm (int): p of the p-norm (default 2).
        """
        self.centers = np.atleast_2d(np.asarray(centers, dtype=float))
        self.fixed_zero_radius = float(radius)
        self.norm = norm

    @property
    def J(self):
        return self.centers.shape[0]

    @property
    def center(self):
        """Centroid of the centres (plotting only; the set is not a ball about it)."""
        return self.centers.mean(axis=0)

    def reviseCenters(self, centers):
        self.centers = np.atleast_2d(np.asarray(centers, dtype=float))

    def eval(self, point, zero_radius):
        """
        Parameters:
            point (np.ndarray): Points of shape (n, N).
            zero_radius (float): Additional radius offset to subtract.
        Returns:
            np.ndarray: shape (N,).
        """
        point = np.asarray(point, dtype=float)
        # (J, n, N) differences -> (J, N) norms -> min over J
        dx = point[None, :, :] - self.centers[:, :, None]
        dist = np.linalg.vector_norm(dx, axis=1, ord=self.norm)
        return np.min(dist, axis=0) - self.fixed_zero_radius - zero_radius

    def bbox(self, theta=0.0):
        """Axis-aligned bounding box of the union: envelope of the individual ball boxes."""
        R = max(self.fixed_zero_radius + theta, 0.0)
        return self.centers.min(axis=0) - R, self.centers.max(axis=0) + R

    def volume(self, theta=0.0):
        raise NotImplementedError("unionOfBalls has no closed-form volume; use tubeUtils.mc_volume")


class ScaledBox:
    def __init__(self, center, half_extents):
        """
        Level set function of an axis-aligned box that ``theta`` scales rather than pads:

            g(x) = max_i |x_i - c_i| / rho_i - 1 - zero_radius,

        so theta = 0 is the supplied box and {g <= theta} is the box scaled by (1 + theta) about c.
        Every corner of the supplied box evaluates to exactly 0.

        Parameters:
            center (np.ndarray): c, shape (n,).
            half_extents (np.ndarray): rho > 0, shape (n,).
        """
        self.center = np.asarray(center, dtype=float)
        self.half_extents = np.asarray(half_extents, dtype=float)
        if np.any(self.half_extents <= 0):
            raise ValueError("half_extents must be strictly positive")

    def reviseCenter(self, center):
        self.center = np.asarray(center, dtype=float)

    def eval(self, point, zero_radius):
        """
        Parameters:
            point (np.ndarray): Points of shape (n, N).
            zero_radius (float): Additional offset to subtract.
        Returns:
            np.ndarray: shape (N,).
        """
        point = np.asarray(point, dtype=float)
        d = np.abs(point - self.center.reshape((-1, 1))) / self.half_extents.reshape((-1, 1))
        return np.max(d, axis=0) - 1.0 - zero_radius

    def bbox(self, theta=0.0):
        half = self.half_extents * max(1.0 + theta, 0.0)
        return self.center - half, self.center + half

    def volume(self, theta=0.0):
        """Closed-form volume prod_i (2 rho_i) max(1 + theta, 0)^n of {eval <= theta}."""
        n = self.center.size
        return float(np.prod(2.0 * self.half_extents) * max(1.0 + theta, 0.0) ** n)


class polytope:
    def __init__(self,W,B):
        """
        Level set function of the polytope P = { x : w_i^T x + b_i >= 0 for all i }, its exact
        Euclidean signed distance:

            g(x) = -min_i (w_i^T x + b_i) / ||w_i||_2 - zero_radius    for x in P,
            g(x) = dist_2(x, P) - zero_radius                          for x outside P,

        negative inside, zero on the boundary, positive outside (each outside point costs one
        quadratic program). The sublevel set {g <= theta} is P grown by Euclidean distance
        ``theta``; ``theta = 0`` is the supplied polytope.

        Parameters:
            W (numpy.ndarray): halfspace normals, one row w_i^T per halfspace, shape (m, n); the A
                of the standard form A x <= b is -W.
            B (numpy.ndarray): halfspace offsets b_i, shape (m,).
        """

        self.W = W
        self.B = B

    def reviseCenter(self,W,B):
        """
        Update the weight matrix and bias vector of the polytope.
        Parameters:
            W (numpy.ndarray): halfspace normals, one row w_i^T per halfspace, shape (m, n).
            B (numpy.ndarray): halfspace offsets b_i, shape (m,).
        """
        self.W = W
        self.B = B

    def eval(self, point, zero_radius):
        """
        Signed distance of each point to the polytope {x : w_i^T x + b_i >= 0 for all i}.
        Parameters:
            point (np.ndarray): Points of shape (n, N) -- one column per point, as for the other classes.
            zero_radius (float): Additional offset to subtract.
        Returns:
            np.ndarray: shape (N,); negative inside, positive outside.
        """
        point = np.asarray(point, dtype=float)
        if point.ndim == 1:
            point = point[:, None]
        return np.array([self.signed_distance_function(x, self.W, self.B) for x in point.T]) - zero_radius
    
    def generate_A_b(self,W,B):
        """
        Generate the matrix A and vector b from the list of halfspaces defined by
        w_i^T x + b_i >= 0 for each halfspace.
        
        Parameters:
            W (numpy.ndarray): Rows of w_i^T.
            B (numpy.ndarray): array of b_i.
        Returns: 
        A (np.ndarray): A matrix for the polytope defined by halfspaces.
        b (np.ndarray): b vector for the polytope defined by halfspaces.
        """
        # Initialize lists to store A and b
        A = []
        b = []
        
        # Iterate over the list of halfspaces
        for w, b_i in zip(W,B):
            # Convert w_i^T x + b_i >= 0 into standard form -w_i^T x <= b_i
            A.append(-np.array(w))
            b.append(b_i)
        
        # Convert lists to numpy arrays
        A = np.array(A)
        b = np.array(b)
        
        return A, b


    def signed_distance_function(self,s, w_list, b_list):
        """
        Computes the signed distance of point s to the intersection of half-spaces
        defined by w_i and b_i for each half-space, as per the given function.

        Parameters:
        s (np.array): The point whose signed distance we want to compute.
        w_list (list of np.array): List of normal vectors defining the half-spaces.
        b_list (list of float): List of offsets defining the half-spaces.

        Returns:
        float: The signed distance to the intersection of the half-spaces.
        """

        # Compute the signed distance for each half-space
        with np.errstate(invalid="ignore"):
            distances = [(np.dot(w, s) + b) / np.linalg.norm(w) for w, b in zip(w_list, b_list)]
        
        # Check if the point is inside the intersection (all distances are non-negative)
        if all(d >= 0 for d in distances):
            # Inside: Return the minimum distance:
            return -1*min(distances)
        elif not np.all(np.isfinite(s)):
            # Outside and diverged to NaN or infinity: there is no finite distance to solve for
            return np.inf
        else:
            # Outside: Return the minimum distance via cvxpy:
            A,b =  self.generate_A_b(w_list,b_list)
            x = cp.Variable(A.shape[1])
            x0 = np.array(s)
            objective = cp.Minimize(cp.sum_squares(x - x0))
            constraints = [A @ x <= b]
            problem = cp.Problem(objective, constraints)
            problem.solve()
            x_star = x.value
            distance = np.linalg.norm(x_star - x0)
            return distance
        


