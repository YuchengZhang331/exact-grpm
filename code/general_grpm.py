"""
Tools for the GRP_m of ANY system of conservation laws

        U(V)_t + F(V)_x = 0          <=>          V_t + A(V) V_x = 0      (where V is smooth).

You give the system once, with the three functions A, U, F.  All tools use the same three functions:

    exact(problem, K)          our exact GRP_m solver (grpm_solver.py)             -> Taylor series in t at x = 0
    tt(problem, K)             the TT solver of Toro and Titarev                    -> Taylor series in t at x = 0
    simulate(problem, T)       a simulation on a fine grid (MUSCL-Hancock, HLL flux) -> the solution in space and at x = 0
    compare(problem, T, K)     all three in one call, and a picture of the values at x = 0

Parts:  1 the system and the problem   2 exact solver and TT solver   3 simulation   4 pictures
"""
import numpy as np
import matplotlib.pyplot as plt
from grpm_solver import Series, System as _Box, cauchy_kowalevskaya, solve_grpm, taylor


# =====================================================================================================================
# 1. The system and the problem
# =====================================================================================================================
class System:
    """A system of n equations.
    A(V), U(V), F(V)   the matrix of V_t + A(V) V_x = 0 (a list of rows), the conserved variables, the fluxes
    names              short names of the variables that you give and see, for example ("rho", "u", "p")
    titles             their names in the pictures, for example ("density", "velocity", "pressure")
    to_V, from_V       the change between these variables and V (default: they are the same as V)
    The functions may use + - * /, powers ** and sqrt, exp, log, sin, cos (from grpm_solver.py or numpy).
    Then they work for numbers, arrays and power series."""

    def __init__(self, A, U, F, names, titles=None, to_V=None, from_V=None):
        self.A, self.U, self.F = A, U, F
        self.names, self.titles = tuple(names), tuple(titles or names)
        self.n = len(self.names)
        self.to_V = to_V or (lambda *w: list(w))
        self.from_V = from_V or (lambda *v: list(v))
        self.box = _Box(A, U, F, self.n)                                    # the same system inside grpm_solver.py

    def shown(self, V):
        """The variables that you see, from V.  V[:, ...] are numbers or arrays."""
        out = self.from_V(*V)
        return np.array([np.asarray(w, float) + 0 * np.asarray(V[0], float) for w in out])


def polynomial(**coefficients):
    """Data from coefficients, for example polynomial(h=[2, 0.3], u=[0, -0.5]) means h = 2 + 0.3 x and u = -0.5 x."""
    def value(c, x):
        out = c[-1] + 0 * x
        for a in c[-2::-1]:
            out = out * x + a
        return out
    return lambda x: {name: value(c, x) for name, c in coefficients.items()}


class GRP:
    """A generalized Riemann problem.  left(x) for x < 0 and right(x) for x > 0 return the variables of the system:
    a dictionary {name: value} (for example from polynomial) or a list in the order of system.names."""

    def __init__(self, system, left, right, domain=(-1.0, 1.0)):
        self.system, self.left, self.right, self.domain = system, left, right, domain

    def _list(self, values):
        if isinstance(values, dict):
            missing = [m for m in self.system.names if m not in values]
            if missing:
                raise ValueError(f"The data have no value for {', '.join(missing)}. The names are {self.system.names}.")
            return [values[m] for m in self.system.names]
        return list(values)

    def initial(self, x):
        """The initial condition (variables that you see) at the points x.  Shape [n, len(x)]."""
        x = np.asarray(x, float)
        side = [np.array([np.asarray(w, float) + 0 * x for w in self._list(f(x))]) for f in (self.left, self.right)]
        return np.where(x < 0, side[0], side[1])

    def coefficients(self, K):
        """Taylor coefficients at x = 0 of V on the two sides.  Each [n, K + 1]."""
        return [taylor(lambda x, f=f: self.system.to_V(*self._list(f(x))), K) for f in (self.left, self.right)]


# =====================================================================================================================
# 2. The exact solver and the TT solver
# =====================================================================================================================
class Interface:
    """A Taylor series in time at x = 0:   V(0,t) = V[:, 0] + V[:, 1] t + ... + V[:, K] t^K."""

    def __init__(self, V, system, name, details=None):
        self.V, self.system, self.name, self.details = np.asarray(V, float), system, name, details

    def __call__(self, t, K=None):
        """The variables that you see, at x = 0 at the times t.  K: use only the terms up to t^K."""
        c = self.V if K is None else self.V[:, :K + 1]
        t = np.asarray(t, float)
        return self.system.shown([np.polyval(row[::-1], t) for row in c])


def exact(problem, K, N=24, implementation="B", riemann=None):
    """Our exact GRP_m solver: implementation B (grpm_solver.py), with N + 1 points in each fan.  .details has the waves, the
    states, the regions, the paths of the jumps and the fans, and .details.estimate, the change of the coefficients when the
    computation is repeated with dilated data and, if there are fans, other N (a warning is given if it is large; see solve_grpm).
    implementation = "A": the coefficients of implementation A (grpkit) instead, with a warning if they differ from B's by more
    than 1e-6 (relative); .details.V_B keeps B's.
    riemann: optional, an exact Riemann solver for the system, passed to solve_grpm (for problems its general solver cannot solve)."""
    if implementation not in ("A", "B"):
        raise ValueError('implementation must be "A" or "B"')
    s = problem.system
    sol = solve_grpm(s.A, s.U, s.F, *problem.coefficients(K), K, N=N, riemann=riemann)
    sol.implementation = "B"
    if implementation == "A" and K > 0:
        from grpkit import rp_general, grpm_general
        VA = np.asarray(grpm_general.grpm(rp_general.System(s.n, s.A, s.U, s.F), *problem.coefficients(K + 2), K=K)["V"], float)
        size = np.max(np.abs(np.array(sol.states)), axis=0)[:, None] + 1e-300
        differ = (np.abs((VA - sol.V) / size).max(0) / np.maximum(np.abs(sol.V / size).max(0), 1e-300)).max()
        if differ > 1e-6:
            import warnings
            warnings.warn(f"Implementations A and B differ by {differ:.0e} (relative).", stacklevel=2)
        sol.V_B, sol.V, sol.implementation = sol.V, VA, "A"
    return Interface(sol.V, s, "exact", sol)


def _series_rows(values, K):
    """A list of series or numbers -> array [component, power]."""
    return np.array([v.c if isinstance(v, Series) else np.r_[float(v), np.zeros(K)] for v in values])


def tt(problem, K):
    """The TT solver of Toro and Titarev, as in Castro & Toro (2008), for any system.
    Step 1: the Riemann problem of the two values at x = 0.  Its state at x = 0 is V_0.
    Step 2: for each j = 1 .. K, a LINEAR Riemann problem for the coefficients of x^j of the conserved variables, with the
            matrix dF/dU at V_0.  At x = 0 it takes the families with a positive speed from the left side, the others from
            the right side.
    Step 3: change these coefficients in x into coefficients in t (Cauchy-Kowalevskaya)."""
    s, S, n = problem.system, problem.system.box, problem.system.n
    VL, VR = problem.coefficients(K)
    V0 = solve_grpm(s.A, s.U, s.F, VL[:, :1], VR[:, :1], 0).V[:, 0]           # step 1
    QL, QR = (_series_rows(s.U([Series(r) for r in side]), K) for side in (VL, VR))

    lam, R, L = S.eig(V0)                                                       # step 2
    dU = S.jacobian(S.U, V0)
    R, L = dU @ R, L @ np.linalg.inv(dU)                                        # eigenvectors of dF/dU = U_V A U_V^-1
    from_left = np.where(np.abs(lam) < 1e-9 * np.abs(lam).max(), 0.5, lam > 0)
    Q = np.zeros((n, K + 1))
    Q[:, 0] = S.numbers(S.U, V0)
    for j in range(1, K + 1):
        Q[:, j] = R @ (from_left * (L @ QL[:, j]) + (1 - from_left) * (L @ QR[:, j]))

    V = [Series(np.r_[v, np.zeros(K)]) for v in V0]                             # V as a series in x from U(V) = Q:
    inverse = np.linalg.inv(dU)                                                 # each step gives one more correct power
    for _ in range(K + 1):
        r = Q - _series_rows(s.U(V), K)
        V = [v + Series(inverse[a] @ r) for a, v in enumerate(V)]
    c = np.zeros((n, K + 1, K + 1))                                             # step 3: V = sum c[:, p, q] x^p t^q
    c[:, :, 0] = [v.c for v in V]
    for j in range(1, K + 1):
        cauchy_kowalevskaya(S, c, j)
    return Interface(c[:, 0, :], s, "TT")


def crossing_time(solution):
    """First time at which a wave edge comes back to x = 0, from the paths that the exact solver calculated (inf: never).
    After this time, x = 0 is in another region, and the series for x = 0 is not the solution any more."""
    s = solution.details
    paths = list(s.paths.values()) + [fan.xi[:, i] for fan in s.fans.values() for i in (0, -1)]
    first = np.inf
    for path in paths:                                                      # X(t) / t = path[0] + path[1] t + ...
        path = np.trim_zeros(np.asarray(path)[::-1], "f")
        if len(path) < 2:
            continue
        roots = np.roots(path)
        real = roots.real[(np.abs(roots.imag) < 1e-9 * np.abs(roots)) & (roots.real > 0)]
        first = min([first, *real])
    trusted = s.radius() if s.V.shape[1] > 4 else np.inf
    return first if first < trusted else np.inf


def exact_field(solution, x, t):
    """The exact solver also knows the solution AROUND x = 0: polynomials in the regions, and the fans between them.
    Returns the variables that you see at the points x, at ONE time t > 0.  Good only near x = 0 and for small t."""
    s = solution.details
    n, K = s.V.shape[0], s.V.shape[1] - 1
    power = t ** np.arange(K + 1)
    edges = []                                                          # left and right edge of each wave at the time t
    for k in range(n):
        if k in s.paths:
            edges.append((t * power @ s.paths[k],) * 2)
        else:
            X = t * power @ s.fans[k].xi
            edges.append((X[0], X[-1]))
    V = np.zeros((n, len(x)))
    for r in range(n + 1):
        left, right = edges[r - 1][1] if r else -np.inf, edges[r][0] if r < n else np.inf
        m = (x >= left) & (x <= right)
        in_x = s.regions[r] @ power                                     # coefficients of x^p at the time t
        V[:, m] = [np.polyval(row[::-1], x[m]) for row in in_x]
    for k, fan in s.fans.items():
        m = (x > edges[k][0]) & (x < edges[k][1])
        nodes = (2 * fan.alpha - fan.alpha[0] - fan.alpha[-1]) / (fan.alpha[-1] - fan.alpha[0])
        y = np.linspace(-1, 1, 200)
        fine = lambda v: np.polynomial.chebyshev.chebval(y, np.polynomial.chebyshev.chebfit(nodes, v, len(v) - 1))
        X = fine(t * power @ fan.xi)
        V[:, m] = [np.interp(x[m], X, fine(power @ fan.V[c])) for c in range(n)]
    with np.errstate(divide="ignore", invalid="ignore"):
        return solution.system.shown(V)


# =====================================================================================================================
# 3. Simulation: MUSCL-Hancock with the HLL flux
# =====================================================================================================================
class Run:
    """Result of a simulation.
    t, W               all time steps, and the variables at x = 0 at these times (see value_at_face)
    x, times, fields   the cell centres, the times of the pictures, and the pictures [picture, variable, cell]"""

    def __init__(self, t, W, x, times, fields):
        self.t, self.W, self.x, self.times, self.fields = t, W, x, times, fields

    def __call__(self, t):
        return np.array([np.interp(t, self.t, w) for w in self.W])


def _eigenvalues(M):
    """Eigenvalues of many real matrices M[..., n, n].  For n = 2 and n = 3 from formulas (fast); a complex pair gives nan."""
    n = M.shape[-1]
    with np.errstate(all="ignore"):
        if n == 1:
            return M[..., 0]
        if n == 2:
            half, det = 0.5 * (M[..., 0, 0] + M[..., 1, 1]), M[..., 0, 0] * M[..., 1, 1] - M[..., 0, 1] * M[..., 1, 0]
            root = np.sqrt(half**2 - det)                                    # nan if the eigenvalues are complex
            return np.stack([half - root, half + root], -1)
        if n == 3:                                                           # lambda^3 + a lambda^2 + b lambda + c = 0
            m = lambda i, j: M[..., i, j]
            a = -(m(0, 0) + m(1, 1) + m(2, 2))
            b = m(0, 0) * m(1, 1) - m(0, 1) * m(1, 0) + m(0, 0) * m(2, 2) - m(0, 2) * m(2, 0) + m(1, 1) * m(2, 2) - m(1, 2) * m(2, 1)
            c = -(m(0, 0) * (m(1, 1) * m(2, 2) - m(1, 2) * m(2, 1)) - m(0, 1) * (m(1, 0) * m(2, 2) - m(1, 2) * m(2, 0))
                  + m(0, 2) * (m(1, 0) * m(2, 1) - m(1, 1) * m(2, 0)))
            p, q = b - a * a / 3, 2 * a**3 / 27 - a * b / 3 + c                # y^3 + p y + q = 0 with lambda = y - a / 3
            scale = (a * a / 9 + np.abs(b) / 3 + 1e-300)
            real = 4 * p**3 + 27 * q**2 <= 1e-10 * scale**3                   # three real roots
            r = np.sqrt(np.maximum(-p / 3, 0))
            angle = np.arccos(np.clip(np.where(r > 0, -q / (2 * r**3 + 1e-300), 0), -1, 1)) / 3
            y = 2 * r[..., None] * np.cos(angle[..., None] - 2 * np.pi * np.arange(3) / 3)
            return np.where(real[..., None], np.sort(y, -1) - a[..., None] / 3, np.nan)
    lam = np.linalg.eigvals(M)
    return np.where(np.abs(lam.imag) <= 1e-9 * (1 + np.abs(lam.real)), lam.real, np.nan)


def _speeds(S, V):
    """Smallest and largest eigenvalue of A(V) in each cell."""
    lam = _eigenvalues(np.moveaxis(S.numbers(S.A, V), (0, 1), (-2, -1)))
    if not np.all(np.isfinite(lam)):
        raise FloatingPointError("The simulation reached a state that is not hyperbolic (for example a negative depth or pressure).")
    return lam.min(-1), lam.max(-1)


def _hyperbolic(S, V):
    """True in the cells where A(V) has real eigenvalues (for example: depth, density and pressure are positive)."""
    with np.errstate(all="ignore"):
        lam = _eigenvalues(np.nan_to_num(np.moveaxis(S.numbers(S.A, V), (0, 1), (-2, -1)), nan=np.inf))
    return np.all(np.isfinite(lam), axis=-1) & np.all(np.isfinite(V), axis=0)


def _V_from_U(S, Q, V):
    """V from the conserved variables Q, by Newton's method that starts at V (the values of the last time step).
    A step is halved in the cells where it does not make the error smaller, or where it leaves the hyperbolic states (a
    full step can jump too far, for example to a negative 1/density, in the first time steps after a jump)."""
    n = len(V)
    error = lambda V: np.abs(S.numbers(S.U, V) - Q).max(0) / (np.abs(Q).max(0) + 1e-300)         # relative, in each cell
    e = error(V)
    for _ in range(60):
        todo = e > 1e-13
        if not todo.any():
            break
        J = np.array([S.derivative(S.U, V, np.multiply.outer(c, np.ones(V.shape[1]))) for c in np.eye(n)])
        r = S.numbers(S.U, V) - Q
        dV = np.linalg.solve(J.transpose(2, 1, 0), r.T[..., None])[..., 0].T      # J[b, a, cell] = dU_a / dV_b
        big = np.abs(dV).max(0) > 0.05 * (np.abs(V).max(0) + 1e-300)              # only big steps can leave the states
        step = np.ones(V.shape[1])
        for _ in range(40):
            with np.errstate(all="ignore"):
                new = V - step * dV
                e_new = error(new)
                worse = ~(e_new < e)                                             # also true for nan
                if big.any():
                    worse[big] |= ~_hyperbolic(S, new[:, big])
            worse &= todo
            if not worse.any():
                break
            step[worse] *= 0.5
        V, e = np.where(todo, new, V), np.where(todo, e_new, e)
        if np.all(np.abs(step * dV)[:, todo] <= 1e-15 * np.abs(V).max(1)[:, None]):
            break                                                            # round-off is reached
    if not np.all(e < 1e-8):
        raise FloatingPointError(f"V could not be found from the conserved variables in {np.sum(~(e < 1e-8))} cells.")
    return V


def simulate(problem, T, cells=4000, pictures=0, cfl=0.8, boundary=None):
    """MUSCL-Hancock for V with the monotonised central limiter, and the HLL flux with Davis' wave speeds.
    Only A, U and F are used.  x = 0 is a face of the grid.
    pictures   number of pictures of the solution in space, at equal times 0 .. T 
    boundary   optional: boundary(x, t) returns the variables outside the domain.  Default: open ends (the last cell is repeated)."""
    s, S, n = problem.system, problem.system.box, problem.system.n
    a, b = problem.domain
    dx = (b - a) / cells
    middle = int(round(-a / dx))
    if not 0 < middle < cells or abs(a + middle * dx) > 1e-9 * dx:
        raise ValueError("x = 0 must be a face of the grid: use a symmetric domain and an even number of cells.")
    x = a + (np.arange(cells) + 0.5) * dx
    ghost_x = np.r_[a - 1.5 * dx, a - 0.5 * dx, b + 0.5 * dx, b + 1.5 * dx]
    as_V = lambda shown: np.array([np.asarray(v, float) + 0 * shown[0] for v in s.to_V(*shown)])
    V = as_V(problem.initial(x))
    Q = S.numbers(S.U, V)
    limiter = lambda d1, d2: 0.5 * (np.sign(d1) + np.sign(d2)) * np.minimum(np.minimum(2 * np.abs(d1), 2 * np.abs(d2)), 0.5 * np.abs(d1 + d2))
    t, history, fields, times = 0.0, [], [], []
    wanted = np.linspace(0, T, pictures) if pictures else []
    while True:
        if boundary is None:
            G = np.hstack([V[:, :1], V[:, :1], V, V[:, -1:], V[:, -1:]])
        else:
            outside = as_V(np.array([np.asarray(w, float) + 0 * ghost_x for w in boundary(ghost_x, t)]))
            G = np.hstack([outside[:, :2], V, outside[:, 2:]])
        d = G[:, 1:] - G[:, :-1]
        slope = limiter(d[:, :-1], d[:, 1:])                                 # cells 0 .. cells + 1 of G[:, 1:-1]
        C = G[:, 1:-1]
        history.append((t, C[:, middle] + 0.5 * slope[:, middle], C[:, middle + 1] - 0.5 * slope[:, middle + 1]))   # the two values at x = 0
        if len(fields) < len(wanted) and t >= wanted[len(fields)] - 1e-12 * T:
            fields.append(s.shown(V))
            times.append(t)
        if t >= T * (1 - 1e-12):
            break
        lo, hi = _speeds(S, V)
        dt = min(cfl * dx / max(np.abs(lo).max(), np.abs(hi).max()), T - t)
        if len(fields) < len(wanted):
            dt = min(dt, max(wanted[len(fields)] - t, 1e-9 * T))
        half = -0.5 * dt / dx * np.einsum("abk,bk->ak", S.numbers(S.A, C), slope)      # V_t = -A V_x, half a time step
        right_end, left_end = C + 0.5 * slope + half, C - 0.5 * slope + half
        Vl, Vr = right_end[:, :-1], left_end[:, 1:]                            # the two states at each face
        (lo_l, hi_l), (lo_r, hi_r) = _speeds(S, Vl), _speeds(S, Vr)
        sl, sr = np.minimum(lo_l, lo_r), np.maximum(hi_l, hi_r)              # Davis
        Ul, Ur, Fl, Fr = S.numbers(S.U, Vl), S.numbers(S.U, Vr), S.numbers(S.F, Vl), S.numbers(S.F, Vr)
        hll = (sr * Fl - sl * Fr + sl * sr * (Ur - Ul)) / np.where(sr > sl, sr - sl, 1.0)
        flux = np.where(sl >= 0, Fl, np.where(sr <= 0, Fr, hll))
        Q = Q - dt / dx * (flux[:, 1:] - flux[:, :-1])
        V = _V_from_U(S, Q, V)
        t += dt
    t = np.array([h[0] for h in history])
    W = value_at_face(s, np.array([h[1] for h in history]).T, np.array([h[2] for h in history]).T)
    return Run(t, s.shown(W), x, np.array(times), np.array(fields))


def value_at_face(system, Vl, Vr, big=1e-2):
    """The value at x = 0 of the simulation: the solution at x / t = 0 of the Riemann problem between the two values Vl, Vr
    at the face x = 0 (from the reconstruction in the two cells next to it).  Vl, Vr: [n, times].
    At t = 0 this is exact.  Later, in smooth flow, it is the same as the mean of the two cells.
    The exact Riemann solver (grpm_solver.py) is used where the two values differ by more than big (relative); elsewhere
    the linearised Riemann solution, whose error is of the order of the square of this difference."""
    S = system.box
    lam, R, L = S.eig(0.5 * (Vl + Vr))                                      # linearised: eigenvectors at the mean state
    alpha = np.einsum("mij,jm->mi", L, Vr - Vl)
    from_right = np.where(lam < 0, 1.0, np.where(lam > 0, 0.0, 0.5))       # families with a negative speed pass x = 0
    W = Vl + np.einsum("mij,mj->im", R, from_right * alpha)
    jump = np.max(np.abs(Vr - Vl) / (np.abs(Vl) + np.abs(Vr) + 1e-300), axis=0)
    failed = []
    for m in np.flatnonzero(jump > big):
        try:
            W[:, m] = solve_grpm(system.A, system.U, system.F, Vl[:, m:m + 1], Vr[:, m:m + 1], 0).V[:, 0]
        except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError) as error:
            failed.append(str(error))                                       # for example: x = 0 exactly on a wave edge
    if failed:
        import warnings
        warnings.warn(f"value_at_face: the Riemann problem was not solved at {len(failed)} of {np.sum(jump > big)} times "
                      f"(first reason: {failed[0]}); the linearised solution is used there.", stacklevel=2)
    return W


# =====================================================================================================================
# 4. Pictures
# =====================================================================================================================
STYLE = {"exact": dict(color="#e0641f", ls="-", lw=2),
         "TT": dict(color="#257de0", ls=(0, (5, 2)), lw=2),
         "exact solution": dict(color="#111111", ls=(0, (1, 1.6)), lw=1.8),
         "formula": dict(color="#111111", ls=(0, (1, 1.6)), lw=1.8),
         "formula, 2 terms": dict(color="#a0a0a0", ls=(0, (1, 1.6)), lw=2.2),
         "formula, 3 terms": dict(color="#111111", ls=(0, (1, 1.6)), lw=1.8)}
GREY, DARK, LIGHT = "#8a8a8a", "#333333", "#c4c4c4"


def _style(name):
    return STYLE.get(name, dict(color="#00a37a", ls="-.", lw=2))


def _range(run, i, T):
    """Smallest and largest value of the simulation at x = 0 for t >= T / 10.  The first time steps are left out: there a
    wave can still be within a few cells of x = 0, and the scheme smears it over these cells."""
    late = run.t >= T / 10
    return np.nanmin(run.W[i][late]), np.nanmax(run.W[i][late])


def plot_interface(run, solutions, T, titles):
    """The variables at x = 0 as functions of time: the simulation (grey) and the solvers (lines)."""
    t = np.linspace(0, T, 400)
    fig, axes = plt.subplots(1, len(titles), figsize=(3.7 * len(titles), 3.2))
    pick = np.unique(np.linspace(0, len(run.t) - 1, 25).astype(int))
    for i, (ax, name) in enumerate(zip(axes, titles)):
        ax.plot(run.t, run.W[i], color=LIGHT, lw=4, label="simulation")
        ax.plot(run.t[pick], run.W[i][pick], "o", ms=3.5, mfc="white", mec=DARK, mew=0.9)
        for sol in solutions:
            ax.plot(t, sol(t)[i], label=sol.name, **_style(sol.name))
        ax.set(title=f"{name} at x = 0", xlabel="t")
        lo, hi = _range(run, i, T)
        ax.set_ylim(lo - 0.35 * (hi - lo + 1e-9 * abs(hi)), hi + 0.35 * (hi - lo + 1e-9 * abs(hi)))
    axes[0].legend()
    fig.tight_layout()


def compare(problem, T, K=6, cells=4000, pictures=0, truth=None, boundary=None):
    """Everything in one call: the exact solver, the TT solver and a simulation, and a picture of the values at x = 0.
    truth: optional, the known solution at x = 0: truth(t) returns the variables, truth.name is its label.  Returns the exact solution, the TT solution and the simulation.
    A solver that cannot treat the problem gives None."""
    run, results = simulate(problem, T, cells, pictures, boundary=boundary), []
    for name, solver in (("exact", exact), ("TT", tt)):
        try:
            results.append(solver(problem, K))
        except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError) as message:
            results.append(None)
            print(f"{name} stopped: {message}")
    ex, approx = results
    if ex:
        print("waves: " + ", ".join(w[0] for w in ex.details.waves) + f";  x = 0 is in: {ex.details.where}")
        if crossing_time(ex) < T:
            print(f"Warning: a wave comes back to x = 0 at about t = {crossing_time(ex):.3g}. After this time, the series at x = 0 is wrong.")
        if K >= 4 and ex.details.radius() < T:
            print(f"Warning: the series converges only until about t = {ex.details.radius():.3g}.")
    solutions = [r for r in results if r]
    titles = problem.system.titles
    late = run.t > T / 4
    size = np.maximum(np.abs(run.W[:, late]).max(1), 1e-12)
    if truth is not None:
        t = np.linspace(T / 4, T, 301)
        print(f"largest distance from the {truth.name} for T/4 <= t <= T, relative: " + "   ".join(f"{m:>10s}" for m in titles))
        for name, values in [(r.name, r(t)) for r in solutions] + [("simulation", run(t))]:
            d = np.abs(values - truth(t)).max(1) / size
            print(f"{name:>56s}    " + "   ".join(f"{v:10.1e}" for v in d))
    else:
        print("mean distance from the simulation for t > T/4, relative:   " + "   ".join(f"{m:>10s}" for m in titles))
        for r in solutions:
            d = np.abs(r(run.t[late]) - run.W[:, late]).mean(1) / size
            print(f"{r.name:>56s}    " + "   ".join(f"{v:10.1e}" for v in d))
    if solutions or truth is not None:
        plot_interface(run, solutions + ([truth] if truth is not None else []), T, titles)
    return ex, approx, run
