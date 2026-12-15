"""
Exact solution of a generalized Riemann problem (GRP_m) at the interface x = 0, for any order K and for general systems

        U(V)_t + F(V)_x = 0          <=>          V_t + A(V) V_x = 0      (smooth parts).

How to use it
-------------
    from grpm_solver import solve_grpm, taylor

    def A(V): ...          # n x n matrix as a list of rows
    def U(V): ...          # list of the n conserved variables
    def F(V): ...          # list of the n fluxes
    sol = solve_grpm(A, U, F, left, right, K=8)

    sol.V                  # Taylor coefficients: V(0,t) = V[:, 0] + V[:, 1] t + ... + V[:, K] t^K
    sol(t)                 # V(0,t) for an array of times t

  * A, U and F may use + - * /, real powers x**r, and the functions np.sqrt, np.exp, np.log, np.sin, np.cos.
    Then they work for numbers and for power series without a change.
  * left[c, i] and right[c, i] are the coefficients of x^i of component c on each side (a 1-D array is a constant state).
    taylor(f, K) calculates them from a function f.

Assumptions: the eigenvalues of A are real and different; each family is genuinely nonlinear or linearly degenerate; there is
no vacuum; the solution has the same waves as its Riemann problem; no wave has (almost) zero strength and no fan is narrow
(below 1e-4 of the distance to the other characteristic speeds); x = 0 is not on a wave edge at t = 0.  The results do not
depend on the units of the variables (the whole problem is solved in scaled variables).

The fans are discretised by Chebyshev collocation with N + 1 points. Round-off grows with N and with the order, most if x = 0 lies
inside a fan: sol.estimate is the change of the coefficients when the orders are repeated with the data dilated and, if there
are fans, with N - 8 and N + 8 points; a warning is given if it is large.

The file has seven parts: 1 power series, 2 the system, 3 the Riemann problem (order 0), 4 regions, 5 fans,
6 the linear equations of order j, 7 the main function.  Equation numbers refer to the paper (paper/exact_grpm_general.tex).
"""
from math import factorial

import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import binom


# =====================================================================================================================
# 1. Power series that we can add, multiply, divide and insert into functions
# =====================================================================================================================
class Series:
    """Truncated power series.  c[j, ...] is the coefficient of t^j, or c[p, q] that of x^p t^q with p + q <= K (two=True)."""

    def __init__(self, c, two=False):
        self.c, self.two, self.K = np.asarray(c, float), two, len(c) - 1

    def constant(self, value):
        c = np.zeros_like(self.c)
        c[(0, 0) if self.two else 0] = value
        return Series(c, self.two)

    def _lift(self, other):
        return other if isinstance(other, Series) else self.constant(other)

    def __add__(self, other):
        return Series(self.c + self._lift(other).c, self.two)

    def __neg__(self):
        return Series(-self.c, self.two)

    def __sub__(self, other):
        return self + (-other)

    def __rsub__(self, other):
        return (-self) + other

    def __mul__(self, other):
        if not isinstance(other, Series):
            return Series(self.c * other, self.two)
        a, b, K = self.c, other.c, self.K
        out = np.zeros(np.broadcast(a, b).shape)
        if not self.two:
            for i in range(K + 1):                                  # the product rule: a_i t^i times b_j t^j
                out[i:] += a[i] * b[:K + 1 - i]
        else:
            for p in range(K + 1):
                for q in range(K + 1 - p):
                    if a[p, q] != 0:
                        out[p:, q:] += a[p, q] * b[:K + 1 - p, :K + 1 - q]
            out[np.add.outer(np.arange(K + 1), np.arange(K + 1)) > K] = 0
        return Series(out, self.two)

    def inverse(self):
        """1 / self by Newton's method: each step doubles the number of correct coefficients."""
        b = self.constant(1.0 / self.c[(0, 0) if self.two else 0])
        for _ in range(int(np.ceil(np.log2(self.K + 1))) + 1):
            b = b * (2 - self * b)
        return b

    def __truediv__(self, other):
        return self * (other.inverse() if isinstance(other, Series) else 1.0 / other)

    def __rtruediv__(self, other):
        return self.inverse() * other

    __radd__, __rmul__ = __add__, __mul__

    def compose(self, f):
        """f(x) for this series x.  f(x0, i) is the i-th Taylor coefficient of the function f at the number x0.
        With x = x0 + d, the sum of f(x0, i) d^i stops at i = K, because d has no constant term (Horner's rule)."""
        first = (0, 0) if self.two else 0
        x0, d = self.c[first], self.c.copy()
        d[first] = 0
        d = Series(d, self.two)
        out = self.constant(f(x0, self.K))
        for i in range(self.K - 1, -1, -1):
            out = out * d + self.constant(f(x0, i))
        return out

    def __pow__(self, r):
        if r == int(r):                                             # integer power: multiply (also correct for x0 = 0)
            out = self.constant(1.0)
            for _ in range(abs(int(r))):
                out = out * self
            return out if r >= 0 else out.inverse()
        return self.compose(lambda x0, i: binom(r, i) * x0 ** (r - i))

    # numpy calls these methods for np.sqrt(x), np.exp(x), np.log(x), np.sin(x), np.cos(x)
    def sqrt(self): return self ** 0.5
    def exp(self): return self.compose(lambda x0, i: np.exp(x0) / factorial(i))
    def log(self): return self.compose(lambda x0, i: -(-1 / x0) ** i / i if i else np.log(x0))
    def sin(self): return self.compose(lambda x0, i: np.sin(x0 + i * np.pi / 2) / factorial(i))
    def cos(self): return self.compose(lambda x0, i: np.cos(x0 + i * np.pi / 2) / factorial(i))


sin, cos, exp, log, sqrt = np.sin, np.cos, np.exp, np.log, np.sqrt                # for numbers, arrays and series


def taylor(f, K):
    """Taylor coefficients at x = 0 of the functions in the list f(x).  Result: array [component, power of x]."""
    x = Series(np.eye(K + 1)[min(1, K)] if K else np.zeros(1))
    return np.array([x._lift(component).c for component in f(x)])


def _matvec(A, v):
    return [sum((a * x for a, x in zip(row[1:], v[1:])), row[0] * v[0]) for row in A]


def _evaluate(polynomial, x):
    """Polynomial with coefficients polynomial[i], evaluated at a series or a number x."""
    out = polynomial[-1] + 0 * x
    for a in polynomial[-2::-1]:
        out = out * x + a
    return out


# =====================================================================================================================
# 2. The system: matrices, eigenvectors, derivatives
# =====================================================================================================================
class System:
    def __init__(self, A, U, F, n):
        self.A, self.U, self.F, self.n = A, U, F, n

    def numbers(self, f, V):
        """f(V) as an array of numbers.  V[:] is one state, V[:, i] are many states."""
        V = np.asarray(V, float)
        return np.array([[np.asarray(e, float) + 0 * V[0] for e in row] if isinstance(row, (list, tuple)) else np.asarray(row, float) + 0 * V[0]
                         for row in f(list(V))])

    def derivative(self, f, V, w):
        """Derivative of f at V in the direction w: the coefficient of eps in f(V + eps w)."""
        V, w = np.asarray(V, float), np.asarray(w, float)
        out = f([Series([v, d]) for v, d in zip(V, w)])
        first = lambda e: e.c[1] if isinstance(e, Series) else np.zeros(np.shape(V[0]))
        return np.array([[first(e) for e in row] if isinstance(row, (list, tuple)) else first(row) for row in out])

    def jacobian(self, f, V):
        """Matrix df/dV at one state V."""
        return np.array([self.derivative(f, V, e) for e in np.eye(self.n)]).T

    def eig(self, V):
        """Sorted eigenvalues, right eigenvectors (columns) and left eigenvectors (rows) of A(V)."""
        A = np.moveaxis(self.numbers(self.A, V), (0, 1), (-2, -1))
        lam, R = np.linalg.eig(A)
        if not np.all(np.isfinite(lam)) or np.any(np.abs(lam.imag).max(-1) > 1e-9 * np.abs(lam).max(-1)):
            raise FloatingPointError("the state is not hyperbolic")
        order = np.argsort(lam.real, -1)
        R = np.take_along_axis(R.real, order[..., None, :], -1)
        return np.take_along_axis(lam.real, order, -1), R, np.linalg.inv(R)

    def family(self, V, k):
        """r_k, grad(lambda_k) and dA[b] = dA/dV_b, at one or many states."""
        V = np.asarray(V, float)
        _, R, L = self.eig(V)
        r = np.moveaxis(R[..., k], -1, 0)
        dA = np.array([self.derivative(self.A, V, np.multiply.outer(e, np.ones(V.shape[1:]))) for e in np.eye(self.n)])
        grad = np.einsum("...a,bal...,...l->b...", L[..., k, :], dA, R[..., k])            # l_k (dA/dV_b) r_k
        return r, grad, dA


# =====================================================================================================================
# 3. Order 0: exact Riemann solver for a general system
# =====================================================================================================================
def is_genuinely_nonlinear(S, V, k):
    """grad(lambda_k) . r_k is not zero, compared with the sum of the absolute values of its terms (independent of the units)."""
    r, grad, _ = S.family(V, k)
    return abs(grad @ r) > 1e-8 * np.abs(grad * r).sum()


def one_wave(S, V0, k, s, nonlinear, near=()):
    """Go through wave k from the left state V0.  Strength s: change of lambda_k (s > 0 rarefaction, s < 0 shock), or the
    distance along the curve for a linearly degenerate family.  Returns the right state, the type and the edge speeds.
    near: earlier shocks (V0, s, V and speed) of this family, as starting values for Newton's method."""
    lam = S.eig(V0)[0][k]
    if s == 0:
        return V0, ("shock" if nonlinear else "contact", lam, lam)
    if not nonlinear or s > 0:                                     # rarefaction or contact: dV/ds = r_k(V)
        r0 = S.family(V0, k)[0]

        calls = [0]

        def slope(_, V):
            calls[0] += 1
            if calls[0] > 20000:                                    # the curve approaches a singular point (a vacuum, for example)
                raise FloatingPointError("integral curve")
            if nonlinear:
                r, grad, _ = S.family(V, k)
                return r / (grad @ r)
            r = S.eig(V)[1][:, k]
            return r * np.sign(r @ r0)
        far = lambda _, V: np.abs(V).max() - 1e8 * (1 + np.abs(V0).max())          # the curve goes to infinity (vacuum)
        far.terminal = True
        out = solve_ivp(slope, (0, s), V0, method="DOP853", rtol=1e-12, atol=1e-13, events=far)
        if out.status != 0:
            raise FloatingPointError("integral curve")
        return out.y[:, -1], ("fan", lam, lam + s) if nonlinear else ("contact", lam, lam)
    n, U0, F0 = S.n, S.numbers(S.U, V0), S.numbers(S.F, V0)             # shock: Rankine-Hugoniot and lambda_k(V) = lam + s

    def newton(z, si):
        last = np.inf
        for _ in range(30):
            V, sigma = z[:n], z[n]
            _, g, _ = S.family(V, k)
            res = np.r_[sigma * (S.numbers(S.U, V) - U0) - (S.numbers(S.F, V) - F0), S.eig(V)[0][k] - lam - si]
            J = np.zeros((n + 1, n + 1))
            J[:n, :n] = sigma * S.jacobian(S.U, V) - S.jacobian(S.F, V)
            J[:n, n], J[n, :n] = S.numbers(S.U, V) - U0, g
            dz = np.linalg.solve(J, -res)
            z = z + dz
            size = np.abs(dz).max() / (1 + np.abs(z).max())
            if size < 1e-14 or (size < 1e-7 and size >= last):             # converged, or round-off is reached
                if not lam + si < z[n] < lam:                       # Lax: lambda_k(right) < speed < lambda_k(left)
                    raise FloatingPointError("this is not a shock of this family")
                return z
            last = size
        raise FloatingPointError("Newton's method for the shock")

    for V1, s1, z1 in near[::-1]:                                   # a shock with almost the same data: start from it
        if np.abs(V1 - V0).max() + abs(s1 - s) < 0.1 * abs(s):
            try:
                z = newton(z1, s)
                return z[:n], ("shock", z[n], z[n])
            except (FloatingPointError, np.linalg.LinAlgError):
                break
    r, grad, _ = S.family(V0, k)
    for steps in (4, 16, 64):
        z, old = np.r_[V0, lam], None
        try:
            for i in range(1, steps + 1):                           # continuation in the strength
                si = s * i / steps
                guess = np.r_[V0 + si * r / (grad @ r), lam + si / 2] if old is None else 2 * z - old
                old, z = z, newton(guess, si)
            return z[:n], ("shock", z[n], z[n])
        except (FloatingPointError, np.linalg.LinAlgError):
            continue
    raise FloatingPointError("no shock of this strength was found")


def scaled_system(S, VL, VR, exact=False):
    """The system in the variables V / d, with the speeds divided by sigma, and U / e: all numbers of the data are of size 1.
    A variable that is zero in the data gets the size that A gives it (A[c, b] V_b / sigma).  d, e and sigma are powers of 2
    (no rounding errors), or with exact = True not rounded, so that the scaled problem is the same in all units."""
    p2 = (lambda x: np.where(x > 0, x, 1.0)) if exact else (lambda x: 2.0 ** np.round(np.log2(np.where(x > 0, x, 1.0))))
    A0 = [np.abs(S.numbers(S.A, V)) * (1 - np.eye(S.n)) for V in (VL, VR)]
    sigma = p2(max(np.abs(S.eig(V)[0]).max() for V in (VL, VR)))
    d = p2(np.max([np.abs(VL), np.abs(VR)] + [(a * np.abs(V)).max(1) / sigma for a, V in zip(A0, (VL, VR))], axis=0))
    e = p2(np.max([np.abs(S.numbers(S.U, V)) for V in (VL, VR)] + [(np.abs(S.jacobian(S.U, V)) * d).max(1) for V in (VL, VR)], axis=0))
    d, e, sigma = [float(x) for x in d], [float(x) for x in e], float(sigma)
    V = lambda W: [x * w for x, w in zip(d, W)]
    T = System(lambda W: [[a * (d[b] / (d[c] * sigma)) for b, a in enumerate(row)] for c, row in enumerate(S.A(V(W)))],
               lambda W: [u * (1 / x) for u, x in zip(S.U(V(W)), e)],
               lambda W: [f * (1 / (x * sigma)) for f, x in zip(S.F(V(W)), e)], S.n)
    return T, np.array(d), sigma


def check_states(S, VL, VR):
    """The two states must be finite and strictly hyperbolic."""
    for side, V in (("left", VL), ("right", VR)):
        try:
            lam = S.eig(V)[0]
        except FloatingPointError:
            raise ValueError(f"The {side} state {V} is not hyperbolic: A has complex eigenvalues there (for example a negative "
                             "pressure or depth).") from None
        except Exception as error:
            raise ValueError(f"A could not be evaluated at the {side} state {V} ({S.n} components): {error}") from None
        if S.n > 1 and np.min(np.diff(lam)) <= 1e-10 * np.abs(lam).max():
            raise ValueError(f"The {side} state {V} is not strictly hyperbolic: the eigenvalues of A are {lam}.")


def check_waves(S, states, waves, tol=1e-8):
    """Refuse a Riemann solution that violates sigma [U] = [F] across a shock or contact, the Lax inequalities across a shock, the
    same speed on both sides of a contact, or increasing speeds across a fan (scaled variables)."""
    lam = [S.eig(V)[0] for V in states]; big = tol * (1 + max(np.abs(l).max() for l in lam))
    for k, (kind, a, _) in enumerate(waves):
        left, right = lam[k][k], lam[k + 1][k]
        if kind == "fan":
            ok = right >= left - big
        else:
            UA, UB, FA, FB = (np.asarray(S.numbers(f, V), float) for f in (S.U, S.F) for V in states[k:k + 2])
            scale = abs(a) * (np.abs(UA) + np.abs(UB)) + np.abs(FA) + np.abs(FB) + 1e-300
            ok = np.max(np.abs(a * (UB - UA) - (FB - FA)) / scale) <= tol
            ok = ok and (abs(right - left) <= big if kind == "contact" else right - big <= a <= left + big)
        if not ok:
            raise RuntimeError(f"The general Riemann solver failed: wave {k + 1} ({kind}) violates the jump conditions, the Lax "
                               "inequalities or its speeds. An exact Riemann solver for the system can be passed as riemann=..., or "
                               "implementation A can be used.")


def solve_riemann(S, VL, VR, sizes=True):
    """States W_0 .. W_n and waves (type, speed of the left edge, speed of the right edge) of the Riemann problem (GRP_0).
    It is solved for the scaled system (scaled_system), so that the result does not depend on the units of the variables.
    sizes: refuse waves of almost zero strength and narrow fans (they matter only for the orders j >= 1)."""
    n, VL, VR = S.n, np.asarray(VL, float), np.asarray(VR, float)
    check_states(S, VL, VR)
    lam = np.r_[S.eig(VL)[0], S.eig(VR)[0]]
    q = np.abs(lam).max() / (lam.max() - lam.min()) if n > 1 else 0.0
    if q > 20:                                                      # a large mean speed
        raise ValueError(f"The largest characteristic speed of the data is {q:.0f} times their spread (a large mean speed). Beyond 20 "
                         "the general Riemann solver is not reliable.")
    S, d, sigma = scaled_system(S, VL, VR)
    VL, VR = VL / d, VR / d
    nonlinear = [is_genuinely_nonlinear(S, VL, k) or is_genuinely_nonlinear(S, VR, k) for k in range(n)]
    known, shocks = {}, {k: [] for k in range(n)}

    def wave(k, V0, s):                                             # one_wave, but each wave is calculated only once
        key = (k, V0.tobytes(), float(s))
        if key not in known:
            if len(known) > 5000:
                raise RuntimeError("The Riemann problem (order 0) could not be solved by the general solver. "
                                   "An exact Riemann solver for the system can be passed as riemann=..., "
                                   "or implementation A can be used.")
            known[key] = one_wave(S, V0, k, s, nonlinear[k], shocks[k])
            if known[key][1][0] == "shock" and s != 0:
                shocks[k] = shocks[k][-9:] + [(V0, s, np.r_[known[key][0], known[key][1][1]])]
        return known[key]

    def all_waves(s):
        states, waves = [VL], []
        for k in range(n):
            V, w = wave(k, states[-1], s[k])
            states.append(V)
            waves.append(w)
        return states, waves

    def newton(s, target, damped=True):
        """Newton's method for the strengths, with damping: the step is halved until the error decreases (damped = False: full
        steps, halved only where the waves cannot be calculated)."""
        res = all_waves(s)[0][-1] - target
        for _ in range(25):
            error = np.abs(res).max()
            if error < 2e-12:
                return s
            J = np.zeros((n, n))
            for k in range(n):
                h = 1e-6 * (1 + abs(s[k])) * np.eye(n)[k]
                J[:, k] = (all_waves(s + h)[0][-1] - all_waves(s - h)[0][-1]) / (2 * h[k])
            ds, step = np.linalg.solve(J, -res), 1.0
            while True:
                try:
                    new = all_waves(s + step * ds)[0][-1] - target
                    if np.abs(new).max() < error or not damped:
                        break
                except (FloatingPointError, np.linalg.LinAlgError, ValueError):
                    pass
                step /= 2
                if step < 1e-3:
                    if error < 1e-10:                               # round-off is reached
                        return s
                    raise FloatingPointError("Newton's method for the strengths")
            s, res = s + step * ds, new
        raise FloatingPointError("Newton's method for the strengths")

    s, theta, step = np.zeros(n), 0.0, 1.0                           # move the right state from VL to VR in steps, if necessary
    while theta < 1:
        new = min(1.0, theta + step)
        try:
            try:
                s = newton(s * (new / theta if theta else 1), VL + new * (VR - VL))
            except (FloatingPointError, np.linalg.LinAlgError, ValueError):     # full Newton steps, as a second try
                s = newton(s * (new / theta if theta else 1), VL + new * (VR - VL), damped=False)
            theta, step = new, 2 * step
        except (FloatingPointError, np.linalg.LinAlgError, ValueError):
            step /= 2
            if step < 1e-4:
                raise RuntimeError("The Riemann problem (order 0) could not be solved by the general solver. "
                                   "An exact Riemann solver for the system can be passed as riemann=..., "
                                   "or implementation A can be used.") from None
    states, waves = all_waves(s)
    check_waves(S, states, waves)
    lam = [S.eig(V)[0] for V in states]
    for k in range(n if sizes else 0):                              # the size of each wave, independent of the frame and units
        gap = min((abs(l[i] - l[k]) for l in lam[k:k + 2] for i in range(n) if i != k), default=1.0)   # 1: the scaled speeds (n = 1)
        if nonlinear[k]:                                            # s[k] is the change of lambda_k (the width of a fan)
            size, smallest = abs(s[k]) / gap, (1e-4 if waves[k][0] == "fan" else 1e-7)
        else:                                                       # the change of the scaled variables
            size, smallest = np.abs(states[k + 1] - states[k]).max(), 1e-7
        if size < smallest:
            kind = "is a narrow fan" if waves[k][0] == "fan" else "has almost zero strength"
            raise ValueError(f"Wave {k + 1} {kind} (relative size {size:.0e}). This program does not treat this case (use grpkit).")
    edges = [e for w in waves for e in w[1:]]
    if any(b < a - 1e-12 * (1 + abs(a)) for a, b in zip(edges[:-1], edges[1:])):
        raise RuntimeError("The waves are not in the correct sequence.")
    return [W * d for W in states], [(kind, a * sigma, b * sigma) for kind, a, b in waves]


# =====================================================================================================================
# 4. Regions: V(x,t) = sum c[p, q] x^p t^q
# =====================================================================================================================
def cauchy_kowalevskaya(S, c, j):
    """Equation (7): all coefficients c[:, p, q] with p + q = j from c[:, j, 0] and the lower orders."""
    n, K = c.shape[0], c.shape[1] - 1
    low = c.copy()
    for p in range(j + 1):
        low[:, p, j - p] = 0
    dx = np.zeros_like(c)
    dx[:, :K] = low[:, 1:] * np.arange(1, K + 1)[None, :, None]              # the series of V_x
    G = _matvec(S.A([Series(v, True) for v in low]), [Series(v, True) for v in dx])     # A(V) V_x without the new terms
    A0 = S.numbers(S.A, c[:, 0, 0])
    for q in range(j):
        p = j - 1 - q
        c[:, p, q + 1] = -(np.array([g.c[p, q] for g in G]) + (p + 1) * A0 @ c[:, p + 1, q]) / (q + 1)


def value_on_path(c, X):
    """The series in t of V(X(t), t), for a path with the coefficients X = [0, X_1, X_2, ...]."""
    return [_evaluate([Series(a) for a in component], Series(X)) for component in c]


# =====================================================================================================================
# 5. Fans: ray coordinates  x = X(alpha, t),  V = V(alpha, t)
# =====================================================================================================================
class Fan:
    """The fan of family k between two regions.  V[c, j, i] is V_j(alpha_i), and xi[j, i] is xi_{j+1}(alpha_i)."""

    def __init__(self, S, k, W, left, right, K, N):
        n, self.S, self.k, self.K = S.n, S, k, K
        i = np.arange(N + 1)                                         # Chebyshev points and differentiation matrix
        y, w = -np.cos(np.pi * i / N), np.r_[2, np.ones(N - 1), 2] * (-1.0) ** i
        D = np.outer(w, 1 / w) / (y[:, None] - y[None] + np.eye(N + 1))
        self.D = (D - np.diag(D.sum(1))) * 2 / (right - left)
        self.alpha = (left + right) / 2 + (right - left) / 2 * y
        self.alpha[0], self.alpha[-1] = left, right

        def slope(V):
            r, grad, _ = S.family(V, k)
            return r / (grad * r).sum(0)
        try:                                                        # order 0: the fan of the Riemann problem, V' = r_k
            out = solve_ivp(lambda _, v: slope(v), (left, right), W, method="DOP853", rtol=1e-13, atol=1e-14, t_eval=self.alpha)
        except FloatingPointError:
            out = None
        if out is None or not out.success:
            raise FloatingPointError(f"The fan of wave {k + 1} could not be calculated: it reaches states that are not hyperbolic.")
        V0 = out.y
        integrate = np.zeros((N + 1, N + 1))
        integrate[1:, 1:] = np.linalg.inv(self.D[1:, 1:])
        last, best = np.inf, V0
        for _ in range(100):                                        # improve it to round-off with spectral integration
            try:
                new = W[:, None] + slope(V0) @ integrate.T
            except (FloatingPointError, np.linalg.LinAlgError):
                break
            change = (np.abs(new - V0).max(1) / (np.abs(new).max(1) + 1e-300)).max()
            V0 = new
            if change < 1e-15 or (change < 1e-11 and change >= last):         # converged, or round-off is reached
                best = V0
                break
            last = change
        V0 = best                                                   # too few points to improve it: the ODE solution
        self.V, self.xi = np.zeros((n, K + 1, N + 1)), np.zeros((K + 1, N + 1))
        self.V[:, 0], self.xi[0] = V0, self.alpha
        self.dV0, (_, self.grad, self.dA) = slope(V0), S.family(V0, k)
        self.A0 = np.moveaxis(S.numbers(S.A, V0), -1, 0)
        lam, _, self.L = S.eig(V0)
        self.dp = np.prod([lam[:, k] - lam[:, i] for i in range(n) if i != k], axis=0)

    def residual(self, j):
        """The coefficient of t^j in the two equations (11), with the values that are stored now."""
        n, power = self.S.n, np.arange(self.K + 1)[:, None]
        V = [Series(v) for v in self.V]
        V_alpha = [Series(v @ self.D.T) for v in self.V]
        t_V_t = [Series(v * power) for v in self.V]
        X_alpha, X_t = Series(self.xi @ self.D.T), Series(self.xi * (power + 1))
        A = self.S.A(V)
        g = np.array([(X_alpha * a + b - X_t * c).c[j] for a, b, c in zip(t_V_t, _matvec(A, V_alpha), V_alpha)])
        one = X_t.constant(1.0)                                       # det(X_t I - A) with products only (Section 4.3)
        B = [[(X_t if a == b else 0 * X_t) - A[a][b] for b in range(n)] for a in range(n)]
        M, c = [[one * (a == b) for b in range(n)] for a in range(n)], one
        for i in range(1, n + 1):
            BM = [list(row) for row in zip(*[_matvec(B, column) for column in zip(*M)])]
            c = sum((BM[a][a] for a in range(1, n)), BM[0][0]) * (-1.0 / i)
            M = [[BM[a][b] + (c if a == b else 0 * c) for b in range(n)] for a in range(n)]
        return g, (c * (-1.0) ** n).c[j] / self.dp

    def matrix(self, j):
        """Equation (12a) for the unknown values V_j(alpha_i), after (12b) is inserted.  Shape (n, points, n, points)."""
        n, m = self.S.n, len(self.alpha)
        M, i = np.zeros((n, m, n, m)), np.arange(m)
        for a in range(n):
            for b in range(n):
                M[a, :, b] += (self.A0[:, a, b] - (a == b) * self.alpha)[:, None] * self.D
                M[a, i, b, i] += j * (a == b) + np.einsum("ci,ci->i", self.dA[b, a], self.dV0) - self.dV0[a] * self.grad[b]
        return M

    def store(self, j, Vj):
        """Store V_j and calculate xi_{j+1} from (12b)."""
        h = self.residual(j)[1]
        self.V[:, j] = Vj
        self.xi[j] = ((self.grad * Vj).sum(0) - h) / (j + 1)

    def value_at_interface(self):
        """x = 0 inside the fan: find the ray alpha(t) that is at x = 0 from (16), then take V(alpha(t), t)."""
        K, m = self.K, len(self.alpha)
        a, b = self.alpha[0], self.alpha[-1]
        angle, w = np.pi * np.arange(m)[::-1] / (m - 1), np.r_[0.5, np.ones(m - 2), 0.5]
        to_chebyshev = 2 / (m - 1) * w[:, None] * np.cos(np.arange(m)[:, None] * angle) * w

        def at(values, alpha):                                        # a function of alpha, evaluated at the series alpha(t)
            c = to_chebyshev @ values
            keep = np.nonzero(np.abs(c) > 1e-14 * np.abs(c).max())[0]
            y = (2 * alpha - (a + b)) * (1 / (b - a))
            u = v = 0 * y
            for cn in (c[:keep[-1] + 1][:0:-1] if len(keep) else []):
                u, v = 2 * y * u - v + cn, u
            return y * u - v + c[0]
        t = [Series(e) for e in np.eye(K + 1)]                          # t[j] is the series t^j
        zero = Series(np.zeros(K + 1))
        alpha = zero
        for _ in range(K + 1):
            alpha = -sum((at(self.xi[j], alpha) * t[j] for j in range(1, K + 1)), zero)
        return np.array([sum((at(self.V[c, j], alpha) * t[j] for j in range(K + 1)), zero).c for c in range(self.S.n)])


# =====================================================================================================================
# 6. The linear equations of order j
# =====================================================================================================================
def jump_equations(S, j, k, W, A, dU, c, s, region, position, size):
    """Shock or contact k: the coefficient of t^j in Rankine-Hugoniot, equation (10).  n rows."""
    n, sigma, I = S.n, s[0], np.eye(S.n)
    power = np.linalg.matrix_power
    M = np.zeros((n, size))
    M[:, position[k]] = (j + 1) * (S.numbers(S.U, W[k + 1]) - S.numbers(S.U, W[k]))
    if k + 1 < n:
        M[:, region(k + 1)] = dU[k + 1] @ power(sigma * I - A[k + 1], j + 1)
    if k > 0:
        M[:, region(k)] = -dU[k] @ power(sigma * I - A[k], j + 1)
    X = np.r_[0, s[:-1]]
    speed = Series(s * np.arange(1, len(s) + 1))
    minus, plus = value_on_path(c[k], X), value_on_path(c[k + 1], X)
    jump = lambda f: [a - b for a, b in zip(f(plus), f(minus))]
    known = np.array([(speed * u - f).c[j] for u, f in zip(jump(S.U), jump(S.F))])
    return M, -known


def fan_equations(S, j, k, fan, A, c, region, position, size):
    """Fan k: the equations (12) inside, and the continuity (14) at the two edges for the families i != k."""
    n, m = S.n, len(fan.alpha)
    g, h = fan.residual(j)
    M, b = fan.matrix(j), -(g + fan.dV0 * h)
    inside, outside = [], []
    for edge, r in ((0, k), (m - 1, k + 1)):                             # left edge / region k, right edge / region k+1
        L, sigma = fan.L[edge], fan.alpha[edge]
        M[:, edge], b[:, edge] = np.einsum("ia,a...->i...", L, M[:, edge]), L @ b[:, edge]
        y = np.array([v.c[j] for v in value_on_path(c[r], np.r_[0, fan.xi[:-1, edge]])])
        for i in range(n):
            if i == k:
                continue                                            # this condition is always satisfied (Lemma 3)
            at_edge = np.zeros((n, m))
            at_edge[:, edge] = L[i]
            row = np.zeros(size)
            row[position[k]] = at_edge.ravel()
            if 0 < r < n:
                row[region(r)] = -L[i] @ np.linalg.matrix_power(sigma * np.eye(n) - A[r], j)
            enters = (i > k) == (edge == 0)
            (inside if enters else outside).append((i * m + edge, row, L[i] @ y))
    rows, rhs = np.zeros((n * m, size)), b.ravel()
    rows[:, position[k]] = M.reshape(n * m, n * m)
    for index, row, value in inside:                                    # a family that enters: boundary condition of the ODE
        rows[index], rhs[index] = row, value
    return np.vstack([rows] + [row for _, row, _ in outside]), np.r_[rhs, [value for _, _, value in outside]]


# =====================================================================================================================
# 7. The main function
# =====================================================================================================================
class Solution:
    """V(0,t) = sum_j V[:, j] t^j, together with everything that was calculated on the way."""

    def __init__(self, V, states, waves, where, regions, paths, fans):
        self.V, self.states, self.waves, self.where = V, states, waves, where
        self.regions, self.paths, self.fans = regions, paths, fans

    def __call__(self, t, K=None):
        """V(0,t), shape (n, len(t)).  K: use only V_0 .. V_K."""
        t = np.asarray(t, float)
        c = self.V if K is None else self.V[:, :K + 1]
        return np.array([np.polyval(row[::-1], t) for row in c])

    def radius(self):
        """Rough estimate of the time up to which the series converges (from the last coefficients)."""
        K = self.V.shape[1] - 1
        if K < 4:
            return np.nan
        scale = np.abs(self.V[:, 0]).max()
        j = np.arange(K - 3, K + 1)
        return float(np.min((np.abs(self.V[:, j]).max(0) / scale + 1e-300) ** (-1.0 / j)))


def solve_grpm(A, U, F, left, right, K, N=24, riemann=None, check=True, tol=1e-6):
    """Taylor coefficients V_0 .. V_K of the exact interface solution V(0,t).  See the top of the file.
    N + 1 is the number of points in each fan.
    riemann: optional, a special solver for order 0.  riemann(VL, VR) returns (states, waves) like solve_riemann.  This is
    useful where the general solve_riemann is slow or fails, for example for very strong shocks.
    check: compute the orders again (and the fans of order 0) with the data dilated by 0.8 and 1.25, (x, t) -> (L x, L t), an exact
    symmetry that changes only the round-off, and, if there are fans, with N - 8 and N + 8 points; sol.estimate[j] is the smaller of
    the two relative changes of V_j, and a warning is given if it exceeds tol at an order whose coefficient is not negligible."""
    left, right = (np.asarray(v, float) for v in (left, right))
    left, right = (v[:, None] if v.ndim == 1 else v for v in (left, right))     # a 1-D array is a constant state
    if left.ndim != 2 or right.ndim != 2 or len(left) != len(right) or not (np.all(np.isfinite(left)) and np.all(np.isfinite(right))):
        raise ValueError("left[c, i] and right[c, i] must be finite numbers: the coefficients of x^i of the components c.")
    n = len(left)
    S = System(A, U, F, n)
    fill = lambda a: np.hstack([a, np.zeros((n, K + 1))])[:, :K + 1]        # coefficients that are not given are zero
    left, right = fill(left), fill(right)
    check_states(S, left[:, 0], right[:, 0])

    # ---- the whole problem in scaled variables: V = d W, t = (scaled t) / sigma, the same x; mapped back at the end
    T, d, sigma = scaled_system(S, left[:, 0], right[:, 0], exact=True)
    scale = lambda W, w: ([np.asarray(x) / d for x in W], [(k, p / sigma, q / sigma) for k, p, q in w])
    if riemann:
        user = riemann
        riemann = lambda a, b: scale(*user(a * d, b * d))
    S0, left0, right0 = S, left[:, 0], right[:, 0]
    S, left, right = T, left / d[:, None], right / d[:, None]

    # ---- order 0: the Riemann problem
    if riemann:
        W, waves = riemann(left[:, 0], right[:, 0])
    else:
        try:
            W, waves = solve_riemann(S, left[:, 0], right[:, 0], sizes=K > 0)
        except RuntimeError:            # once more for the user's data, which solve_riemann scales by powers of 2: other round-off
            W, waves = scale(*solve_riemann(S0, left0, right0, sizes=K > 0))
    speeds = [abs(edge) for w in waves for edge in w[1:]]
    if min(speeds) < 1e-12 * max(speeds):
        raise ValueError("x = 0 is exactly on a wave edge at t = 0.")

    def orders(N, L=1.0):                                              # L: the data dilated, (x, t) -> (L x, L t)
        A0 = [S.numbers(S.A, w) for w in W]
        dU = [S.jacobian(S.U, w) for w in W]
        jumps = [k for k in range(n) if waves[k][0] != "fan"]
        fan_waves = [k for k in range(n) if waves[k][0] == "fan"]

        # ---- the coefficients of all pieces
        c = [np.zeros((n, K + 1, K + 1)) for _ in range(n + 1)]                 # region r: c[r][component, p, q]
        for r in range(n + 1):
            c[r][:, 0, 0] = W[r]
        c[0][:, :, 0], c[n][:, :, 0] = left * L ** np.arange(K + 1), right * L ** np.arange(K + 1)
        path = {k: np.r_[waves[k][1], np.zeros(K)] for k in jumps}             # X_k(t) = path[0] t + path[1] t^2 + ...
        fans = {k: Fan(S, k, W[k], waves[k][1], waves[k][2], K, N) for k in fan_waves}

        # ---- places of the unknowns in the vector z_j, equation (15)
        region = lambda r: slice((r - 1) * n, r * n)
        position, size = {}, n * (n - 1)
        for k in jumps:
            position[k], size = size, size + 1
        for k in fan_waves:
            position[k], size = slice(size, size + n * (N + 1)), size + n * (N + 1)

        # ---- orders 1 .. K: one linear system each
        for j in range(1, K + 1):
            for r in range(n + 1):
                cauchy_kowalevskaya(S, c[r], j)                             # the unknown c[:, j, 0] is still zero
            blocks = [jump_equations(S, j, k, W, A0, dU, c, path[k], region, position, size) for k in jumps]
            blocks += [fan_equations(S, j, k, fans[k], A0, c, region, position, size) for k in fan_waves]
            M, g = np.vstack([b[0] for b in blocks]), np.concatenate([b[1] for b in blocks])
            z = np.linalg.solve(M, g)
            for r in range(1, n):
                c[r][:, j, 0] = z[region(r)]
                cauchy_kowalevskaya(S, c[r], j)
            for k in jumps:
                path[k][j] = z[position[k]]
            for k in fan_waves:
                fans[k].store(j, z[position[k]].reshape(n, N + 1))

        # ---- read V(0,t) from the piece that contains x = 0
        inside = [k for k in fan_waves if waves[k][1] < 0 < waves[k][2]]
        if inside:
            V, where = fans[inside[0]].value_at_interface(), f"fan {inside[0] + 1}"
        else:
            r = sum(w[2] < 0 for w in waves)
            V, where = c[r][:, 0, :].copy(), "left outer region" if r == 0 else "right outer region" if r == n else f"star region {r}"
        return Solution(V / L ** np.arange(K + 1), W, waves, where, c, path, fans)

    sol = orders(N)
    sol.estimate = None
    if check:                        # the error: the same orders with the data dilated (only the round-off changes) and other N
        fanned = any(w[0] == "fan" for w in waves)
        size = np.max(np.abs(np.array(W)), axis=0)[:, None] + 1e-300
        rel = lambda V: np.abs((V - sol.V) / size).max(0) / np.maximum(np.abs(sol.V / size).max(0), 1e-300)
        other = []
        for M, L in ((N - 8, 0.8), (N + 8, 1.25)) if fanned else ((N, 0.8), (N, 1.25)):
            try:
                other.append(rel(orders(M, L).V))
            except (FloatingPointError, np.linalg.LinAlgError, ValueError):
                pass                                                # too few points for the fan of order 0
        sol.estimate = np.min(other, axis=0) if other else np.full(K + 1, np.inf)
        r = sol.radius() if K >= 4 else 1.0
        r = r if np.isfinite(r) and r > 0 else 1.0
        with np.errstate(all="ignore"):                             # orders whose coefficient is not negligible
            weight = np.nan_to_num(np.abs(sol.V / size).max(0) * r ** np.arange(K + 1), nan=0.0, posinf=1e300)
        keep = weight > 1e-10 * weight.max()
        worst = sol.estimate[keep].max() if keep.any() else sol.estimate.max()
        if worst > tol:
            import warnings
            warnings.warn(f"The coefficients change by up to {worst:.0e} (relative) when the orders are repeated with the data "
                          f"dilated{' and with N - 8 or N + 8 points in the fans' if fanned else ''}: round-off"
                          f"{' or the resolution of the fans' if fanned else ''} limits their accuracy.", stacklevel=2)
    return unscaled(sol, d, sigma)


def unscaled(sol, d, sigma):
    """The solution in the user's variables from the solution of the scaled system: V = d W, the same x, t = (scaled t) / sigma.
    V_j, the regions (coefficients of x^p t^q), the paths, the states, the wave speeds and the fans' alpha, V and xi are mapped;
    the other attributes of the fans stay in the scaled variables."""
    tp = sigma ** np.arange(sol.V.shape[1])
    sol.V = sol.V * d[:, None] * tp
    sol.states = [np.asarray(W) * d for W in sol.states]
    sol.waves = [(kind, a * sigma, b * sigma) for kind, a, b in sol.waves]
    sol.regions = [c * d[:, None, None] * tp[None, None, :] for c in sol.regions]
    sol.paths = {k: p * sigma * tp for k, p in sol.paths.items()}                     # X_k(t) = sum_j path[j] t^(j+1)
    for fan in sol.fans.values():
        fan.alpha, fan.V, fan.xi = fan.alpha * sigma, fan.V * d[:, None, None] * tp[None, :, None], fan.xi * (sigma * tp)[:, None]
    return sol
