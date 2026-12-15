"""
The Euler equations (ideal gas) for the tests of the paper.

    Euler(gamma)            the system: A, U, F in V = (1/density, velocity, pressure)
    GRP(...)                a GRP_m problem with data given as functions of x
    order_0(problem)        the classical Riemann solution in the format of implementation B (grpm_solver.py)
    star(WL, WR, gamma)     Toro's exact Riemann solver: star pressure and velocity
    sample(...)             the Riemann solution at x/t

The states are W = (density, velocity, pressure), in arrays of the shape [3, number of points or times].
"""
import numpy as np
from grpm_solver import taylor


# =====================================================================================================================
# 1. The Euler equations
# =====================================================================================================================
class Euler:
    """The solvers use V = (1/density, velocity, pressure) and the conserved variables Q = (density, momentum, energy)."""

    def __init__(self, gamma=1.4):
        self.gamma = gamma

    def A(self, V):                                                # V_t + A(V) V_x = 0
        tau, u, p = V
        return [[u, -tau, 0], [0, u, tau], [0, self.gamma * p, u]]

    def U(self, V):                                                # Q as a function of V
        tau, u, p = V
        rho = 1 / tau
        return [rho, rho * u, p / (self.gamma - 1) + 0.5 * rho * u * u]

    def F(self, V):                                                # the flux
        tau, u, p = V
        rho, m, E = self.U(V)
        return [m, m * u + p, u * (E + p)]

    def V(self, Q):                                                # V as a function of Q
        rho, m, E = Q
        tau = 1 / rho
        return [tau, m * tau, (self.gamma - 1) * (E - 0.5 * m * m * tau)]


# =====================================================================================================================
# 2. The problem
# =====================================================================================================================
class GRP:
    """A generalized Riemann problem: left(x) for x < 0 and right(x) for x > 0, each returns [density, velocity, pressure].
    Use + - * /, powers **, and the functions sin, cos, exp, log, sqrt of grpm_solver.py: then the solvers can calculate
    the Taylor coefficients of the data."""

    def __init__(self, left, right, gamma=1.4, domain=(-1.0, 1.0), name="GRP"):
        self.left, self.right, self.gamma, self.domain, self.name = left, right, gamma, domain, name
        self.euler = Euler(gamma)

    def initial(self, x):
        """The initial condition at the points x.  Shape [3, len(x)]."""
        x = np.asarray(x, float)
        side = [np.array([w + 0 * x for w in f(x)]) for f in (self.left, self.right)]
        W = np.where(x < 0, side[0], side[1])
        if W[0].min() <= 0 or W[2].min() <= 0:
            raise ValueError("The density or the pressure of the initial condition is not positive.")
        return W

    def two_states(self):
        """The states on the two sides of x = 0: the data of the classical Riemann problem.  Each [3, 1]."""
        return [np.array([[float(w)] for w in f(0.0)]) for f in (self.left, self.right)]

    def coefficients(self, K):
        """Taylor coefficients at x = 0 of V = (1/density, velocity, pressure) on the two sides.  Each [3, K + 1]."""
        def in_V(f):
            def g(x):
                rho, u, p = f(x)
                return [1 / rho, u, p]
            return g
        return taylor(in_V(self.left), K), taylor(in_V(self.right), K)


# =====================================================================================================================
# 3. The classical Riemann solution in the format of implementation B
# =====================================================================================================================


def order_0(problem):
    """GRP_0, the classical Riemann problem, with the formulas for the Euler equations (part 4).
    Returns the 4 states V = (1/density, velocity, pressure) and the 3 waves (type, speed of the left edge, speed of the right edge)."""
    g, sides = problem.gamma, problem.two_states()
    ps, us = (a[0] for a in star(*sides, g)[:2])
    if ps <= 0:
        raise ValueError("A vacuum appears between the two gases.")
    densities, waves = [], []
    for sign, (rho, u, p) in zip((-1, 1), (w[:, 0] for w in sides)):
        c, ratio, mu = np.sqrt(g * p / rho), ps / p, (g - 1) / (g + 1)
        if ratio > 1:
            densities.append(rho * (ratio + mu) / (mu * ratio + 1))
            waves.append(("shock",) + (u + sign * c * np.sqrt(1 + (g + 1) / (2 * g) * (ratio - 1)),) * 2)
        else:
            densities.append(rho * ratio ** (1 / g))
            waves.append(("fan", *sorted((u + sign * c, us + sign * np.sqrt(g * ps / densities[-1])))))
    waves.insert(1, ("contact", us, us))
    W = [sides[0][:, 0]] + [np.array([rho, us, ps]) for rho in densities] + [sides[1][:, 0]]
    for k in range(3):
        if np.max(np.abs(W[k + 1] - W[k]) / (np.abs(W[k]) + np.abs(W[k + 1]) + 1e-300)) < 1e-7:
            raise ValueError(f"Wave {k + 1} ({waves[k][0]}) has almost zero strength.")
    return [np.array([1 / rho, u, p]) for rho, u, p in W], waves


# =====================================================================================================================
# 4. Exact Riemann solver for many pairs of states at the same time (Toro's book, Chapter 4)
# =====================================================================================================================
def star(WL, WR, gamma):
    """Pressure and velocity between the two outer waves, and the largest wave speed of each Riemann problem.
    Pressure 0 means: there is a vacuum between the waves."""
    (rL, uL, pL), (rR, uR, pR) = WL, WR
    cL, cR = np.sqrt(gamma * pL / np.maximum(rL, 1e-300)), np.sqrt(gamma * pR / np.maximum(rR, 1e-300))
    du = uR - uL
    vacuum = (rL <= 0) | (rR <= 0) | (2 * (cL + cR) <= (gamma - 1) * du)
    if np.any(vacuum):
        result = np.zeros((3, len(rL)))
        result[:, ~vacuum] = star(WL[:, ~vacuum], WR[:, ~vacuum], gamma) if np.any(~vacuum) else 0
        end_L, end_R = uL + 2 * cL / (gamma - 1), uR - 2 * cR / (gamma - 1)             # the two ends of the vacuum
        middle = np.where(rL <= 0, np.where(rR <= 0, 0, end_R), np.where(rR <= 0, end_L, (end_L + end_R) / 2))
        fastest = np.maximum((rL > 0) * np.maximum(np.abs(uL - cL), np.abs(end_L)), (rR > 0) * np.maximum(np.abs(uR + cR), np.abs(end_R)))
        result[1:, vacuum] = middle[vacuum], fastest[vacuum]
        return tuple(result)

    def f(p, r, pk, c):                                               # change of the velocity across one wave, and d/dp
        ratio = p / pk
        power = ratio ** ((gamma - 1) / (2 * gamma))
        root = np.sqrt(2 / r / ((gamma + 1) * p + (gamma - 1) * pk))
        shock = p > pk
        value = np.where(shock, (p - pk) * root, 2 * c / (gamma - 1) * (power - 1))
        slope = np.where(shock, root * (1 - 0.5 * (p - pk) / (p + (gamma - 1) / (gamma + 1) * pk)), power / (ratio * r * c))
        return value, slope

    p = np.maximum(0.5 * (pL + pR) - 0.125 * du * (rL + rR) * (cL + cR), 1e-3 * np.minimum(pL, pR))
    todo = np.arange(len(p))                                          # Newton's method, only where it is still necessary
    for _ in range(50):
        l, r = (rL[todo], pL[todo], cL[todo]), (rR[todo], pR[todo], cR[todo])
        (fL, gL), (fR, gR) = f(p[todo], *l), f(p[todo], *r)
        new = np.maximum(p[todo] - (fL + fR + du[todo]) / (gL + gR), 1e-3 * p[todo])
        far = np.abs(new - p[todo]) > 1e-9 * new                          # one more step from 1e-9 is at round-off
        p[todo] = new
        todo = todo[far]
        if len(todo) == 0:
            break
    else:
        raise FloatingPointError(f"Newton's method for the star pressure did not converge in {len(todo)} Riemann problems.")
    u = 0.5 * (uL + uR) + 0.5 * (f(p, rR, pR, cR)[0] - f(p, rL, pL, cL)[0])
    speed = lambda pk, c: c * np.sqrt(1 + (gamma + 1) / (2 * gamma) * np.maximum(p / pk - 1, 0))      # shock or head of the fan
    return p, u, np.maximum(np.abs(uL - speed(pL, cL)), np.abs(uR + speed(pR, cR)))


def sample(WL, WR, ps, us, xi, gamma):
    """The solution of the Riemann problems at x/t = xi.  ps, us come from star()."""
    g1 = gamma - 1
    sign = np.where(xi < us, -1.0, 1.0)                                    # -1: left of the contact, +1: right of the contact
    r, u, p = np.where(sign < 0, WL, WR)
    if np.any(ps <= 0):                                                      # vacuum: one fan on each side, and nothing between them
        out, full, empty = np.zeros_like(WL), ps > 0, (ps <= 0) & (r <= 0)
        out[:, full] = sample(WL[:, full], WR[:, full], ps[full], us[full], xi, gamma) if np.any(full) else 0
        c = np.sqrt(gamma * p / np.maximum(r, 1e-300))
        c_fan = 2 / (gamma + 1) * (c + 0.5 * g1 * sign * (xi - u))
        ratio = np.clip(c_fan / np.maximum(c, 1e-300), 0, 1)                         # 1: not yet in the fan, 0: vacuum
        values = np.array([r * ratio ** (2 / g1), np.where(ratio < 1, xi - sign * np.maximum(c_fan, 0), u), p * ratio ** (2 * gamma / g1)])
        values[:, empty | (values[0] < 1e-30)] = 0
        out[:, ~full] = values[:, ~full]
        return out
    c, ratio = np.sqrt(gamma * p / r), ps / p
    shock = ratio > 1
    mu = g1 / (gamma + 1)
    r_star = r * np.where(shock, (ratio + mu) / (mu * ratio + 1), ratio ** (1 / gamma))
    head = np.where(shock, u + sign * c * np.sqrt(np.maximum(1 + (gamma + 1) / (2 * gamma) * (ratio - 1), 0)), u + sign * c)
    tail = np.where(shock, head, us + sign * np.sqrt(gamma * ps / r_star))
    c_fan = np.maximum(2 / (gamma + 1) * (c + 0.5 * g1 * sign * (xi - u)), 1e-300)
    outside, inside = sign * (xi - head) >= 0, sign * (xi - tail) <= 0
    pick = lambda data, fan, st: np.where(outside, data, np.where(inside, st, fan))
    return np.array([pick(r, r * (c_fan / c) ** (2 / g1), r_star), pick(u, xi - sign * c_fan, us), pick(p, p * (c_fan / c) ** (2 * gamma / g1), ps)])
