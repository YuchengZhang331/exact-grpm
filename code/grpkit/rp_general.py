"""Exact Riemann solver for a GENERAL strictly hyperbolic system (order 0 of the GRP_m), from the system spec only.

System spec (class System): n; the quasilinear matrix (nested lists), A(V, mul, one) if it is polynomial in V or
A(V, mul, one, inv) if it is rational; U(V, mul, inv, one), F(V, mul, inv, one) conserved variables and fluxes (for
Rankine-Hugoniot), written with +, -, scalar *, mul and inv so that they also act on power series; `one` is the unit of the
current arithmetic (1.0, or the series 1 + 0 t + ...): additive constants must be written as c * one. Families sorted by increasing eigenvalue.
Simpler, and also for roots, powers, exp, log, sin, cos: functions A(V), U(V), F(V) of V alone with ordinary operators (see elementary.py).

Wave curves from a state V0, parameter s (normalisation: grad lambda_k . r_k = 1 for genuinely nonlinear families, so s > 0
is a rarefaction; |r_k| = 1 for linearly degenerate families):
 * rarefaction (s > 0, GNL) / contact (LD): integral curve dV/de = r_k(V), e in [0, s];
 * shock (s < 0, GNL): Hugoniot locus  sigma (U(V) - U(V0)) = F(V) - F(V0),  V = V0 + s r_k(V0) + sum_{i != k} w_i r_i(V0),
   solved for (w, sigma) by Newton with continuation in s.
The Riemann problem: Newton on (s_1..s_n) for the composite curve V_L -> V_1 -> ... -> V_n = V_R.
"""
import operator
import numpy as np
import jax
import jax.numpy as jnp
from scipy.integrate import solve_ivp

jax.config.update("jax_enable_x64", True)
MUL = operator.mul
INV = lambda x: 1.0 / x


def call_A(A_fn, V, mul, one, inv):
    """Evaluate a system matrix A(V). A_fn(V, mul, one) for polynomial A, or A_fn(V, mul, one, inv) for RATIONAL A
    (the reciprocal `inv` acts in the same arithmetic as `mul`: numbers, univariate or bivariate series)."""
    if _nargs(A_fn) >= 4:
        return A_fn(V, mul, one, inv)
    return A_fn(V, mul, one)


def _nargs(f):
    import inspect
    try:
        return len(inspect.signature(f).parameters)
    except (TypeError, ValueError):
        return 3


class System:
    def __init__(self, n, A, U, F, name=""):
        if _nargs(A) == 1:                                                # A(V), U(V), F(V) with ordinary operators, powers, exp, log, ...
            from .elementary import wrap
            a, U, F = wrap(A), wrap(U), wrap(F); A = lambda V, mul, one, inv: a(V, mul, inv, one)
        self.n, self.A_fn, self.U_fn, self.F_fn, self.name = n, A, U, F, name

    def A(self, V):
        return np.array([[float(a) for a in row] for row in call_A(self.A_fn, list(V), MUL, 1.0, INV)])

    def U(self, V):
        return np.array([float(x) for x in self.U_fn(list(V), MUL, INV, 1.0)])

    def F(self, V):
        return np.array([float(x) for x in self.F_fn(list(V), MUL, INV, 1.0)])

    def eig(self, V):
        lam, R = np.linalg.eig(self.A(V))
        if not np.all(np.isfinite(lam)):
            raise ValueError("non-finite eigenvalues")
        if getattr(self, "_strict", False) and np.abs(lam.imag).max() > 1e-10 * (1 + np.abs(lam.real).max()):
            raise ValueError("state is not strictly hyperbolic (complex eigenvalues)")
        o = np.argsort(lam.real)
        lam, R = lam.real[o], R.real[:, o]
        return lam, R, np.linalg.inv(R)

    def dA(self, V, r):
        if getattr(self, "_dA_jit", None) is None:                       # compiled once per system (eager jvp ~40 ms/call)
            f = lambda v: jnp.stack([jnp.stack([jnp.asarray(a, float) * jnp.ones(()) for a in row])
                                     for row in call_A(self.A_fn, [v[i] for i in range(self.n)], MUL, 1.0, INV)])
            self._dA_jit = jax.jit(lambda v, w: jax.jvp(f, (v,), (w,))[1])
        cpu = jax.devices("cpu")[0]                                       # small evaluations: on the CPU, also if there is a GPU
        return np.asarray(self._dA_jit(jax.device_put(np.asarray(V, float), cpu), jax.device_put(np.asarray(r, float), cpu)))

    def r_normalised(self, V, k, rref=None):
        lam, R, L = self.eig(V)
        r, l = R[:, k], L[k]
        gnl = l @ self.dA(V, r) @ r / (l @ r)            # grad lambda_k . r_k
        if abs(gnl) > 1e-10 * (1 + np.abs(lam).max()) / (1 + np.abs(V).max()):
            return r / gnl, True
        r = r / np.linalg.norm(r)
        if rref is not None and r @ rref < 0:
            r = -r
        elif rref is None:
            i = np.argmax(np.abs(r)); r = r * np.sign(r[i])
        return r, False

    # --------------------------------------------------------------------------------------- wave curves
    def integral_curve(self, V0, k, s):
        if s == 0:
            return np.array(V0, float)
        r0, _ = self.r_normalised(V0, k)

        count = [0]

        def rhs(e, V):
            count[0] += 1
            if count[0] > 20000:                    # fail fast (e.g. the curve runs towards vacuum / loss of hyperbolicity)
                raise ValueError("integral curve: too many steps")
            r, _ = self.r_normalised(V, k, rref=r0)
            return r
        sol = solve_ivp(rhs, (0.0, s), np.array(V0, float), rtol=1e-12, atol=1e-13, method="DOP853")
        if not sol.success:
            raise ValueError("integral curve integration failed: " + str(sol.message))
        return sol.y[:, -1]

    def hugoniot(self, V0, k, s, steps=8):
        V0 = np.array(V0, float)
        lam, R, _ = self.eig(V0)
        r0, _ = self.r_normalised(V0, k)
        others = [i for i in range(self.n) if i != k]
        U0, F0 = self.U(V0), self.F(V0)
        z = np.r_[np.zeros(self.n - 1), lam[k]]
        for ss in np.linspace(0, s, steps + 1)[1:]:
            def res(z):
                V = V0 + ss * r0 + R[:, others] @ z[:-1]
                return z[-1] * (self.U(V) - U0) - (self.F(V) - F0)
            z[-1] = z[-1] if ss != s / steps else lam[k] + 0.5 * ss
            for _ in range(50):
                r = res(z)
                J = np.zeros((self.n, self.n)); h = 1e-7
                for i in range(self.n):
                    e = np.zeros(self.n); e[i] = h
                    J[:, i] = (res(z + e) - res(z - e)) / (2 * h)
                dz = np.linalg.solve(J, -r); z = z + dz
                if np.abs(dz).max() < 1e-14 * (1 + np.abs(z).max()):
                    break
        V = V0 + s * r0 + R[:, others] @ z[:-1]
        return V, z[-1]

    def hugoniot_lam(self, V0, k, s, steps=8):
        """FALLBACK Hugoniot locus for strong shocks, parametrised by s = lambda_k(V) - lambda_k(V0) (the same parameter
        as the normalised integral curve, so the strength is continuous across s = 0). Unknowns (V, sigma); rows:
        det(sigma Ubar - Fbar) = 0, L_i (sigma Ubar - Fbar)(V - V0) = 0 (i != k; exact averaged Jacobians, non-degenerate
        for weak shocks), the n rows sigma (U(V) - U(V0)) = F(V) - F(V0), and lambda_k(V) - lambda_k(V0) = s; Gauss-Newton.
        Continuation in s with a secant predictor (r_k(V0) on the first step) and adaptive steps."""
        from .grpm_general import averaged_jacobians
        V0 = np.array(V0, float); n = self.n
        lam0, _, L0 = self.eig(V0)
        others = [i for i in range(n) if i != k]
        mul, inv = (lambda a, b: a * b), (lambda a: 1.0 / a)
        U0, F0 = self.U(V0), self.F(V0)

        def res(z, ss):
            V, sig = z[:n], z[n]
            Ub, Fb = averaged_jacobians(self, V0, V, mul, inv, 1.0)
            M = sig * np.array(Ub, float) - np.array(Fb, float)
            rows = [np.linalg.det(M) / (1 + np.abs(M).max()) ** (n - 1)]
            rows += list(L0[others] @ (M @ (V - V0)))
            # classical Rankine-Hugoniot rows too: the robust rows alone are equivalent to RH only near V0 (far from it
            # they admit spurious solutions); together (Gauss-Newton on the consistent over-determined system) they
            # select the true Hugoniot point for strong shocks and keep sigma determined for weak ones
            rows += list(sig * (self.U(V) - U0) - (self.F(V) - F0))
            rows.append(self.eig(V)[0][k] - lam0[k] - ss)
            return np.array(rows)
        r0, _ = self.r_normalised(V0, k)

        def newton(z, ss):
            try:
                return _newton(z, ss)
            except (ValueError, np.linalg.LinAlgError, FloatingPointError):
                return None

        def _newton(z, ss):
            for _ in range(40):
                r = res(z, ss)
                if not np.all(np.isfinite(r)):
                    return None
                J = np.zeros((len(r), n + 1)); h = 1e-7 * (1 + np.abs(z))
                for i in range(n + 1):
                    e = np.zeros(n + 1); e[i] = h[i]
                    J[:, i] = (res(z + e, ss) - res(z - e, ss)) / (2 * h[i])
                dz = np.linalg.lstsq(J, -r, rcond=None)[0]
                z = z + dz
                if np.abs(dz).max() < 1e-13 * (1 + np.abs(z).max()):
                    return z if np.all(np.isfinite(res(z, ss))) else None
            return None
        # continuation in s with a secant predictor and adaptive steps (halved when Newton fails)
        z_prev, s_prev = None, 0.0
        z = np.r_[V0, lam0[k]]; done = 0.0; h = s / steps
        while abs(done) < abs(s) * (1 - 1e-14):
            ss = done + h if abs(done + h) < abs(s) else s
            if z_prev is None:
                guess = np.r_[V0 + ss * r0, lam0[k] + 0.5 * ss]
            else:
                guess = z + (z - z_prev) * (ss - done) / (done - s_prev)
            zn = newton(guess, ss)
            if zn is None:
                h *= 0.5
                if abs(h) < 1e-6 * abs(s):
                    raise ValueError("Hugoniot continuation failed")
                continue
            z_prev, s_prev, z, done = z, done, zn, ss
            h *= 1.5
        return z[:n], z[n]

    def wave(self, V0, k, s):
        """State behind the k-wave of strength s, its type and speeds."""
        r0, gnl = self.r_normalised(V0, k)
        if not gnl:
            V1 = self.integral_curve(V0, k, s)
            return V1, dict(type="contact", speed=self.eig(V0)[0][k])
        if s >= 0:
            V1 = self.integral_curve(V0, k, s)
            return V1, dict(type="rare", head=self.eig(V0)[0][k], tail=self.eig(V1)[0][k])
        lam0 = self.eig(V0)[0]; scale = 1 + np.abs(lam0).max()                 # if the gap from lambda_k to the other speeds is below
        gap = min((abs(lam0[i] - lam0[k]) for i in range(self.n) if i != k), default=scale)   # 1 % of the speeds, compare with the gap
        if abs(s) < 1e-5 * min(scale, 100 * gap):
            # very weak shock: sigma [U] = [F] leaves sigma undetermined as [U] -> 0. The state lies on the integral curve up to
            # O(s^3), and sigma is the k-th eigenvalue of the exact averaged matrix Ubar^-1 Fbar (well defined at s = 0)
            from .grpm_general import averaged_jacobians
            V1 = self.integral_curve(V0, k, s)
            Ub, Fb = averaged_jacobians(self, np.asarray(V0, float), V1, lambda a, b: a * b, lambda a: 1.0 / a, 1.0)
            sig = float(np.sort(np.linalg.eigvals(np.linalg.solve(np.array(Ub, float), np.array(Fb, float))).real)[k])
            return V1, dict(type="shock", speed=sig)
        if getattr(self, "_lam_param", False):
            V1, sig = self.hugoniot_lam(V0, k, s)
        else:
            V1, sig = self.hugoniot(V0, k, s)
            if not np.all(np.isfinite(V1)):
                raise np.linalg.LinAlgError("Hugoniot continuation failed")
        return V1, dict(type="shock", speed=sig)

    # --------------------------------------------------------------------------------------- Riemann problem
    def scaled(self, VL, VR, exact=False, speed=1.0):
        """The system in the variables V / d, with the speeds divided by sigma and U / e: all numbers of the data are of size 1.
        A variable that is zero in the data gets the size that A gives it (A[c, b] V_b / sigma). sigma is the largest
        characteristic speed of the data divided by speed. exact = False: d, e and sigma are rounded to powers of 2 (no rounding
        errors); exact = True: not rounded, so that the scaled problem is the same in all units. Returns the system, d and sigma."""
        n, VL, VR = self.n, np.asarray(VL, float), np.asarray(VR, float)
        size = (lambda x: np.where(x > 0, x, 1.0)) if exact else (lambda x: 2.0 ** np.round(np.log2(np.where(x > 0, x, 1.0))))
        sigma = float(size(max(np.abs(self.eig(V)[0]).max() for V in (VL, VR)) / speed))
        d = size(np.max([np.abs(VL), np.abs(VR)] + [(np.abs(self.A(V)) * (1 - np.eye(n)) * np.abs(V)).max(1) / sigma for V in (VL, VR)], axis=0))
        u = lambda v: jnp.stack([jnp.asarray(x, float) * jnp.ones(()) for x in self.U_fn([v[i] for i in range(n)], MUL, INV, 1.0)])
        e = size(np.max([np.abs(self.U(V)) for V in (VL, VR)] + [(np.abs(np.asarray(jax.jacfwd(u)(jnp.asarray(V)))) * d).max(1) for V in (VL, VR)], axis=0))
        key = (tuple(d), tuple(e), sigma)
        cache = self.__dict__.setdefault("_scaled", {})
        if key not in cache:
            dd, ee, A_fn, U_fn, F_fn = [float(x) for x in d], [float(x) for x in e], self.A_fn, self.U_fn, self.F_fn
            V_of = lambda W: [W[i] * dd[i] for i in range(n)]
            cache[key] = System(n, lambda W, mul, one, inv: [[a * (dd[b] / (dd[c] * sigma)) for b, a in enumerate(row)]
                                                             for c, row in enumerate(call_A(A_fn, V_of(W), mul, one, inv))],
                                lambda W, mul, inv, one: [x * (1.0 / ee[c]) for c, x in enumerate(U_fn(V_of(W), mul, inv, one))],
                                lambda W, mul, inv, one: [x * (1.0 / (ee[c] * sigma)) for c, x in enumerate(F_fn(V_of(W), mul, inv, one))],
                                self.name)
        return cache[key], d, sigma

    def riemann(self, VL, VR, tol=1e-13, maxit=50):
        """Exact Riemann solver (riemann_scaled), applied to the scaled system (scaled): the result does not depend on the units of
        the variables. Returns the states, the waves (type, speed or head and tail) and, in the scaled variables, the strengths s."""
        lam = np.r_[self.eig(VL)[0], self.eig(VR)[0]]
        q = np.abs(lam).max() / (lam.max() - lam.min()) if self.n > 1 else 0.0
        if q > 20:                                                        # a large mean speed
            raise ValueError(f"The largest characteristic speed of the data is {q:.0f} times their spread (a large mean speed). Beyond 20 "
                             "the general Riemann solver is not reliable.")
        T, d, sigma = self.scaled(VL, VR)
        out = T.riemann_scaled(np.asarray(VL, float) / d, np.asarray(VR, float) / d, tol, maxit)
        out["states"] = [np.asarray(W) * d for W in out["states"]]
        out["waves"] = [{key: v * sigma if key in ("speed", "head", "tail") else v for key, v in w.items()} for w in out["waves"]]
        return out

    def riemann_scaled(self, VL, VR, tol=1e-13, maxit=50):
        """Exact Riemann solver. First the classical Hugoniot parametrisation (along the fixed eigenvector r_k(V0)) with
        plain Newton on the strengths; if that fails (strong shocks: the parametrisation folds; strong expansions: Newton
        leaves the admissible set), the shock strengths are re-parametrised by s = lambda_k(V) - lambda_k(V0)
        (hugoniot_lam) and the strengths are found by damped Newton (the step is halved until the residual decreases); if that
        fails too, Newton is globalised by homotopy continuation in the data (_riemann_homotopy)."""
        try:
            self._lam_param = False
            out = self._riemann(VL, VR, tol, maxit, damped=False)
            if np.isfinite(out["residual"]) and out["residual"] < 1e-9 * (1 + np.abs(np.asarray(VR, float)).max()):
                return out
        except (np.linalg.LinAlgError, ValueError, FloatingPointError):
            pass
        self._lam_param, self._strict = True, True
        try:
            try:
                out = self._riemann(VL, VR, tol, maxit, damped=True)
                if np.isfinite(out["residual"]) and out["residual"] < 1e-9 * (1 + np.abs(np.asarray(VR, float)).max()):
                    out["parametrisation"] = "lambda+damped"
                    return out
            except (np.linalg.LinAlgError, ValueError, FloatingPointError):
                pass
            out = self._riemann_homotopy(VL, VR, tol)
            out["parametrisation"] = "lambda+homotopy"
            return out
        finally:
            self._lam_param, self._strict = False, False

    def _riemann_homotopy(self, VL, VR, tol=1e-13, maxit=12):
        """Globalised Newton: homotopy continuation in the data. Solve the Riemann problem for the right state
        VL + theta (VR - VL), theta: 0 -> 1, each stage warm-started from the previous one (theta step halved when a stage
        fails, doubled when it succeeds). Intermediate states are convex combinations of admissible states."""
        VL, VR = np.array(VL, float), np.array(VR, float)
        n = self.n; scale = 1 + np.abs(VR).max()

        def end(s):
            V = VL
            for k in range(n):
                V, _ = self.wave(V, k, s[k])
            return V

        def safe_end(s):
            try:
                V = end(s)
                return V if np.all(np.isfinite(V)) else None
            except (np.linalg.LinAlgError, ValueError, FloatingPointError):
                return None
        s_acc, theta, dth = np.zeros(n), 0.0, 0.25
        while theta < 1.0:
            th1 = min(1.0, theta + dth); target = VL + th1 * (VR - VL)
            st, ok = s_acc.copy(), False
            for _ in range(maxit):
                Ve = safe_end(st)
                if Ve is None:
                    break
                r = Ve - target
                if np.abs(r).max() < 1e2 * tol * scale:
                    ok = True; break
                J = np.zeros((n, n)); h = 1e-7; bad = False
                for i in range(n):
                    e = np.zeros(n); e[i] = h
                    a, b = safe_end(st + e), safe_end(st - e)
                    if a is None or b is None:
                        bad = True; break
                    J[:, i] = (a - b) / (2 * h)
                if bad:
                    break
                st = st + np.linalg.solve(J, -r)
            if ok:
                s_acc, theta, dth = st, th1, min(2 * dth, 1.0)
            else:
                dth *= 0.5
                if dth < 1e-3:
                    raise np.linalg.LinAlgError("The Riemann problem could not be solved: a vacuum, or waves too strong for the general solver?")
        states, waves = [VL], []
        for k in range(n):
            V, w = self.wave(states[-1], k, s_acc[k]); states.append(V); waves.append(w)
        return dict(s=s_acc, states=states, waves=waves, residual=float(np.abs(states[-1] - VR).max()))

    def _riemann(self, VL, VR, tol=1e-13, maxit=50, damped=False):
        VL, VR = np.array(VL, float), np.array(VR, float)
        L = self.eig(0.5 * (VL + VR))[2]
        s = np.zeros(self.n)
        for k in range(self.n):                      # linearised guess in the normalised eigenbasis
            r, _ = self.r_normalised(0.5 * (VL + VR), k)
            s[k] = (L[k] @ (VR - VL)) / (L[k] @ r)

        def end(s):
            V = VL
            for k in range(self.n):
                V, _ = self.wave(V, k, s[k])
            return V
        def safe_end(s):
            try:
                V = end(s)
                return V if np.all(np.isfinite(V)) else None
            except (np.linalg.LinAlgError, ValueError, FloatingPointError):
                return None
        for it in range(maxit):
            Ve = end(s) if not damped else safe_end(s)
            if Ve is None:                               # infeasible strengths: shrink towards the trivial solution
                s = 0.5 * s
                continue
            r = Ve - VR
            J = np.zeros((self.n, self.n)); h = 1e-7
            for i in range(self.n):
                e = np.zeros(self.n); e[i] = h
                J[:, i] = (end(s + e) - end(s - e)) / (2 * h)
            ds = np.linalg.solve(J, -r)
            if damped:                                   # step halving until the residual decreases
                lam_ = 1.0
                while lam_ > 1e-4:
                    Vn = safe_end(s + lam_ * ds)
                    if Vn is not None and np.abs(Vn - VR).max() < (1 - 1e-4 * lam_) * np.abs(r).max() + 1e-15:
                        break
                    lam_ *= 0.5
                ds = lam_ * ds
            s = s + ds
            if np.abs(ds).max() < tol * (1 + np.abs(s).max()):
                break
        states, waves = [VL], []
        for k in range(self.n):
            V, w = self.wave(states[-1], k, s[k]); states.append(V); waves.append(w)
        return dict(s=s, states=states, waves=waves, residual=float(np.abs(states[-1] - VR).max()))

    @staticmethod
    def region_at_zero(rp):
        """('outer', 0) left state, ('fan', k) inside the k-fan, ('star', k) state between wave k and k+1, ('outer', n)."""
        for k, w in enumerate(rp["waves"]):
            left_edge = w["head"] if w["type"] == "rare" else w["speed"]
            right_edge = w["tail"] if w["type"] == "rare" else w["speed"]
            if 0 < left_edge:
                return ("outer", 0) if k == 0 else ("star", k)
            if w["type"] == "rare" and left_edge <= 0 < right_edge:
                return ("fan", k + 1)
        return ("outer", len(rp["waves"]))


# ------------------------------------------------------------------------------------------- example systems
def euler_system(g=1.4):
    def A(V, mul, one):
        t, u, p = V; z = 0 * u
        return [[u, -t, z], [z, u, t], [z, g * p, u]]

    def U(V, mul, inv, one):
        t, u, p = V; r = inv(t)
        return [r, mul(r, u), p / (g - 1) + 0.5 * mul(mul(r, u), u)]

    def F(V, mul, inv, one):
        t, u, p = V; r = inv(t); E = p / (g - 1) + 0.5 * mul(mul(r, u), u)
        return [mul(r, u), mul(mul(r, u), u) + p, mul(u, E + p)]
    s = System(3, A, U, F, f"Euler gamma={g}")

    def V_of_U(Uc):
        r = Uc[0]; u = Uc[1] / r
        return jnp.stack([1.0 / r, u, (g - 1) * (Uc[2] - 0.5 * r * u * u)])
    s.V_of_U = V_of_U
    s.lam_range = lambda V: (V[1] - jnp.sqrt(g * V[2] * V[0]), V[1] + jnp.sqrt(g * V[2] * V[0]))
    return s


def swe_system(g=9.81):
    def A(V, mul, one):
        h, u = V
        return [[u, h], [g * one, u]]

    def U(V, mul, inv, one):
        h, u = V
        return [h, mul(h, u)]

    def F(V, mul, inv, one):
        h, u = V
        return [mul(h, u), mul(mul(h, u), u) + 0.5 * g * mul(h, h)]
    return System(2, A, U, F, "shallow water")


def van_der_waals(g=1.4, a=0.5, b=0.1):
    """Euler equations for a van der Waals gas, p = R T/(tau - b) - a/tau^2, e = c_v T - a/tau (gamma = 1 + R/c_v),
    variables V = (tau, u, p). A(V) is RATIONAL: rho c^2 = gamma tau (p + a/tau^2)/(tau - b) - 2a/tau^2.
    Reduces to the ideal gas for a = b = 0."""
    def A(V, mul, one, inv):
        t, u, p = V; z = 0 * u
        it = inv(t); it2 = mul(it, it)
        K = g * mul(mul(t, p + a * it2), inv(t - b * one)) - 2 * a * it2
        return [[u, -t, z], [z, u, t], [z, K, u]]

    def energy(V, mul, inv, one):
        t, u, p = V; r = inv(t)
        e = mul(p + a * mul(r, r), t - b * one) / (g - 1) - a * r
        return r, mul(r, e) + 0.5 * mul(mul(r, u), u)

    def U(V, mul, inv, one):
        t, u, p = V; r, E = energy(V, mul, inv, one)
        return [r, mul(r, u), E]

    def F(V, mul, inv, one):
        t, u, p = V; r, E = energy(V, mul, inv, one)
        return [mul(r, u), mul(mul(r, u), u) + p, mul(u, E + p)]
    s = System(3, A, U, F, f"van der Waals g={g} a={a} b={b}")

    def V_of_U(Uc):
        r = Uc[0]; u = Uc[1] / r; e = Uc[2] / r - 0.5 * u * u; t = 1.0 / r
        return jnp.stack([t, u, (g - 1) * (e + a * r) / (t - b) - a * r * r])

    def c(V):
        t, p = V[0], V[2]
        return jnp.sqrt(t * (g * t * (p + a / t ** 2) / (t - b) - 2 * a / t ** 2))
    s.V_of_U = V_of_U
    s.lam_range = lambda V: (V[1] - c(V), V[1] + c(V))
    return s


def planar_mhd(g=5.0 / 3.0, Bx=0.75):
    """Ideal MHD in a plane (w = B_z = 0, B_x constant, units with mu = 1), variables V = (tau, u, v, B_y, p).
    Five waves: fast-, slow-, entropy (contact), slow+, fast+; strictly hyperbolic while B_y != 0. Quasilinear form:
      tau_t + u tau_x - tau u_x = 0,   u_t + u u_x + tau (p_x + B_y B_y,x) = 0,   v_t + u v_x - tau B_x B_y,x = 0,
      B_y,t + u B_y,x + B_y u_x - B_x v_x = 0,   p_t + u p_x + g p u_x = 0."""
    def A(V, mul, one):
        t, u, v, b, p = V; z = 0 * u
        return [[u, -t, z, z, z],
                [z, u, z, mul(t, b), t],
                [z, z, u, -Bx * t, z],
                [z, b, -Bx * one, u, z],
                [z, g * p, z, z, u]]

    def U(V, mul, inv, one):
        t, u, v, b, p = V; r = inv(t)
        E = p / (g - 1) + 0.5 * (mul(mul(r, u), u) + mul(mul(r, v), v)) + 0.5 * (mul(b, b) + Bx * Bx * one)
        return [r, mul(r, u), mul(r, v), b, E]

    def F(V, mul, inv, one):
        t, u, v, b, p = V; r = inv(t)
        E = p / (g - 1) + 0.5 * (mul(mul(r, u), u) + mul(mul(r, v), v)) + 0.5 * (mul(b, b) + Bx * Bx * one)
        ps = p + 0.5 * (mul(b, b) + Bx * Bx * one)
        return [mul(r, u), mul(mul(r, u), u) + ps - Bx * Bx * one, mul(mul(r, u), v) - Bx * b,
                mul(b, u) - Bx * v, mul(E + ps, u) - Bx * (Bx * u + mul(b, v))]
    s = System(5, A, U, F, f"planar MHD g={g:.4g} Bx={Bx}")

    def V_of_U(Uc):
        r = Uc[0]; u = Uc[1] / r; v = Uc[2] / r; b = Uc[3]
        p = (g - 1) * (Uc[4] - 0.5 * r * (u * u + v * v) - 0.5 * (b * b + Bx * Bx))
        return jnp.stack([1.0 / r, u, v, b, p])

    def cfast(V):
        a2 = g * V[4] * V[0]; b2 = (Bx * Bx + V[3] * V[3]) * V[0]; bx2 = Bx * Bx * V[0]
        return jnp.sqrt(0.5 * (a2 + b2 + jnp.sqrt((a2 + b2) ** 2 - 4 * a2 * bx2)))
    s.V_of_U = V_of_U
    s.lam_range = lambda V: (V[1] - cfast(V), V[1] + cfast(V))
    return s


def rotated_burgers(R):
    """n decoupled Burgers equations (w_i)_t + (w_i^2/2)_x = 0 written in mixed variables V = R w (R constant, invertible):
    V_t + F(V)_x = 0 with F(V) = R (w_i^2/2)_i. A(V) = R diag(w) R^-1 is linear in V and its eigenvectors are constant, but
    the GRP_m solver is not told: it sees a coupled n x n conservation law. Exact solution family by family (Burgers)."""
    R = np.asarray(R, float); n = R.shape[0]; Ri = np.linalg.inv(R)

    def w_of(V):
        return [sum(Ri[i, j] * V[j] for j in range(n)) for i in range(n)]

    def A(V, mul, one):
        w = w_of(V)
        return [[sum(R[i, m] * Ri[m, j] * w[m] for m in range(n)) for j in range(n)] for i in range(n)]

    def U(V, mul, inv, one):
        return list(V)

    def F(V, mul, inv, one):
        w = w_of(V)
        G = [0.5 * mul(w[m], w[m]) for m in range(n)]
        return [sum(R[i, m] * G[m] for m in range(n)) for i in range(n)]
    return System(n, A, U, F, f"rotated Burgers n={n}")
