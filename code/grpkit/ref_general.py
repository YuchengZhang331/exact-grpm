"""Fine-grid reference for the interface value U(0, t) of a GENERAL system (JAX, float64): MUSCL-Hancock with MC-limited
slopes in the system variables V and the HLL flux (Davis wave-speed estimates). Needs only the system's U(V), F(V)
(as in rp_general.System, evaluated with elementwise arithmetic), the inverse map V(U) and the extreme eigenvalues
lam_range(V) -> (lam_min, lam_max). Polynomial data in V on each side, held constant beyond |x| = X0.
"""
from functools import partial
import operator
import numpy as np
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)


def mc(a, b):
    m = jnp.minimum(jnp.minimum(2 * jnp.abs(a), 2 * jnp.abs(b)), 0.5 * jnp.abs(a + b))
    return jnp.where(a * b > 0, jnp.sign(a) * m, 0.0)


def make_runner(sys, V_of_U, lam_range):
    Uf = lambda V: jnp.stack(sys.U_fn([V[i] for i in range(sys.n)], operator.mul, lambda x: 1.0 / x, 1.0))
    Ff = lambda V: jnp.stack(sys.F_fn([V[i] for i in range(sys.n)], operator.mul, lambda x: 1.0 / x, 1.0))

    def step(U, dt, dx):
        V = V_of_U(U)
        Vp = jnp.pad(V, ((0, 0), (2, 2)), mode="edge")
        dV = mc(Vp[:, 1:-1] - Vp[:, :-2], Vp[:, 2:] - Vp[:, 1:-1])
        Vc = Vp[:, 1:-1]
        VL, VR = Vc - 0.5 * dV, Vc + 0.5 * dV
        corr = 0.5 * dt / dx * (Ff(VL) - Ff(VR))
        UL, UR = Uf(VL) + corr, Uf(VR) + corr
        a, b = V_of_U(UR[:, :-1]), V_of_U(UL[:, 1:])                     # left / right states at each face
        la, ha = lam_range(a); lb, hb = lam_range(b)
        SL, SR = jnp.minimum(la, lb), jnp.maximum(ha, hb)
        Fa, Fb, Ua, Ub = Ff(a), Ff(b), Uf(a), Uf(b)
        Fhll = (SR * Fa - SL * Fb + SL * SR * (Ub - Ua)) / (SR - SL)
        Fi = jnp.where(SL >= 0, Fa, jnp.where(SR <= 0, Fb, Fhll))
        return U - dt / dx * (Fi[:, 1:] - Fi[:, :-1])

    @partial(jax.jit, static_argnames=("nsteps",))
    def run(U, dx, dt, nsteps):
        m = U.shape[1] // 2

        def body(U, _):
            U = step(U, dt, dx)
            return U, V_of_U(0.5 * (U[:, m - 1:m] + U[:, m:m + 1]))[:, 0]
        return jax.lax.scan(body, U, None, length=nsteps)
    return Uf, run


def poly_averages(sys, Uf, VxL, VxR, L, N, X0, ngauss=5):
    """Cell averages of U(V(x)) for x-series data VxL, VxR (n, deg+1) in the system variables."""
    dx = 2 * L / N
    xc = -L + (np.arange(N) + 0.5) * dx
    gp, gw = np.polynomial.legendre.leggauss(ngauss)
    U = np.zeros((sys.n, N))
    for gq, w in zip(gp, gw):
        x = np.clip(xc + 0.5 * dx * gq, -X0, X0)
        VLx = np.array([np.polyval(np.asarray(c)[::-1], x) for c in VxL])
        VRx = np.array([np.polyval(np.asarray(c)[::-1], x) for c in VxR])
        V = np.where(x[None, :] < 0, VLx, VRx)
        U += 0.5 * w * np.asarray(Uf(jnp.asarray(V)))
    return U, dx


def interface_history(sys, V_of_U, lam_range, VxL, VxR, T, L, N, smax, X0, cfl=0.8):
    Uf, run = make_runner(sys, V_of_U, lam_range)
    U0, dx = poly_averages(sys, Uf, VxL, VxR, L, N, X0)
    nsteps = int(np.ceil(T / (cfl * dx / smax))); dt = T / nsteps
    _, hist = run(jnp.asarray(U0), float(dx), float(dt), nsteps)
    return dt * np.arange(1, nsteps + 1), np.asarray(hist)
