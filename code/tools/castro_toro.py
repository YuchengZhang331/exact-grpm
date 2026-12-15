"""Castro & Toro (J. Comput. Phys. 227, 2008), Test 2 with an initial pressure jump: the solver of Toro and Titarev (TT) of order K in
conserved variables Q = (rho, rho u, E), with the exact Riemann solver for the leading term; our exact GRP_m series; and the fine-grid
reference, the random choice method with Castro and Toro's interface extraction. Figure 3 of the paper.

  TT : Q(0,t) = C_0 + sum_k C_k t^k. C_0 = Godunov state of the Riemann problem of Q_L(0-), Q_R(0+). The spatial derivatives at the
       interface are the Godunov states of the LINEARISED Riemann problems d_t D + A(C_0) d_x D = 0 with data d_x^k Q_L(0-), d_x^k Q_R(0+);
       C_k = G^(k)(D^(0..k)) / k! by Cauchy-Kowalevskaya.

Run (from code/):  python3 -W ignore tools/castro_toro.py      (the reference, 128 000 cells; GPU recommended) -> results/castro_toro_rcm.npz
"""
import os as _os, sys as _sys                                                     # code/ and code/tools/ on the path, run from code/
_CODE = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_p for _p in (_CODE, _os.path.join(_CODE, "tools")) if _p not in _sys.path]
_os.chdir(_CODE)
import os
import numpy as np
import jax
import jax.numpy as jnp
from math import factorial
from grpkit import rp_general as RG, grpm_general as GG, ref_euler as RE

G = 1.4


def ct_data(x, dp):
    """The data of Test 2 (primitive variables) at the points x."""
    rL = 1.433903078 + 0.8 * np.sin(np.pi * (x - 0.3) / 2) + 0.1 * np.sin(5 * np.pi * (x - 0.3) / 2)
    uL = 0.5 * (x - 0.8) ** 4 - 0.17355
    pL = 9.9838 + 2 * (x - 0.3) ** 4 + dp * 10.0
    rR = 1 + 0.8 * np.sin(np.pi * x / 2) + 0.1 * np.sin(5 * np.pi * x / 2)
    uR = 0.5 * (x - 0.5) ** 4
    pR = 10 + 2 * x ** 4
    left = x < 0
    return np.where(left, rL, rR), np.where(left, uL, uR), np.where(left, pL, pR)


def ct_taylor(dp, K):
    """Taylor coefficients at x = 0-/0+ of the Test 2 data (primitive), length K+1."""
    j = np.arange(K + 1); f = np.array([float(factorial(i)) for i in j])

    def sin_series(a, x0):            # sin(a (x - x0)) at x = 0
        return a ** j * np.sin(-a * x0 + j * np.pi / 2) / f

    def poly4(x0):                    # (x - x0)^4
        c = np.zeros(K + 1)
        for k in range(5):
            if k <= K:
                c[k] = factorial(4) / (factorial(k) * factorial(4 - k)) * (-x0) ** (4 - k)
        return c
    one = np.eye(1, K + 1)[0]
    rL = 1.433903078 * one + 0.8 * sin_series(np.pi / 2, 0.3) + 0.1 * sin_series(5 * np.pi / 2, 0.3)
    uL = 0.5 * poly4(0.8) - 0.17355 * one
    pL = (9.9838 + dp * 10.0) * one + 2 * poly4(0.3)
    rR = one + 0.8 * sin_series(np.pi / 2, 0.0) + 0.1 * sin_series(5 * np.pi / 2, 0.0)
    uR = 0.5 * poly4(0.5)
    pR = 10 * one + 2 * poly4(0.0)
    return (rL, uL, pL), (rR, uR, pR)


def van_der_corput(n, base=2):
    out = np.zeros(n)
    for k in range(n):
        i, f, x = k + 1, 1.0 / base, 0.0
        while i > 0:
            x += f * (i % base); i //= base; f /= base
        out[k] = x
    return out


def cpu():
    return jax.default_device(jax.devices("cpu")[0])


# ----------------------------------------------------------------------------------------------- series helpers
def smul(a, b, K):
    return np.convolve(a, b)[:K + 1]


def sinv(a, K):
    b = np.zeros(K + 1); b[0] = 1.0 / a[0]
    for k in range(1, K + 1):
        b[k] = -np.dot(a[1:k + 1], b[k - 1::-1][:k]) / a[0]
    return b


def V_to_Q(tau, u, p, K):
    """Series (tau, u, p) -> conserved series (rho, rho u, E)."""
    r = sinv(tau, K); m = smul(r, u, K)
    return np.array([r, m, p[:K + 1] / (G - 1) + 0.5 * smul(m, u, K)])


def Q_to_V(rho, m, E, K):
    tau = sinv(rho, K); u = smul(m, tau, K)
    return np.array([tau, u, (G - 1) * (E[:K + 1] - 0.5 * smul(m, u, K))])


def data_V(dp, K):
    """One-sided Taylor coefficients (length K+1) of the Test 2 data in V = (tau, u, p)."""
    (rL, uL, pL), (rR, uR, pR) = ct_taylor(dp, K)
    return np.array([sinv(rL, K), uL, pL]), np.array([sinv(rR, K), uR, pR])


def cons_jacobian_eig(V):
    """Eigen-decomposition of the conserved Jacobian dF/dQ at the state V = (tau, u, p) (via the similarity transform
    A_Q = U_V A_V U_V^-1)."""
    S = RG.euler_system(G)
    t, u, p = V
    UV = np.array([[-1 / t ** 2, 0, 0], [-u / t ** 2, 1 / t, 0], [-0.5 * u * u / t ** 2, u / t, 1 / (G - 1)]])
    lam, RV, LV = S.eig(np.asarray(V, float))
    return lam, UV @ RV, LV @ np.linalg.inv(UV)


def godunov_linear(lam, R, L, DL, DR):
    """Godunov state (x/t = 0) of the linear Riemann problem with eigen-decomposition (lam, R, L), data DL | DR."""
    out = np.zeros_like(DL)
    for i in range(len(lam)):
        a = L[i] @ DL if lam[i] > 0 else (L[i] @ DR if lam[i] < 0 else 0.5 * L[i] @ (DL + DR))
        out = out + a * R[:, i]
    return out


def leading_state(VL0, VR0):
    """V at x/t = 0 of the classical Riemann problem (exact)."""
    S = RG.euler_system(G)
    rp = S.riemann(VL0, VR0); reg = S.region_at_zero(rp)
    if reg[0] == "outer":
        return np.asarray(VL0 if reg[1] == 0 else VR0, float)
    if reg[0] == "star":
        return np.asarray(rp["states"][reg[1]], float)
    k = reg[1] - 1
    return GG.fan_profile(S, rp["states"][k], k, np.array([0.0]))[:, 0]


# ----------------------------------------------------------------------------------------------- the solvers
def exact_series(dp, K=10, N=48):
    """Our exact GRP_m interface series, conserved variables, coefficients (3, K+1)."""
    VxL, VxR = data_V(dp, K + 2)
    with cpu():
        o = GG.grpm(RG.euler_system(G), VxL, VxR, K=K, N=N)
    return V_to_Q(*o["V"], K), o


def tt_series(dp, K=4):
    VxL, VxR = data_V(dp, K)
    V0 = leading_state(VxL[:, 0], VxR[:, 0])
    lam, R, L = cons_jacobian_eig(V0)
    QxL, QxR = V_to_Q(*VxL, K), V_to_Q(*VxR, K)                      # conserved x-series of the data
    Dx = np.zeros((3, K + 1)); Dx[:, 0] = V_to_Q(*[np.r_[v, np.zeros(K)] for v in V0], K)[:, 0]
    for k in range(1, K + 1):                                     # Taylor coefficients d_x^k Q / k! (linear: same as derivatives)
        Dx[:, k] = godunov_linear(lam, R, L, QxL[:, k], QxR[:, k])
    Vx = Q_to_V(*Dx, K)                                           # polynomial data with these derivatives -> CK
    S = RG.euler_system(G)
    C = GG.ck_general(S.A_fn, Vx, K)
    return V_to_Q(*C[:, 0, :], K)


def series_values(C, t, M=None):
    M = C.shape[1] - 1 if M is None else M
    return np.stack([np.polyval(C[c, :M + 1][::-1], t) for c in range(C.shape[0])], -1)


# ----------------------------------------------------------------------------------------------- references
def data_averages(dp, N):
    """Cell averages (5-point Gauss) of the conserved Test 2 data on [-1, 1]; x = 0 is a face."""
    dx = 2.0 / N; xc = -1 + (np.arange(N) + 0.5) * dx; U0 = np.zeros((3, N))
    gp, gw = np.polynomial.legendre.leggauss(5)
    for gq, w in zip(gp, gw):
        r, u, p = ct_data(xc + 0.5 * dx * gq, dp)
        U0 += 0.5 * w * np.array([r, r * u, p / (G - 1) + 0.5 * r * u * u])
    smax = 1.3 * np.max(np.abs(U0[1] / U0[0]) + np.sqrt(G * (G - 1) * (U0[2] - 0.5 * U0[1] ** 2 / U0[0]) / U0[0]))
    return U0, dx, smax


def _rcm_face(U, dx, dt, thetas, nsteps):
    """Glimm's random choice method on staggered grids (two half steps per step, exact Riemann solutions sampled at
    van der Corput points). After each full step x = 0 is a face again; the interface value is the Godunov state of the
    Riemann problem between the two neighbouring cells (Castro & Toro's extraction)."""
    m = U.shape[1] // 2

    def half(V, theta):
        Vp = jnp.pad(V, ((0, 0), (1, 1)), mode="edge")
        W = RE._prim(Vp)
        xi = (theta - 0.5) * dx / (0.5 * dt)
        r, u, p = RE.rp_sample(W[0, :-1], W[1, :-1], W[2, :-1], W[0, 1:], W[1, 1:], W[2, 1:], xi)
        return RE._cons(jnp.stack([r, u, p]))

    def step(U, th):
        Un = half(half(U, th[0]), th[1])[:, 1:-1]
        W = RE._prim(Un[:, m - 1:m + 1])
        r, u, p = RE.rp_sample(W[0, 0], W[1, 0], W[2, 0], W[0, 1], W[1, 1], W[2, 1], 0.0)
        return Un, RE._cons(jnp.stack([r, u, p]))
    return jax.lax.scan(step, U, thetas.reshape(nsteps, 2))


_rcm_face_jit = jax.jit(_rcm_face, static_argnames=("nsteps",))


def rcm_reference(dp, N, T, cfl=0.9):
    """RCM on [-1, 1] with N cells (Courant number at most 0.45 per half step). Returns t, Q(0, t)."""
    U0, dx, smax = data_averages(dp, N)
    nsteps = int(np.ceil(T / (cfl * dx / smax))); dt = T / nsteps
    th = jnp.asarray(van_der_corput(2 * nsteps))
    _, hist = _rcm_face_jit(jnp.asarray(U0), float(dx), float(dt), th, nsteps)
    return dt * np.arange(1, nsteps + 1), np.asarray(hist)


# ----------------------------------------------------------------------------------------------- precomputation
RES = "results/castro_toro_rcm.npz"


def compute(dp=10.0, T=0.01, N=128000, keep=3000):
    """The reference of Figure 3: random choice method with N cells (GPU recommended)."""
    import time
    t0 = time.time(); t, q = rcm_reference(dp, N, T)
    idx = np.unique(np.linspace(0, len(t) - 1, min(keep, len(t))).astype(int))
    out = dict(dp=dp, T=T, Ns=np.array([N]), **{f"rcm_{N}_t": t[idx], f"rcm_{N}_Q": q[idx]})
    print(f"RCM N={N}: {len(t)} steps, {time.time() - t0:.0f}s", flush=True)
    np.savez_compressed(RES, **out)
    return out


def castro_toro_data(dp=10.0, T=0.01, nt=400):
    """Curves of Figure 3: TT of orders 1..4 and the exact series of orders 0..10 at x = 0, and the stored reference."""
    R = dict(np.load(os.path.join(_CODE, RES)))
    t = np.linspace(0, T, nt)
    Cex, o = exact_series(dp, K=10)
    Ctt = tt_series(dp, 4)
    q = {"TT": {k: series_values(Ctt, t, k)[:, 1] for k in range(1, 5)},
         "exact": {k: series_values(Cex, t, k)[:, 1] for k in range(0, 11)}}
    return dict(t=t, q=q, R=R, Cex=Cex, Ctt=Ctt, dp=dp, T=T, types=o["types"], region=o["region"])


if __name__ == "__main__":
    compute()
