"""Exact GRP_m for the shallow-water equations: interface Taylor series of ANY order, EVERY wave configuration
(two rarefactions, rarefaction-shock, shock-rarefaction, two shocks, sonic fans, supersonic).

Variables: Riemann invariants P = R+ = u + 2c, M = R- = u - 2c. Then the equations are polynomial:
    P_t + lam+ P_x = 0,   M_t + lam- M_x = 0,   lam+ = (3P + M)/4,  lam- = (P + 3M)/4,
and h = (P - M)^2/(16 g), u = (P + M)/2. Data: polynomials (any degree) in conserved variables on each side.

The solution near the origin is assembled from (all as truncated power series of total order K):
 * outer regions OL, OR: Taylor polynomials in (x, t) from the data (Cauchy-Kowalevskaya), exact;
 * centred fans, in ray coordinates  x = X(alpha, t) = alpha t + sum_{j>=2} xi_j(alpha) t^j,
   P = sum_j P_j(alpha) t^j,  M = M_0(alpha) (exactly constant on the rays of a 1-fan). Order j is ONE linear ODE
       (P_0 - M_0) P_j'/2 + j P_j = -sum_{l<j} l xi'_{j-l+1} P_l - (1/2) sum_{0<p<j} P_p P'_{j-p},   xi_{j+1} = P_j/(4(j+1)),
   with head data from the outer region (Chebyshev collocation in alpha). Fans never depend on the star region.
 * star region S: an unknown Taylor polynomial in (x, t) that satisfies the PDE and, on each side, either the
   transmitted fan-tail value (R+ along the 1-fan tail, R- along the 2-fan tail) or the Rankine-Hugoniot conditions
   along an unknown shock path x_s(t) = sum_j s_j t^(j+1). The count is square at every order. Solved by Newton (JAX).
 * x = 0 is sampled in the region that contains it; sonic case: along the fan ray with X(alpha(t), t) = 0.
2-waves are handled by mirror symmetry (x -> -x, u -> -u maps R+(x) to -R-(-x)).
"""
import numpy as np
import jax
import jax.numpy as jnp
from numpy.polynomial import chebyshev as Ch
from . import swe
from .hodograph import invariants_series
from .series import bmul, TRI, dx, dt, compose, cheb, _scompose

jax.config.update("jax_enable_x64", True)
G = swe.G


# --------------------------------------------------------------------------- truncated series (numpy or jax)
def smul(a, b, K, xp=np):
    return xp.convolve(a, b)[:K + 1]


# --------------------------------------------------------------------------- outer regions (Cauchy-Kowalevskaya)
def ck(rp, rm, K):
    P = np.zeros((K + 1, K + 1)); M = np.zeros((K + 1, K + 1))
    P[:, 0] = rp[:K + 1]; M[:, 0] = rm[:K + 1]
    for q in range(K):
        rP = bmul((3 * P + M) / 4, dx(P), K)
        rM = bmul((P + 3 * M) / 4, dx(M), K)
        P[:K - q, q + 1] = -rP[:K - q, q] / (q + 1)
        M[:K - q, q + 1] = -rM[:K - q, q] / (q + 1)
    return P, M


# --------------------------------------------------------------------------- centred 1-fan in ray coordinates


def left_fan(PO, aH, aT, P0, K, N=48):
    """1-fan between head ray aH and tail ray aT; head data from the outer polynomial PO (R+).
    Returns node values of P_j and xi_j, plus tail series X_T(t), P_T(t)."""
    D, xn = cheb(N)
    al = 0.5 * (aH + aT) + 0.5 * (aT - aH) * xn          # node 0 = tail, node N = head
    D = D * 2 / (aT - aH)
    M0 = (4 * al - P0) / 3
    D0 = P0 - M0
    Pj = [np.full(N + 1, P0)]
    xi = {}
    I = np.eye(N + 1)
    for j in range(1, K + 1):
        XH = np.zeros(j + 1); XH[1] = aH
        for i in range(2, j + 1):
            XH[i] = xi[i][N]
        head = compose(PO[:j + 1, :j + 1], XH, j)[j]
        S = np.zeros(N + 1)
        for l in range(1, j):
            S -= (D @ xi[j - l + 1]) * l * Pj[l]
        for p in range(1, j):
            S -= 0.5 * Pj[p] * (D @ Pj[j - p])
        A = 0.5 * D0[:, None] * D + j * I
        A[N] = 0.0; A[N, N] = 1.0
        rhs = S.copy(); rhs[N] = head
        Pj.append(np.linalg.solve(A, rhs))
        xi[j + 1] = Pj[j] / (4 * (j + 1))
    XT = np.zeros(K + 1); XT[1] = aT
    for i in range(2, K + 1):
        XT[i] = xi[i][0]
    PT = np.array([Pj[j][0] for j in range(K + 1)])
    return dict(alpha=al, P=Pj, xi=xi, XT=XT, PT=PT, aH=aH, aT=aT, P0=P0, N=N)


def _taylor_at(nodes_vals, fan, a0, K):
    """Taylor coefficients in alpha at a0 of a function given at the Chebyshev nodes of the fan."""
    xn = np.cos(np.pi * np.arange(fan["N"] + 1) / fan["N"])
    c = Ch.chebfit(xn, nodes_vals, fan["N"])
    f = Ch.Chebyshev(c, domain=[fan["aH"], fan["aT"]]) if fan["aT"] > fan["aH"] else Ch.Chebyshev(c, domain=[fan["aT"], fan["aH"]])
    if fan["aT"] < fan["aH"]:
        raise ValueError("unexpected fan orientation")
    out, fac = [], 1.0
    for m in range(K + 1):
        out.append(f(a0) / fac)
        f = f.deriv(); fac *= (m + 1)
    return np.array(out)


def fan_at_x0(fan, K):
    """Sonic case: (P, M)(0, t) along the ray X(alpha(t), t) = 0 inside the fan."""
    xiT = {j: _taylor_at(fan["xi"][j], fan, 0.0, K) for j in range(2, K + 2) if j in fan["xi"]}
    PT = [_taylor_at(fan["P"][j], fan, 0.0, K) for j in range(K + 1)]
    a = np.zeros(K + 1)
    for _ in range(K + 1):                                  # alpha(t) = -sum_j xi_j(alpha(t)) t^(j-1)
        new = np.zeros(K + 1)
        for j, cj in xiT.items():
            if j - 1 <= K:
                comp = _scompose(cj, a, K)
                new[j - 1:] -= comp[:K + 2 - j]
        a = new
    P = np.zeros(K + 1)
    for j in range(K + 1):
        P[j:] += _scompose(PT[j], a, K)[:K + 1 - j]
    M = 4 * a / 3; M[0] -= fan["P0"] / 3                    # M_0(alpha) = (4 alpha - P_0)/3 on the rays
    return P, M, a


# --------------------------------------------------------------------------- star region
def _hquf(P, M, K, xp):
    d = (P - M)
    h = smul(d, d, K, xp) / (16 * G)
    u = (P + M) / 2
    q = smul(h, u, K, xp)
    f = smul(q, u, K, xp) + 0.5 * G * smul(h, h, K, xp)
    return h, q, f


def star_solve(K, left, right, Ps, Ms, tol=1e-13, maxit=60):
    """left/right: ("fan", X_T, value_T) with value = R+ (left) or R- (right) on the tail curve, or
    ("shock", P_outer, M_outer, sigma0). Returns star arrays (P, M) and shock paths."""
    tri = np.argwhere(TRI(K) > 0); ntri = len(tri)
    tri1 = np.argwhere(np.add.outer(np.arange(K + 1), np.arange(K + 1)) <= K - 1)
    nsL = K + 1 if left[0] == "shock" else 0
    nsR = K + 1 if right[0] == "shock" else 0

    def unpack(z):
        P = jnp.zeros((K + 1, K + 1)).at[tri[:, 0], tri[:, 1]].set(z[:ntri])
        M = jnp.zeros((K + 1, K + 1)).at[tri[:, 0], tri[:, 1]].set(z[ntri:2 * ntri])
        sL = z[2 * ntri:2 * ntri + nsL]; sR = z[2 * ntri + nsL:]
        return P, M, sL, sR

    def shock_res(P, M, Po, Mo, s):
        xs = jnp.concatenate([jnp.zeros(1), s[:K]])                     # x_s(t) up to t^K
        sig = s * jnp.arange(1, K + 2)                                    # x_s'(t) up to t^K
        hp, qp, fp = _hquf(compose(P, xs, K, jnp), compose(M, xs, K, jnp), K, jnp)
        hm, qm, fm = _hquf(compose(jnp.asarray(Po), xs, K, jnp), compose(jnp.asarray(Mo), xs, K, jnp), K, jnp)
        return [smul(sig, hp - hm, K, jnp) - (qp - qm), smul(sig, qp - qm, K, jnp) - (fp - fm)]

    def residual(z):
        P, M, sL, sR = unpack(z)
        rP = dt(P, jnp) + bmul((3 * P + M) / 4, dx(P, jnp), K, jnp)
        rM = dt(M, jnp) + bmul((P + 3 * M) / 4, dx(M, jnp), K, jnp)
        res = [rP[tri1[:, 0], tri1[:, 1]], rM[tri1[:, 0], tri1[:, 1]]]
        if left[0] == "fan":
            res.append(compose(P, jnp.asarray(left[1]), K, jnp) - jnp.asarray(left[2]))
        else:
            res += shock_res(P, M, left[1], left[2], sL)
        if right[0] == "fan":
            res.append(compose(M, jnp.asarray(right[1]), K, jnp) - jnp.asarray(right[2]))
        else:
            res += shock_res(P, M, right[1], right[2], sR)
        return jnp.concatenate(res)

    z = np.zeros(2 * ntri + nsL + nsR)
    z[0] = Ps; z[ntri] = Ms
    if nsL: z[2 * ntri] = left[3]
    if nsR: z[2 * ntri + nsL] = right[3]
    z = jnp.asarray(z)
    F = jax.jit(residual); J = jax.jit(jax.jacfwd(residual))
    for it in range(maxit):
        r = F(z)
        dz = jnp.linalg.solve(J(z), -r)
        z = z + dz
        if float(jnp.abs(dz).max()) < tol * (1 + float(jnp.abs(z).max())):
            break
    r = np.asarray(F(z))
    P, M, sL, sR = (np.asarray(v) for v in unpack(z))
    return dict(P=P, M=M, sL=sL, sR=sR, residual=float(np.abs(r).max()), iters=it + 1)


# --------------------------------------------------------------------------- driver
def mirror(rp, rm):
    s = (-1.0) ** np.arange(len(rp))
    return -rm * s, -rp * s


def grpm(UL, UR, dUL, dUR, d2UL=(0, 0), d2UR=(0, 0), K=8, N=48, hiL=(), hiR=()):
    """Exact Taylor coefficients of (h, q)(0, t) up to order K. Data on each side (conserved variables):
    U + U' x + U'' x^2/2 + sum_{j>=3} U^(j) x^j/j!, with hiL/hiR = (third, fourth, ... derivative): GRP_m data of
    any degree m. Returns dict with h, q, P = R+, M = R- (series in t) and the region containing x = 0."""
    Kd = K + 2
    rpL, rmL = invariants_series(UL, dUL, d2UL, Kd, hiL)
    rpR, rmR = invariants_series(UR, dUR, d2UR, Kd, hiR)
    WL, WR = swe.prim(np.asarray(UL, float)), swe.prim(np.asarray(UR, float))
    d = swe.rp_structure(WL, WR)
    Ps, Ms = d["us"] + 2 * d["cs"], d["us"] - 2 * d["cs"]
    reg = d["region"]
    out = dict(region=reg, left=d["left"], right=d["right"])
    if reg == "L":
        PO, MO = ck(rpL, rmL, K); P, M = PO[0], MO[0]
    elif reg == "R":
        PO, MO = ck(rpR, rmR, K); P, M = PO[0], MO[0]
    elif reg == "fanL":
        PO, MO = ck(rpL, rmL, K + 1)
        fan = left_fan(PO, (rpL[0] + 3 * rmL[0]) / 4, (Ps + 3 * Ms) / 4, rpL[0], K + 1, N)
        P, M, _ = fan_at_x0(fan, K)
    elif reg == "fanR":
        mp, mm = mirror(rpR, rmR)
        PO, MO = ck(mp, mm, K + 1)
        Psm, Msm = -Ms, -Ps
        fan = left_fan(PO, (mp[0] + 3 * mm[0]) / 4, (Psm + 3 * Msm) / 4, mp[0], K + 1, N)
        Pm, Mm, _ = fan_at_x0(fan, K)
        P, M = -Mm, -Pm
    else:
        if d["left"] == "rare":
            PO, _ = ck(rpL, rmL, K)
            fan = left_fan(PO, (rpL[0] + 3 * rmL[0]) / 4, (Ps + 3 * Ms) / 4, rpL[0], K, N)
            left = ("fan", fan["XT"], fan["PT"])
        else:
            PO, MO = ck(rpL, rmL, K)
            left = ("shock", PO, MO, d["SL"])
        if d["right"] == "rare":
            mp, mm = mirror(rpR, rmR)
            PO2, _ = ck(mp, mm, K)
            fan = left_fan(PO2, (mp[0] + 3 * mm[0]) / 4, (-Ms + 3 * -Ps) / 4, mp[0], K, N)
            right = ("fan", -fan["XT"], -fan["PT"])
        else:
            PO2, MO2 = ck(rpR, rmR, K)
            right = ("shock", PO2, MO2, d["SR"])
        st = star_solve(K, left, right, Ps, Ms)
        P, M = st["P"][0], st["M"][0]
        out.update(star_residual=st["residual"], newton_iters=st["iters"], sL=st["sL"], sR=st["sR"])
    h, q, _ = _hquf(np.asarray(P), np.asarray(M), K, np)
    out.update(h=h, q=q, P=np.asarray(P), M=np.asarray(M))
    return out
