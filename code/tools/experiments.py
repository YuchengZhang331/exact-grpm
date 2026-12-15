"""Experiments of the paper (paper/exact_grpm_general.tex): the implementations against exact solutions and against each other.

Two implementations of the same equations are compared throughout:
  A = grpkit.grpm_general (JAX; the outer regions and exterior fans first, then the star regions, paths and interior fans in one
      residual; robust jump conditions, narrow fans, scaled variables)
  B = code/grpm_solver.py (numpy; the level matrices are assembled explicitly from the formulas of the paper, conservative jump
      conditions, its own general Riemann solver; no waves of vanishing strength)

exact_solutions           exact solutions, orders 0..16: decoupled Burgers equations in mixed variables; Euler flows with shocks,
                          contacts and fans (gamma = 3, projective symmetry of gas dynamics); transport through an interior fan from
                          both sides (rational fluxes); rays that bend at x = 0 inside an exterior and an interior fan; a curved
                          interior shock; and the error of B against N for two flows with x = 0 inside a fan
a_vs_b                    A (N = 32) against B (N = 24; also N = 32 if x = 0 lies in a fan): the test of Castro and Toro, random
                          Euler problems, van der Waals gas, planar MHD, random MHD problems
castro_toro_coefficients  Taylor coefficients of TT and the exact ones for the test of Castro and Toro
units                     the same problems in other units (masses, velocities; physical units for the exact Euler flows)
run_times                 run times for the test of Castro and Toro (run it alone on an idle machine)

Run:  JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 python3 -W ignore tools/experiments.py exact_solutions a_vs_b castro_toro_coefficients units
      JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 python3 -W ignore tools/experiments.py run_times
-> results/<part>.json
"""
import os as _os, sys as _sys                                                     # code/ and code/tools/ on the path, run from code/
_CODE = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_p for _p in (_CODE, _os.path.join(_CODE, "tools")) if _p not in _sys.path]
_os.chdir(_CODE)
import json, os, sys, time
from math import comb, factorial
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import grpm_solver as B                                                       # noqa: E402
import euler_problems as EB                                                       # noqa: E402
from grpkit import rp_general as RG, grpm_general as GG          # noqa: E402

NB = 24                                                                       # Chebyshev degree in fans unless stated otherwise
mul = lambda a, b: np.convolve(a, b)[:len(a)]


# ==================================================================================================== systems for implementation B
def euler_B(g):
    e = EB.Euler(g); return e.A, e.U, e.F


def vdw_B(g=1.4, a=0.5, b=0.1):
    def A(V): t, u, p = V; r = 1 / t; return [[u, -t, 0 * t], [0 * t, u, t], [0 * t, g * t * (p + a * r * r) / (t - b) - 2 * a * r * r, u]]
    def U(V): t, u, p = V; r = 1 / t; return [r, r * u, r * ((p + a * r * r) * (t - b) / (g - 1) - a * r) + 0.5 * r * u * u]
    def F(V): t, u, p = V; r, m, E = U(V); return [m, m * u + p, u * (E + p)]
    return A, U, F


def mhd_B(g=5 / 3, Bx=0.75):
    def A(V):
        t, u, v, b, p = V; z = 0 * u
        return [[u, -t, z, z, z], [z, u, z, t * b, t], [z, z, u, -Bx * t, z], [z, b, z - Bx, u, z], [z, g * p, z, z, u]]
    def E(V): t, u, v, b, p = V; return p / (g - 1) + 0.5 * (u * u + v * v) / t + 0.5 * b * b
    def U(V): t, u, v, b, p = V; r = 1 / t; return [r, r * u, r * v, b, E(V)]
    def F(V): t, u, v, b, p = V; r = 1 / t; return [r * u, r * u * u + p + 0.5 * b * b, r * u * v - Bx * b, u * b - Bx * v, u * (E(V) + p + 0.5 * b * b) - Bx * b * v]
    return A, U, F


def burgers_B(Rm):
    Rm = np.array(Rm, float); Ri = np.linalg.inv(Rm); n = len(Rm)
    lin = lambda M, x: [sum((M[i, a] * x[a] for a in range(1, n)), M[i, 0] * x[0]) for i in range(n)]
    def A(V):
        w = lin(Ri, V); return [[sum((Rm[a, i] * Ri[i, b] * w[i] for i in range(1, n)), Rm[a, 0] * Ri[0, b] * w[0]) for b in range(n)] for a in range(n)]
    return A, (lambda V: [1.0 * v for v in V]), (lambda V: lin(Rm, [0.5 * x * x for x in lin(Ri, V)]))


SLOW, FAST = (-2.0, 0.22, 0.18), (1.9, -0.23, 0.27)                             # a(w) = a0 + d w + e / (2 + w)


def transport_A():
    """(q-, w, q+): Burgers' equation for w, and q+-_t + (a+-(w) q+-)_x = 0 with a- < w < a+; conserved variables, rational fluxes."""
    def sp(w, one, mul_, inv):
        i = inv(2 * one + w); return [(a * one + d * w + e * i, d * one - e * mul_(i, i)) for a, d, e in (SLOW, FAST)]

    def A(V, mul_, one, inv):
        q, w, z = V; (s, ds), (f, df) = sp(w, one, mul_, inv); o = 0 * one
        return [[s, mul_(ds, q), o], [o, w, o], [o, mul_(df, z), f]]

    def F(V, mul_, inv, one):
        q, w, z = V; (s, _), (f, _) = sp(w, one, mul_, inv); return [mul_(s, q), 0.5 * mul_(w, w), mul_(f, z)]
    return RG.System(3, A, lambda V, m, i, o: list(V), F, "transport through a fan")


def transport_B():
    def sp(w): i = 1 / (2 + w); return [(a + d * w + e * i, d - e * i * i) for a, d, e in (SLOW, FAST)]
    def A(V): q, w, z = V; (s, ds), (f, df) = sp(w); o = 0 * w; return [[s, ds * q, o], [o, w, o], [o, df * z, f]]
    def F(V): q, w, z = V; (s, _), (f, _) = sp(w); return [s * q, 0.5 * w * w, f * z]
    return A, (lambda V: [1.0 * v for v in V]), F


# ==================================================================================================== helpers
def rel_err(V, W, sc):
    """Error of every order: |V_j - W_j| / |W_j| in the maximum norm of the components divided by sc."""
    V, W, sc = np.asarray(V, float), np.asarray(W, float), np.asarray(sc, float)[:, None]
    return np.abs((V - W) / sc).max(axis=0) / np.maximum(np.abs(W / sc).max(axis=0), 1e-300)


def run_A(S, VL, VR, K, clear=True, **kw):
    """A, and its time.  clear: free the compiled functions afterwards (the memory would grow from problem to problem).
    The warnings of A (its error estimate) are printed, kept in o["warnings"] and passed on."""
    import warnings
    pad = lambda v: np.hstack([np.asarray(v, float)[:, :K + 1], np.zeros((len(v), K + 3))])[:, :K + 3]
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always", UserWarning)
        t = time.time(); o = GG.grpm(S, pad(VL), pad(VR), K=K, **kw); t = time.time() - t
    o["warnings"] = [str(x.message) for x in w if issubclass(x.category, UserWarning)]
    for m in o["warnings"]:
        print("  A warns:", m[:150], flush=True)
        warnings.warn(m, UserWarning, stacklevel=2)                          # for the caller, too
    if clear:
        GG.clear_caches()
    return o, t


def run_B(fs, VL, VR, K, N=NB, riemann=None):
    t = time.time(); s = B.solve_grpm(*fs, np.asarray(VL, float)[:, :K + 1], np.asarray(VR, float)[:, :K + 1], K, N=N, riemann=riemann); return s, time.time() - t


def short(w):
    return "/".join({"rare": "R", "fan": "R", "shock": "S", "contact": "C"}[x] for x in w)


def burgers_series(w, K):
    """w(0,t) for w_t + w w_x = 0 with w(x,0) = sum w_i x^i (no wave at x = 0)."""
    from grpkit.hodograph import scompose
    x0 = np.zeros(K + 1); w = np.asarray(w, float)[:K + 1]
    for _ in range(K + 2):
        x0 = np.r_[0.0, -scompose(w, x0, K)[:K]]
    return scompose(w, x0, K)


# ==================================================================================================== exact solutions
BURGERS = {"interior fan around $x=0$": (3, (-2.0, -0.5, 1.5), (-1.5, 0.5, 2.0)), "interior fan around $x=0$, two shocks": (3, (-1.5, -0.5, 2.0), (-2.0, 0.5, 1.5)),
           "interior shock": (3, (-2.0, 0.8, 1.5), (-1.5, 0.3, 2.0)), "two interior fans": (4, (-3.0, -1.3, 0.3, 2.0), (-2.6, -0.7, 0.9, 2.5))}
EULER3 = {"two shocks": ((1.0, 1.1, 1.0), (0.7, -0.65, 0.6)), "two strong shocks": ((1.0, 6.0, 1.0), (0.5, -5.0, 0.2)),
          "shock tube": ((1.0, 0.2, 1.0), (0.45, 0.2, 0.3)), "shock tube, pressure ratio $1000$": ((1.0, -0.6, 10.0), (0.125, -0.6, 0.01)),
          "shock tube, $x=0$ in the fan": ((1.0, 1.45, 1.0), (0.45, 1.45, 0.3)), "two rarefactions": ((0.9, -0.6, 0.8), (1.1, 0.85, 1.1))}


def euler3(L, R, K, a=1.0, g=3.0):
    """Data rho, p constant and u = u_0 + a x on each side. Exact interface value: (rho, u, p) = (rho_0/D, u_0/D, p_0/D^3), D = 1 + a t,
    with (rho_0, u_0, p_0) the state at x/t = 0 of the classical Riemann problem (any shocks, contacts and rarefactions)."""
    d = []
    for r, u, p in (L, R):
        v = np.zeros((3, K + 1)); v[:, 0] = 1 / r, u, p; v[1, 1] = a; d.append(v)
    WL, WR = (np.array(w, float)[:, None] for w in (L, R)); ps, us, _ = EB.star(WL, WR, g); r0, u0, p0 = EB.sample(WL, WR, ps, us, 0.0, g)[:, 0]
    ex = np.zeros((3, K + 1)); ex[0, 0] = 1 / r0; ex[0, 1] = a / r0; j = np.arange(K + 1); ex[1] = u0 * (-a) ** j; ex[2] = p0 * (j + 1) * (j + 2) / 2 * (-a) ** j
    pr = EB.GRP(lambda x: list(L), lambda x: list(R), gamma=g); st, wv = EB.order_0(pr)
    return d[0], d[1], ex, np.array([1 / r0, np.sqrt(g * p0 / r0), p0]), (st, wv)


def transport_exact(VL, VR):
    """Characteristics inside the fan w = x/t: the value at (0,t) comes from the edge e at the time r t and from the foot (e - a(e)) r t."""
    from scipy.integrate import quad
    out = np.zeros_like(VL)
    for row, (a0, d, e), src in ((0, SLOW, VR), (2, FAST, VL)):
        w = src[1, 0]; a = lambda x: a0 + d * x + e / (2 + x); da = lambda x: d - e / (2 + x) ** 2
        r = np.exp(-quad(lambda x: 1 / (a(x) - x), w, 0, epsabs=1e-15, epsrel=1e-14)[0]); H = np.exp(-quad(lambda x: da(x) / (a(x) - x), w, 0, epsabs=1e-15, epsrel=1e-14)[0])
        out[row] = H * src[row] * ((w - a(w)) * r) ** np.arange(src.shape[1])
    return out


BENT = dict(a=-1.0, qL=0.5, wL=-0.36, qR=0.2, b=0.5, wR=0.6, bz=2.0, zL=1.0, zR=2.0)       # q: speed a; z: speed bz (interior fan)


def bent_A(interior):
    """q_t + a q_x = 0, w_t + (w^2/2 + q w)_x = 0 (and z_t + bz z_x = 0): conserved variables, speeds a < w + q (< bz)."""
    a, bz = BENT["a"], BENT["bz"]

    def A(V, mul_, one, inv):
        q, w = V[0], V[1]; o = 0 * one; rows = [[a * one, o], [w, w + q]]
        return rows if not interior else [rows[0] + [o], rows[1] + [o], [o, o, bz * one]]

    def F(V, mul_, inv, one):
        q, w = V[0], V[1]; f = [a * q, 0.5 * mul_(w, w) + mul_(q, w)]
        return f if not interior else f + [bz * V[2]]
    return RG.System(3 if interior else 2, A, lambda V, m, i, o: list(V), F, "rays that bend at x = 0")


def bent_B(interior):
    a, bz = BENT["a"], BENT["bz"]

    def A(V):
        q, w = V[0], V[1]; o = 0 * w; rows = [[a + o, o], [w, w + q]]
        return rows if not interior else [rows[0] + [o], rows[1] + [o], [o, o, bz + o]]

    def F(V):
        q, w = V[0], V[1]; f = [a * q, 0.5 * w * w + q * w]
        return f if not interior else f + [bz * V[2]]
    return A, (lambda V: [1.0 * v for v in V]), F


def bent_exact(K, interior):
    """x = 0 inside the w-fan, right of the contact x = a t, where q = qR + b (x - a t). Along a ray dX/dt = w + q and dw/dt = -b w, so
    X(alpha, t) = (alpha - qR) sinh(bt)/b + (qR (e^{bt} - 1) - a (e^{bt} - 1 - bt))/b, and X(alpha(t), t) = 0 gives
    w(0,t) = (alpha(t) - qR) e^{-bt} = -e^{-bt} (qR (e^{bt} - 1) - a (e^{bt} - 1 - bt)) / sinh(bt),  q(0,t) = qR - a b t."""
    a, b, qR = BENT["a"], BENT["b"], BENT["qR"]; j = np.arange(K + 2); f = np.array([float(factorial(i)) for i in j])
    ep, em = b ** j / f, (-b) ** j / f                                          # e^{bt}, e^{-bt}
    num = (qR - a) * ep; num[0] -= qR - a; num[1] += a * b                      # qR (e^{bt} - 1) - a (e^{bt} - 1 - bt)
    w = -mul(em[:K + 1], mul(num[1:], spow(0.5 * (ep - em)[1:], -1.0)))       # both divided by t
    q = np.zeros(K + 1); q[0], q[1] = qR, -a * b
    return np.array([q, w] + ([np.r_[BENT["zL"], np.zeros(K)]] if interior else []))


def bent_data(K, interior):
    L, R = np.zeros((3 if interior else 2, K + 1)), np.zeros((3 if interior else 2, K + 1))
    L[:2, 0], R[:2, 0], R[0, 1] = (BENT["qL"], BENT["wL"]), (BENT["qR"], BENT["wR"]), BENT["b"]
    if interior:
        L[2, 0], R[2, 0] = BENT["zL"], BENT["zR"]
    return L, R


def exact_solutions(K=16, seed=11):
    rows = []

    def add(family, name, waves, region, K, ex, sc, A_, tA, B_, tB, unknowns):
        eA, eB = (rel_err(v, ex, sc) if v is not None else None for v in (A_, B_))
        rows.append(dict(family=family, name=name, waves=waves, region=region, K=K, errA=None if eA is None else eA.tolist(), errB=None if eB is None else eB.tolist(),
                         secondsA=tA, secondsB=tB, unknowns=unknowns, size=np.abs(np.asarray(ex) / np.asarray(sc)[:, None]).max(axis=0).tolist()))
        print(f"exact_solutions {family:9s} {name:40s} {waves:9s} {region:12s} K={K:2d}  A {np.nan if eA is None else eA.max():.1e} ({tA:.0f}s)  B {np.nan if eB is None else eB.max():.1e} ({tB:.2f}s)", flush=True)
    rng = np.random.default_rng(seed)
    for name, (n, wL, wR) in BURGERS.items():
        KK = K if n == 3 else 12
        Rm = np.eye(n) + 0.4 * rng.uniform(-1, 1, (n, n)); L, R = np.zeros((n, KK + 1)), np.zeros((n, KK + 1)); L[:, 0], R[:, 0] = wL, wR
        L[:, 1:5] = 0.5 * rng.uniform(-1, 1, (n, 4)); R[:, 1:5] = 0.5 * rng.uniform(-1, 1, (n, 4)); w = np.zeros((n, KK + 1))
        for i in range(n):
            if wL[i] < 0 < wR[i]: continue                                         # x = 0 in the centred fan of w_i: w_i(0,t) = 0
            w[i] = burgers_series(L[i] if wL[i] + wR[i] > 0 else R[i], KK)
        ex = Rm @ w; sc = np.full(n, np.abs(ex[:, 0]).max()); s, tB = run_B(burgers_B(Rm), Rm @ L, Rm @ R, KK)
        o, tA = run_A(RG.rotated_burgers(Rm), Rm @ L, Rm @ R, KK if n == 3 else 8)
        Va = o["V"] if n == 3 else np.hstack([o["V"], np.full((n, KK - 8), np.nan)]); e = rel_err(np.nan_to_num(Va), ex, sc)
        add("Burgers", name, short(o["types"]), str(o["region"]), KK, ex, sc, None, tA, s.V, tB, o["star"]["nunknowns"]); rows[-1]["errA"] = e[:(KK if n == 3 else 8) + 1].tolist()
        print("       A:", f"{max(rows[-1]['errA']):.1e}", flush=True)
    for name, (Ls, Rs) in EULER3.items():
        L, R, ex, sc, _ = euler3(Ls, Rs, K); s, tB = run_B(euler_B(3.0), L, R, K)
        o, tA = run_A(RG.euler_system(3.0), L, R, K); add("Euler", name, short(o["types"]), str(o["region"]), K, ex, sc, o["V"], tA, s.V, tB, o.get("star", {}).get("nunknowns", 0))
    L, R = np.zeros((3, 13)), np.zeros((3, 13)); L[:, 0], R[:, 0] = (0.9, -0.55, 1.2), (1.3, 0.75, 0.6); j = np.arange(1, 13)
    L[0, 1:], L[2, 1:] = 0.16 * (-0.66) ** j, -0.19 * 0.71 ** j; R[0, 1:], R[2, 1:] = 0.20 * (-0.73) ** j, 0.13 * 0.60 ** j
    ex = transport_exact(L, R); s, tB = run_B(transport_B(), L, R, 12); o, tA = run_A(transport_A(), L, R, 12)
    add("transport", "both transverse fields cross the fan", short(o["types"]), str(o["region"]), 12, ex, np.ones(3), o["V"], tA, s.V, tB, o["star"]["nunknowns"])
    # curved shock path hidden in mixed variables: X(t) = t (u_l sqrt(1 + b_r t) + u_r sqrt(1 + b_l t)) / (sqrt(1 + b_r t) + sqrt(1 + b_l t))
    Rm = np.eye(3) + 0.4 * np.random.default_rng(5).uniform(-1, 1, (3, 3)); L, R = np.zeros((3, K + 1)), np.zeros((3, K + 1))
    L[:, 0], R[:, 0] = (-2.0, 0.8, 1.5), (-1.5, 0.3, 2.0); L[:, 1], R[:, 1] = (0.4, -0.7, 0.3), (-0.5, 0.9, 0.6); sq = lambda b: spow(np.r_[1.0, b, np.zeros(K - 1)], 0.5)
    sl, sr = sq(L[1, 1]), sq(R[1, 1]); X = mul(L[1, 0] * sr + R[1, 0] * sl, spow(sl + sr, -1.0))
    o, tA = run_A(RG.rotated_burgers(Rm), Rm @ L, Rm @ R, K); s, tB = run_B(burgers_B(Rm), Rm @ L, Rm @ R, K)
    path = dict(exact=X.tolist(), errA=(np.abs(o["star"]["paths"][1] - X) / np.abs(X)).tolist(), errB=(np.abs(s.paths[1] - X) / np.abs(X)).tolist())
    print("exact_solutions curved shock path: largest relative error of s_0..s_16  A", f"{max(path['errA']):.1e}", " B", f"{max(path['errB']):.1e}", flush=True)
    for interior in (False, True):                                             # rays that bend at x = 0
        L, R = bent_data(K, interior); ex = bent_exact(K, interior); s, tB = run_B(bent_B(interior), L, R, K); o, tA = run_A(bent_A(interior), L, R, K)
        add("bending", "interior fan" if interior else "exterior fan", short(o["types"]), str(o["region"]), K, ex, np.ones(len(L)), o["V"], tA, s.V, tB, o.get("star", {}).get("nunknowns", 0))
    resolution = {}                                                            # B (collocation) against N, x = 0 inside a fan
    for label, (L, R, ex, sc, fs), Ns in (("shock tube, $x=0$ in the fan", (*euler3(*EULER3["shock tube, $x=0$ in the fan"], K)[:4], euler_B(3.0)), (12, 16, 24, 32, 48)),
                                          ("exterior fan", (*bent_data(K, False), bent_exact(K, False), np.ones(2), bent_B(False)), range(12, 49))):   # bending rays: every N
        resolution[label] = {str(N): rel_err(B.solve_grpm(*fs, L, R, K, N=N, check=False).V, ex, sc).tolist() for N in Ns}
        print("exact_solutions resolution of B", label, {N: f"{max(e):.1e}" for N, e in resolution[label].items()}, flush=True)
    return dict(rows=rows, path=path, resolution=resolution)


# ==================================================================================================== A against B
def problems():
    """(group, name, system A, functions B, VL, VR, scale) of the problems of the other tables."""
    import simulations as X, castro_toro as CT
    K = 8; out = []
    mid = lambda S, VL, VR: (lambda ed, i: 0.5 * (ed[max(i - 1, 0)] + ed[min(i, len(ed) - 1)]))(*(lambda ed: (ed, int(np.searchsorted(ed, 0.0))))(sorted(
        w[k] for w in S.riemann(np.array(VL, float), np.array(VR, float))["waves"] for k in ("speed", "head", "tail") if k in w)))
    rng = np.random.default_rng(13); S = RG.van_der_waals()                             # the problems of simulations.py
    def data_vdw(V0):
        co = np.zeros((3, K + 3)); co[:, 0] = V0; co[:, 1:5] = 0.1 * rng.uniform(-1, 1, (3, 4)) * np.maximum(np.abs(np.asarray(V0)), 0.5)[:, None]; return co
    for _ in range(3): data_vdw((1, 1, 1)); data_vdw((1, 1, 1))
    for nm, (VL, VR, T) in X.VDW_CASES.items():
        a, b = data_vdw(VL), data_vdw(VR); U0 = mid(S, VL, VR); a[1, 0] -= U0; b[1, 0] -= U0; out.append(("systems", nm.replace("vdW", "van der Waals gas"), S, vdw_B(), a, b))
    rng = np.random.default_rng(9); S = RG.planar_mhd()                                 # the problems of simulations.py
    for nm, (VL, VR, U0, T) in X.MHD_CASES.items():
        a, b = np.zeros((5, K + 3)), np.zeros((5, K + 3)); a[:, 0], b[:, 0] = VL, VR
        for j in range(1, 5):
            a[:, j] = rng.uniform(-0.1, 0.1, 5) * np.maximum(np.abs(a[:, 0]), 0.5); b[:, j] = rng.uniform(-0.1, 0.1, 5) * np.maximum(np.abs(b[:, 0]), 0.5)
        U0 = mid(S, VL, VR) if U0 is None else U0; a[1, 0] -= U0; b[1, 0] -= U0; out.append(("systems", nm, S, mhd_B(), a, b))
    for dp in (0.01, 0.1, 1.0, 10.0):
        a, b = CT.data_V(dp, K + 2); out.append(("Castro-Toro", f"dp={dp}", RG.euler_system(1.4), euler_B(1.4), a, b))
    rng = np.random.default_rng(21)                                                  
    for sysname, S, fs, nprob in (("Euler", RG.euler_system(), euler_B(1.4), 30), ("planar MHD", RG.planar_mhd(), mhd_B(), 10)):
        for it in range(nprob):
            n = S.n
            if sysname == "Euler":
                VL = np.array([1.0, rng.uniform(-2, 2), 1.0]); VR = np.array([np.exp(rng.uniform(-np.log(30), np.log(30))), rng.uniform(-2, 2), np.exp(rng.uniform(-np.log(30), np.log(30)))])
            else:
                VL = np.array([1.0, rng.uniform(-0.6, 0.6), rng.uniform(-0.4, 0.4), rng.uniform(0.6, 1.4), 1.0])
                VR = np.array([rng.uniform(0.6, 1.6), rng.uniform(-0.6, 0.6), rng.uniform(-0.4, 0.4), rng.uniform(0.6, 1.4), rng.uniform(0.4, 1.6)])
            a, b = np.zeros((n, K + 3)), np.zeros((n, K + 3)); a[:, 0], b[:, 0] = VL, VR
            for j in range(1, 5):
                a[:, j] = 0.1 * rng.uniform(-1, 1, n) * np.maximum(np.abs(VL), 0.5); b[:, j] = 0.1 * rng.uniform(-1, 1, n) * np.maximum(np.abs(VR), 0.5)
            out.append((f"random {sysname}", str(it), S, fs, a, b))
    return out


def euler_order0(VL, VR, g=1.4):
    """States and waves of the classical Riemann problem from the Euler formulas (Toro's book), in the format of implementation B."""
    pr = type("P", (), {})(); pr.gamma = g; pr.two_states = lambda: [np.array([[1 / v[0, 0]], [v[1, 0]], [v[2, 0]]]) for v in (np.asarray(VL), np.asarray(VR))]; return EB.order_0(pr)


def a_vs_b(K=8):
    rows = []
    for group, name, S, fs, VL, VR in problems():
        r = dict(group=group, name=name)
        o, r["secondsA"] = run_A(S, VL, VR, K, N=32); r.update(waves=short(o["types"]), region=str(o["region"]))       # N = 32 against N = 24 in B: the collocation errors differ
        st = [np.abs(v) for v in o["rp"]["states"]]; sc = np.max(st, axis=0); lam = np.abs(np.concatenate([S.eig(v)[0] - v[1] * (S.n != 2) for v in o["rp"]["states"]])).max()
        for c in ([1] if S.n in (2, 3) else [1, 2]): sc[c] = lam                              # velocities are scaled by the largest sound speed
        try:
            s, r["secondsB"] = run_B(fs, VL, VR, K); r["diff"] = rel_err(s.V, o["V"], sc).tolist(); r["maxdiff"] = max(r["diff"]); r["size"] = np.abs(o["V"] / sc[:, None]).max(axis=0).tolist()
            if o["region"][0] == "fan":                                        # B with N = 32 (same Riemann solution)
                s32, _ = run_B(fs, VL, VR, K, N=32, riemann=lambda a, b: (s.states, s.waves)); r["diff32"] = rel_err(s32.V, o["V"], sc).tolist()
        except Exception as ex:
            r["error"] = f"{type(ex).__name__}: {str(ex)[:150]}"
        rows.append(r)
        print(f"a_vs_b {group:18s} {name:38s} {r['waves']:10s} {r['region']:12s} A {r['secondsA']:5.1f}s  B {r.get('secondsB', np.nan):5.2f}s  diff {r.get('maxdiff', np.nan):.1e} {r.get('error', '')}", flush=True)
    return rows


# ==================================================================================================== the test of Castro and Toro: TT and the exact coefficients
def spow(a, r):
    """Real power of a power series."""
    a = np.asarray(a, float); b = np.zeros(len(a)); b[0] = a[0] ** r
    for k in range(1, len(a)):
        i = np.arange(1, k + 1); b[k] = ((r * i - (k - i)) * a[1:k + 1] * b[k - 1::-1][:k]).sum() / (k * a[0])
    return b


def V2Q(V, g): t, u, p = V; r = spow(t, -1.0); m = mul(r, u); return np.array([r, m, p / (g - 1) + 0.5 * mul(m, u)])
def Q2V(Q, g): r, m, E = Q; t = spow(r, -1.0); u = mul(m, t); return np.array([t, u, (g - 1) * (E - 0.5 * mul(m, u))])


def one_sided(e, Vx):
    """t-series at x = 0 of the smooth solution with the data of one side."""
    K = Vx.shape[1] - 1; S = B.System(e.A, e.U, e.F, 3); c = np.zeros((3, K + 1, K + 1)); c[:, :, 0] = Vx
    for j in range(1, K + 1): B.cauchy_kowalevskaya(S, c, j)
    return c[:, 0, :]


def godunov(e, VL0, VR0):
    WL, WR = (np.array([[1 / v[0]], [v[1]], [v[2]]]) for v in (VL0, VR0)); ps, us, _ = EB.star(WL, WR, e.gamma); r, u, p = EB.sample(WL, WR, ps, us, 0.0, e.gamma)[:, 0]
    return np.array([1 / r, u, p])


def linear_rp(e, V0):
    """Godunov state of the linear Riemann problem with the matrix dF/dQ at V0, for every column of the arguments."""
    S = B.System(e.A, e.U, e.F, 3); lam, R, L = S.eig(V0); dU = S.jacobian(S.U, V0); R, L = dU @ R, L @ np.linalg.inv(dU)
    w = np.where(np.abs(lam) < 1e-9 * np.abs(lam).max(), 0.5, (lam > 0) * 1.0); return lambda a, b: R @ (w[:, None] * (L @ a) + (1 - w[:, None]) * (L @ b))


def tt(e, VL, VR):
    """Toro & Titarev: linear Riemann problems for the spatial derivatives, then Cauchy-Kowalevskaya at the Godunov state."""
    g = e.gamma; V0 = godunov(e, VL[:, 0], VR[:, 0]); Q = linear_rp(e, V0)(V2Q(VL, g), V2Q(VR, g)); Q[:, 0] = e.U(V0); return V2Q(one_sided(e, Q2V(Q, g)), g)


def exact_Q(e, VL, VR, N=NB):
    """Exact series of the conserved variables with implementation B (order 0: classical exact Riemann solver)."""
    pr = type("P", (), {})(); pr.gamma = e.gamma; pr.two_states = lambda: [np.array([[1 / v[0, 0]], [v[1, 0]], [v[2, 0]]]) for v in (VL, VR)]; st, wv = EB.order_0(pr)
    s, _ = run_B((e.A, e.U, e.F), VL, VR, VL.shape[1] - 1, N=N, riemann=lambda a, b: (st, wv)); return V2Q(s.V, e.gamma), s


def castro_toro_V(dp, K):
    """Taylor coefficients (tau, u, p) of the data of Castro & Toro, test 2."""
    k = np.arange(K + 1); fac = np.array([factorial(i) for i in k], float); sn = lambda a, off: a ** k * np.sin(-a * off + k * np.pi / 2) / fac
    q = lambda off, s, c: np.array([s * comb(4, i) * (-off) ** (4 - i) if i <= 4 else 0.0 for i in k]) + c * (k == 0)
    rho = lambda off, c: 0.8 * sn(np.pi / 2, off) + 0.1 * sn(5 * np.pi / 2, off) + c * (k == 0)
    return np.array([spow(rho(0.3, 1.433903078), -1.0), q(0.8, 0.5, -0.17355), q(0.3, 2, 9.9838 + 10 * dp)]), np.array([spow(rho(0, 1.0), -1.0), q(0.5, 0.5, 0), q(0, 2, 10)])


def Q_scale(Q, g):
    r = Q[0, 0]; u = Q[1, 0] / r; p = (g - 1) * (Q[2, 0] - 0.5 * Q[1, 0] * u); return np.array([r, np.sqrt(g * p * r), g * p / (g - 1)])


def castro_toro_coefficients(K=6):
    """Taylor coefficients of Q(0,t) for the test of Castro and Toro: exact (implementation B) and TT, with the relative errors of TT."""
    e = EB.Euler(1.4); ctr = []
    for dp in (0.01, 0.1, 1.0, 10.0):
        VL, VR = castro_toro_V(dp, K); Qe, s = exact_Q(e, VL, VR); sc = Q_scale(Qe, 1.4); q = tt(e, VL, VR)
        ctr.append(dict(dp=float(dp), exact=Qe.tolist(), waves=short(w_[0] for w_ in s.waves), where=s.where, TT=dict(Q=q.tolist(), err=rel_err(q, Qe, sc).tolist())))
        print("castro_toro_coefficients dp", dp, "exact momentum", np.round(ctr[-1]["exact"][1][:5], 5), "TT", np.round(q[1][:5], 4).tolist(), flush=True)
    return dict(K=K, castro_toro=ctr)


# ==================================================================================================== other units
def swe_B(g=9.81):
    def A(V): h, u = V; return [[u, h], [g + 0 * h, u]]
    def U(V): h, u = V; return [h, h * u]
    def F(V): h, u = V; return [h * u, h * u * u + 0.5 * g * h * h]
    return A, U, F


UNIT_SYSTEMS = {                       # the same problem with masses times lam and velocities times mu: V -> S V, constants adjusted
    "Euler": lambda lam, mu: (RG.euler_system(1.4), euler_B(1.4), np.array([1 / lam, mu, lam * mu * mu])),
    "van der Waals gas": lambda lam, mu: (RG.van_der_waals(1.4, 0.5 * mu * mu / lam, 0.1 / lam), vdw_B(1.4, 0.5 * mu * mu / lam, 0.1 / lam),
                                          np.array([1 / lam, mu, lam * mu * mu])),
    "planar MHD": lambda lam, mu: (RG.planar_mhd(5 / 3, 0.75 * mu * np.sqrt(lam)), mhd_B(5 / 3, 0.75 * mu * np.sqrt(lam)),
                                   np.array([1 / lam, mu, mu, mu * np.sqrt(lam), lam * mu * mu])),
    "shallow water": lambda lam, mu: (RG.swe_system(9.81 * mu * mu / lam), swe_B(9.81 * mu * mu / lam), np.array([lam, mu]))}
PHYSICAL = {"SI, air": (1.2, np.sqrt(1e5 / 1.2), 1.0), "SI, dense gas": (1e3, np.sqrt(1e8 / 1e3), 1.0), "cgs, air": (1.2e-3, np.sqrt(1e6 / 1.2e-3), 100.0)}


def units(K=8, KE=16):
    """The same problems in other units. With masses times lam, velocities times mu and lengths times l (the constants of the system
    adjusted), V -> S V, x -> l x and t -> (l / mu) t give the same GRP: its coefficients are S V_j (mu / l)^j. Each problem is solved in
    the new units and mapped back. Rows: the largest relative difference from the original units (random Euler 1, 3, 6, the problems of
    Appendix A, two shallow-water problems; K = 8) and the errors of the exact Euler flows in physical units (K = 16)."""
    rows = []; P = problems(); prob = []
    for g, nm, S, fs, a, b in P:
        if (g == "random Euler" and nm in ("1", "3", "6")) or g == "systems":
            prob.append(("Euler" if g == "random Euler" else "van der Waals gas" if nm.startswith("van der") else "planar MHD", f"{g} {nm}", a, b))
    rng = np.random.default_rng(31)
    for nm, (WL, WR) in (("dam break", ((2.0, 0.0), (1.0, 0.0))), ("x = 0 in the fan", ((3.0, 1.0), (0.5, 0.5)))):
        a, b = np.zeros((2, K + 3)), np.zeros((2, K + 3)); a[:, 0], b[:, 0] = WL, WR
        for j in range(1, 5):
            a[:, j] = 0.1 * rng.uniform(-1, 1, 2) * np.maximum(np.abs(WL), 0.5); b[:, j] = 0.1 * rng.uniform(-1, 1, 2) * np.maximum(np.abs(WR), 0.5)
        prob.append(("shallow water", f"shallow water, {nm}", a, b))
    for fam, nm, a, b in prob:
        SA, fs, _ = UNIT_SYSTEMS[fam](1.0, 1.0)
        o, _ = run_A(SA, a, b, K); VB = B.solve_grpm(*fs, a[:, :K + 1], b[:, :K + 1], K, check=False).V
        st = [np.abs(v) for v in o["rp"]["states"]]; sc = np.max(st, axis=0); lam = np.abs(np.concatenate([SA.eig(v)[0] - v[1] * (SA.n != 2) for v in o["rp"]["states"]])).max()
        for c in ([1] if SA.n in (2, 3) else [1, 2]): sc[c] = lam
        for lam_, mu in ((1e6, 1.0), (1e-6, 1.0), (1.0, 1e3), (1.0, 1e-3)):
            SAx, fsx, S = UNIT_SYSTEMS[fam](lam_, mu); back = lambda V: np.asarray(V) / S[:, None] / mu ** np.arange(K + 1)
            r = dict(part="units", family=fam, name=nm, region=str(o["region"]), mass=lam_, velocity=mu)
            try:
                r["A"] = float(rel_err(back(run_A(SAx, S[:, None] * a, S[:, None] * b, K)[0]["V"]), o["V"], sc).max())
            except Exception as ex:
                r["A"] = f"{type(ex).__name__}: {str(ex)[:80]}"
            try:
                r["B"] = float(rel_err(back(B.solve_grpm(*fsx, S[:, None] * a[:, :K + 1], S[:, None] * b[:, :K + 1], K, check=False).V), VB, sc).max())
            except Exception as ex:
                r["B"] = f"{type(ex).__name__}: {str(ex)[:80]}"
            rows.append(r); print("units", r, flush=True)
    for name, (Ls, Rs) in EULER3.items():                                   # the exact flows of Table 3 in physical units
        L, R, ex, sc, _ = euler3(Ls, Rs, KE)
        for unit, (lam_, mu, ell) in PHYSICAL.items():
            S = np.array([1 / lam_, mu, lam_ * mu * mu]); xs = ell ** -np.arange(KE + 1, dtype=float); ts = (mu / ell) ** np.arange(KE + 1, dtype=float)
            a, b = S[:, None] * L * xs, S[:, None] * R * xs; r = dict(part="physical", name=name, units=unit)
            for imp in "AB":
                try:
                    V = run_A(RG.euler_system(3.0), a, b, KE)[0]["V"] if imp == "A" else B.solve_grpm(*euler_B(3.0), a, b, KE, check=False).V
                    r[imp] = float(rel_err(np.asarray(V) / S[:, None] / ts, ex, sc).max())
                except Exception as ex_:
                    r[imp] = f"{type(ex_).__name__}: {str(ex_)[:80]}"
            rows.append(r); print("units", r, flush=True)
    return rows


# ==================================================================================================== run times
def compile_seconds(f):
    """f() and the seconds that JAX spent in it on tracing, lowering and compiling (from JAX's log of the compilations)."""
    import logging, re, jax
    found, log = [], logging.getLogger("jax")

    class Handler(logging.Handler):
        def emit(self, record):
            m = re.match(r"Finished (tracing|jaxpr to MLIR module conversion|XLA compilation).* in ([0-9.e+-]+) sec", record.getMessage())
            if m:
                found.append((m.group(1), float(m.group(2))))
    h, old = Handler(), (log.level, log.propagate)
    log.addHandler(h); log.setLevel(logging.WARNING); log.propagate = False; jax.config.update("jax_log_compiles", True)
    try:
        out = f()
    finally:
        jax.config.update("jax_log_compiles", False); log.removeHandler(h); log.setLevel(old[0]); log.propagate = old[1]
    return out, {k: sum(t for k_, t in found if k_ == k) for k in ("tracing", "jaxpr to MLIR module conversion", "XLA compilation")}


def run_times(K=8, rep=5):
    """Wall-clock times on an idle machine; B: single-threaded BLAS (OMP_NUM_THREADS=1), median of rep runs with different data:
    its Riemann solver, the orders without the error check (Riemann solution given), the orders with the check, and a call with all
    defaults. A: first and second call (with its error check, the default), and a third call without the check."""
    out = dict(cpu=[l.split(":")[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")][0], threads=os.environ.get("OMP_NUM_THREADS")); rows = []; P = problems(); rng = np.random.default_rng(0)
    pick = [("Castro-Toro", "dp=10.0")]
    for g_, nm in pick:
        _, _, S, fs, VL, VR = [p for p in P if p[0] == g_ and p[1] == nm][0]; tA, tB, tR, tk, tC, tD = [], [], [], {}, [], []
        for i in range(rep):
            a, b = VL.copy(), VR.copy(); a[:, 1:5] *= 1 + 0.1 * rng.uniform(-1, 1, a[:, 1:5].shape); b[:, 1:5] *= 1 + 0.1 * rng.uniform(-1, 1, b[:, 1:5].shape)
            t0 = time.perf_counter(); rp = B.solve_riemann(B.System(*fs, S.n), a[:, 0], b[:, 0]); tR.append(time.perf_counter() - t0)
            for KK in (2, 4, K): t0 = time.perf_counter(); s = B.solve_grpm(*fs, a[:, :KK + 1], b[:, :KK + 1], KK, N=NB, riemann=lambda x, y: rp, check=False); tk.setdefault(KK, []).append(time.perf_counter() - t0)
            t0 = time.perf_counter(); B.solve_grpm(*fs, a[:, :K + 1], b[:, :K + 1], K, N=NB, riemann=lambda x, y: rp); tC.append(time.perf_counter() - t0)
            t0 = time.perf_counter(); B.solve_grpm(*fs, a[:, :K + 1], b[:, :K + 1], K); tD.append(time.perf_counter() - t0)       # all defaults
            if i == 0: o, t = run_A(S, a, b, K, clear=False); tA.append(t)
            if i == 1: (o, t), comp = compile_seconds(lambda: run_A(S, a, b, K, clear=False)); tA.append(t)
            if i == 2: (_, t), comp0 = compile_seconds(lambda: run_A(S, a, b, K, clear=False, check=False)); tA.append(t)
        size = S.n * (S.n - 1) + sum(w[0] != "fan" for w in s.waves) + S.n * (NB + 1) * sum(w[0] == "fan" for w in s.waves)
        rows.append(dict(name=nm, waves=short(w[0] for w in s.waves), n=S.n, size=int(size), riemann=float(np.median(tR)), orders={str(k): float(np.median(v)) for k, v in tk.items()},
                         B_orders_check=float(np.median(tC)), B_default=float(np.median(tD)), A_first=tA[0], A_second=tA[1], A_second_compile=comp,
                         A_nocheck=tA[2], A_nocheck_compile=comp0, unknownsA=int(o.get("star", {}).get("nunknowns", 0))))
        print("run_times", rows[-1], flush=True)
    out["rows"] = rows; return out


if __name__ == "__main__":
    os.chdir(ROOT); t0 = time.time()
    parts = dict(exact_solutions=exact_solutions, a_vs_b=a_vs_b, castro_toro_coefficients=castro_toro_coefficients, units=units, run_times=run_times)
    for p in sys.argv[1:] or ["exact_solutions", "a_vs_b", "castro_toro_coefficients", "units"]:
        res = parts[p](); json.dump(res, open(f"results/{p}.json", "w")); print(f"--- {p} done ({time.time() - t0:.0f}s)", flush=True)
