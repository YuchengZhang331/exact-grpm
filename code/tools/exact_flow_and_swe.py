"""Data of the two verification figures of paper/exact_grpm_general.tex (Sections 5.2 and 5.3).

euler3  exact Euler flow (gamma = 3, projective symmetry), shock tube with x = 0 inside the fan: the exact solution, implementation B
        (K = 16) and TT (K = 16), at x = 0 and in space at t = T, and the reference simulation
swe     shallow water, two rarefactions, u + 2c = u_L + 2c_L + b x^j on the left (j = 2, b = 1): implementation B and TT (K = 10), the
        closed formula with A_1 and with A_1, A_2 (Section 5.3), and the reference simulation
swe_table  Section 5.3: coefficients of u + 2c at x = 0 from implementations A and B against A_1 and A_2 for the three problems of the
           paper and j = 1, 2, 4, 8, below t^{3j}

Implementation B and TT: code/general_grpm.py. Implementation A: grpkit/grpm_general.py (only in swe_table). Exact Riemann solver for
gamma = 3: code/euler_problems.py (Toro).
Simulation: grpkit/ref_general.py, the scheme of Section 5 (MUSCL-Hancock, MC limiter in V, HLL flux with Davis' wave speeds,
Courant number at most 0.8; interface value = mean of the two cells next to x = 0).

Run:  JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 python3 -W ignore tools/exact_flow_and_swe.py      -> results/exact_flow_and_swe.npz
"""
import os as _os, sys as _sys                                                     # code/ and code/tools/ on the path, run from code/
_CODE = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_p for _p in (_CODE, _os.path.join(_CODE, "tools")) if _p not in _sys.path]
_os.chdir(_CODE)
import os, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("JAX_PLATFORMS", "cpu")
import jax.numpy as jnp                                                          # noqa: E402
from general_grpm import System, GRP, polynomial, exact, tt, exact_field       # noqa: E402
from grpm_solver import Series                                                   # noqa: E402
import euler_problems as EG                                                          # noqa: E402
from grpkit import rp_general as RG, ref_general as RF, grpm_general as GG           # noqa: E402

G = 9.81


def bb_euler(gamma):
    """The black box's Euler system: V = (1/rho, u, p), shown as (rho, u, p)."""
    def A(V):
        tau, u, p = V
        return [[u, -tau, 0], [0, u, tau], [0, gamma * p, u]]

    def U(V):
        tau, u, p = V
        rho = 1 / tau
        return [rho, rho * u, p / (gamma - 1) + 0.5 * rho * u * u]

    def F(V):
        tau, u, p = V
        rho, m, E = U(V)
        return [m, m * u + p, u * (E + p)]
    return System(A, U, F, names=("rho", "u", "p"), titles=("density", "velocity", "pressure"),
                  to_V=lambda rho, u, p: [1 / rho, u, p], from_V=lambda tau, u, p: [1 / tau, u, p])


def bb_swe():
    def A(V):
        h, u = V
        return [[u, h], [G, u]]

    def U(V):
        h, u = V
        return [h, h * u]

    def F(V):
        h, u = V
        return [h * u, h * u * u + 0.5 * G * h * h]
    return System(A, U, F, names=("h", "u"), titles=("depth", "velocity"))


def reference(S, VxL, VxR, T, L, N, X0, smax, window):
    """The reference scheme on [-L, L] with N cells (data constant for |x| > X0): interface history and cells with |x| <= window at T."""
    Uf, run = RF.make_runner(S, S.V_of_U, S.lam_range)
    U0, dx = RF.poly_averages(S, Uf, VxL, VxR, L, N, X0)
    nsteps = int(np.ceil(T / (0.8 * dx / smax)))
    dt = T / nsteps
    U, hist = run(jnp.asarray(U0), float(dx), float(dt), nsteps)
    xc = -L + (np.arange(N) + 0.5) * dx
    sel = np.abs(xc) <= window
    return dt * np.arange(1, nsteps + 1), np.asarray(hist).T, xc[sel], np.asarray(S.V_of_U(U))[:, sel], dx


def euler3(T=0.3, K=16, window=1.2, N=24000):
    gamma, a = 3.0, 1.0
    left, right = (1.0, 1.45, 1.0), (0.45, 1.45, 0.3)                           # (rho, u, p) at x = 0; u = u_0 + a x on each side
    WL, WR = (np.array(w, float)[:, None] for w in (left, right))
    p_star, u_star, _ = EG.star(WL, WR, gamma)

    def riemann(xi):
        xi = np.atleast_1d(np.asarray(xi, float))
        m = len(xi)
        return np.asarray(EG.sample(np.repeat(WL, m, 1), np.repeat(WR, m, 1), np.repeat(p_star, m), np.repeat(u_star, m), xi, gamma))

    def solution(x, t):                                                          # (rho, u, p) of the GRP_1, Eq. (18), t > 0
        rho, u, p = riemann(x / t)
        D = 1 + a * t
        return np.array([rho / D, (a * x + u) / D, p / D**3])

    problem = GRP(bb_euler(gamma), left=polynomial(rho=[left[0]], u=[left[1], a], p=[left[2]]),
                  right=polynomial(rho=[right[0]], u=[right[1], a], p=[right[2]]), domain=(-1.5, 1.5))
    ex, ttr = exact(problem, K), tt(problem, K)
    t = np.linspace(0, T, 401)
    tp = np.maximum(t, 1e-12)
    x = np.linspace(-window, window, 1601)
    X0 = 3.2
    smax = 1.3 * (abs(left[1]) + a * X0 + max(np.sqrt(gamma * w[2] / w[0]) for w in (left, right)))
    L = X0 + smax * T + 0.5
    S = RG.euler_system(gamma)
    ts, Vs, xs, Fs, dx = reference(S, [[1 / left[0]], [left[1], a], [left[2]]], [[1 / right[0]], [right[1], a], [right[2]]],
                                   T, L, N, X0, smax, window)
    shown = lambda V: np.array([1 / V[0], V[1], V[2]])
    return dict(t=t, exact_solution=solution(0 * tp, tp), series=ex(t), tt=ttr(t), x=x, field_solution=solution(x, T),
                field_series=exact_field(ex, x, T), sim_t=ts, sim=shown(Vs), sim_x=xs, sim_field=shown(Fs), T=T, K=K, N=N, dx=dx,
                L=L, window=window, waves=", ".join(w[0] for w in ex.details.waves), where=str(ex.details.where))


def swe(T=0.12, K=10, j=2, b=1.0, window=0.8, N=16000, hL=2.0, uL=-1.0, hR=1.0, uR=2.5):
    cL, cR = np.sqrt(G * hL), np.sqrt(G * hR)
    w, z = uL + 2 * cL, uR - 2 * cR                                              # u + 2c and u - 2c in the star region
    us, cs = (w + z) / 2, (w - z) / 4
    k = (us + cs) * np.sqrt(cs / cL)
    A1 = (-k)**j
    A2 = j * k**(2 * j) * (3 / (4 * (us + cs)) + (3 * j + 2) / (16 * (j + 1)) * (1 / cs - 1 / cL))
    problem = GRP(bb_swe(), lambda x: {"h": (cL + b * x**j / 4)**2 / G, "u": uL + b * x**j / 2}, polynomial(h=[hR], u=[uR]),
                  domain=(-2, 2))
    ex, ttr = exact(problem, K), tt(problem, K)
    t = np.linspace(0, T, 401)
    s = b * t**j
    from_w = lambda P: np.array([((P - z) / 4)**2 / G, (P + z) / 2])            # (h, u) from u + 2c = P and u - 2c = z
    x = np.linspace(-window, window, 1601)
    S = RG.swe_system(G)
    S.V_of_U = lambda Uc: jnp.stack([Uc[0], Uc[1] / Uc[0]])
    S.lam_range = lambda V: (V[1] - jnp.sqrt(G * V[0]), V[1] + jnp.sqrt(G * V[0]))
    X0 = 1.6
    xx = np.linspace(-X0, 0, 400)
    speeds = max((np.abs(uL + b * xx**j / 2) + (cL + b * xx**j / 4)).max(), abs(uR) + cR)
    smax = 1.3 * speeds
    L = X0 + smax * T + 0.5
    hc = np.zeros(2 * j + 1)
    hc[0], hc[j], hc[2 * j] = cL**2 / G, cL * b / (2 * G), b * b / (16 * G)
    uc = np.zeros(j + 1)
    uc[0], uc[j] = uL, b / 2
    ts, Vs, xs, Fs, dx = reference(S, [hc, uc], [[hR], [uR]], T, L, N, X0, smax, window)
    return dict(t=t, series=ex(t), tt=ttr(t), formula1=from_w(w + A1 * s), formula2=from_w(w + A1 * s + A2 * s * s), x=x,
                field_series=exact_field(ex, x, T), sim_t=ts, sim=Vs, sim_x=xs, sim_field=Fs, T=T, K=K, j=j, b=b, N=N, dx=dx, L=L,
                window=window, A1=A1, A2=A2, ratio=cL / cs, waves=", ".join(w_[0] for w_ in ex.details.waves), where=str(ex.details.where))


def swe_coefficients(hL, uL, hR, uR, j):
    """A_1 and A_2 of Eq. (21) (k of Eq. (20)), and c_L / c_*."""
    cL, cR = np.sqrt(G * hL), np.sqrt(G * hR)
    w, z = uL + 2 * cL, uR - 2 * cR
    us, cs = (w + z) / 2, (w - z) / 4
    k = (us + cs) * np.sqrt(cs / cL)
    return (-k)**j, j * k**(2 * j) * (3 / (4 * (us + cs)) + (3 * j + 2) / (16 * (j + 1)) * (1 / cs - 1 / cL)), cL / cs


def swe_table(cases=((1.25, -0.85, 0.95, 0.9), (2.0, -1.0, 1.0, 2.5), (3.0, -3.0, 1.2, 2.0)), js=(1, 2, 4, 8), b=1.0):
    """Rows (c_L/c_*, j, A_1, A_2, then for implementation B: rel. error of the coefficient of t^j, of t^2j, largest other coefficient
    below t^3j relative to max(|A_1|, |A_2|); coefficient of t^j from TT; then the same three errors for implementation A).
    K = 3j; B with N = 24, A with its defaults (collocation, N = 24)."""
    rows = []
    S_A = RG.swe_system(G)
    w_of = lambda V: (lambda h, u: (u + 2 * (G * h)**0.5).c)(*(Series(r) for r in V))
    for hL, uL, hR, uR in cases:
        cL = np.sqrt(G * hL)
        for j in js:
            A1, A2, ratio = swe_coefficients(hL, uL, hR, uR, j)
            problem = GRP(bb_swe(), lambda x, cL=cL, uL=uL, j=j: {"h": (cL + b * x**j / 4)**2 / G, "u": uL + b * x**j / 2},
                          polynomial(h=[hR], u=[uR]), domain=(-2, 2))
            w, wt = w_of(exact(problem, 3 * j).V), w_of(tt(problem, 3 * j).V)
            wA = w_of(GG.grpm(S_A, *problem.coefficients(3 * j + 2), K=3 * j)["V"])           # A uses the data only to order K
            others = [m for m in range(1, 3 * j) if m not in (j, 2 * j)]
            errors = lambda w: [abs(w[j] / A1 - 1), abs(w[2 * j] / A2 - 1), max((abs(w[m]) for m in others), default=0.0) / max(abs(A1), abs(A2))]
            rows.append([ratio, j, A1, A2, *errors(w), wt[j], *errors(wA)])
    return np.array(rows)


if __name__ == "__main__":
    t0 = time.time()
    out = {}
    for name, f in (("euler3", euler3), ("swe", swe)):
        d = f()
        out.update({f"{name}_{k}": v for k, v in d.items()})
        late = d["sim_t"] >= d["T"] / 10
        ref = d["exact_solution"] if name == "euler3" else d["formula2"]
        size = np.abs(ref).max(1)
        print(f"{name}: waves {d['waves']}, x = 0 in {d['where']}, N = {d['N']}, dx = {d['dx']:.2e}", flush=True)
        print(f"   series - {'exact solution' if name == 'euler3' else 'formula with A1, A2'} at x = 0 (relative):",
              np.abs(d["series"] - ref).max(1) / size)
        sim_ref = np.array([np.interp(d["sim_t"][late], d["t"], r) for r in d["series"]])
        print("   simulation - series at x = 0, t >= T/10 (relative):", np.abs(d["sim"][:, late] - sim_ref).max(1) / size,
              f"({time.time() - t0:.0f}s)", flush=True)
    tab = swe_table()
    out["swe_table"] = tab
    for name, (i1, i2, io) in (("B", (4, 5, 6)), ("A", (8, 9, 10))):
        print(f"swe_table {name}: A_1 to {tab[:, i1].max():.1e}, A_2 to {tab[:, i2].max():.1e}, other coefficients below t^3j: "
              f"{tab[:, io].max():.1e}", flush=True)
    print(f"({time.time() - t0:.0f}s)", flush=True)
    np.savez(os.path.join(ROOT, "results", "exact_flow_and_swe.npz"), **out)
    print("-> results/exact_flow_and_swe.npz")
