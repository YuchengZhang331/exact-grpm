"""Robustness cases: the three cases whose numbers the paper quotes, lemma5 (Section 4.3), weak_fan (Section 4.4) and top_orders
(Section 5.2).

Every run must end in one of three ways:
  correct   the error against an exact answer or a converged reference is at most TOL (a warning may come with it);
  warned    the error is larger, and the program gave a UserWarning;
  raised    the program raised an exception with a message.
A larger error without a warning ("SILENT") and an exception without a message of this program ("UNCLEAR") are failures.

Each case runs in its own process, one at a time (each needs up to about 1 GB).
Run from code/:  JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 python3 tools/robustness_cases.py [case ...]      (all cases if none is given)
"""
import os as _os, sys as _sys                                                     # code/ and code/tools/ on the path, run from code/
_CODE = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_p for _p in (_CODE, _os.path.join(_CODE, "tools")) if _p not in _sys.path]
_os.chdir(_CODE)
import json, math, os, subprocess, sys, time, warnings
import numpy as np

TOL = 1e-6
OURS = (RuntimeError, ValueError, FloatingPointError, np.linalg.LinAlgError)     # the exceptions this program raises with a message
GENERIC = ("Singular matrix", "Array must not contain infs or NaNs", "SVD did not converge", "Eigenvalues did not converge")


def attempt(impl, label, call, error):
    """Run call(); error(result) is the relative error against the reference. Returns one row of the report."""
    t = time.time()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:
            out = call()
        except Exception as e:                                                  # noqa: BLE001
            ours = isinstance(e, OURS) and str(e) and not str(e).startswith(GENERIC)    # numpy's own messages are not clear
            kind = "raised" if ours else "UNCLEAR"
            return dict(impl=impl, label=label, outcome=kind, message=f"{type(e).__name__}: {str(e)[:110]}", seconds=time.time() - t)
    msgs = [str(x.message) for x in w if issubclass(x.category, UserWarning)]
    es = np.atleast_1d(np.asarray(error(out), float))                           # one error, or one for each order
    e = float(es.max())
    outcome = "correct" if e <= TOL else ("warned" if msgs else "SILENT")
    return dict(impl=impl, label=label, outcome=outcome, error=e, errors=es.tolist() if len(es) > 1 else None, warned=bool(msgs),
                message=msgs[0][:110] if msgs else None, seconds=time.time() - t)


def lazy():
    import experiments as EX, grpm_solver as B
    from grpkit import rp_general as RG, grpm_general as GG
    return EX, B, RG, GG


def pad(v, K):
    return np.hstack([np.asarray(v, float), np.zeros((len(v), K + 3))])[:, :K + 3]


def A_run(GG, S, VL, VR, K, **kw):
    o = GG.grpm(S, pad(VL, K), pad(VR, K), K=K, **kw)
    GG.clear_caches()
    return np.asarray(o["V"])


# ============================================================================================================== the cases
def lemma5_data():
    """The data of lemma5 (V = (h, u)): g, K, j, b, the star state (c_*, u_*), c_L and the coefficients VL, VR."""
    g, K, j, b = 9.81, 16, 8, -8.718369568435632
    cs, us = 5.771710615803641, 3.231840920486817; cL, cR = 11.90289164753864 * cs, 2.537611503037295 * cs
    VL, VR = np.zeros((2, K + 1)), np.zeros((2, K + 1))
    VL[:, 0], VR[:, 0] = (cL ** 2 / g, us + 2 * cs - 2 * cL), (cR ** 2 / g, us - 2 * cs + 2 * cR)
    VL[1, j], VL[0, j], VL[0, 2 * j] = 0.5 * b, 0.5 * cL * b / g, (0.25 * b) ** 2 / g        # u + 2c = u_L + 2c_L + b x^j
    return g, K, j, b, cs, us, cL, VL, VR


def lemma5():
    """Shallow water downstream of a strong rarefaction (Lemma 5), c_L/c_* = 11.9, data ~ x^8, K = 16."""
    EX, B, RG, GG = lazy()
    g, K, j, b, cs, us, cL, VL, VR = lemma5_data()
    k = (us + cs) * math.sqrt(cs / cL)
    A1, A2 = (-k) ** j * b, j * k ** (2 * j) * (3 / (4 * (us + cs)) + (3 * j + 2) / (16 * (j + 1)) * (1 / cs - 1 / cL)) * b * b
    w = lambda V: np.asarray(V, float)[1] + 2 * math.sqrt(g) * EX.spow(np.asarray(V, float)[0], 0.5)
    def err(V):                                                                 # orders j and 2j; the others, which vanish
        x = w(V); others = [m for m in range(1, K + 1) if m not in (j, 2 * j)]
        return [abs(x[j] / A1 - 1), abs(x[2 * j] / A2 - 1), np.abs(x[others]).max() / abs(A1)]
    return [attempt("A", "order 8 and 16", lambda: A_run(GG, RG.swe_system(g), VL, VR, K), err),
            attempt("B", "order 8 and 16", lambda: B.solve_grpm(*EX.swe_B(g), VL, VR, K).V, err)]


TOP_ORDERS = (("density ratio 1/889", (1.0, 1.530931, 1.0), (888.889, 0.892042, 0.625)),        # (rho, u, p); the labels give the
              ("density ratio 889 (mirrored)", (888.889, -0.892042, 0.625), (1.0, -1.530931, 1.0)))   # density ratio of the data


def top_orders():
    """Two shocks with a density ratio of 1000 across the contact (889 between the data), and the mirror image of this flow, K = 16,
    exact (Lemma 4)."""
    EX, B, RG, GG = lazy()
    K = 16
    rows = []
    for label, Lw, Rw in TOP_ORDERS:
        VL, VR, ex, sc, _ = EX.euler3(Lw, Rw, K)
        err = lambda V, ex=ex, sc=sc: EX.rel_err(V, ex, sc)                     # each order
        rows += [attempt("A", label, lambda: A_run(GG, RG.euler_system(3.0), VL, VR, K), err),
                 attempt("B", label, lambda: B.solve_grpm(*EX.euler_B(3.0), VL, VR, K).V, err)]
    return rows


def weak_fan_data():
    """The data of weak_fan: gamma, K and the coefficients VL, VR of (tau, u, p)."""
    g, K = 1.4, 8
    VL, VR = np.zeros((3, K + 1)), np.zeros((3, K + 1))
    VL[:, 0], VR[:, 0] = (1.0, math.sqrt(g) - 0.003, 1.0), (1.2, math.sqrt(g) + 0.007, 1.0)
    VL[:, 1:3] = [[0.05, 0.02], [0.03, -0.01], [0.04, 0.01]]; VR[:, 1:3] = [[-0.02, 0.01], [0.02, 0.01], [-0.03, 0.02]]
    return g, K, VL, VR


def weak_fan():
    """x = 0 inside a weak transonic fan, 0.005 of the distance to the other speeds (Euler, gamma = 1.4,
    V = (tau, u, p)), K = 8. Reference: A with one Taylor polynomial in the fan (B at N = 8 agrees with it to 4e-5)."""
    EX, B, RG, GG = lazy()
    g, K, VL, VR = weak_fan_data()
    ref = A_run(GG, RG.euler_system(g), VL, VR, K, check=False)
    err = lambda V: EX.rel_err(V, ref, np.abs(VL[:, 0]) + np.abs(VR[:, 0]))         # each order
    return [attempt("B", f"N = {N}", lambda N=N: B.solve_grpm(*EX.euler_B(g), VL, VR, K, N=N).V, err) for N in (8, 24)] + \
           [attempt("A", "narrow = 0", lambda: A_run(GG, RG.euler_system(g), VL, VR, K, narrow=0.0), err)]


CASES = {"lemma5": lemma5, "top_orders": top_orders, "weak_fan": weak_fan}


def report(name, rows):
    for r in rows:
        err = f"{r['error']:.1e}" if "error" in r else "-"
        flag = "" if r["outcome"] in ("correct", "warned", "raised") else "   <-- FAILURE"
        print(f"{name:17s} {r['impl']}  {r['label']:28s} {r['outcome']:8s} error {err:8s} {r['seconds']:6.1f} s {r.get('peak_MB', 0):5.0f} MB"
              f"{'  warns' if r.get('warned') else ''}{flag}")
        if r.get("message"):
            print(f"{'':20s}{r['message']}")


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--one":                            # one case, in this process
        import resource
        rows = CASES[sys.argv[2]]()
        for r in rows:
            r["peak_MB"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024           # of the whole case so far
        print("ROWS " + json.dumps(rows))
        sys.exit(0)
    names = sys.argv[1:] or list(CASES)
    env = dict(os.environ, JAX_PLATFORMS="cpu", OMP_NUM_THREADS=os.environ.get("OMP_NUM_THREADS", "1"))
    failures, out = 0, {}
    for name in names:
        p = subprocess.run([sys.executable, "-W", "ignore::RuntimeWarning", os.path.abspath(__file__), "--one", name],
                           capture_output=True, text=True, env=env)
        line = [x for x in p.stdout.splitlines() if x.startswith("ROWS ")]
        if p.returncode or not line:
            print(f"{name:17s} the case itself failed:\n{p.stderr[-2000:]}")
            failures += 1
            continue
        rows = json.loads(line[0][5:])
        out[name] = rows
        report(name, rows)
        sys.stdout.flush()
        failures += sum(r["outcome"] not in ("correct", "warned", "raised") for r in rows)
    print(f"\n{failures} failure(s)")
    path = "results/robustness.json"                                              # all cases, or update the cases run
    if not sys.argv[1:] or os.path.exists(path):
        json.dump({**(json.load(open(path)) if sys.argv[1:] else {}), **out}, open(path, "w"), indent=0)
