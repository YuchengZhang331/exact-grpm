"""Implementation A against the specialised solvers written for the Euler equations (grpkit/grpm_euler.py, nine problems) and
the shallow-water equations (grpkit/grpm_swe.py, six problems): data of degree 5, orders 0..8.

Run (from code/):  env -u OMP_NUM_THREADS JAX_PLATFORMS=cpu python3 -W ignore tools/specialised.py      -> results/specialised.json
(default number of threads, as for the stored results)
"""
import os as _os, sys as _sys                                                     # code/ and code/tools/ on the path, run from code/
_CODE = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_p for _p in (_CODE, _os.path.join(_CODE, "tools")) if _p not in _sys.path]
_os.chdir(_CODE)
import json
from math import factorial
import numpy as np
from grpkit import rp_general as RG, grpm_general as GG, grpm_euler as GE, grpm_swe as GS, euler as E, swe
from grpkit.hodograph import sinv

K = 8
CONFIGS = {                                                                     # Euler, (rho, u, p) on the left and on the right
    "Sod (R/S, starL)":            ((1.0, 0.0, 1.0), (0.125, 0.0, 0.1)),
    "mirrored Sod (S/R, starR)":   ((0.125, 0.0, 0.1), (1.0, 0.0, 1.0)),
    "two rarefactions (starL)":    ((1.0, -0.8, 1.0), (0.8, 1.0, 0.8)),
    "two shocks (starR)":          ((1.0, 1.0, 1.0), (1.3, -1.4, 1.2)),
    "strong R/S, dp = 10 (starL)": ((1.0, 0.0, 10.0), (1.0, 0.0, 1.0)),
    "contact-dominated (starL)":   ((1.0, 0.2, 1.0), (0.25, 0.1, 0.8)),
    "sonic fanL":                  ((1.0, 0.75, 1.0), (0.125, 0.0, 0.1)),
    "sonic fanR":                  ((0.125, 0.0, 0.1), (1.0, -0.75, 1.0)),
    "supersonic (x = 0 in L)":     ((1.0, 2.5, 1.0), (0.6, 2.8, 0.7)),
}


def rand_derivs(rng, W, deg, scale):
    """Euler: random data derivatives of the conserved variables at the state W (orders 1..deg)."""
    U = E.cons(W); c = E.sound(W)
    sc = np.array([W[0], W[0] * (abs(W[1]) + c), U[2]])
    return [rng.uniform(-0.12, 0.12, 3) * sc * factorial(j) * scale ** j for j in range(1, deg + 1)]


def rd_swe(rng, W, deg, scale):
    """Shallow water: data derivatives U^(1..deg) of size ~ scale^j * (h, h c) * j!."""
    h, u = W; c = np.sqrt(swe.G * h)
    return [rng.uniform(-0.12, 0.12, 2) * np.array([h, h * c]) * np.prod(np.arange(1, j + 1)) * scale ** j for j in range(1, deg + 1)]


def call(fun, UL, UR, dL, dR, K):
    return fun(UL, UR, dL[0], dR[0], dL[1], dR[1], K=K, hiL=dL[2:], hiR=dR[2:])


def specialised(seed=2):
    rng = np.random.default_rng(seed); rows = []
    S = RG.euler_system()
    for name, (WL, WR) in CONFIGS.items():
        WL, WR = np.array(WL), np.array(WR)
        DL = [E.cons(WL)] + rand_derivs(rng, WL, 5, 1.0); DR = [E.cons(WR)] + rand_derivs(rng, WR, 5, 1.0)
        a = GE.grpm(DL, DR, K=K)
        b = GG.grpm(S, GE.data_series(DL, K + 2, 1.4), GE.data_series(DR, K + 2, 1.4), K=K)
        rows.append(dict(system="Euler", name=name, region=str(b["region"]), waves="/".join(b["types"]),
                         rel_diff=float(np.abs(a["V"] - b["V"]).max() / np.abs(a["V"]).max())))
        print("specialised", rows[-1], flush=True)
    W = RG.swe_system()
    for name, (WL, WR) in {"R/S dam break": ((2, 0), (1, 0)), "S/S colliding": ((1, 2), (1, -2)), "R/R": ((1.5, -1.2), (0.8, 1.0)),
                           "sonic fanL": ((3, 1), (0.5, 0.5)), "sonic fanR": ((0.5, -0.5), (3.0, -1.0)),
                           "hydraulic jump": ((1.0, 4.0), (1.45, 2.75))}.items():
        WL, WR = np.array(WL, float), np.array(WR, float); UL, UR = swe.cons(WL), swe.cons(WR)
        dL, dR = rd_swe(rng, WL, 5, 1.0), rd_swe(rng, WR, 5, 1.0)
        a = call(GS.grpm, UL, UR, dL, dR, K)

        def vser(U, d):
            fact = np.cumprod([1.0] + list(range(1, len(d) + 1)))
            co = np.array([U] + list(d)) / fact[:, None]
            h = np.pad(co[:, 0], (0, K + 3 - len(co))); q = np.pad(co[:, 1], (0, K + 3 - len(co)))
            return np.array([h, np.convolve(q, sinv(h, K + 2))[:K + 3]])
        b = GG.grpm(W, vser(UL, dL), vser(UR, dR), K=K)
        hb, ub = b["V"]
        rows.append(dict(system="shallow water", name=name, region=str(b["region"]), waves="/".join(b["types"]),
                         rel_diff=float(max(np.abs(a["h"] - hb).max() / np.abs(a["h"]).max(),
                                            np.abs(a["q"] - np.convolve(hb, ub)[:K + 1]).max() / np.abs(a["q"]).max()))))
        print("specialised", rows[-1], flush=True)
    return rows


if __name__ == "__main__":
    json.dump(specialised(), open("results/specialised.json", "w"))
    print("-> results/specialised.json")
