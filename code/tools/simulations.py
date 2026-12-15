"""The series of implementation A against simulations with 32 000 ... 256 000 cells: planar MHD (n = 5: fast, slow and contact
waves, interior slow fans) and the van der Waals gas (rational A(V)). The simulations use grpkit/ref_general.py.

Run (from code/):  python3 -W ignore tools/simulations.py mhd van_der_waals      (GPU for 256 000 cells) -> results/simulations.json
                   python3 -W ignore tools/simulations.py mhd:<name>,<name>      (only these MHD problems, merged into the stored ones)
"""
import os as _os, sys as _sys                                                     # code/ and code/tools/ on the path, run from code/
_CODE = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_p for _p in (_CODE, _os.path.join(_CODE, "tools")) if _p not in _sys.path]
_os.chdir(_CODE)
import json, sys, time
import numpy as np
from grpkit import rp_general as RG, grpm_general as GG, ref_general as RF

K = 8


MHD_CASES = {  # (VL, VR) in (tau, u, v, B_y, p), frame shift U0 (u -> u - U0), T
    "MHD R/R/C/R/R, x=0 in star 2": ((1.0, -0.4, 0.0, 1.0, 1.0), (1.2, 0.4, 0.1, 0.8, 0.8), -0.202, 0.15),
    "MHD R/R/C/S/S, x=0 in star 2": ((1.0, 0.0, 0.0, 1.0, 1.0), (1 / 0.6, 0.0, 0.0, 0.6, 0.4), 0.066, 0.15),
    "MHD S/S/C/S/S, x=0 in star 2": ((1.0, 0.3, 0.2, 1.0, 1.0), (1.25, -0.3, -0.2, 0.9, 1.1), None, 0.15),
    "MHD R/R/C/S/R, x=0 inside slow- fan": ((1.0, -0.373, 0.136, 0.78, 0.691), (1.463, 0.064, -0.009, 1.379, 0.312), -0.789, 0.15)}


def mhd(Ns=(32000, 64000, 128000, 256000), seed=9, only=None):
    """Planar MHD (n = 5; interior slow fans, contact, slow and fast shocks) vs the general reference. The series is
    computed on the CPU (fast XLA compilation of the small jits), the reference on the default device."""
    import jax
    rng = np.random.default_rng(seed); out = {}
    S = RG.planar_mhd()
    for name, (VL, VR, U0, T) in MHD_CASES.items():
        VxL = np.zeros((5, K + 3)); VxR = np.zeros((5, K + 3))
        VxL[:, 0], VxR[:, 0] = VL, VR
        for j in range(1, 5):                                       # degree-4 data
            VxL[:, j] = rng.uniform(-0.1, 0.1, 5) * np.maximum(np.abs(VxL[:, 0]), 0.5)
            VxR[:, j] = rng.uniform(-0.1, 0.1, 5) * np.maximum(np.abs(VxR[:, 0]), 0.5)
        if only and not any(o_ in name for o_ in only):
            continue
        if U0 is None:                                              # shift: x = 0 mid-way between its two neighbouring waves
            rp0 = S.riemann(np.array(VL, float), np.array(VR, float))
            ed = sorted([w[k] for w in rp0["waves"] for k in ("speed", "head", "tail") if k in w])
            i = int(np.searchsorted(ed, 0.0)); U0 = 0.5 * (ed[max(i - 1, 0)] + ed[min(i, len(ed) - 1)])
        VxL[1, 0] -= U0; VxR[1, 0] -= U0
        t0 = time.time()
        with jax.default_device(jax.devices("cpu")[0]):
            o = GG.grpm(S, VxL, VxR, K=K, N=32)
        secs = time.time() - t0
        rp = o["rp"]
        sp = max([abs(w.get("speed", 0)) for w in rp["waves"]] + [abs(w.get("head", 0)) for w in rp["waves"]]
                 + [abs(w.get("tail", 0)) for w in rp["waves"]]) + 1
        smax = 1.5 * sp; X0 = 1.6 * smax * T; L = X0 + smax * T + 0.5
        ser = lambda t, M=K: np.stack([np.polyval(o["V"][i][:M + 1][::-1], t) for i in range(S.n)], -1)
        cf = float(np.asarray(S.lam_range(np.array(VL, float)))[1] - VL[1])
        sc = np.array([max(VL[0], VR[0]), cf, cf, max(abs(VL[3]), abs(VR[3])), max(VL[4], VR[4])])
        edges = sorted([w[k] for w in rp["waves"] for k in ("speed", "head", "tail") if k in w])
        rec = dict(region=str(o["region"]), waves="/".join(o["types"]), T=T, shift=U0, seconds=secs,
                   unknowns=int(o.get("star", {}).get("nunknowns", 0)), V=o["V"].tolist(),
                   wave_speeds=[{k: float(v) for k, v in w.items() if k in ("speed", "head", "tail")} | {"type": w["type"]}
                                for w in rp["waves"]],
                   min_edge_distance=float(min(abs(e) for e in edges)), grid={})
        print(f"mhd {name}: {rec['waves']} {rec['region']} ({secs:.0f}s, {rec['unknowns']} unknowns), nearest wave {rec['min_edge_distance']:.3f} t", flush=True)
        hist = {}
        for N in Ns:
            t, v = RF.interface_history(S, S.V_of_U, S.lam_range, VxL, VxR, T, L, N, smax, X0)
            hist[N] = (t, v)
            e = (np.abs(ser(t) - v) / sc).max(axis=1)
            idx = [int(np.argmin(np.abs(t - f * T))) for f in (0.125, 0.25, 0.5, 1.0)]
            rec["grid"][str(N)] = [float(e[i]) for i in idx]
            if N == Ns[-1]:
                tf = np.array([f * T for f in (0.125, 0.25, 0.5, 1.0)])          # Richardson (first order), two finest grids
                va = np.stack([np.interp(tf, *[hist[Ns[-2]][0], hist[Ns[-2]][1][:, c]]) for c in range(v.shape[1])], -1)
                vb = np.stack([np.interp(tf, *[hist[Ns[-1]][0], hist[Ns[-1]][1][:, c]]) for c in range(v.shape[1])], -1)
                rec["rich"] = (np.abs(ser(tf) - (2 * vb - va)) / sc).max(axis=1).tolist()
                sel = slice(None, None, max(1, len(t) // 600))
                rec["curves"] = dict(t=t[sel].tolist(), orders={str(M): (np.abs(ser(t[sel], M) - v[sel]) / sc).max(axis=1).tolist()
                                                                for M in (0, 1, 2, 4, 6, 8)})
            print(f"mhd {name:30s} N={N}: " + " ".join(f"{e[i]:.1e}" for i in idx), flush=True)
        out[name] = rec
        if "rich" in rec:
            print(f"mhd {name:30s} Richardson: " + " ".join(f"{x:.1e}" for x in rec["rich"]), flush=True)
    return out


VDW_CASES = {"vdW R/C/S": ((1.0, 0.0, 1.0), (1 / 0.3, 0.0, 0.2), 0.15),
             "vdW R/C/R": ((1.0, -0.5, 1.0), (1.2, 0.6, 0.8), 0.15),
             "vdW S/C/S": ((1.0, 0.6, 1.0), (1.1, -0.6, 1.2), 0.15)}


def van_der_waals(Ns=(32000, 64000, 128000, 256000), seed=13):
    """RATIONAL A(V): Euler with the van der Waals law (a = 0.5, b = 0.1, gamma = 1.4) vs the general reference; frame
    shifted so that x = 0 is mid-way between its two neighbouring waves; degree-4 data. Also a = b = 0 == ideal-gas Euler."""
    import jax
    rng = np.random.default_rng(seed); S = RG.van_der_waals(); out = {"cases": {}, "ideal_limit": []}

    def data(V0):
        co = np.zeros((3, K + 3)); co[:, 0] = V0
        co[:, 1:5] = 0.1 * rng.uniform(-1, 1, (3, 4)) * np.maximum(np.abs(np.asarray(V0)), 0.5)[:, None]
        return co
    S0, E_ = RG.van_der_waals(a=0.0, b=0.0), RG.euler_system()
    for VL, VR in [((1.0, 0.0, 1.0), (8.0, 0.0, 0.1)), ((1.0, -0.5, 1.0), (1.2, 0.6, 0.8)), ((1.0, 0.6, 1.0), (1.1, -0.6, 1.2))]:
        VxL, VxR = data(VL), data(VR)
        with jax.default_device(jax.devices("cpu")[0]):
            a_, b_ = GG.grpm(S0, VxL, VxR, K=K, N=32), GG.grpm(E_, VxL, VxR, K=K, N=32)
        out["ideal_limit"].append(dict(waves="/".join(a_["types"]), rel_diff=float(np.abs(a_["V"] - b_["V"]).max() / np.abs(b_["V"]).max())))
        print("van_der_waals a=b=0 vs ideal gas", out["ideal_limit"][-1], flush=True)
    for name, (VL, VR, T) in VDW_CASES.items():
        VxL, VxR = data(VL), data(VR)
        rp0 = S.riemann(np.array(VL, float), np.array(VR, float))
        ed = sorted([w[k] for w in rp0["waves"] for k in ("speed", "head", "tail") if k in w])
        i = int(np.searchsorted(ed, 0.0)); U0 = 0.5 * (ed[max(i - 1, 0)] + ed[min(i, len(ed) - 1)])
        VxL[1, 0] -= U0; VxR[1, 0] -= U0
        t0 = time.time()
        with jax.default_device(jax.devices("cpu")[0]):
            o = GG.grpm(S, VxL, VxR, K=K, N=32)
        rp = o["rp"]
        sp = max(abs(w.get(k, 0)) for w in rp["waves"] for k in ("speed", "head", "tail")) + 1
        smax = 1.5 * sp; X0 = 1.6 * smax * T; L = X0 + smax * T + 0.5
        ser = lambda t, M=K: np.stack([np.polyval(o["V"][c][:M + 1][::-1], t) for c in range(3)], -1)
        cs = float(np.asarray(S.lam_range(np.array(VL, float)))[1] - VL[1])
        sc = np.array([max(VL[0], VR[0]), cs, max(VL[2], VR[2])])
        rec = dict(region=str(o["region"]), waves="/".join(o["types"]), T=T, shift=float(U0), seconds=time.time() - t0, grid={})
        print(f"van_der_waals {name}: {rec['waves']} {rec['region']} shift {U0:.3f}", flush=True)
        hist = {}
        for N in Ns:
            t, v = RF.interface_history(S, S.V_of_U, S.lam_range, VxL, VxR, T, L, N, smax, X0)
            hist[N] = (t, v)
            e = (np.abs(ser(t) - v) / sc).max(axis=1)
            idx = [int(np.argmin(np.abs(t - f * T))) for f in (0.125, 0.25, 0.5, 1.0)]
            rec["grid"][str(N)] = [float(e[j]) for j in idx]
            print(f"van_der_waals {name:12s} N={N}: " + " ".join(f"{e[j]:.1e}" for j in idx), flush=True)
        tf = np.array([f * T for f in (0.125, 0.25, 0.5, 1.0)])
        va = np.stack([np.interp(tf, hist[Ns[-2]][0], hist[Ns[-2]][1][:, c]) for c in range(3)], -1)
        vb = np.stack([np.interp(tf, hist[Ns[-1]][0], hist[Ns[-1]][1][:, c]) for c in range(3)], -1)
        rec["rich"] = (np.abs(ser(tf) - (2 * vb - va)) / sc).max(axis=1).tolist()
        t, v = hist[Ns[-1]]; sel = slice(None, None, max(1, len(t) // 600))
        rec["curves"] = dict(t=t[sel].tolist(), orders={str(M): (np.abs(ser(t[sel], M) - v[sel]) / sc).max(axis=1).tolist()
                                                        for M in (0, 1, 2, 4, 6, 8)})
        print(f"van_der_waals {name:12s} Richardson: " + " ".join(f"{x:.1e}" for x in rec["rich"]), flush=True)
        out["cases"][name] = rec
    return out


if __name__ == "__main__":
    parts = sys.argv[1:] or ["mhd", "van_der_waals"]
    path = "results/simulations.json"
    t0 = time.time()
    for p in parts:
        try:
            res = json.load(open(path))
        except Exception:
            res = {}
        if p.startswith("mhd:"):
            out = dict(res.get("mhd", {}), **mhd(only=p[4:].split(","))); p = "mhd"
        else:
            out = dict(mhd=mhd, van_der_waals=van_der_waals)[p]()
        res[p] = out
        json.dump(res, open(path, "w"))
        print(f"--- {p} done ({time.time() - t0:.0f}s)", flush=True)
