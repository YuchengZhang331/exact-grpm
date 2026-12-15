"""Recomputes numbers that the paper (../paper/exact_grpm_general.tex) states in its sentences (33 statements), mostly from the
stored results (code/results/), and checks each against the value written in the paper. Tables and figures are written by
tools/make_paper_figs.py; of the captions, only the parameters of Figures 4 and 5 are checked here.

Run (from code/):  JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 python3 -W ignore tools/check_paper_numbers.py      (about 1.5 min)
In a notebook:     import check_paper_numbers as C; rows = C.run()      (rows: section, statement in the paper, computed value, ok)
"""
import os as _os, sys as _sys                                                     # code/ and code/tools/ on the path, run from code/
_CODE = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_p for _p in (_CODE, _os.path.join(_CODE, "tools")) if _p not in _sys.path]
_os.chdir(_CODE)
import json, os, sys
os.environ.setdefault("JAX_PLATFORMS", "cpu"); os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3"); os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np                                                                                 # noqa: E402
import experiments as E                                                                                  # noqa: E402
import grpm_solver as B                                                                                 # noqa: E402
import euler_problems as EB                                                                            # noqa: E402
import castro_toro_by_hand as OR                                                                               # noqa: E402
import robustness_cases as RC                                                                           # noqa: E402
import simulations as SM                                                                                # noqa: E402
from grpkit import rp_general as RG                                                                # noqa: E402

ROOT = _CODE
load = lambda f: json.load(open(os.path.join(ROOT, "results", f"{f}.json")))
f1 = lambda x: f"{x:.2e}"
ROWS = []


def check(where, text, value, ok):
    ROWS.append((where, text, value, bool(ok)))
    print(f"[{'ok ' if ok else 'BAD'}] {where:22s} {text}   computed: {value}", flush=True)


def run():
    ROWS.clear()
    # ---- Section 4.1: the general Riemann solver of implementation A against the classical one
    S_ = RG.euler_system(1.4); rng = np.random.default_rng(17); worst = []
    while len(worst) < 60:
        l_, r_ = (np.array([np.exp(rng.uniform(-2, 2)), rng.uniform(-1.5, 1.5), np.exp(rng.uniform(-2, 2))]) for _ in range(2))     # (tau, u, p)
        if 5 * (np.sqrt(1.4 * l_[0] * l_[2]) + np.sqrt(1.4 * r_[0] * r_[2])) - (r_[1] - l_[1]) < 1: continue                        # vacuum, or almost
        try: st = E.euler_order0(l_[:, None], r_[:, None])[0]
        except ValueError: continue
        worst.append(max(np.abs(np.asarray(x_) - y_).max() / np.abs(y_).max() for x_, y_ in zip(S_.riemann(l_, r_)["states"], st)))
    check("4.1 Riemann solver", "star states agree with the classical solver to 3e-12 on 60 random problems", f1(max(worst)), max(worst) < 3e-12)

    # ---- Section 4.2: the known terms
    part = lambda n_, m_: 1 if n_ == 0 else sum(part(n_ - i, i) for i in range(1, min(n_, m_) + 1))     # partitions of n_, parts <= m_
    check("4.2 known terms", "21 terms for j = 8 (the partitions of 8 into at least two parts)", part(8, 8) - 1, part(8, 8) - 1 == 21)

    # ---- Section 4.4: run times (test of Castro and Toro, dp = 10)
    rt = [r_ for r_ in load("run_times")["rows"] if r_["name"] == "dp=10.0"][0]
    comp0 = sum(rt["A_nocheck_compile"].values())
    v = (rt["waves"], rt["size"], round(rt["orders"]["8"], 3), round(rt["riemann"], 2), round(rt["B_orders_check"], 2), round(rt["B_default"], 2),
         round(rt["A_first"], 1), round(rt["A_second"], 1), round(rt["A_nocheck"], 1), round(comp0, 1))
    check("4.4 run times", "R/C/S, 83 unknowns; B: 0.07 s (orders 1-8), 0.17 s (Riemann), 0.20 s (orders with the check), 0.40 s (all defaults); "
          "A with its check: 13.6 s, 5.8 s; without: 2.4 s, of which 1.6 s compilation", v,
          rt["waves"] == "R/C/S" and rt["size"] == 83 and round(rt["orders"]["8"], 2) == 0.07 and round(rt["riemann"], 2) == 0.17
          and round(rt["B_orders_check"], 2) == 0.20 and round(rt["B_default"], 2) == 0.40 and round(rt["A_first"], 1) == 13.6
          and round(rt["A_second"], 1) == 5.8 and round(rt["A_nocheck"], 1) == 2.4 and round(comp0, 1) == 1.6)
    nB = sum(1 for _ in open(os.path.join(ROOT, "grpm_solver.py")))
    check("4.4 implementation B", "a program of about 750 lines", f"{nB} lines", round(nB, -1) == 750)

    # ---- Section 5: start-up error of the simulations (Figures 4 and 5)
    D = dict(np.load(os.path.join(ROOT, "results", "exact_flow_and_swe.npz")))
    late, early = [], []
    for pre in ("euler3", "swe"):
        t, ts, T = D[f"{pre}_t"], D[f"{pre}_sim_t"], float(D[f"{pre}_T"])
        ser = np.array([np.interp(ts, t, r) for r in D[f"{pre}_series"]]); size = np.abs(ser).max(1)[:, None]
        err = (np.abs(D[f"{pre}_sim"] - ser) / size).max(0)
        late.append(err[ts >= T / 10].max()); early.append(err[ts < T / 100].max())
    check("5 simulations", "Figures 4, 5: start-up error large at first, small for t >= T/10", (f1(max(early)), f1(max(late))),
          min(early) > 1e-2 and max(late) < 1e-3)

    # ---- Section 5.1: the test of Castro and Toro
    ab = load("a_vs_b"); ct3 = [q_ for q_ in ab if q_["group"] == "Castro-Toro"]
    check("5.1 A against B", "four pressure jumps: A and B agree to 1.8e-11", (len(ct3), f1(max(q_["maxdiff"] for q_ in ct3))),
          len(ct3) == 4 and round(max(q_["maxdiff"] for q_ in ct3), 12) == 1.8e-11)
    e14 = EB.Euler(1.4); h = []                                                  # V_1, V_2 of Castro-Toro, derived by hand, against implementation B
    for dp in (0.01, 0.1, 1.0, 10.0):
        V = E.exact_Q(e14, *E.castro_toro_V(dp, 2), N=24)[1].V; W_ = np.array([E.spow(V[0], -1.0), V[1], V[2]])
        h.append(max(E.rel_err(W_, OR.ct_quadratic(dp)[0], [W_[0, 0], np.sqrt(1.4 * W_[2, 0] / W_[0, 0]), W_[2, 0]])))
    check("5.1 by hand", "V_1 and V_2 agree with implementation B to 1e-13", [f1(v_) for v_ in h], max(h) < 1e-13)
    ct = {r_["dp"]: r_ for r_ in load("castro_toro_coefficients")["castro_toro"]}
    ex, tt = np.array(ct[10.0]["exact"])[1], np.array(ct[10.0]["TT"]["Q"])[1]
    check("5.1 dp = 10", "TT: first derivative too large by a factor of 24, second coefficient of the wrong sign",
          (round(tt[1] / ex[1], 1), round(tt[2] / ex[2], 2)), round(tt[1] / ex[1]) == 24 and tt[2] * ex[2] < 0)
    ex, tt = np.array(ct[0.01]["exact"])[1], np.array(ct[0.01]["TT"]["Q"])[1]
    check("5.1 dp = 0.01", "TT: first derivative accurate to about 1 %, third coefficient wrong by 86 %",
          (round(tt[1] / ex[1] - 1, 4), round(tt[3] / ex[3] - 1, 3)), abs(tt[1] / ex[1] - 1) < 0.0115 and round(tt[3] / ex[3] - 1, 2) == 0.86)

    # ---- Section 5.2: exact Euler flows, Figure 4; Section 5.4: random problems, specialised Euler solver
    exact_res = load("exact_solutions"); eu = [r_ for r_ in exact_res["rows"] if r_["family"] == "Euler"]; A = [max(r_["errA"]) for r_ in eu]; Bq = [max(r_["errB"]) for r_ in eu]
    fe = [r_ for r_ in eu if "fan" in r_["region"]][0]
    check("5.2 exact", "six flows; with fans, errors at most 2.0e-11 (A) and 3.9e-11 (B), both largest with x = 0 in the fan",
          (len(eu), f1(max(A)), f1(max(Bq)), f1(max(fe["errA"]))), len(eu) == 6 and round(max(A), 12) == 2.0e-11 and round(max(Bq), 12) == 3.9e-11
          and "fan" in eu[int(np.argmax(A))]["region"] and "fan" in eu[int(np.argmax(Bq))]["region"])
    res = exact_res["resolution"]; rv = [max(res["shock tube, $x=0$ in the fan"][str(N_)]) for N_ in (16, 24, 32, 48)]
    check("4.3 resolution", "Figure 4 flow, collocation, K = 16: 2.8e-13, 3.9e-11, 2.7e-9, 1.8e-5 for N = 16, 24, 32, 48; bending rays: at least 5e-4 for every N from 12 to 48",
          ([f1(v_) for v_ in rv], f1(min(max(e_) for e_ in res["exterior fan"].values()))),
          [round(v_ / 10 ** np.floor(np.log10(v_)), 1) for v_ in rv] == [2.8, 3.9, 2.7, 1.8] and [int(np.floor(np.log10(v_))) for v_ in rv] == [-13, -11, -9, -5]
          and min(max(e_) for e_ in res["exterior fan"].values()) >= 5e-4 and sorted(map(int, res["exterior fan"])) == list(range(12, 49)))
    w = [r_ for r_ in eu if "R" not in r_["waves"]]
    check("5.2 no fan", "the two flows without a fan: round-off at every order up to 16", (len(w), f1(max(max(r_["errA"] + r_["errB"]) for r_ in w))),
          len(w) == 2 and max(max(r_["errA"] + r_["errB"]) for r_ in w) < 1e-15)
    S3, hi_, lo_ = RG.euler_system(3.0), [], []                                  # the pressure ratios of the waves of Table 3
    for Ls, Rs in E.EULER3.values():
        rp3 = S3.riemann(np.array([1 / Ls[0], Ls[1], Ls[2]]), np.array([1 / Rs[0], Rs[1], Rs[2]]))
        for k_, w_ in enumerate(rp3["waves"]):
            pa, pb = rp3["states"][k_][2], rp3["states"][k_ + 1][2]
            if w_["type"] == "shock": hi_.append(max(pa, pb) / min(pa, pb))
            if w_["type"] == "rare": lo_.append(min(pa, pb) / max(pa, pb))
    check("5, 6 Table 3", "shocks with pressure ratios up to 214, fans with pressure ratios down to 0.16", (round(max(hi_), 1), round(min(lo_), 3)),
          round(max(hi_)) == 214 and round(min(lo_), 2) == 0.16)
    rnd = [q_ for q_ in ab if q_["group"] == "random Euler"]; d = sorted(q_["maxdiff"] for q_ in rnd)
    two = sorted(rnd, key=lambda q_: q_["maxdiff"])[-2:]
    check("5.4 random", "30 problems: median 7.2e-13, 28 agree to 6e-11; the other two have x = 0 inside a fan, one agrees to 3.2e-10",
          (len(rnd), f1(np.median(d)), f1(d[-3]), [(q_["region"], f1(q_["maxdiff"])) for q_ in two]),
          len(rnd) == 30 and round(float(np.median(d)), 14) == 7.2e-13 and d[-3] < 6e-11 and all("fan" in q_["region"] for q_ in two)
          and round(d[-2], 11) == 3.2e-10 and d[-1] > 1e-8)
    w = max(rnd, key=lambda q_: q_["maxdiff"])
    P = [p for p in E.problems() if p[0] == "random Euler"][int(w["name"])]; rp = E.euler_order0(P[4], P[5])
    Bn = {N_: B.solve_grpm(*P[3], P[4][:, :9], P[5][:, :9], 8, N=N_, check=False) for N_ in (32, 48)}
    sc_ = np.max([np.abs(v_) for v_ in Bn[48].states], axis=0); sc_[1] = max(np.abs(P[2].eig(v_)[0] - v_[1]).max() for v_ in Bn[48].states)
    conv = E.rel_err(Bn[32].V, Bn[48].V, sc_).max()
    check("5.4 exception", "x = 0 in the fan; 4.6e-7 at order 8; B with N = 32 and 48 agrees to 1.7e-9; A at N = 32 differs from B at N = 32 by 3.8e-7",
          (w["name"], w["region"], f1(w["diff"][8]), f1(conv), f1(w["diff32"][8])),
          "fan" in str(w["region"]) and round(w["diff"][8], 8) == 4.6e-7 and round(conv, 10) == 1.7e-9
          and round(w["diff32"][8], 8) == 3.8e-7 and max(w["diff32"]) == w["diff32"][8])
    check("5.4 exception", "an expansion by a factor of 170 in pressure", round(P[4][2, 0] / rp[0][1][2], 1), 165 < P[4][2, 0] / rp[0][1][2] < 175)
    spec = load("specialised"); se = [r_ for r_ in spec if r_["system"] == "Euler"]
    check("5.4 specialised", "Euler: nine problems, two of them with x = 0 inside a fan, largest difference 2.0e-12",
          (len(se), sum("fan" in r_["region"] for r_ in se), f1(max(r_["rel_diff"] for r_ in se))),
          len(se) == 9 and sum("fan" in r_["region"] for r_ in se) == 2 and round(max(r_["rel_diff"] for r_ in se), 13) == 2.0e-12)
    check("5.2 Figure 4", "K = 16, T = 0.3, dx = 5.2e-4", (int(D["euler3_K"]), float(D["euler3_T"]), f1(float(D["euler3_dx"]))),
          int(D["euler3_K"]) == 16 and float(D["euler3_T"]) == 0.3 and round(float(D["euler3_dx"]), 5) == 5.2e-4)

    # ---- Section 5.3: closed formula for shallow water, Figure 5; Section 5.4: specialised shallow-water solver
    tab = D["swe_table"]; e1, e2, eo = tab[:, [4, 8]].max(), tab[:, [5, 9]].max(), tab[:, [6, 10]].max()     # columns 4-6: B, 8-10: A
    check("5.3 A_1, A_2", "c_L/c_* = 1.23, 1.52, 1.71; j = 1, 2, 4, 8: A and B reproduce A_1 to 5e-13, A_2 to 4e-11, all other coefficients below t^3j vanish",
          (sorted(set(np.round(tab[:, 0], 2).tolist())), sorted(set(tab[:, 1].astype(int).tolist())), f1(e1), f1(e2), f1(eo)),
          sorted(set(np.round(tab[:, 0], 2).tolist())) == [1.23, 1.52, 1.71] and sorted(set(tab[:, 1].astype(int).tolist())) == [1, 2, 4, 8]
          and tab.shape[1] == 11 and e1 < 5e-13 and e2 < 4e-11 and eo == 0)
    r_ = tab[(np.round(tab[:, 0], 2) == 1.52) & (tab[:, 1] == 2)][0]
    check("5.3 TT", "Figure 5 problem: TT has a wrong coefficient of t^2", (f"{r_[7]:.4g}", f"{r_[2]:.4g}"), abs(r_[7] / r_[2] - 1) > 0.1)
    ss = [r_ for r_ in spec if r_["system"] == "shallow water"]
    check("5.4 specialised", "six problems, two with x = 0 inside a fan, largest difference 1.1e-12",
          (len(ss), sum("fan" in r_["region"] for r_ in ss), f1(max(r_["rel_diff"] for r_ in ss))),
          len(ss) == 6 and sum("fan" in r_["region"] for r_ in ss) == 2 and round(max(r_["rel_diff"] for r_ in ss), 13) == 1.1e-12)
    check("5.3 Figure 5", "c_L/c_* = 1.52, j = 2, b = 1, K = 10, T = 0.12, dx = 3.7e-4",
          (round(float(D["swe_ratio"]), 2), int(D["swe_j"]), float(D["swe_b"]), int(D["swe_K"]), float(D["swe_T"]), f1(float(D["swe_dx"]))),
          round(float(D["swe_ratio"]), 2) == 1.52 and int(D["swe_j"]) == 2 and float(D["swe_b"]) == 1 and int(D["swe_K"]) == 10
          and float(D["swe_T"]) == 0.12 and round(float(D["swe_dx"]), 5) == 3.7e-4)

    # ---- Section 5.4: other units
    un = load("units"); u = [r_ for r_ in un if r_["part"] == "units"]; ph = [r_ for r_ in un if r_["part"] == "physical"]
    ok_ = all(isinstance(r_[i], float) for r_ in u + ph for i in "AB")
    m_ = lambda i, fan: max(r_[i] for r_ in u if ("fan" in r_["region"]) == fan)
    nm_ = lambda *fams: {r_["name"] for r_ in u if r_["family"] in fams}
    eu_ = {r_["name"]: "fan" in r_["region"] for r_ in u if r_["family"] == "Euler"}                       # the three random Euler problems
    strong = "random Euler " + max(rnd, key=lambda q_: q_["maxdiff"])["name"]                              # the strong expansion
    sets = (len(eu_) == 3 and sum(eu_.values()) == 2 and eu_.get(strong) is True and len(nm_("shallow water")) == 2
            and nm_("van der Waals gas", "planar MHD") == {"systems " + q_["name"] for q_ in ab if q_["name"].startswith(("van der", "MHD"))}
            and sorted({(r_["mass"], r_["velocity"]) for r_ in u}) == [(1e-6, 1.0), (1.0, 1e-3), (1.0, 1e3), (1e6, 1.0)]
            and all(sum(r_["name"] == x_ for r_ in u) == 4 for x_ in nm_("Euler", "van der Waals gas", "planar MHD", "shallow water"))
            and sorted({r_["name"] for r_ in ph}) == sorted(E.EULER3) and len(ph) == 3 * len(E.EULER3))
    v = (sorted(eu_.items()), len(nm_("van der Waals gas", "planar MHD")), len(nm_("shallow water")), len(u), f1(m_("A", False)), f1(m_("B", False)),
         f1(m_("A", True)), f1(m_("B", True)), f1(max(r_["A"] for r_ in ph)), f1(max(r_["B"] for r_ in ph)))
    check("5.4 units", "three random Euler problems (two with x = 0 in a fan, one of them the strong expansion), the seven of App. A, two shallow-water "
          "problems; masses x 1e+-6, velocities x 1e+-3: x = 0 outside the fans 1.2e-13 (A), 1.8e-11 (B); inside 5.6e-9 (A), 2.5e-9 (B); "
          "exact flows of Table 3 in SI/cgs units: 5.4e-11 (A), 1.3e-11 (B)", v,
          ok_ and sets and len(u) == 48 and round(m_("A", False), 14) == 1.2e-13 and round(m_("B", False), 12) == 1.8e-11 and round(m_("A", True), 10) == 5.6e-9
          and round(m_("B", True), 10) == 2.5e-9 and round(max(r_["A"] for r_ in ph), 12) == 5.4e-11 and round(max(r_["B"] for r_ in ph), 12) == 1.3e-11)

    # ---- Appendix A
    check("App. A path", "curved interior shock: path coefficients to 5.0e-15 (A) and 1.0e-14 (B)", (f1(max(exact_res["path"]["errA"])), f1(max(exact_res["path"]["errB"]))),
          round(max(exact_res["path"]["errA"]), 16) == 5.0e-15 and round(max(exact_res["path"]["errB"]), 15) == 1.0e-14)
    o = [q_ for q_ in ab if q_["name"].startswith(("van der", "MHD")) or q_["group"] == "random planar MHD"]
    n_ = [sum(q_["name"].startswith(s_) for q_ in o) for s_ in ("van der", "MHD")] + [sum(q_["group"] == "random planar MHD" for q_ in o)]
    check("App. A, A against B", "3 + 4 + 10 problems, all below 4e-11", (n_, f1(max(q_["maxdiff"] for q_ in o))), n_ == [3, 4, 10] and max(q_["maxdiff"] for q_ in o) < 4e-11)
    grp = {"Castro-Toro": lambda q_: q_["group"] == "Castro-Toro", "random Euler": lambda q_: q_["group"] == "random Euler",       # as in Tables 4 and A.6
           "van der Waals": lambda q_: q_["name"].startswith("van der"), "MHD": lambda q_: q_["name"].startswith("MHD"),
           "random MHD": lambda q_: q_["group"] == "random planar MHD"}
    med = {k_: float(np.median([q_["maxdiff"] for q_ in ab if f_(q_)])) for k_, f_ in grp.items()}
    check("3.6 solvability", "A against B: the medians of the differences lie between 4e-13 and 3e-12 (Tables 4 and A.6)",
          {k_: f1(v_) for k_, v_ in med.items()}, round(min(med.values()), 13) == 4e-13 and round(max(med.values()), 12) == 3e-12)
    bd = {r_["name"]: r_ for r_ in exact_res["rows"] if r_["family"] == "bending"}
    v = (f1(bd["exterior fan"]["errB"][8]), f1(bd["interior fan"]["errB"][8]), f1(bd["exterior fan"]["errA"][8]), f1(bd["interior fan"]["errA"][8]),
         f1(min(min(r_["errA"][16], r_["errB"][16]) for r_ in bd.values())))
    check("App. A bending", "collocation: B 1.0e-5 and 1.8e-6, A 2.5e-5 and 1.7e-5 at order 8, both above 1 at order 16", v,
          round(bd["exterior fan"]["errB"][8], 6) == 1.0e-5 and round(bd["interior fan"]["errB"][8], 7) == 1.8e-6 and round(bd["exterior fan"]["errA"][8], 6) == 2.5e-5
          and round(bd["interior fan"]["errA"][8], 6) == 1.7e-5 and min(min(r_["errA"][16], r_["errB"][16]) for r_ in bd.values()) > 1)
    SIM = load("simulations"); SC = {**SIM["van_der_waals"]["cases"], **SIM["mhd"]}
    check("App. A times", "T = 0.15", sorted(set(v_["T"] for v_ in SC.values())), sorted(set(v_["T"] for v_ in SC.values())) == [0.15])
    tr_ = {}                                                                     # the series of order 8 of Table A.7 against order 16 (B, same data)
    for _, nm_, Sy_, fs_, a_, b_ in (p_ for p_ in E.problems() if p_[0] == "systems"):
        k_ = nm_.replace("van der Waals gas", "vdW")
        if k_ in SM.VDW_CASES:                                                   # the scales of tools/simulations.py
            VL_, VR_, T_ = SM.VDW_CASES[k_]; c_ = float(np.asarray(Sy_.lam_range(np.array(VL_, float)))[1] - VL_[1])
            sc_ = np.array([max(VL_[0], VR_[0]), c_, max(VL_[2], VR_[2])])
        else:
            VL_, VR_, _, T_ = SM.MHD_CASES[nm_]; c_ = float(np.asarray(Sy_.lam_range(np.array(VL_, float)))[1] - VL_[1])
            sc_ = np.array([max(VL_[0], VR_[0]), c_, c_, max(abs(VL_[3]), abs(VR_[3])), max(VL_[4], VR_[4])])
        V_ = B.solve_grpm(*fs_, np.pad(a_, ((0, 0), (0, 17 - a_.shape[1]))), np.pad(b_, ((0, 0), (0, 17 - b_.shape[1]))), 16, check=False).V
        ser_ = lambda t_, M_: np.array([np.polyval(V_[c][:M_ + 1][::-1], t_) for c in range(len(V_))])
        tr_[k_] = [float((np.abs(ser_(f_ * T_, 8) - ser_(f_ * T_, 16)) / sc_).max()) for f_ in (1 / 8, 1 / 4, 1 / 2, 1)]
    half_ = max(max(v_[:3]) for v_ in tr_.values())
    share_ = {k_: tr_[k_][3] / min(SC[k_]["grid"][max(SC[k_]["grid"], key=int)][3], SC[k_]["rich"][3]) for k_ in tr_}   # of both t = T columns
    big_ = sorted(k_ for k_ in tr_ if share_[k_] >= 0.05)
    check("App. A truncation", "order 8 against order 16: below 1e-9 up to t = T/2; at t = T below 5 % of the differences, except MHD R/R/C/R/R "
          "and S/S/C/S/S: 8.5e-9 and 1.6e-7", (f1(half_), [(k_[:17], f1(tr_[k_][3]), f"{100 * share_[k_]:.1f} %") for k_ in tr_]),
          half_ < 1e-9 and big_ == ["MHD R/R/C/R/R, x=0 in star 2", "MHD S/S/C/S/S, x=0 in star 2"]
          and round(tr_[big_[0]][3], 10) == 8.5e-9 and round(tr_[big_[1]][3], 8) == 1.6e-7)
    g = {k: np.array(v_["grid"][max(v_["grid"], key=int)]) for k, v_ in SC.items()}
    noS = [k for k in g if "S" not in k.split(",")[0].replace("MHD", "")]
    fan = "MHD R/R/C/S/R, x=0 inside slow- fan"
    S_ = [k for k in g if k not in noS and k not in ("vdW S/C/S", fan)]; tt_ = np.array([1 / 8, 1 / 4, 1 / 2, 1])
    v = (f1(min(g[k].min() for k in noS)), f1(max(g[k].max() for k in noS)), f1(min(g[k].min() for k in S_)), f1(max(g[k].max() for k in S_)),
         f1(g["vdW S/C/S"].max()), np.round(g[fan] * tt_, 6).tolist(), f1(SC[fan]["rich"][-1]))
    check("App. A simulations", "no shocks: 1e-8 .. 5e-7; shocks: 1e-8 .. 2e-6; vdW S/C/S up to 1e-4; fan: ~1/t, 8e-5 -> 1.4e-6", v,
          min(g[k].min() for k in noS) >= 1e-8 and max(g[k].max() for k in noS) <= 5e-7 and min(g[k].min() for k in S_) >= 1e-8
          and max(g[k].max() for k in S_) <= 2e-6 and round(g["vdW S/C/S"].max(), 4) == 1e-4 and np.ptp(g[fan] * tt_) / np.mean(g[fan] * tt_) < 0.1
          and round(g[fan][-1], 5) == 8e-5 and round(SC[fan]["rich"][-1], 7) == 1.4e-6)
    # ---- Sections 4.3, 4.4 and 5.2: cases of tools/robustness_cases.py (results/robustness.json; their data from that script)
    R_ = load("robustness")
    row = lambda case, impl, label: next(r_ for r_ in R_[case] if r_["impl"] == impl and r_["label"] == label)
    l5 = [row("lemma5", i, "order 8 and 16") for i in "AB"]
    g5, K5, j5, _, _, _, _, VL5, VR5 = RC.lemma5_data()
    W5 = B.solve_riemann(B.System(*E.swe_B(g5), 2), VL5[:, 0], VR5[:, 0])[0]
    c5 = np.sqrt(VL5[0, 0] / W5[1][0])                                           # c_L / c_* = sqrt(h_L / h_*)
    check("4.3 strong expansion", "c_L/c_* = 11.9, j = 8, K = 16: t^8 off by 2e-4 (A) and 8e-5 (B), t^16 by orders of magnitude; both warn",
          (round(c5, 2), j5, K5, [(f1(r_["errors"][0]), f1(r_["errors"][1]), r_["warned"]) for r_ in l5]),
          round(c5, 1) == 11.9 and j5 == 8 and K5 == 16 and round(l5[0]["errors"][0], 4) == 2e-4 and round(l5[1]["errors"][0], 5) == 8e-5
          and min(r_["errors"][1] for r_ in l5) > 1e2 and all(r_["warned"] for r_ in l5))
    to = {(i, m): row("top_orders", i, lab)["errors"][16] for i in "AB" for m, lab in ((0, "density ratio 1/889"), (1, "density ratio 889 (mirrored)"))}
    warned = all(r_["warned"] for r_ in R_["top_orders"])
    dr = []                                                                     # the density ratio across the contact
    for _, Lw, Rw in RC.TOP_ORDERS:
        Wd = S3.riemann(np.array([1 / Lw[0], Lw[1], Lw[2]]), np.array([1 / Rw[0], Rw[1], Rw[2]]))["states"]
        dr.append(max(Wd[1][0], Wd[2][0]) / min(Wd[1][0], Wd[2][0]))
    check("5.2 density ratio", "two shocks, density ratio 1000 across the contact: order 16 off by 1.7e-4 (A) and 24 (B); mirror image 1.7e-6 and 2.2; all warn",
          ([round(d_, 3) for d_ in dr], {k_: f1(v_) for k_, v_ in to.items()}, warned),
          all(round(d_) == 1000 for d_ in dr) and round(to["A", 0], 5) == 1.7e-4 and round(to["B", 0]) == 24 and round(to["A", 1], 7) == 1.7e-6
          and round(to["B", 1], 1) == 2.2 and warned)
    wf = row("weak_fan", "B", "N = 24")
    gw, _, VLw, VRw = RC.weak_fan_data(); Sw = B.System(*E.euler_B(gw), 3)
    Ww, wv = B.solve_riemann(Sw, VLw[:, 0], VRw[:, 0])
    k0 = next(k_ for k_, w_ in enumerate(wv) if w_[0] == "fan" and w_[1] < 0 < w_[2])            # the fan that contains x = 0
    width = (wv[k0][2] - wv[k0][1]) / min(abs(l_[i] - l_[k0]) for l_ in (Sw.eig(Ww[k0])[0], Sw.eig(Ww[k0 + 1])[0]) for i in range(3) if i != k0)
    check("4.4 weak fan", "x = 0 inside a fan of width 0.005 of the gap: orders 6 to 8 with N = 24 off by 1e-5 to 1e-2; B warns",
          (round(width, 4), [f1(e_) for e_ in wf["errors"][6:9]], wf["warned"]),
          round(width, 3) == 0.005 and round(np.log10(wf["errors"][6])) == -5 and round(np.log10(wf["errors"][8])) == -2
          and min(wf["errors"][6:9]) == wf["errors"][6] and wf["warned"])
    print(f"\nnumbers that do not match the text: {sum(not r[3] for r in ROWS)} of {len(ROWS)}")
    return list(ROWS)


if __name__ == "__main__":
    sys.exit(min(1, sum(not r[3] for r in run())))
