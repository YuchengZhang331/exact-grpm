"""Figures (PDF) and LaTeX tables of paper/exact_grpm_general.tex, generated from the stored results, so that every number in them
comes from the experiments. Figure 3 also recomputes its series (TT, and implementation A with K = 10 and N = 48); only its
random-choice reference is stored.

Run (from code/):  JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 python3 -W ignore tools/make_paper_figs.py      (everything, about 20 s)
                   ... tools/make_paper_figs.py fig_euler3 tab_exact                                (only these)
Writes ../paper/figs/*.pdf and ../paper/tables/*.tex. Needs the files in results/: specialised.json, simulations.json,
exact_solutions.json, a_vs_b.json, castro_toro_coefficients.json, exact_flow_and_swe.npz and
castro_toro_rcm.npz.
Figures are drawn at the size at which they are printed (text width 468 pt = 6.47 in). Colours: one per type of wave, one ramp for orders.
"""
import os as _os, sys as _sys                                                     # code/ and code/tools/ on the path, run from code/
_CODE = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_p for _p in (_CODE, _os.path.join(_CODE, "tools")) if _p not in _sys.path]
_os.chdir(_CODE)
import json, os, sys
os.environ.setdefault("JAX_PLATFORMS", "cpu"); os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "tools")]; os.chdir(ROOT)
import numpy as np                                                                                 # noqa: E402
import matplotlib                                                                                  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                                                     # noqa: E402
import logging                                                                                     # noqa: E402
logging.getLogger("fontTools").setLevel(logging.ERROR)    # fontTools warns about the header timestamps of the cmr10 font it embeds

FIG = os.environ.get("PAPER_FIGS", os.path.join(os.path.dirname(ROOT), "paper", "figs")); TAB = os.environ.get("PAPER_TABLES", os.path.join(os.path.dirname(ROOT), "paper", "tables"))
os.makedirs(FIG, exist_ok=True); os.makedirs(TAB, exist_ok=True)
W = 6.47                                                                                           # text width in inches
FAN, CON, SHK, INK, MUT, HAIR = "#1f6fd0", "#0a9b78", "#d4500f", "#1a1a1a", "#6b6b6b", "#d9d9d9"          # rarefaction, contact, shock, text, secondary, hairlines
TTc = SHK                                                                                          # TT, the solver of Toro and Titarev
ORD = {0: "#b9adf3", 1: "#9a87ec", 2: "#7a5fe6", 3: "#6446cf", 4: "#5037b0", 5: "#432c98", 6: "#36227d", 8: "#1c0f42", 10: "#1c0f42", 12: "#1c0f42", 16: "#1c0f42"}
plt.rcParams.update({"font.family": "serif", "font.serif": ["cmr10", "DejaVu Serif"], "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True, "axes.unicode_minus": False,
                     "font.size": 8.5, "axes.titlesize": 8.5, "axes.labelsize": 8.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "axes.titlelocation": "left",
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6, "axes.edgecolor": MUT, "xtick.color": INK, "ytick.color": INK, "axes.labelcolor": INK, "text.color": INK,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.minor.width": 0.4, "ytick.minor.width": 0.4, "xtick.major.size": 2.8, "ytick.major.size": 2.8, "xtick.minor.size": 1.6, "ytick.minor.size": 1.6,
                     "legend.frameon": False, "legend.handlelength": 1.6, "legend.borderaxespad": 0.2, "lines.linewidth": 1.2, "lines.solid_capstyle": "round", "pdf.fonttype": 42, "axes.titlepad": 5})
load = lambda f: json.load(open(os.path.join(ROOT, "results", f)))
_c = {}


def cached(key, f):
    if key not in _c: _c[key] = f()
    return _c[key]


J = lambda k: cached(k, lambda: load(f"{k}.json"))                       # the stored results/<k>.json


def save(fig, name):
    fig.savefig(os.path.join(FIG, name + ".pdf"), bbox_inches="tight", pad_inches=0.02); plt.close(fig); print("figure", name, flush=True)


def sci(x, d=1):
    """LaTeX scientific notation."""
    if x is None or not np.isfinite(x): return "--"
    if x == 0: return "0"
    e = int(np.floor(np.log10(abs(x)))); m = round(x / 10 ** e, d)
    if abs(m) >= 10: m /= 10; e += 1
    return f"${m:.{d}f}\\times10^{{{e}}}$"


def sig(x, n):
    """n significant digits in fixed notation, or in scientific notation if the number has more than n digits before the point."""
    e = int(np.floor(np.log10(abs(float(f"{x:.{n - 1}e}")))))
    return f"${x / 10.0 ** e:.{n - 1}f}\\times10^{{{e}}}$" if e >= n else f"${x:.{n - 1 - e}f}$"


def table(name, header, rows, align, groups=()):
    """groups: row numbers before which a thin rule is drawn."""
    L = [f"\\begin{{tabular}}{{{align}}}", "\\toprule", " & ".join(header) + " \\\\", "\\midrule"]
    for i, r in enumerate(rows):
        if i in groups: L.append("\\addlinespace")
        L.append(" & ".join(str(c) for c in r) + " \\\\")
    open(os.path.join(TAB, name + ".tex"), "w").write("\n".join(L + ["\\bottomrule", "\\end{tabular}"]) + "\n"); print("table", name, flush=True)


def logbins(t, y, nb=45, f=np.max, lim=None):
    """f of y in nb logarithmic bins of t (the noise of the simulations would otherwise fill the plot)."""
    t, y = np.asarray(t), np.asarray(y); ok = (t > 0) & np.isfinite(y); t, y = t[ok], y[ok]; e = np.geomspace(*(lim or (t.min(), t.max() * (1 + 1e-12))), nb + 1); i = np.clip(np.digitize(t, e) - 1, 0, nb - 1)
    u = np.unique(i); return np.sqrt(e[u] * e[u + 1]), np.array([f(y[i == k]) for k in u])


def bare(a):
    a.set_xticks([]); a.set_yticks([]); a.spines[["left", "bottom"]].set_visible(False)


# =========================================================================================================== figures
def fig_structure():
    # Euler equations: rarefaction 1, contact 2, shock 3; x = 0 in star region 1, as in the example of Section 3.6
    fig, a = plt.subplots(figsize=(0.7 * W, 2.45), gridspec_kw=dict(left=0.005, right=0.995, top=0.88, bottom=0.05)); t = np.linspace(0, 1, 60); bare(a)
    ray = lambda s, b: s * t + b * t ** 2; (s0, b0), (s1, b1) = (-1.75, -0.5), (-0.9, -0.35)
    a.fill_betweenx(t, ray(s0, b0), ray(s1, b1), color=FAN, alpha=0.13, lw=0)
    for w in np.linspace(0, 1, 6): a.plot(ray(s0 + w * (s1 - s0), b0 + w * (b1 - b0)), t, color=FAN, lw=1.3 if w in (0, 1) else 0.5)
    a.plot(ray(0.42, 0.35), t, color=CON, lw=1.5); a.plot(ray(1.65, -0.4), t, color=SHK, lw=1.5); a.plot([0, 0], [0, 1.0], color=INK, lw=0.7, ls=(0, (4, 3))); a.plot([-2.5, 2.1], [0, 0], color=MUT, lw=0.7)
    for x, s in ((-1.75, "rarefaction 1"), (0.72, "contact 2"), (1.3, "shock 3")): a.text(x, 1.035, s, ha="center", va="bottom", fontsize=7.5)
    a.text(0.0, -0.03, "$x=0$", ha="center", va="top", fontsize=8)
    a.text(0.0, 1.01, "$t$", ha="center", va="bottom", fontsize=8.5)                    # the line x = 0 is the t-axis
    for x, y, s in ((-0.5, 0.86, "$c^1_{pq}$"), (0.86, 0.86, "$c^2_{pq}$"), (-2.1, 0.42, "$c^0_{pq}$\n(known)"), (1.78, 0.42, "$c^3_{pq}$\n(known)")): a.text(x, y, s, ha="center", va="center", fontsize=8.5)
    a.text(-1.45, 0.86, "$v_j(\\alpha),\\,\\xi_{j+1}(\\alpha)$", ha="center", va="center", fontsize=7.5, bbox=dict(fc="white", ec="none", pad=0.8, alpha=0.85))
    a.text(0.36, 0.5, "$s_{2,j}$", ha="left", va="center", fontsize=8); a.text(0.8, 0.5, "$s_{3,j}$", ha="left", va="center", fontsize=8)
    a.set(xlim=(-2.5, 2.1), ylim=(-0.12, 1.2)); a.text(2.08, -0.03, "$x$", ha="right", va="top"); save(fig, "fig_structure")


def fig_fan():
    # One interior fan of family k (Sections 3.4, 3.5): (a) the (x, t) plane, (b) the coordinates (alpha, t), in which every ray is straight
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 2.2), gridspec_kw=dict(wspace=0.22, left=0.01, right=0.99, top=0.88, bottom=0.07))
    t = np.linspace(0, 1, 80); sm, sp = -0.65, 0.65; als = np.linspace(sm, sp, 8); hl = als[3]
    X = lambda al: al * t + (-0.35 + 0.2 * (al - sm) / (sp - sm)) * t ** 2                                # rays bent by the derivatives of the data
    for ax in (a, b): bare(ax)
    a.fill_betweenx(t, X(sm), X(sp), color=FAN, alpha=0.13, lw=0)
    for al in als: a.plot(X(al), t, color=INK if al == hl else FAN, lw=1.3 if al in (sm, sp) else 0.9 if al == hl else 0.5)
    a.plot([-1.45, 1.45], [0, 0], color=MUT, lw=0.7); a.plot(0, 0, "o", ms=2.6, color=INK)
    a.text(-1.12, 0.45, "region $k-1$", ha="center", va="center"); a.text(1.1, 0.45, "region $k$", ha="center", va="center")
    a.text(X(hl)[-1], 1.02, "ray $\\alpha$", ha="center", va="bottom", fontsize=7.5)
    a.text(1.43, -0.03, "$x$", ha="right", va="top"); a.set_title("(a) in $(x,t)$"); a.set(xlim=(-1.45, 1.45), ylim=(-0.12, 1.05))
    b.fill_between([sm, sp], 0, 1, color=FAN, alpha=0.13, lw=0)
    for al in als: b.plot([al, al], [0, 1], color=INK if al == hl else FAN, lw=1.3 if al in (sm, sp) else 0.9 if al == hl else 0.5)
    b.plot([-1.45, 1.45], [0, 0], color=MUT, lw=0.7)
    b.text(sm, -0.03, "$\\sigma_k^-$", ha="center", va="top"); b.text(sp, -0.03, "$\\sigma_k^+$", ha="center", va="top"); b.text(1.43, -0.03, "$\\alpha$", ha="right", va="top")
    b.text(-1.07, 0.45, "region $k-1$", ha="center", va="center"); b.text(1.07, 0.45, "region $k$", ha="center", va="center")
    b.text(hl, 1.02, "ray $\\alpha$", ha="center", va="bottom", fontsize=7.5)
    u2a = lambda u: sm + u * (sp - sm)
    for lam, t0s, ls, lab in ((1.8, (0.05, 0.3), "-", "$i>k$"), (-0.8, (0.18, 0.4), (0, (3, 2)), "$i<k$")):   # characteristics, d alpha/dt ~ (lambda_i - alpha)/t
        for n_, t0 in enumerate(t0s):
            u0 = 0.0 if lam > 1 else 1.0; t1 = (lam - u0) * t0 / (lam - (1.0 - u0)); tt = np.linspace(t0, t1, 40); al = u2a(lam + (u0 - lam) * t0 / tt)
            b.plot(al, tt, color=INK, lw=0.8, ls=ls); b.annotate("", xy=(al[-1], tt[-1]), xytext=(al[-4], tt[-4]), arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.8, mutation_scale=7))
            if n_ == 1: b.text(al[20] + (0.06 if lam > 1 else -0.06), tt[20], lab, ha="left" if lam > 1 else "right", va="center", fontsize=7.5,
                               bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.85))
    b.set_title("(b) in $(\\alpha,t)$"); b.set(xlim=(-1.45, 1.45), ylim=(-0.12, 1.05)); save(fig, "fig_fan")


def fig_castro_toro():
    import castro_toro as CTD; C = CTD.castro_toro_data(); R = C["R"]; Nf = int(max(R["Ns"])); tr, qr = R[f"rcm_{Nf}_t"], R[f"rcm_{Nf}_Q"][:, 1]
    fig = plt.figure(figsize=(W - 0.12, 2.25)); gs = fig.add_gridspec(1, 3, width_ratios=(1, 1, 1.3), wspace=0.42, left=0.075, right=0.99, top=0.88, bottom=0.2)
    ax = [fig.add_subplot(gs[0, i]) for i in range(3)]; sty = {1: (0, (1, 1)), 2: (0, (3, 1.5)), 3: (0, (5, 1.5, 1, 1.5)), 4: "-"}
    for a, nm, ttl in zip(ax, ("TT", "exact"), ("(a) TT", "(b) exact")):
        a.plot(tr[::40] * 1e3, qr[::40], color=HAIR, lw=3.4, solid_capstyle="butt")
        for k in (1, 2, 3, 4): a.plot(C["t"] * 1e3, C["q"][nm][k], color=ORD[k], lw=1.1, ls=sty[k])
        if nm == "exact": a.plot(C["t"] * 1e3, C["q"]["exact"][10], color=INK, lw=1.0)
        a.set(ylim=(3.50, 3.60), xlim=(0, 10), xlabel="$10^3\\,t$"); a.set_title(ttl); a.set_xticks([0, 5, 10])
    ax[1].set_yticklabels([])
    ax[0].set_ylabel("$\\rho u$ at $x=0$"); h = [plt.Line2D([], [], color=HAIR, lw=3.4)] + [plt.Line2D([], [], color=ORD[k], lw=1.1, ls=sty[k]) for k in (1, 2, 3, 4)] + [plt.Line2D([], [], color=INK, lw=1.0)]; ax[1].legend(h, ["simulation", "order 1", "order 2", "order 3", "order 4", "order 10"], loc="upper left", fontsize=6.8, labelspacing=0.25)
    a = ax[2]; tq = np.asarray(C["t"]); dist = lambda q: logbins(tr, np.abs(np.interp(tr, tq, q) - qr), 40)
    for M in (1, 2, 4, 10): t_, y = dist(C["q"]["exact"][M]); a.loglog(t_, y, color=ORD[M], lw=1.2)
    t_, y = dist(C["q"]["TT"][4]); a.loglog(t_, y, color=TTc, lw=1.2)
    a.set(xlabel="$t$", ylabel="difference in $\\rho u$", ylim=(2e-5, 0.6), xlim=(2e-6, 0.034)); a.set_title("(c) distance from the simulation")
    for y, s_ in ((0.115, "TT"), (0.0205, "1"), (0.0042, "2"), (1.5e-4, "4, 10")): a.text(0.0112, y, s_, fontsize=7.5, va="center")
    save(fig, "fig_castro_toro")


# =========================================================================================================== tables
def region(s):
    s = s.replace("'", ""); k = s.strip("()").split(","); return {"star": "star ", "fan": "fan ", "outer": "outer"}[k[0]] + ("" if k[0] == "outer" else k[1].strip())


def tab_exact(name="tab_exact", fams=("Euler",)):
    """Table 3 (Euler: the data of each flow, all with K = 16 as stated in the caption) and Table A.5 (fams = Burgers, transport,
    bending rays)."""
    rows = []; G = []; last = None; names = dict(Burgers="Burgers, mixed", Euler="Euler, $\\gamma=3$", transport="transport", bending="bending rays")
    euler = tuple(fams) == ("Euler",)
    if euler:
        from experiments import EULER3                                    # (rho, u_0, p) on each side; u = u_0 + x (Lemma 4 with a = 1)
        state = lambda w: "$(" + ",".join(f"{v:g}" for v in w) + ")$"
    for r in (r for r in J("exact_solutions")["rows"] if r["family"] in fams):
        if last and r["family"] != last: G.append(len(rows))
        first = r["family"] != last; last = r["family"]; KA = len(r["errA"]) - 1
        err = [sci(max(r["errA"])) + (f"$^{{*}}$" if KA < r["K"] else ""), sci(max(r["errB"]))]
        if euler:
            assert r["K"] == 16 and r["name"] in EULER3, (r["name"], r["K"])     # the caption says K = 16; the data come from EULER3
            rows.append([r["name"].replace("shock tube, pressure ratio $1000$", "strong shock tube"),       # the ratio is in the data
                         *(state(w) for w in EULER3[r["name"]]), r["waves"], region(r["region"]), *err])
        else:
            rows.append([names[last] if first else "", r["name"].replace("interior fan around $x=0$, two shocks", "the same with two shocks").replace("both transverse fields cross the fan", "both fields cross the fan"), r["waves"], region(r["region"]), r["K"], *err])
    if euler:
        table(name, ["problem", "$(\\bar\\rho,\\bar u,\\bar p)_L$", "$(\\bar\\rho,\\bar u,\\bar p)_R$", "waves", "$x=0$ in", "A", "B"], rows, "@{}llllcll@{}", G)   # text width with tabcolsep 3pt
    else:
        table(name, ["system", "problem", "waves", "$x=0$ in", "$K$", "A", "B"], rows, "lllcrll", G)


def tab_exact_other(): tab_exact("tab_exact_other", ("Burgers", "transport", "bending"))


def tab_crosscheck(name="tab_crosscheck", main=True):
    """Table 4 (main: A against B, then A against the specialised solvers, the order of Section 5.4) and Table A.6 (further systems,
    A against B). Columns: what is compared, the number of problems, and the median and largest difference over these problems."""
    P = J("a_vs_b"); rows = []; spec = J("specialised")
    if main: grp = [("A and B, Castro--Toro", lambda r: r["group"] == "Castro-Toro"), ("A and B, random Euler", lambda r: r["group"] == "random Euler")]
    else: grp = [("van der Waals gas", lambda r: r["name"].startswith("van der")), ("planar MHD", lambda r: r["name"].startswith("MHD")), ("planar MHD, random", lambda r: r["group"] == "random planar MHD")]
    for nm, f in grp:
        q = [r for r in P if f(r)]; d = [r["maxdiff"] for r in q if "maxdiff" in r]; assert len(d) == len(q), (nm, [r.get("error") for r in q]); rows.append([nm, len(q), sci(float(np.median(d))), sci(max(d))])
    if main:
        for s_ in ("Euler", "shallow water"): q = [r["rel_diff"] for r in spec if r["system"] == s_]; rows.append([f"A and specialised solver, {s_}", len(q), sci(float(np.median(q))), sci(max(q))])
    table(name, ["comparison" if main else "system", "problems", "median", "largest"], rows, "lrll", (2,) if main else ())


def tab_crosscheck_other(): tab_crosscheck("tab_crosscheck_other", False)


def tab_systems():
    R = J("simulations"); rows = []; G = []; fr = ("T/8", "T/4", "T/2", "T"); sh = lambda s: s.replace("rare", "R").replace("shock", "S").replace("contact", "C")

    def add(blk, name, lab):
        r = blk[name]; g = r["grid"][max(r["grid"], key=int)]; rows.append([lab, sh(r["waves"]), region(r["region"]), *[sci(q) for q in g], sci(r["rich"][-1])])
    for i, k in enumerate(R["van_der_waals"]["cases"]): add(R["van_der_waals"]["cases"], k, "" if i else "van der Waals gas")
    G.append(len(rows))
    for i, k in enumerate(R["mhd"]): add(R["mhd"], k, "" if i else "planar MHD")
    table("tab_systems", ["system", "waves", "$x=0$ in"] + [f"$t={f}$" for f in fr] + ["extrap."], rows, "lllrrrrr", G)


def tab_castro_toro():
    P = {r["dp"]: r for r in J("castro_toro_coefficients")["castro_toro"]}; rows = []; G = []
    for dp in (0.01, 0.1, 1.0, 10.0):
        r = P[dp]; q = np.array(r["exact"])[1]; rows.append([f"{dp:g}", "exact"] + [sig(q[j], 6) for j in range(5)])
        rows.append(["", "TT", ""] + [sig(np.array(r["TT"]['Q'])[1][j], 4) for j in range(1, 5)])
        G.append(len(rows))
    table("tab_castro_toro", ["$\\Delta p$", "solver"] + [f"$j={j}$" for j in range(5)], rows, "rlrrrrr", G[:-1])


NPZ = lambda: cached("exact_flow_and_swe", lambda: dict(np.load(os.path.join(ROOT, "results", "exact_flow_and_swe.npz"))))
FORM1, FORM2 = dict(color=FAN, lw=1.1, ls=(0, (1, 1.2))), dict(color=CON, lw=1.2, ls=(0, (4, 2)))


def _verification(pre, syms, lines, name, height=3.75):
    """Upper row: the solution in space at t = T; lower row: the values at x = 0. lines: extra curves (key, label, style) for x = 0.
    The simulation is drawn at x = 0 only for t >= T/10: before, its start-up error dominates (Section 5)."""
    D = NPZ(); p = lambda k: D[f"{pre}_{k}"]; T, win, K = float(p("T")), float(p("window")), int(p("K")); t, x, ts, xs = p("t"), p("x"), p("sim_t"), p("sim_x")
    n = len(syms); fig, ax = plt.subplots(2, n, figsize=(W, height), gridspec_kw=dict(hspace=0.75, wspace=0.3 if n == 3 else 0.2, top=0.86, bottom=0.11, left=0.07, right=0.99))
    pick = np.unique(np.searchsorted(ts, np.linspace(T / 10, T, 12)).clip(0, len(ts) - 1)); every = max(1, len(xs) // 170)
    exact_sol = f"{pre}_field_solution" in D
    for i, sym in enumerate(syms):
        a = ax[0, i]
        if exact_sol: a.plot(x, p("field_solution")[i], color=HAIR, lw=3.4, solid_capstyle="butt")
        a.plot(xs[::every], p("sim_field")[i][::every], ".", ms=2.2, color=MUT); a.plot(x, p("field_series")[i], color=INK, lw=0.9)
        a.axvline(0, color=MUT, lw=0.5, ls=":"); a.set(xlabel="$x$", xlim=(-win, win)); a.set_title(f"({'abcdef'[i]}) ${sym}$ at $t={T:g}$")
        b = ax[1, i]
        if exact_sol: b.plot(t, p("exact_solution")[i], color=HAIR, lw=3.4, solid_capstyle="butt")
        b.plot(ts[pick], p("sim")[i][pick], "o", ms=3.2, mfc="white", mec=MUT, mew=0.8)
        b.plot(t, p("tt")[i], color=TTc, lw=1.1)
        for key, _, st in lines: b.plot(t, p(key)[i], **st)
        b.plot(t, p("series")[i], color=INK, lw=0.9); b.set(xlabel="$t$", xlim=(0, T)); b.set_title(f"({'abcdef'[n + i]}) ${sym}$ at $x=0$")
    h = ([plt.Line2D([], [], color=HAIR, lw=3.4)] if exact_sol else []) + [plt.Line2D([], [], ls="", marker="o", ms=3.2, mfc="white", mec=MUT, mew=0.8), plt.Line2D([], [], color=INK, lw=0.9), plt.Line2D([], [], color=TTc, lw=1.1)] + [plt.Line2D([], [], **st) for _, _, st in lines]
    lab = (["exact solution"] if exact_sol else []) + ["simulation", f"exact series, $K={K}$", f"TT, $K={K}$"] + [l for _, l, _ in lines]
    fig.legend(h, lab, loc="upper center", ncol=len(lab), bbox_to_anchor=(0.53, 1.0), columnspacing=1.2, handlelength=2.0)
    save(fig, name)


def fig_euler3(): _verification("euler3", ("\\rho", "u", "p"), (), "fig_euler3")


def fig_swe(): _verification("swe", ("h", "u"), (("formula1", "formula with $A_1$", FORM1), ("formula2", "formula with $A_1, A_2$", FORM2)), "fig_swe")


ALL = [fig_structure, fig_fan, fig_castro_toro, fig_euler3, fig_swe, tab_exact, tab_exact_other, tab_crosscheck, tab_crosscheck_other, tab_systems, tab_castro_toro]
if __name__ == "__main__":
    want = sys.argv[1:]
    for f in ALL:
        if not want or f.__name__ in want: f()
