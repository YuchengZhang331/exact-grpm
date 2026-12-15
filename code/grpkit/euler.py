"""1D Euler (gamma-law): exact Riemann solver
"""
import numpy as np

GAMMA = 1.4


# ----------------------------------------------------------------------------- basics
def cons(W, g=GAMMA):
    r, u, p = W
    return np.array([r, r * u, p / (g - 1) + 0.5 * r * u * u])


def sound(W, g=GAMMA):
    return np.sqrt(g * W[2] / W[0])


# ----------------------------------------------------------------------------- exact RP (Toro ch. 4)
def fK(p, WK, g=GAMMA):
    r, u, pK = WK
    cK = np.sqrt(g * pK / r)
    if p > pK:
        A = 2 / ((g + 1) * r); B = (g - 1) / (g + 1) * pK
        return (p - pK) * np.sqrt(A / (p + B))
    return 2 * cK / (g - 1) * ((p / pK) ** ((g - 1) / (2 * g)) - 1)


def dfK_dp(p, WK, g=GAMMA):
    r, u, pK = WK
    cK = np.sqrt(g * pK / r)
    if p > pK:
        A = 2 / ((g + 1) * r); B = (g - 1) / (g + 1) * pK
        return np.sqrt(A / (p + B)) * (1 - (p - pK) / (2 * (B + p)))
    return 1 / (r * cK) * (p / pK) ** (-(g + 1) / (2 * g))


def star(WL, WR, g=GAMMA):
    cL, cR = sound(WL, g), sound(WR, g)
    du = WR[1] - WL[1]
    if 2 * (cL + cR) / (g - 1) <= du:
        raise ValueError("vacuum")
    p = max(1e-10, 0.5 * (WL[2] + WR[2]) - 0.125 * du * (WL[0] + WR[0]) * (cL + cR))   # PVRS
    for _ in range(100):
        F = fK(p, WL, g) + fK(p, WR, g) + du
        pn = max(p - F / (dfK_dp(p, WL, g) + dfK_dp(p, WR, g)), 1e-12)
        if abs(pn - p) < 1e-15 * (1 + p):
            p = pn; break
        p = pn
    u = 0.5 * (WL[1] + WR[1]) + 0.5 * (fK(p, WR, g) - fK(p, WL, g))
    return p, u


def rp_structure(WL, WR, g=GAMMA):
    ps, us = star(WL, WR, g)
    mu2 = (g - 1) / (g + 1)
    d = dict(ps=ps, us=us)
    for side, W, sgn in (("L", WL, -1), ("R", WR, 1)):
        r, u, p = W; c = sound(W, g)
        if ps > p:
            d[side] = "shock"
            d["S" + side] = u + sgn * c * np.sqrt((g + 1) / (2 * g) * ps / p + (g - 1) / (2 * g))
            d["rs" + side] = r * (ps / p + mu2) / (mu2 * ps / p + 1)
        else:
            d[side] = "rare"
            d["rs" + side] = r * (ps / p) ** (1 / g)
            cs = c * (ps / p) ** ((g - 1) / (2 * g))
            d["H" + side] = u + sgn * c
            d["T" + side] = us + sgn * cs
    if us >= 0:
        if d["L"] == "shock":
            region = "L" if d["SL"] >= 0 else "starL"
        else:
            region = "L" if d["HL"] >= 0 else ("starL" if d["TL"] <= 0 else "fanL")
    else:
        if d["R"] == "shock":
            region = "R" if d["SR"] <= 0 else "starR"
        else:
            region = "R" if d["HR"] <= 0 else ("starR" if d["TR"] >= 0 else "fanR")
    d["region"] = region
    return d
