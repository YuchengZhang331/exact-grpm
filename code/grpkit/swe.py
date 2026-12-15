"""Shallow-water equations: exact Riemann solver
"""
import numpy as np

G = 9.81

# ----------------------------------------------------------------------------- basics
def prim(U):
    h, q = U
    return np.array([h, q / h])

def cons(W):
    h, u = W
    return np.array([h, h * u])


# ----------------------------------------------------------------------------- exact RP (Toro, SWE)
def fK(h, hK):
    """Toro's function f_K(h) and its derivative wrt h."""
    cK = np.sqrt(G * hK)
    if h <= hK:
        f = 2.0 * (np.sqrt(G * h) - cK)
        df = np.sqrt(G / h)
    else:
        Gs = np.sqrt(0.5 * G * (h + hK) / (h * hK))
        f = (h - hK) * Gs
        df = Gs - G * (h - hK) / (4.0 * h * h * Gs)
    return f, df

def star_state(WL, WR, tol=1e-14, maxit=100):
    hL, uL = WL
    hR, uR = WR
    cL, cR = np.sqrt(G * hL), np.sqrt(G * hR)
    if uR - uL >= 2 * (cL + cR):
        raise ValueError("dry state generated")
    h = (0.5 * (cL + cR) - 0.25 * (uR - uL)) ** 2 / G  # two-rarefaction guess
    for _ in range(maxit):
        fl, dfl = fK(h, hL)
        fr, dfr = fK(h, hR)
        F = fl + fr + uR - uL
        hn = max(h - F / (dfl + dfr), 1e-12)
        if abs(hn - h) < tol * max(1.0, h):
            h = hn
            break
        h = hn
    fl, _ = fK(h, hL)
    fr, _ = fK(h, hR)
    u = 0.5 * (uL + uR) + 0.5 * (fr - fl)
    return h, u

def rp_structure(WL, WR):
    """Describe the exact RP solution: star state, wave types/speeds, region of xi = 0."""
    hL, uL = WL
    hR, uR = WR
    cL, cR = np.sqrt(G * hL), np.sqrt(G * hR)
    hs, us = star_state(WL, WR)
    cs = np.sqrt(G * hs)
    d = dict(hs=hs, us=us, cs=cs)
    if hs > hL:
        d["left"] = "shock"
        d["SL"] = uL - np.sqrt(G * hs * (hs + hL) / (2 * hL))
        le = lt = d["SL"]
    else:
        d["left"] = "rare"
        d["HL"], d["TL"] = uL - cL, us - cs
        le, lt = d["HL"], d["TL"]
    if hs > hR:
        d["right"] = "shock"
        d["SR"] = uR + np.sqrt(G * hs * (hs + hR) / (2 * hR))
        re = rt = d["SR"]
    else:
        d["right"] = "rare"
        d["HR"], d["TR"] = uR + cR, us + cs
        re, rt = d["HR"], d["TR"]
    if le >= 0:
        region = "L"
    elif lt > 0:
        region = "fanL"
    elif re <= 0:
        region = "R"
    elif rt < 0:
        region = "fanR"
    else:
        region = "star"
    d["region"] = region
    return d
