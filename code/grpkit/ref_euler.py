"""Exact Riemann solver of the Euler equations (gamma-law gas; Toro, Riemann Solvers and Numerical Methods, Chapter 4) in JAX,
vectorised over many Riemann problems: rp_sample returns the solution (rho, u, p) at x/t = xi. Newton's method for the star
pressure takes a fixed number of steps (NIT), so that the function can be compiled with jax.jit. No vacuum.
Helpers: Toro's pressure function f_K(p) of one side of the Riemann problem and its derivative (_fK), and the conversions between
the primitive variables (rho, u, p) and the conserved variables (rho, rho u, E) (_prim, _cons).
Used by the random choice method of tools/castro_toro.py, the reference of Figure 3."""

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)
GAMMA = 1.4
NIT = 25


def _fK(p, r, pK, cK, g):
    A = 2 / ((g + 1) * r); B = (g - 1) / (g + 1) * pK
    sh = p > pK
    f = jnp.where(sh, (p - pK) * jnp.sqrt(A / (p + B)), 2 * cK / (g - 1) * ((p / pK) ** ((g - 1) / (2 * g)) - 1))
    df = jnp.where(sh, jnp.sqrt(A / (p + B)) * (1 - (p - pK) / (2 * (B + p))), 1 / (r * cK) * (p / pK) ** (-(g + 1) / (2 * g)))
    return f, df


def _prim(U, g=GAMMA):
    r = U[0]; u = U[1] / r
    return jnp.stack([r, u, (g - 1) * (U[2] - 0.5 * r * u * u)])


def _cons(W, g=GAMMA):
    r, u, p = W[0], W[1], W[2]
    return jnp.stack([r, r * u, p / (g - 1) + 0.5 * r * u * u])


def rp_sample(rL, uL, pL, rR, uR, pR, xi, g=GAMMA):
    """Exact Euler Riemann solution (rho, u, p) at xi = x/t (vectorised; no vacuum)."""
    cL, cR = jnp.sqrt(g * pL / rL), jnp.sqrt(g * pR / rR)
    du = uR - uL
    p = jnp.maximum(0.5 * (pL + pR) - 0.125 * du * (rL + rR) * (cL + cR), 1e-8)

    def body(_, p):
        fl, dfl = _fK(p, rL, pL, cL, g); fr, dfr = _fK(p, rR, pR, cR, g)
        return jnp.maximum(p - (fl + fr + du) / (dfl + dfr), 1e-12)
    ps = jax.lax.fori_loop(0, NIT, body, p)
    fl, _ = _fK(ps, rL, pL, cL, g); fr, _ = _fK(ps, rR, pR, cR, g)
    us = 0.5 * (uL + uR) + 0.5 * (fr - fl)
    mu2 = (g - 1) / (g + 1)
    # left of the contact
    shL = ps > pL
    SL = uL - cL * jnp.sqrt((g + 1) / (2 * g) * ps / pL + (g - 1) / (2 * g))
    rsL = jnp.where(shL, rL * (ps / pL + mu2) / (mu2 * ps / pL + 1), rL * (ps / pL) ** (1 / g))
    csL = cL * (ps / pL) ** ((g - 1) / (2 * g))
    HL, TL = uL - cL, us - csL
    cf = 2 / (g + 1) * (cL + 0.5 * (g - 1) * (uL - xi))
    cf = jnp.maximum(cf, 1e-12)
    fanL = (rL * (cf / cL) ** (2 / (g - 1)), 2 / (g + 1) * (cL + 0.5 * (g - 1) * uL + xi), pL * (cf / cL) ** (2 * g / (g - 1)))
    isL = jnp.where(shL, xi <= SL, xi <= HL)
    isfan = (~shL) & (xi > HL) & (xi < TL)
    Lv = [jnp.where(isL, a, jnp.where(isfan, f, s)) for a, f, s in zip((rL, uL, pL), fanL, (rsL, us, ps))]
    # right of the contact
    shR = ps > pR
    SR = uR + cR * jnp.sqrt((g + 1) / (2 * g) * ps / pR + (g - 1) / (2 * g))
    rsR = jnp.where(shR, rR * (ps / pR + mu2) / (mu2 * ps / pR + 1), rR * (ps / pR) ** (1 / g))
    csR = cR * (ps / pR) ** ((g - 1) / (2 * g))
    HR, TR = uR + cR, us + csR
    cfr = 2 / (g + 1) * (cR - 0.5 * (g - 1) * (uR - xi))
    cfr = jnp.maximum(cfr, 1e-12)
    fanR = (rR * (cfr / cR) ** (2 / (g - 1)), 2 / (g + 1) * (-cR + 0.5 * (g - 1) * uR + xi), pR * (cfr / cR) ** (2 * g / (g - 1)))
    isR = jnp.where(shR, xi >= SR, xi >= HR)
    isfanR = (~shR) & (xi < HR) & (xi > TR)
    Rv = [jnp.where(isR, a, jnp.where(isfanR, f, s)) for a, f, s in zip((rR, uR, pR), fanR, (rsR, us, ps))]
    left = xi <= us
    return tuple(jnp.where(left, a, b) for a, b in zip(Lv, Rv))
