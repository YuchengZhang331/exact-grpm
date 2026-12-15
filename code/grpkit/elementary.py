"""Systems written with ordinary operators and elementary functions for grpkit.

    def A(V): tau, u, p = V; return [[u, -tau, 0], [0, u, tau], [0, 1.4 * p, u]]          # n x n list of rows
    def U(V): ...;  def F(V): ...                                                          # lists of n entries
    S = System(3, A, U, F)                                                                 # rp_general.System recognises functions of V alone

A, U and F may use + - * /, real powers x**r, np.sqrt, np.exp, np.log, np.sin, np.cos. 

How it works. The solver evaluates a system in several arithmetics: numbers, power series in t (also at all nodes of a fan), in (x, t), in
(t, alpha), and divided differences (DD) on top of them. Each arithmetic is given by a product `mul`, a reciprocal `inv` and a unit `one`.
Q wraps a quantity together with its arithmetic, so that the operators work in all of them. Elementary functions are added as follows.

 * Series: f(x) = sum_i f^(i)(x_0)/i! (x - x_0)^i, a finite sum because x - x_0 is nilpotent. `one` is 1 exactly at the constant terms, so
   x_0 = one * x (entry by entry).
 * Divided differences: f(b) - f(a) = D (b - a) with D = int_0^1 f'(a + s (b - a)) ds. This is an identity for power series and stays regular
   for b -> a. The integral is computed by a Gauss rule after the interval has been shortened by exact identities:
       x^r:   x^r = x^m x^(r - m) with the integer m next to r; with y = sqrt(x),  D_r(a, b) = D_2r(sqrt a, sqrt b) / (sqrt a + sqrt b)
       log:   D(a, b) = 2 D(sqrt a, sqrt b) / (sqrt a + sqrt b)
       exp:   D(a, b) = D(a/2, b/2) (e^(a/2) + e^(b/2)) / 2
       sin:   D(a, b) = cos((a+b)/2) sinc((b-a)/2),  cos: D(a, b) = -sin((a+b)/2) sinc((b-a)/2),  sinc(h) = cos(h/2) sinc(h/2)
   HALVINGS = 4 steps turn a ratio b/a = 100 into 1.33, and TRIG_HALVINGS = 10 steps turn h into h/1024, where GAUSS = 12 points are
   exact to round-off (for |h| up to about 1000)."""
from math import factorial
import operator
import numpy as np
import jax.numpy as jnp
from scipy.special import binom

HALVINGS, GAUSS, TRIG_HALVINGS = 4, 12, 10
_x, _w = np.polynomial.legendre.leggauss(GAUSS); NODES, WEIGHTS = 0.5 * (1 + _x), 0.5 * _w


def _power(r): return (lambda a, i, xp: binom(r, i) * a ** (r - i)), lambda a, xp: a ** r
def _trig(shift): return (lambda a, i, xp: xp.sin(a + (i + shift) * np.pi / 2) / float(factorial(i))), lambda a, xp: xp.sin(a + shift * np.pi / 2)


TAYLOR = dict(exp=((lambda a, i, xp: xp.exp(a) / float(factorial(i))), lambda a, xp: xp.exp(a)),
              log=((lambda a, i, xp: -(-1 / a) ** i / i if i else xp.log(a)), lambda a, xp: xp.log(a)), sin=_trig(0), cos=_trig(1))


class Q:
    """A quantity x in the arithmetic (mul, inv, one)."""
    __slots__ = ("x", "ar")

    def __init__(self, x, ar):
        self.x, self.ar = x, ar

    def _c(self, o): return o.x if isinstance(o, Q) else o * self.ar[2]
    def __add__(self, o): return Q(self.x + self._c(o), self.ar)
    def __neg__(self): return Q(-self.x, self.ar)
    def __sub__(self, o): return Q(self.x - self._c(o), self.ar)
    def __rsub__(self, o): return Q(self._c(o) - self.x, self.ar)
    def __mul__(self, o): return Q(self.ar[0](self.x, o.x) if isinstance(o, Q) else self.x * o, self.ar)
    def __truediv__(self, o): return Q(self.ar[0](self.x, self.ar[1](o.x)) if isinstance(o, Q) else self.x * (1.0 / o), self.ar)
    def __rtruediv__(self, o): return Q(self.ar[1](self.x) * o, self.ar)
    __radd__, __rmul__ = __add__, __mul__

    def __pow__(self, r):
        if r == int(r):                                                       # integer power: multiply (also for x_0 = 0)
            m = abs(int(r)); out, b = None, self
            while m:
                if m & 1: out = b if out is None else out * b
                m >>= 1
                if m: b = b * b
            out = Q(1.0 * self.ar[2], self.ar) if out is None else out
            return out if r >= 0 else 1.0 / out
        if _is_dd(self.x):                                                    # x^r = x^m x^(r - m), |r - m| <= 1/2: the product rule treats x^m
            m = round(r); f = self._dd(lambda a, b: _dd_power(a, b, float(r - m)), lambda q: q ** (r - m)); return f * self ** m if m else f
        return self._apply(*_power(float(r)))

    def sqrt(self): return self ** 0.5
    def exp(self): return self._dd(_dd_exp, Q.exp) if _is_dd(self.x) else self._apply(*TAYLOR["exp"])
    def log(self): return self._dd(_dd_log, Q.log) if _is_dd(self.x) else self._apply(*TAYLOR["log"])
    def sin(self): return self._dd(_dd_sin, Q.sin) if _is_dd(self.x) else self._apply(*TAYLOR["sin"])
    def cos(self): return self._dd(_dd_cos, Q.cos) if _is_dd(self.x) else self._apply(*TAYLOR["cos"])

    def __array_ufunc__(self, ufunc, method, *args, **kw):                      # np.sqrt(q), ..., and numpy scalars on the left
        f = _UFUNC.get(ufunc.__name__)
        return NotImplemented if f is None or method != "__call__" or kw else f(*args)

    def _apply(self, coef, value):
        """f(x): coef(a, i, xp) = i-th Taylor coefficient of f at a, value(a, xp) = f(a)."""
        x, (mul, inv, one) = self.x, self.ar
        xp = np if all(isinstance(v, (int, float, np.ndarray, np.generic)) for v in (x, one)) else jnp
        if np.ndim(one) == 0: return Q(value(x, xp), self.ar)                    # numbers, or arrays of independent numbers
        mask = one != 0; a = xp.where(mask, x, 1.0); d = xp.where(mask, 0.0, x); m = _degree(mul, np.shape(x)); out = coef(a, m, xp) * one
        for i in range(m - 1, -1, -1): out = mul(out, d) + coef(a, i, xp) * one
        return Q(out, self.ar)

    def _dd(self, mean_derivative, f):
        """Function of a divided-difference quantity (values a, b on the two sides, coefficients d of the jump)."""
        v = self.x; ar = self.ar[0].base + (self.ar[2].a,); a, b = Q(v.a, ar), Q(v.b, ar); D = mean_derivative(a, b)
        return Q(type(v)(f(a).x, f(b).x, [ar[0](D.x, dx) for dx in v.d]), self.ar)


def _is_dd(x): return type(x).__name__ == "DD"


def _degree(mul, shape):
    """Largest power of a series without constant term that is not zero after truncation."""
    from .grpm_general import mul_ta
    return sum(shape) - len(shape) if mul is mul_ta else shape[0] - 1           # (t, alpha) is truncated in each variable, (x, t) in the total degree


def _mean(df):
    """int_0^1 f'(a + s (b - a)) ds by the Gauss rule, f' = df."""
    def D(a, b):
        out = df(a + (b - a) * NODES[0]) * WEIGHTS[0]
        for s, w in zip(NODES[1:], WEIGHTS[1:]): out = out + df(a + (b - a) * s) * w
        return out
    return D


def _halve(a, b, r=None):
    """Square roots: (a, b, r) -> (a^(1/2^H), b^(1/2^H), 2^H r) and the product of the factors 1 / (sqrt a + sqrt b)."""
    g = None
    for _ in range(HALVINGS):
        a, b = a ** 0.5, b ** 0.5; f = 1.0 / (a + b); g = f if g is None else g * f
        r = None if r is None else 2 * r
    return a, b, r, g


def _dd_power(a, b, r): a, b, r, g = _halve(a, b, r); return g * _mean(lambda q: r * q ** (r - 1))(a, b)
def _dd_log(a, b): a, b, _, g = _halve(a, b); return g * _mean(lambda q: 2.0 ** HALVINGS / q)(a, b)


def _sinc(h):
    """sin(h)/h by sinc(h) = cos(h/2) sinc(h/2), TRIG_HALVINGS times, and sinc(x) = int_0^1 cos(s x) ds by the Gauss rule."""
    out = None
    for i in range(1, TRIG_HALVINGS + 1):
        c = (h * 0.5 ** i).cos(); out = c if out is None else out * c
    x = h * 0.5 ** TRIG_HALVINGS
    return out * _mean(Q.cos)(x * 0.0, x)


def _dd_sin(a, b): return ((a + b) * 0.5).cos() * _sinc((b - a) * 0.5)             # sin b - sin a = 2 cos((a+b)/2) sin((b-a)/2)
def _dd_cos(a, b): return -((a + b) * 0.5).sin() * _sinc((b - a) * 0.5)            # cos b - cos a = -2 sin((a+b)/2) sin((b-a)/2)


def _dd_exp(a, b):
    a, b = a * 0.5 ** HALVINGS, b * 0.5 ** HALVINGS; D = _mean(Q.exp)(a, b); ea, eb = a.exp(), b.exp()
    for _ in range(HALVINGS): D = D * ((ea + eb) * 0.5); ea, eb = ea * ea, eb * eb
    return D


_UFUNC = dict(sqrt=Q.sqrt, exp=Q.exp, log=Q.log, sin=Q.sin, cos=Q.cos, negative=operator.neg, power=operator.pow,
              add=lambda a, b: b + a if isinstance(b, Q) else a + b, multiply=lambda a, b: b * a if isinstance(b, Q) else a * b,
              subtract=lambda a, b: b.__rsub__(a) if isinstance(b, Q) else a - b, true_divide=lambda a, b: b.__rtruediv__(a) if isinstance(b, Q) else a / b)


def wrap(f):
    """f(V) with operators -> f(V, mul, inv, one)."""
    def g(V, mul, inv, one):
        ar = (mul, inv, one); un = lambda e: e.x if isinstance(e, Q) else e * one
        return [[un(e) for e in row] if isinstance(row, (list, tuple)) else un(row) for row in f([Q(v, ar) for v in V])]
    return g
