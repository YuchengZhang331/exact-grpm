"""Orders one and two of the test of Castro and Toro computed by hand (Section 5.1): the ordinary differential equations for the
entropy and the Riemann invariant in the fan at fixed x/t, and the shock relations differentiated once and twice."""

from math import comb, factorial

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq


def ct_profiles(jump, order):
    """Taylor coefficients of (rho, u, p) in Castro & Toro, Eq. (47) and §5.3."""
    powers = np.arange(order + 1)

    def density(offset, constant):
        rho = np.zeros(order + 1)
        rho[0] = constant
        for j in powers:
            for amp, freq in [(0.8, np.pi / 2), (0.1, 5 * np.pi / 2)]:
                rho[j] += amp * freq**j * np.sin(-freq * offset + j * np.pi / 2) / factorial(j)
        return rho

    def quartic(offset, scale, constant=0):
        v = np.zeros(order + 1)
        for j in range(min(order, 4) + 1):
            v[j] = scale * comb(4, j) * (-offset)**(4-j)
        v[0] += constant
        return v

    left = [density(0.3, 1.433903078), quartic(0.8, 0.5, -0.17355),
            quartic(0.3, 2, 9.9838 + 10 * jump)]
    right = [density(0, 1), quartic(0.5, 0.5), quartic(0, 2, 10)]
    return np.array(left), np.array(right)


def euler_riemann(left, right, gamma):
    """Pressure matching for a perfect gas. States use (rho,u,p)."""
    rl, ul, pl = left
    rr, ur, pr = right
    kappa = (gamma - 1) / (gamma + 1)

    def speed_increment(p, state):
        r, _, p0 = state
        if p > p0:
            return (p - p0) * np.sqrt(2 / ((gamma + 1) * r * (p + kappa * p0)))
        c = np.sqrt(gamma * p0 / r)
        return 2 * c / (gamma - 1) * ((p / p0)**((gamma - 1) / (2 * gamma)) - 1)

    def balance(p):
        return speed_increment(p, left) + speed_increment(p, right) + ur - ul

    upper = max(pl, pr)
    while balance(upper) < 0:
        upper *= 2
    p = brentq(balance, 0, upper, xtol=1e-14, rtol=1e-15)
    u = (ul + ur + speed_increment(p, right) - speed_increment(p, left)) / 2

    def post(state, sign):
        r, u0, p0 = state
        c = np.sqrt(gamma * p0 / r)
        if p > p0:
            density = r * (p + kappa * p0) / (kappa * p + p0)
            speed = u0 + sign * np.sqrt(((gamma + 1) * p + (gamma - 1) * p0) / (2 * r))
            return density, (speed, speed), "shock"
        density = r * (p / p0)**(1 / gamma)
        return density, (u0 + sign*c, u + sign*np.sqrt(gamma*p/density)), "rare"

    rsl, wl, ltype = post(left, -1)
    rsr, wr, rtype = post(right, 1)
    return p, u, rsl, rsr, wl, wr, (ltype, "contact", rtype)


def ct_quadratic(jump, gamma=1.4):
    """Fixed-x/t second-order Euler reference. Eliminate shock speed using the two shock polars."""
    left, right = ct_profiles(jump, 2)
    wl, wr = left[:,0], right[:,0]
    p, u, r1, r2, (head,tail), (shock,_), pattern = euler_riemann(wl,wr,gamma)
    assert pattern == ("rare","contact","shock") and tail < 0 < u
    sl, sr = np.array([r1,u,p]), np.array([r2,u,p])
    kappa = (gamma-1)/(gamma+1)
    mul = lambda a,b: np.convolve(a,b)[:3]

    def power(v, alpha):
        base, a, b = v[0], v[1]/v[0], v[2]/v[0]
        return base**alpha*np.array([1.,alpha*a,alpha*b+0.5*alpha*(alpha-1)*a*a])

    def log(v):
        a = v[1]/v[0]
        return np.array([np.log(v[0]),a,v[2]/v[0]-a*a/2])

    def acoustic(v):
        return power(gamma*mul(v[2],power(v[0],-1)),0.5)

    def invariants(v):
        return np.stack([log(v[2])-gamma*log(v[0]), v[1]+2*acoustic(v)/(gamma-1)])

    def edge(state, g, q, speed, bend):
        # g=W_x, q=W_xx/2. Evaluate the physical-space PDE along X=speed*t+bend*t².
        rho, vel, pressure = state
        A = np.array([[vel,rho,0],[0,vel,1/rho],[0,gamma*pressure,vel]])
        def dA(v):
            return np.array([[v[1],v[0],0],[0,v[1],-v[0]/rho**2],[0,gamma*v[2],v[1]]])
        H = speed*np.eye(3)-A
        N = dA(g)@g
        quadratic = H@H@q + bend*g - speed*N + 0.5*(dA(A@g)@g + A@N)
        return np.column_stack((state,H@g,quadratic))

    def match(j, target, gradients, bends):
        gt = np.zeros((2,3)) if gradients is None else gradients
        bt, bc, bs = bends
        ahead = edge(wr,right[:,1],right[:,2],shock,bs)
        def residual(v):
            coeff = v.reshape(2,3)
            g, q = (coeff, np.zeros((2,3))) if j==1 else (gt, coeff)
            tail_state = edge(sl,g[0],q[0],tail,bt)
            contact_diff = edge(sl,g[0],q[0],u,bc) - edge(sr,g[1],q[1],u,bc)
            behind = edge(sr,g[1],q[1],shock,bs)
            rb, ub, pb = behind
            ra, ua, pa = ahead
            polar = mul(pb-pa,power((gamma+1)/2*mul(ra,pb+kappa*pa),-0.5))
            density = mul(mul(ra,pb+kappa*pa),power(pa+kappa*pb,-1))
            return np.r_[invariants(tail_state)[:,j]-target, contact_diff[1:,j],
                         (ub-ua-polar)[j],(rb-density)[j]]
        zero = residual(np.zeros(6))
        J = np.column_stack([residual(v)-zero for v in np.eye(6)])
        return np.linalg.solve(J,-zero).reshape(2,3)

    head_series = edge(wl,left[:,1],left[:,2],head,0.)
    psi0 = invariants(head_series)[1,0]
    def background(xi):
        c = (gamma-1)/(gamma+1)*(psi0-xi)
        return c,c*c/(gamma*(gamma-1))

    def first(xi, y):
        c,C = background(xi)
        hprime = -y[0]/c
        return np.array([hprime,(C*hprime-y[1])/(2*c)])

    opts = dict(method="DOP853",rtol=7e-14,atol=1e-14)
    f1 = solve_ivp(first,(head,tail),invariants(head_series)[:,1],dense_output=True,**opts)
    assert f1.success
    g = match(1,f1.y[:,-1],None,(0.,0.,0.))
    tail_series = edge(sl,g[0],np.zeros(3),tail,0.)
    bh = 0.5*(head_series[1]-acoustic(head_series))[1]
    bt = 0.5*(tail_series[1]-acoustic(tail_series))[1]
    bc = 0.5*edge(sl,g[0],np.zeros(3),u,0.)[1,1]
    ahead = edge(wr,right[:,1],right[:,2],shock,0.)
    behind = edge(sr,g[1],np.zeros(3),shock,0.)
    rad = 0.5*mul((gamma+1)*behind[2]+(gamma-1)*ahead[2],power(ahead[0],-1))
    bs = 0.5*(ahead[1]+power(rad,0.5))[1]

    def second(xi, y):
        c,C = background(xi)
        h,w = f1.sol(xi)
        hp,wp = first(xi,(h,w))
        # The other acoustic invariant phi=u-2c/(gamma-1) has an algebraic first correction.
        phi1 = (C*hp-(3-gamma)/(gamma+1)*w)/2
        u1, c1 = (w+phi1)/2, (gamma-1)*(w-phi1)/4
        hp2 = (-2*y[0]-u1*hp)/c
        wp2 = (C*hp2+2*c*c1/(gamma*(gamma-1))*hp-(u1+c1)*wp-2*y[1])/(2*c)
        return np.array([hp2,wp2])

    start = invariants(edge(wl,left[:,1],left[:,2],head,bh))[:,2] - bh*first(head,f1.y[:,0])
    f2 = solve_ivp(second,(head,tail),start,**opts)
    assert f2.success
    target = f2.y[:,-1] + bt*first(tail,f1.y[:,-1])
    q = match(2,target,g,(bt,bc,bs))
    w = edge(sl,g[0],q[0],0.,0.)
    return w,mul(w[0],w[1])


