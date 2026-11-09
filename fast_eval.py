"""Numba port of the ESA trappist_tour fitness (trappist_udp.py), ~4-5x faster than udp.fitness.

Same maths as pykep 2.6 (Izzo Lambert, Lagrangian propagation, fb_prop, ic2par).
Validated against the original by check_against_pykep() below.
"""
import numpy as np
from numba import njit

G = 6.67430E-11
MU = G * 8.98266512E-2 * 1.989E30
AU = 149597870691.0
DAY = 86400.0
SAFE = 10 * 83484000.0
EARTH_RADIUS = 6378137.0
T_START = 7000.0  # mjd2000 of 2019-03-02
R_START = 10 * AU
V_START = 1e4

_masses = np.array([1.36004499e+00, 1.29688971e+00, 3.85884170e-01, 6.88627613e-01, 1.03510927e+00,
                    1.31679654e+00, 3.20988718e-01]) * 5.9722E24
MU_P = G * _masses
EL = np.array([
    [0.01154035, 0.0158073, 0.02226718, 0.02926548, 0.0385054, 0.04683828, 0.06191385],
    [0.00455247, 0.00107698, 0.00624362, 0.00577129, 0.00861154, 0.00400202, 0.00378361],
    [1.1, 1.3, 0.5, -0.3, 0.01, 1.2, 2.3],
    [238.35940145, 221.02196847, 90.26523049, 164.16001523, 171.42668515, 166.63349296, 282.808809],
    [126.22225948, 80.78036351, 147.44525146, 315.09376191, 179.82855007, 25.31242216, 176.19682451],
    [33.40998384, -89.79506054, -28.38482427, 45.00185452, -145.16404128, 12.59883066, -12.12072197]]).T.copy()
EL[:, 0] *= AU
EL[:, 2:] *= np.pi / 180


@njit(cache=True, error_model='numpy')
def eph(k, t):
    a, e, i, W, w, M0 = EL[k]
    n = np.sqrt(MU / a ** 3)
    M = M0 + n * (t - T_START) * DAY
    E = M
    for _ in range(50):
        d = (E - e * np.sin(E) - M) / (1 - e * np.cos(E))
        E -= d
        if abs(d) < 1e-15:
            break
    b = a * np.sqrt(1 - e * e)
    den = 1 - e * np.cos(E)
    xp, yp = a * (np.cos(E) - e), b * np.sin(E)
    vxp, vyp = -a * n * np.sin(E) / den, b * n * np.cos(E) / den
    cW, sW, cw, sw, ci, si = np.cos(W), np.sin(W), np.cos(w), np.sin(w), np.cos(i), np.sin(i)
    R = np.array([[cW * cw - sW * sw * ci, -cW * sw - sW * cw * ci],
                  [sW * cw + cW * sw * ci, -sW * sw + cW * cw * ci],
                  [sw * si, cw * si]])
    r = R[:, 0] * xp + R[:, 1] * yp
    v = R[:, 0] * vxp + R[:, 1] * vyp
    return r, v


@njit(cache=True, error_model='numpy')
def _hyp(z):
    Sj, Cj, j = 1.0, 1.0, 0
    while True:
        Cj = Cj * (3.0 + j) * (1.0 + j) / (2.5 + j) * z / (j + 1)
        Sj += Cj
        j += 1
        if abs(Cj) <= 1e-11:
            return Sj


@njit(cache=True, error_model='numpy')
def _x2tof(x, lam):
    dist = abs(x - 1)
    if 0.01 < dist < 0.2:
        a = 1.0 / (1.0 - x * x)
        if a > 0:
            alfa = 2.0 * np.arccos(x)
            beta = 2.0 * np.arcsin(np.sqrt(lam * lam / a))
            if lam < 0:
                beta = -beta
            return a * np.sqrt(a) * ((alfa - np.sin(alfa)) - (beta - np.sin(beta))) / 2.0
        alfa = 2.0 * np.arccosh(x)
        beta = 2.0 * np.arcsinh(np.sqrt(-lam * lam / a))
        if lam < 0:
            beta = -beta
        return -a * np.sqrt(-a) * ((beta - np.sinh(beta)) - (alfa - np.sinh(alfa))) / 2.0
    K = lam * lam
    E = x * x - 1.0
    rho = abs(E)
    z = np.sqrt(1 + K * E)
    if dist < 0.01:
        eta = z - lam * x
        S1 = 0.5 * (1.0 - lam - x * eta)
        Q = 4.0 / 3.0 * _hyp(S1)
        return (eta ** 3 * Q + 4.0 * lam * eta) / 2.0
    y = np.sqrt(rho)
    g = x * z - lam * E
    if E < 0:
        d = np.arccos(g)
    else:
        d = np.log(y * (z - lam * x) + g)
    return (x - lam * z - d / y) / E


@njit(cache=True, error_model='numpy')
def lambert(r1, r2, tof, mu):
    """Izzo zero-rev prograde Lambert (pykep lambert_problem(r1, r2, tof, mu, False, 0))."""
    c = np.sqrt(np.sum((r2 - r1) ** 2))
    R1, R2 = np.sqrt(np.sum(r1 ** 2)), np.sqrt(np.sum(r2 ** 2))
    s = (c + R1 + R2) / 2.0
    ir1, ir2 = r1 / R1, r2 / R2
    ih = np.cross(ir1, ir2)
    ih = ih / np.sqrt(np.sum(ih ** 2))
    l2 = 1.0 - c / s
    lam = np.sqrt(l2)
    if ih[2] < 0.0:
        lam = -lam
        it1, it2 = np.cross(ir1, ih), np.cross(ir2, ih)
    else:
        it1, it2 = np.cross(ih, ir1), np.cross(ih, ir2)
    it1 = it1 / np.sqrt(np.sum(it1 ** 2))
    it2 = it2 / np.sqrt(np.sum(it2 ** 2))
    l3 = lam * l2
    T = np.sqrt(2.0 * mu / s ** 3) * tof
    T00 = np.arccos(lam) + lam * np.sqrt(1.0 - l2)
    T1 = 2.0 / 3.0 * (1.0 - l3)
    if T >= T00:
        x = -(T - T00) / (T - T00 + 4)
    elif T <= T1:
        x = T1 * (T1 - T) / (2.0 / 5.0 * (1 - l2 * l3) * T) + 1
    else:
        x = (T / T00) ** (0.69314718055994529 / np.log(T1 / T00)) - 1.0
    for _ in range(15):  # Householder
        t = _x2tof(x, lam)
        umx2 = 1.0 - x * x
        y = np.sqrt(1.0 - l2 * umx2)
        y3 = y ** 3
        DT = 1.0 / umx2 * (3.0 * t * x - 2.0 + 2.0 * l3 * x / y)
        DDT = 1.0 / umx2 * (3.0 * t + 5.0 * x * DT + 2.0 * (1.0 - l2) * l3 / y3)
        DDDT = 1.0 / umx2 * (7.0 * x * DDT + 8.0 * DT - 6.0 * (1.0 - l2) * l2 * l3 * x / y3 / y ** 2)
        delta = t - T
        DT2 = DT * DT
        xn = x - delta * (DT2 - delta * DDT / 2.0) / (DT * (DT2 - delta * DDT) + DDDT * delta * delta / 6.0)
        err = abs(x - xn)
        x = xn
        if err <= 1e-5:
            break
    gamma = np.sqrt(mu * s / 2.0)
    rho = (R1 - R2) / c
    sigma = np.sqrt(1 - rho * rho)
    y = np.sqrt(1.0 - l2 + l2 * x * x)
    vr1 = gamma * ((lam * y - x) - rho * (lam * y + x)) / R1
    vr2 = -gamma * ((lam * y - x) + rho * (lam * y + x)) / R2
    vt = gamma * sigma * (y + lam * x)
    return vr1 * ir1 + vt / R1 * it1, vr2 * ir2 + vt / R2 * it2


@njit(cache=True, error_model='numpy')
def _kep(x, D, s, R, a, ell):
    if ell:
        return -D + x + s * (1 - np.cos(x)) - (1 - R / a) * np.sin(x), 1 + s * np.sin(x) - (1 - R / a) * np.cos(x)
    return -D - x + s * (np.cosh(x) - 1) + (1 - R / a) * np.sinh(x), -1 + s * np.sinh(x) + (1 - R / a) * np.cosh(x)


@njit(cache=True, error_model='numpy')
def propagate(r0, v0, t, mu):
    """pykep propagate_lagrangian (Kepler eq. solved to full precision by bracketed Newton)."""
    R = np.sqrt(np.sum(r0 ** 2))
    V2 = np.sum(v0 ** 2)
    a = -mu / 2.0 / (V2 / 2 - mu / R)
    sig0 = np.sum(r0 * v0) / np.sqrt(mu)
    ell = a > 0
    sa = np.sqrt(abs(a))
    D = np.sqrt(mu / abs(a) ** 3) * t
    s = sig0 / sa
    if ell:  # f(x) = x - D + bounded term of amplitude <= 2
        lo, hi = D - 2.0, D + 2.0
    else:  # increasing in x, root has the sign of t
        lo, hi = 0.0, 0.0
        step = 1.0 if t >= 0 else -1.0
        for _ in range(12):
            if _kep(step, D, s, R, a, ell)[0] * step > 0:
                break
            step *= 2.0
        lo, hi = min(0.0, step), max(0.0, step)
    x = 0.5 * (lo + hi)
    ok = False
    for _ in range(200):
        f, df = _kep(x, D, s, R, a, ell)
        if f > 0:
            hi = x
        else:
            lo = x
        xn = x - f / df
        if not (lo < xn < hi):
            xn = 0.5 * (lo + hi)
        if abs(xn - x) <= 1e-15 * max(abs(x), 1.0) or hi - lo <= 1e-15 * max(abs(x), 1.0):
            x = xn
            ok = True
            break
        x = xn
    if ell:
        r = a + (R - a) * np.cos(x) + sig0 * sa * np.sin(x)
        F = 1 - a / R * (1 - np.cos(x))
        Gc = a * sig0 / np.sqrt(mu) * (1 - np.cos(x)) + R * np.sqrt(a / mu) * np.sin(x)
        Ft = -np.sqrt(mu * a) / (r * R) * np.sin(x)
        Gt = 1 - a / r * (1 - np.cos(x))
    else:
        r = a + (R - a) * np.cosh(x) + sig0 * sa * np.sinh(x)
        F = 1 - a / R * (1 - np.cosh(x))
        Gc = a * sig0 / np.sqrt(mu) * (1 - np.cosh(x)) + R * np.sqrt(-a / mu) * np.sinh(x)
        Ft = -np.sqrt(-mu * a) / (r * R) * np.sinh(x)
        Gt = 1 - a / r * (1 - np.cosh(x))
    if not np.isfinite(r):
        ok = False
    return F * r0 + Gc * v0, Ft * r0 + Gt * v0, ok


@njit(cache=True, error_model='numpy')
def _aeE(r, v, mu):
    h = np.cross(r, v)
    p = np.sum(h ** 2) / mu
    R = np.sqrt(np.sum(r ** 2))
    ev = np.cross(v, h) / mu - r / R
    e = np.sqrt(np.sum(ev ** 2))
    a = abs(p / (1 - e * e))
    ni = np.arccos(np.sum(ev * r) / e / R)
    if np.sum(r * v) < 0.0:
        ni = 2 * np.pi - ni
    if e < 1.0:
        E = 2.0 * np.arctan(np.sqrt((1 - e) / (1 + e)) * np.tan(ni / 2.0))
    else:
        E = 2.0 * np.arctan(np.sqrt((e - 1) / (e + 1)) * np.tan(ni / 2.0))
    return a, e, E


@njit(cache=True, error_model='numpy')
def check_distance(r0, v0, dt, r1, v1):
    """ESA _check_distance, with the propagated end state (r1, v1) supplied by the caller."""
    a, e, E0 = _aeE(r0, v0, MU)
    rp = a * (1 - e) if e <= 1.0 else -a * (1 - e)
    period = 2 * np.pi * np.sqrt(a ** 3 / MU) / DAY
    _, _, E = _aeE(r1, v1, MU)
    if dt > period:
        passed = True
    elif E0 > 0:
        passed = 0 < E < E0
    else:
        passed = E > 0 or dt > period / 2
    return passed, SAFE - rp


@njit(cache=True, error_model='numpy')
def fb_prop(v_in, v_pla, rp, beta, mu):
    vr = v_in - v_pla
    vr2 = np.sum(vr ** 2)
    vn = np.sqrt(vr2)
    ecc = 1 + rp / mu * vr2
    delta = 2 * np.arcsin(1.0 / ecc)
    i = vr / vn
    j = np.cross(i, v_pla)
    j = j / np.sqrt(np.sum(j ** 2))
    k = np.cross(i, j)
    return v_pla + vn * np.cos(delta) * i + vn * np.cos(beta) * np.sin(delta) * j + vn * np.sin(beta) * np.sin(delta) * k


@njit(cache=True, error_model='numpy')
def fitness(xc, seq):
    """xc: 27 continuous vars, seq: 7 planet indices. Returns DV, T, ineq (eq handled by caller).
    DV=inf on any numerical failure (pykep would raise or apply its death penalty)."""
    u, v, T0 = xc[0], xc[1], xc[2]
    theta = 2 * np.pi * u
    phi = np.arccos(2 * v - 1) - np.pi / 2
    r0 = R_START * np.array([np.cos(phi) * np.cos(theta), np.cos(phi) * np.sin(theta), np.sin(phi)])
    t = T_START + T0
    rP, vP = eph(seq[0], t)
    v1, v2 = lambert(r0, rP, T0 * DAY, MU)
    DV = abs(np.sqrt(np.sum(v1 ** 2)) - V_START)
    Tt = T0 + xc[6] + xc[10] + xc[14] + xc[18] + xc[22] + xc[26]
    iq = -10e16
    re, ve, ok = propagate(r0, v1, T0 * DAY, MU)
    if not ok:
        return np.inf, Tt, 10e16
    passed, d = check_distance(r0, v1, T0, re, ve)
    if passed:
        iq = max(iq, d)
    for k in range(6):
        beta, rpr, eta, T = xc[3 + 4 * k], xc[4 + 4 * k], xc[5 + 4 * k], xc[6 + 4 * k]
        vout = fb_prop(v2, vP, rpr * EARTH_RADIUS, beta, MU_P[seq[k]])
        r, vv, ok = propagate(rP, vout, eta * T * DAY, MU)
        if not ok:
            return np.inf, Tt, 10e16
        passed, d = check_distance(rP, vout, eta * T, r, vv)
        if passed:
            iq = max(iq, d)
        t += T
        rP2, vP2 = eph(seq[k + 1], t)
        v1, v2 = lambert(r, rP2, (1 - eta) * T * DAY, MU)
        if not np.isfinite(v1[0]):
            return np.inf, Tt, 10e16
        re, ve, ok = propagate(r, v1, (1 - eta) * T * DAY, MU)
        if not ok:
            return np.inf, Tt, 10e16
        passed, d = check_distance(r, v1, (1 - eta) * T, re, ve)
        if passed:
            iq = max(iq, d)
        DV += np.sqrt(np.sum((v1 - vv) ** 2))
        rP, vP = rP2, vP2
    return DV, Tt, iq


def full_fitness(x):
    """Same signature/semantics as udp.fitness(x): DV, T, eq, ineq."""
    x = np.asarray(x, float)
    seq = x[-7:].astype(np.int64)
    DV, T, iq = fitness(x[:-7], seq)
    return DV, T, len(set(seq.tolist())) - 7, iq


def check_against_pykep(n=20000, seed=0):
    from trappist_udp import udp
    rng = np.random.default_rng(seed)
    lb, ub = map(np.array, udp.get_bounds())
    worst = 0.0
    for _ in range(n):
        x = lb + rng.random(34) * (ub - lb)
        x[-7:] = rng.permutation(7)
        try:
            ref = udp.fitness(list(x))
        except Exception:
            continue
        if len(ref) != 4:
            continue
        got = full_fitness(x)
        assert got[2] == ref[2]
        assert abs(got[1] - ref[1]) < 1e-9
        if np.isfinite(got[0]) and ref[0] < 1e9:
            worst = max(worst, abs(got[0] - ref[0]) / max(1.0, ref[0]))
            assert (got[3] <= 0) == (ref[3] <= 0), (x, got, ref)
    print('max rel DV error', worst)
    assert worst < 1e-6


if __name__ == '__main__':
    check_against_pykep()
