"""Allocation-free scalar (tuple) versions of the leg kernels (same maths as fast_eval/search, ~2.4x faster)."""
import numpy as np
from numba import njit
from fast_eval import EL, MU, MU_P, DAY, EARTH_RADIUS, T_START, _x2tof, _kep

# per-planet constants: a, e, n, b, M0, R(3x2) flattened
_pc = []
for a, e, i, W, w, M0 in EL:
    cW, sW, cw, sw, ci, si = np.cos(W), np.sin(W), np.cos(w), np.sin(w), np.cos(i), np.sin(i)
    _pc.append([a, e, np.sqrt(MU / a ** 3), a * np.sqrt(1 - e * e), M0,
                cW * cw - sW * sw * ci, -cW * sw - sW * cw * ci,
                sW * cw + cW * sw * ci, -sW * sw + cW * cw * ci,
                sw * si, cw * si])
PC = np.array(_pc)


@njit(cache=True, error_model='numpy', inline='always')
def eph_s(k, t):
    a, e, n, b, M0 = PC[k, 0], PC[k, 1], PC[k, 2], PC[k, 3], PC[k, 4]
    M = M0 + n * (t - T_START) * DAY
    E = M
    for _ in range(50):
        d = (E - e * np.sin(E) - M) / (1 - e * np.cos(E))
        E -= d
        if abs(d) < 1e-15:
            break
    sE, cE = np.sin(E), np.cos(E)
    den = 1 - e * cE
    xp, yp = a * (cE - e), b * sE
    vxp, vyp = -a * n * sE / den, b * n * cE / den
    return (PC[k, 5] * xp + PC[k, 6] * yp, PC[k, 7] * xp + PC[k, 8] * yp, PC[k, 9] * xp + PC[k, 10] * yp,
            PC[k, 5] * vxp + PC[k, 6] * vyp, PC[k, 7] * vxp + PC[k, 8] * vyp, PC[k, 9] * vxp + PC[k, 10] * vyp)


@njit(cache=True, error_model='numpy', inline='always')
def fb_s(vx, vy, vz, px, py, pz, rp, beta, mu):
    ax, ay, az = vx - px, vy - py, vz - pz
    vr2 = ax * ax + ay * ay + az * az
    vn = np.sqrt(vr2)
    ecc = 1 + rp / mu * vr2
    delta = 2 * np.arcsin(1.0 / ecc)
    ix, iy, iz = ax / vn, ay / vn, az / vn
    jx, jy, jz = iy * pz - iz * py, iz * px - ix * pz, ix * py - iy * px
    jn = np.sqrt(jx * jx + jy * jy + jz * jz)
    jx, jy, jz = jx / jn, jy / jn, jz / jn
    kx, ky, kz = iy * jz - iz * jy, iz * jx - ix * jz, ix * jy - iy * jx
    c1 = vn * np.cos(delta)
    c2 = vn * np.cos(beta) * np.sin(delta)
    c3 = vn * np.sin(beta) * np.sin(delta)
    return px + c1 * ix + c2 * jx + c3 * kx, py + c1 * iy + c2 * jy + c3 * ky, pz + c1 * iz + c2 * jz + c3 * kz


@njit(cache=True, error_model='numpy', inline='always')
def prop_s(rx, ry, rz, vx, vy, vz, t, mu):
    R = np.sqrt(rx * rx + ry * ry + rz * rz)
    V2 = vx * vx + vy * vy + vz * vz
    a = -mu / 2.0 / (V2 / 2 - mu / R)
    sig0 = (rx * vx + ry * vy + rz * vz) / np.sqrt(mu)
    ell = a > 0
    sa = np.sqrt(abs(a))
    D = np.sqrt(mu / abs(a) ** 3) * t
    s = sig0 / sa
    if ell:
        lo, hi = D - 2.0, D + 2.0
    else:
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
        cx, sx = np.cos(x), np.sin(x)
        r = a + (R - a) * cx + sig0 * sa * sx
        F = 1 - a / R * (1 - cx)
        Gc = a * sig0 / np.sqrt(mu) * (1 - cx) + R * np.sqrt(a / mu) * sx
        Ft = -np.sqrt(mu * a) / (r * R) * sx
        Gt = 1 - a / r * (1 - cx)
    else:
        cx, sx = np.cosh(x), np.sinh(x)
        r = a + (R - a) * cx + sig0 * sa * sx
        F = 1 - a / R * (1 - cx)
        Gc = a * sig0 / np.sqrt(mu) * (1 - cx) + R * np.sqrt(-a / mu) * sx
        Ft = -np.sqrt(-mu * a) / (r * R) * sx
        Gt = 1 - a / r * (1 - cx)
    if not np.isfinite(r):
        ok = False
    return (F * rx + Gc * vx, F * ry + Gc * vy, F * rz + Gc * vz,
            Ft * rx + Gt * vx, Ft * ry + Gt * vy, Ft * rz + Gt * vz, ok)


@njit(cache=True, error_model='numpy', inline='always')
def lambert_s(r1x, r1y, r1z, r2x, r2y, r2z, tof, mu):
    dx, dy, dz = r2x - r1x, r2y - r1y, r2z - r1z
    c = np.sqrt(dx * dx + dy * dy + dz * dz)
    R1 = np.sqrt(r1x * r1x + r1y * r1y + r1z * r1z)
    R2 = np.sqrt(r2x * r2x + r2y * r2y + r2z * r2z)
    s = (c + R1 + R2) / 2.0
    a1x, a1y, a1z = r1x / R1, r1y / R1, r1z / R1
    a2x, a2y, a2z = r2x / R2, r2y / R2, r2z / R2
    hx, hy, hz = a1y * a2z - a1z * a2y, a1z * a2x - a1x * a2z, a1x * a2y - a1y * a2x
    hn = np.sqrt(hx * hx + hy * hy + hz * hz)
    hx, hy, hz = hx / hn, hy / hn, hz / hn
    l2 = 1.0 - c / s
    lam = np.sqrt(l2)
    if hz < 0.0:
        lam = -lam
        t1x, t1y, t1z = a1y * hz - a1z * hy, a1z * hx - a1x * hz, a1x * hy - a1y * hx
        t2x, t2y, t2z = a2y * hz - a2z * hy, a2z * hx - a2x * hz, a2x * hy - a2y * hx
    else:
        t1x, t1y, t1z = hy * a1z - hz * a1y, hz * a1x - hx * a1z, hx * a1y - hy * a1x
        t2x, t2y, t2z = hy * a2z - hz * a2y, hz * a2x - hx * a2z, hx * a2y - hy * a2x
    n1 = np.sqrt(t1x * t1x + t1y * t1y + t1z * t1z)
    n2 = np.sqrt(t2x * t2x + t2y * t2y + t2z * t2z)
    t1x, t1y, t1z = t1x / n1, t1y / n1, t1z / n1
    t2x, t2y, t2z = t2x / n2, t2y / n2, t2z / n2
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
    for _ in range(15):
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
    q1, q2 = vt / R1, vt / R2
    return (vr1 * a1x + q1 * t1x, vr1 * a1y + q1 * t1y, vr1 * a1z + q1 * t1z,
            vr2 * a2x + q2 * t2x, vr2 * a2y + q2 * t2y, vr2 * a2z + q2 * t2z)


@njit(cache=True, error_model='numpy')
def dsm_s(t, p, rP, vP, vin, q, beta, rpr, eta, T, min_sin):
    """leg_eval(check=False) DSM only, scalar kernels."""
    ox, oy, oz = fb_s(vin[0], vin[1], vin[2], vP[0], vP[1], vP[2], rpr * EARTH_RADIUS, beta, MU_P[p])
    rx, ry, rz, vx, vy, vz, ok = prop_s(rP[0], rP[1], rP[2], ox, oy, oz, eta * T * DAY, MU)
    if not ok:
        return np.inf
    qx, qy, qz, _, _, _ = eph_s(q, t + T)
    cx, cy, cz = ry * qz - rz * qy, rz * qx - rx * qz, rx * qy - ry * qx
    if np.sqrt((cx * cx + cy * cy + cz * cz) / ((rx * rx + ry * ry + rz * rz) * (qx * qx + qy * qy + qz * qz))) < min_sin:
        return np.inf
    v1x, v1y, v1z, _, _, _ = lambert_s(rx, ry, rz, qx, qy, qz, (1 - eta) * T * DAY, MU)
    if not np.isfinite(v1x):
        return np.inf
    return np.sqrt((v1x - vx) ** 2 + (v1y - vy) ** 2 + (v1z - vz) ** 2)


@njit(cache=True, error_model='numpy', inline='always')
def aeE_s(rx, ry, rz, vx, vy, vz, mu):
    hx, hy, hz = ry * vz - rz * vy, rz * vx - rx * vz, rx * vy - ry * vx
    p = (hx * hx + hy * hy + hz * hz) / mu
    R = np.sqrt(rx * rx + ry * ry + rz * rz)
    ex = (vy * hz - vz * hy) / mu - rx / R
    ey = (vz * hx - vx * hz) / mu - ry / R
    ez = (vx * hy - vy * hx) / mu - rz / R
    e = np.sqrt(ex * ex + ey * ey + ez * ez)
    a = abs(p / (1 - e * e))
    ni = np.arccos((ex * rx + ey * ry + ez * rz) / e / R)
    if rx * vx + ry * vy + rz * vz < 0.0:
        ni = 2 * np.pi - ni
    if e < 1.0:
        E = 2.0 * np.arctan(np.sqrt((1 - e) / (1 + e)) * np.tan(ni / 2.0))
    else:
        E = 2.0 * np.arctan(np.sqrt((e - 1) / (e + 1)) * np.tan(ni / 2.0))
    return a, e, E


@njit(cache=True, error_model='numpy', inline='always')
def chk_s(r0x, r0y, r0z, v0x, v0y, v0z, dt, r1x, r1y, r1z, v1x, v1y, v1z):
    SAFE = 10 * 83484000.0
    a, e, E0 = aeE_s(r0x, r0y, r0z, v0x, v0y, v0z, MU)
    rp = a * (1 - e) if e <= 1.0 else -a * (1 - e)
    period = 2 * np.pi * np.sqrt(a ** 3 / MU) / DAY
    _, _, E = aeE_s(r1x, r1y, r1z, v1x, v1y, v1z, MU)
    if dt > period:
        passed = True
    elif E0 > 0:
        passed = 0 < E < E0
    else:
        passed = E > 0 or dt > period / 2
    return passed, SAFE - rp


@njit(cache=True, error_model='numpy')
def leg_s(t, p, rP, vP, vin, q, beta, rpr, eta, T, min_sin):
    """leg_eval(check=True) as scalars: returns dsm, iq (no arrival arrays)."""
    ox, oy, oz = fb_s(vin[0], vin[1], vin[2], vP[0], vP[1], vP[2], rpr * EARTH_RADIUS, beta, MU_P[p])
    rx, ry, rz, vx, vy, vz, ok = prop_s(rP[0], rP[1], rP[2], ox, oy, oz, eta * T * DAY, MU)
    if not ok:
        return np.inf, 1e17
    qx, qy, qz, _, _, _ = eph_s(q, t + T)
    cx, cy, cz = ry * qz - rz * qy, rz * qx - rx * qz, rx * qy - ry * qx
    if np.sqrt((cx * cx + cy * cy + cz * cz) / ((rx * rx + ry * ry + rz * rz) * (qx * qx + qy * qy + qz * qz))) < min_sin:
        return np.inf, 1e17
    iq = -1e17
    passed, d = chk_s(rP[0], rP[1], rP[2], ox, oy, oz, eta * T, rx, ry, rz, vx, vy, vz)
    if passed:
        iq = d
    v1x, v1y, v1z, _, _, _ = lambert_s(rx, ry, rz, qx, qy, qz, (1 - eta) * T * DAY, MU)
    if not np.isfinite(v1x):
        return np.inf, 1e17
    ex, ey, ez, wx, wy, wz, ok = prop_s(rx, ry, rz, v1x, v1y, v1z, (1 - eta) * T * DAY, MU)
    if not ok:
        return np.inf, 1e17
    passed, d = chk_s(rx, ry, rz, v1x, v1y, v1z, (1 - eta) * T, ex, ey, ez, wx, wy, wz)
    if passed:
        iq = max(iq, d)
    return np.sqrt((v1x - vx) ** 2 + (v1y - vy) ** 2 + (v1z - vz) ** 2), iq


if __name__ == '__main__':  # the scalar copies must match the reference kernels the beam stores
    import search
    from fast_eval import full_fitness
    rng = np.random.default_rng(0)
    for x in np.load('front.npz')['x'][::10]:
        assert search.prefix_state(x, 6).dv[0] == full_fitness(x)[0]
        for K in range(6):
            s = search.prefix_state(x, K)
            a = (s.t[0], int(s.p[0]), s.rP[0], s.vP[0], s.vin[0], int(x[-6 + K]))
            for _ in range(20):
                leg = rng.uniform(0, 2 * np.pi), rng.uniform(1.1, 100), rng.uniform(0.001, 0.999), rng.uniform(5, 300)
                dsm, iq = search.leg_eval(*a, *leg)[:2]
                gate = search.MIN_SIN
                assert (dsm, iq) == leg_s(*a, *leg, gate), (leg_s(*a, *leg, gate), (dsm, iq))
                assert dsm == dsm_s(*a, *leg, gate) or not np.isfinite(dsm)
    print('ok')
