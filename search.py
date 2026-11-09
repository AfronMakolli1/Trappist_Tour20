"""Leg-by-leg beam search over planet sequences and MGA-1DSM legs.

State = arrival at a planet (epoch, incoming velocity, cumulative DV/time).
Each level expands every state to every unvisited planet: flyby geometries are
gridded, the ballistic orbit's radius crossings with the target planet's orbit
seed candidate leg times, then Nelder-Mead polishes (beta, rp, eta, T).
States are kept per cumulative-DV bin, ranked by time + a capture heuristic.
"""
import numpy as np
from numba import njit, prange
from scalar import dsm_s, leg_s
from fast_eval import eph, lambert, propagate, fb_prop, check_distance, MU, MU_P, DAY, EARTH_RADIUS, \
    R_START, V_START, T_START, EL

RP_LN = np.log(100.0 / 1.1)
MIN_SIN = 2e-3  # Lambert arcs within ~0.1 deg of 0/180/360 deg flip branch under rounding noise: reject them


@njit(cache=True, error_model='numpy')
def _sin_angle(r1, r2):
    return np.sqrt(np.sum(np.cross(r1, r2) ** 2) / (np.sum(r1 ** 2) * np.sum(r2 ** 2)))
LAMS = np.array([0.0, 1.0, 3.0, 8.0, 25.0])  # m/s per day, time value used when polishing a leg
PEN = 1e7


@njit(cache=True, error_model='numpy')
def leg_eval(t, p, rP, vP, vin, q, beta, rpr, eta, T, check=True):
    """One planet-to-planet leg exactly as in the UDP. Returns dsm, iq, rQ, vQ, v_arrival.
    check=False skips the star-distance constraint (iq=-1e17) for speed."""
    vout = fb_prop(vin, vP, rpr * EARTH_RADIUS, beta, MU_P[p])
    r, v, ok = propagate(rP, vout, eta * T * DAY, MU)
    rQ, vQ = eph(q, t + T)
    if not ok:
        return np.inf, 1e17, rQ, vQ, vQ
    if _sin_angle(r, rQ) < MIN_SIN:
        return np.inf, 1e17, rQ, vQ, vQ
    iq = -1e17
    if check:
        passed, d = check_distance(rP, vout, eta * T, r, v)
        if passed:
            iq = d
    v1, v2 = lambert(r, rQ, (1 - eta) * T * DAY, MU)
    if not np.isfinite(v1[0]):
        return np.inf, 1e17, rQ, vQ, vQ
    if not check:
        return np.sqrt(np.sum((v1 - v) ** 2)), iq, rQ, vQ, v2
    re, ve, ok = propagate(r, v1, (1 - eta) * T * DAY, MU)
    if not ok:
        return np.inf, 1e17, rQ, vQ, vQ
    passed, d = check_distance(r, v1, (1 - eta) * T, re, ve)
    if passed:
        iq = max(iq, d)
    return np.sqrt(np.sum((v1 - v) ** 2)), iq, rQ, vQ, v2


@njit(cache=True, error_model='numpy')
def _z2x(z, tlo, thi):
    beta = 2 * np.pi * (z[0] - np.floor(z[0]))
    rpr = 1.1 * np.exp(min(max(z[1], 0.0), 1.0) * RP_LN)
    eta = 0.001 + 0.998 * min(max(z[2], 0.0), 1.0)
    T = tlo + (thi - tlo) * min(max(z[3], 0.0), 1.0)
    return beta, rpr, eta, T


@njit(cache=True, error_model='numpy')
def _leg_cost(z, t, p, rP, vP, vin, q, tlo, thi, lam):
    beta, rpr, eta, T = _z2x(z, tlo, thi)
    c = dsm_s(t, p, rP, vP, vin, q, beta, rpr, eta, T, MIN_SIN) + lam * T
    if not np.isfinite(c):
        c = 1e12
    return c


@njit(cache=True, error_model='numpy')
def nelder_mead(z0, step, t, p, rP, vP, vin, q, tlo, thi, lam, iters):
    n = 4
    S = np.empty((n + 1, n))
    F = np.empty(n + 1)
    S[0] = z0
    for i in range(n):
        S[i + 1] = z0
        S[i + 1, i] += step[i]
    for i in range(n + 1):
        F[i] = _leg_cost(S[i], t, p, rP, vP, vin, q, tlo, thi, lam)
    for _ in range(iters):
        o = np.argsort(F)
        S = S[o]
        F = F[o]
        if F[n] - F[0] < 1e-6 * (1 + abs(F[0])):
            break
        c = np.sum(S[:n], axis=0) / n
        xr = c + (c - S[n])
        fr = _leg_cost(xr, t, p, rP, vP, vin, q, tlo, thi, lam)
        if fr < F[0]:
            xe = c + 2 * (c - S[n])
            fe = _leg_cost(xe, t, p, rP, vP, vin, q, tlo, thi, lam)
            if fe < fr:
                S[n], F[n] = xe, fe
            else:
                S[n], F[n] = xr, fr
        elif fr < F[n - 1]:
            S[n], F[n] = xr, fr
        else:
            xc = c + 0.5 * (S[n] - c) if fr >= F[n] else c + 0.5 * (xr - c)
            fc = _leg_cost(xc, t, p, rP, vP, vin, q, tlo, thi, lam)
            if fc < min(fr, F[n]):
                S[n], F[n] = xc, fc
            else:
                for i in range(1, n + 1):
                    S[i] = S[0] + 0.5 * (S[i] - S[0])
                    F[i] = _leg_cost(S[i], t, p, rP, vP, vin, q, tlo, thi, lam)
    i = np.argmin(F)
    return S[i], F[i]


@njit(cache=True, error_model='numpy')
def capture_period(p, rP, vP, vin):
    """Heuristic: shortest orbital period [days] reachable by the flyby at p (no DSM)."""
    best = 1e4
    for ib in range(24):
        beta = 2 * np.pi * ib / 24
        for rpr in (1.1, 1.6, 3.0):
            vo = fb_prop(vin, vP, rpr * EARTH_RADIUS, beta, MU_P[p])
            E = 0.5 * np.sum(vo ** 2) - MU / np.sqrt(np.sum(rP ** 2))
            if E < 0:
                best = min(best, 2 * np.pi * MU / (-2 * E) ** 1.5 / DAY)
    return best


@njit(cache=True, error_model='numpy')
def expand(t, p, rP, vP, vin, q, tmax, n_nm, seed):
    """Returns up to n_nm polished legs: rows [beta, rpr, eta, T, dsm, lam]."""
    np.random.seed(seed)
    rq = EL[q, 0]
    ncand = 0
    NC = 20000
    cand = np.empty((NC, 4))
    ccost = np.empty(NC)
    for ib in range(24):
        beta = 2 * np.pi * (ib + np.random.random()) / 24
        for ir in range(9):
            zr = (ir + np.random.random()) / 9
            rpr = 1.1 * np.exp(zr * RP_LN)
            vo = fb_prop(vin, vP, rpr * EARTH_RADIUS, beta, MU_P[p])
            R = np.sqrt(np.sum(rP ** 2))
            E = 0.5 * np.sum(vo ** 2) - MU / R
            if E >= 0:
                continue
            a = -MU / (2 * E)
            h = np.cross(rP, vo)
            e = np.sqrt(max(0.0, 1 - np.sum(h ** 2) / (MU * a)))
            if not (a * (1 - e) < rq < a * (1 + e)):
                continue
            n = np.sqrt(MU / a ** 3)
            per = 2 * np.pi / n / DAY
            cosE0 = (1 - R / a) / e
            sinE0 = np.sum(rP * vo) / (e * np.sqrt(MU * a))
            E0 = np.arctan2(sinE0, cosE0)
            M0 = E0 - e * np.sin(E0)
            Ec = np.arccos(min(1.0, max(-1.0, (1 - rq / a) / e)))
            for sgn in (1.0, -1.0):
                Mc = sgn * (Ec - e * np.sin(Ec))
                dM = (Mc - M0) % (2 * np.pi)
                tc = dM / n / DAY
                for _rev in range(8):
                    # rev 0,1: powered shortcuts (early DSM shrinking the orbit), then ballistic crossings
                    tt = tc * (0.65 if _rev == 0 else 0.8 if _rev == 1 else 1.0)
                    if tt >= tmax or ncand >= NC:
                        break
                    if tt >= 5.0:
                        cand[ncand, 0] = beta / (2 * np.pi)
                        cand[ncand, 1] = zr
                        cand[ncand, 2] = 0.02 * np.random.random() if _rev < 2 else 0.1 + 0.8 * np.random.random()
                        cand[ncand, 3] = tt
                        dsm, iq = leg_s(t, p, rP, vP, vin, q, beta, rpr, 0.001 + 0.998 * cand[ncand, 2], tt, MIN_SIN)
                        ccost[ncand] = dsm if (iq < -1e5 and np.isfinite(dsm)) else 1e12
                        ncand += 1
                    if _rev >= 2:
                        tc += per
    out = np.full((n_nm, 6), np.inf)
    if ncand == 0:
        return out
    # interleave two rankings: pure DSM, and DSM + 8 m/s per day (favours powered shortcuts)
    o1 = np.argsort(ccost[:ncand])
    o2 = np.argsort(ccost[:ncand] + 8.0 * cand[:ncand, 3])
    order = np.empty(2 * ncand, np.int64)
    order[0::2], order[1::2] = o1, o2
    step = np.array([0.02, 0.05, 0.1, 0.3])
    used = np.full(n_nm, -1e9)
    k = -1
    for i in order:
        if k + 1 >= n_nm:
            break
        if ccost[i] >= 1e12:
            continue
        tc = cand[i, 3]
        if np.min(np.abs(used - tc)) < 0.5:
            continue
        k += 1
        used[k] = tc
        w = max(2.0, 0.1 * tc)
        tlo, thi = max(5.0, tc - w), min(tmax, tc + w)
        if thi <= tlo:
            continue
        z0 = np.array([cand[i, 0], cand[i, 1], cand[i, 2], (tc - tlo) / (thi - tlo)])
        lam = LAMS[np.random.randint(len(LAMS))]
        z, f = nelder_mead(z0, step, t, p, rP, vP, vin, q, tlo, thi, lam, 400)
        z, f = nelder_mead(z, step * 0.2, t, p, rP, vP, vin, q, tlo, thi, lam, 400)
        if f >= PEN:
            continue
        beta, rpr, eta, T = _z2x(z, tlo, thi)
        if leg_s(t, p, rP, vP, vin, q, beta, rpr, eta, T, MIN_SIN)[1] > -1e5:
            continue
        out[k, 0], out[k, 1], out[k, 2], out[k, 3] = beta, rpr, eta, T
        out[k, 4] = f - lam * T
        out[k, 5] = lam
    return out


@njit(parallel=True, cache=True, error_model='numpy')
def expand_all(ts, ps, rPs, vPs, vins, qs, tmaxs, n_nm, seed):
    m = len(ts)
    res = np.empty((m, n_nm, 6))
    for i in prange(m):
        res[i] = expand(ts[i], ps[i], rPs[i], vPs[i], vins[i], qs[i], tmaxs[i], n_nm, seed + i)
    return res


@njit(cache=True, error_model='numpy')
def expand_warm(t, p, rP, vP, vin, q, tmax, xs, lams):
    """Continuation: polish a known leg xs = [beta, rpr, eta, T] from a new arrival state, once per time
    weight in lams. Follows a proven phasing window instead of rediscovering it from the flyby grid."""
    out = np.full((len(lams), 6), np.inf)
    tc = xs[3]
    if not (np.isfinite(tc) and 5.0 < tc < tmax):
        return out
    w = max(2.0, 0.1 * tc)
    tlo, thi = max(5.0, tc - w), min(tmax, tc + w)
    z0 = np.array([xs[0] / (2 * np.pi), np.log(xs[1] / 1.1) / RP_LN, (xs[2] - 0.001) / 0.998, (tc - tlo) / (thi - tlo)])
    step = np.array([0.004, 0.01, 0.02, 0.06])
    for k in range(len(lams)):
        z, f = nelder_mead(z0, step, t, p, rP, vP, vin, q, tlo, thi, lams[k], 400)
        z, f = nelder_mead(z, step * 0.2, t, p, rP, vP, vin, q, tlo, thi, lams[k], 400)
        if f >= PEN:
            continue
        beta, rpr, eta, T = _z2x(z, tlo, thi)
        if leg_s(t, p, rP, vP, vin, q, beta, rpr, eta, T, MIN_SIN)[1] > -1e5:
            continue
        out[k, 0], out[k, 1], out[k, 2], out[k, 3] = beta, rpr, eta, T
        out[k, 4] = f - lams[k] * T
        out[k, 5] = lams[k]
    return out


@njit(parallel=True, cache=True, error_model='numpy')
def expand_warm_all(ts, ps, rPs, vPs, vins, qs, tmaxs, xss, lams):
    m = len(ts)
    res = np.empty((m, len(lams), 6))
    for i in prange(m):
        res[i] = expand_warm(ts[i], ps[i], rPs[i], vPs[i], vins[i], qs[i], tmaxs[i], xss[i], lams)
    return res


@njit(cache=True, error_model='numpy')
def expand_scan(t, p, rP, vP, vin, q, tmax, Ts, seed, xs, n_rand):
    """Leg duration forced onto each grid value (+-1 d): cheapest leg per duration from n_rand random low-flyby,
    early-DSM starts plus the base leg xs itself (skipped if xs is NaN). Maps the leg's whole DSM-vs-time curve,
    incl. deep powered shortcuts expand never tries."""
    np.random.seed(seed)
    out = np.full((len(Ts), 6), np.inf)
    step = np.array([0.02, 0.05, 0.005, 0.3])
    for k in range(len(Ts)):
        tlo, thi = max(5.0, Ts[k] - 1.0), min(tmax, Ts[k] + 1.0)
        if thi <= tlo:
            continue
        bf, bz = 1e12, np.zeros(4)
        for i in range(n_rand + 1):
            if i < n_rand:
                z0 = np.array([np.random.random(), 0.05 * np.random.random(), 0.01 * np.random.random(), 0.5])
            elif np.isfinite(xs[3]):  # the base leg (draws no random numbers, so the other starts are unchanged)
                z0 = np.array([xs[0] / (2 * np.pi), np.log(xs[1] / 1.1) / RP_LN, (xs[2] - 0.001) / 0.998,
                               min(max((xs[3] - tlo) / (thi - tlo), 0.0), 1.0)])
            else:
                break
            z, f = nelder_mead(z0, step, t, p, rP, vP, vin, q, tlo, thi, 0.0, 500)
            if f < bf:
                bf, bz = f, z
        if bf >= PEN:
            continue
        beta, rpr, eta, T = _z2x(bz, tlo, thi)
        if leg_s(t, p, rP, vP, vin, q, beta, rpr, eta, T, MIN_SIN)[1] > -1e5:
            continue
        out[k, 0], out[k, 1], out[k, 2], out[k, 3], out[k, 4], out[k, 5] = beta, rpr, eta, T, bf, 0.0
    return out


@njit(parallel=True, cache=True, error_model='numpy')
def expand_scan_all(ts, ps, rPs, vPs, vins, qs, tmaxs, Tss, seed, xss, n_rand):
    m = len(ts)
    res = np.empty((m, Tss.shape[1], 6))
    for i in prange(m):
        res[i] = expand_scan(ts[i], ps[i], rPs[i], vPs[i], vins[i], qs[i], tmaxs[i], Tss[i], seed + i, xss[i],
                             n_rand)
    return res


@njit(parallel=True, cache=True, error_model='numpy')
def first_legs(us, vs, T0s, ps):
    m = len(us)
    out = np.empty((m, 11))  # dv, iq, rP(3), vP(3), vin(3)
    for i in prange(m):
        th = 2 * np.pi * us[i]
        ph = np.arccos(2 * vs[i] - 1) - np.pi / 2
        r0 = R_START * np.array([np.cos(ph) * np.cos(th), np.cos(ph) * np.sin(th), np.sin(ph)])
        rP, vP = eph(ps[i], T_START + T0s[i])
        v1, v2 = lambert(r0, rP, T0s[i] * DAY, MU)
        re, ve, ok = propagate(r0, v1, T0s[i] * DAY, MU)
        passed, d = check_distance(r0, v1, T0s[i], re, ve)
        ok = ok and _sin_angle(r0, rP) >= MIN_SIN
        out[i, 0] = abs(np.sqrt(np.sum(v1 ** 2)) - V_START) if ok else np.inf
        out[i, 1] = d if passed else -1e17
        out[i, 2:5], out[i, 5:8], out[i, 8:11] = rP, vP, v2
    return out


@njit(parallel=True, cache=True, error_model='numpy')
def capture_all(ps, rPs, vPs, vins):
    out = np.empty(len(ps))
    for i in prange(len(ps)):
        out[i] = capture_period(ps[i], rPs[i], vPs[i], vins[i])
    return out


class States:
    """Struct-of-arrays beam."""
    def __init__(self, **kw):
        self.__dict__.update(kw)

    def take(self, idx):
        return States(**{k: v[idx] for k, v in self.__dict__.items()})

    def __len__(self):
        return len(self.dv)


def select(S, done, bin_w, per_bin, dv_max=2500.0, hfac=1.0):
    """Keep per_bin states per cumulative-DV bin, ranked by time + hfac * capture heuristic."""
    score = S.T + (0.0 if done else hfac * S.h)
    ok = (S.dv < dv_max) & np.isfinite(score)
    keep = []
    bins = np.floor(S.dv / bin_w).astype(int)
    for b in np.unique(bins[ok]):
        idx = np.where(ok & (bins == b))[0]
        idx = idx[np.argsort(score[idx])]
        # diversity per bin: at most 2 states per (current planet, visited set), or 3 per base trajectory
        # when the beam carries S.base (run_local / refine)
        seen = {}
        for i in idx:
            key = S.base[i] if hasattr(S, 'base') else (S.p[i], S.mask[i])
            if seen.get(key, 0) < (3 if hasattr(S, 'base') else 2):
                seen[key] = seen.get(key, 0) + 1
                keep.append(i)
                if sum(seen.values()) >= per_bin:
                    break
    return S.take(np.array(keep, dtype=int))


def initial_states(n, rng, t0_range=(1240.0, 1530.0), first=(0, 1, 4, 5)):
    # d, e, h are too light/slow to capture from the incoming hyperbola (periods of 560-14000 days);
    # in practice every front trajectory starts at b or c
    return _initial(rng.random(n), 0.25 + 0.5 * rng.random(n), rng.uniform(*t0_range, n),
                    rng.choice(np.array(first), n))


def initial_from(X, n_pert, rng, dT=(-30.0, 3.0), sig=0.003):
    """Perturbed first legs of full decision vectors X (n x 34); the planet order is kept as a plan."""
    X = np.repeat(X, n_pert, axis=0)
    us = (X[:, 0] + rng.normal(0, sig, len(X))) % 1.0
    vs = np.clip(X[:, 1] + rng.normal(0, sig, len(X)), 0.25, 0.75)
    T0s = np.clip(X[:, 2] + rng.uniform(*dT, len(X)), 5.0, 2000.0)
    plan = X[:, -7:].astype(int)
    return _initial(us, vs, T0s, plan[:, 0].copy(), plan, np.repeat(np.arange(len(X) // n_pert), n_pert))


def _initial(us, vs, T0s, ps, plan=None, base=None):
    f = first_legs(us, vs, T0s, ps)
    good = (f[:, 0] < 2500) & (f[:, 1] < -1e5)
    f, us, vs, T0s, ps = f[good], us[good], vs[good], T0s[good], ps[good]
    rP, vP, vin = f[:, 2:5].copy(), f[:, 5:8].copy(), f[:, 8:11].copy()
    h = capture_all(ps, rP, vP, vin)
    m = len(ps)
    x = np.full((m, 27), np.nan)
    x[:, 0], x[:, 1], x[:, 2] = us, vs, T0s
    seq = np.full((m, 7), -1)
    seq[:, 0] = ps
    S = States(dv=f[:, 0], T=T0s.copy(), t=T_START + T0s, p=ps, mask=(1 << ps), rP=rP, vP=vP, vin=vin,
               h=h, x=x, seq=seq, lvl=np.zeros(m, int))
    if plan is not None:
        S.plan, S.base = plan[good], base[good]
    return S


WARM_LAMS = np.array([0.0, 3.0, 8.0, 25.0])


def step(S, level, n_nm, seed, tmax_total=4000.0, XB=None, scan=None, target=None, xs=None):
    """Expand every state one leg. With XB (base trajectories, n x 34, indexed by S.base) each leg is first
    continued from the base's own leg (expand_warm); n_nm extra exploration slots are added if n_nm > 0.
    With scan (a duration grid) the leg goes to planet `target` only and is mapped by expand_scan from base leg xs."""
    if hasattr(S, 'plan'):
        rows = np.c_[np.arange(len(S)), S.plan[:, level + 1]]
    elif target is not None:
        rows = np.c_[np.arange(len(S)), np.full(len(S), target)]
    else:
        rows = np.array([(i, q) for i in range(len(S)) for q in range(7) if not (S.mask[i] >> q) & 1])
    pi, qs = rows[:, 0], rows[:, 1]
    remaining = 6 - level  # legs left after this one
    tmaxs = np.minimum(2000.0, tmax_total - S.T[pi] - 5.0 * remaining)
    args = (S.t[pi], S.p[pi], S.rP[pi], S.vP[pi], S.vin[pi], qs, tmaxs)
    if scan is not None:
        res = expand_scan_all(*args, np.tile(scan, (len(pi), 1)), seed, np.tile(xs, (len(pi), 1)), 16)
    elif XB is None:
        res = expand_all(*args, n_nm, seed)
    else:
        res = expand_warm_all(*args, XB[S.base[pi], 3 + 4 * level: 7 + 4 * level].copy(), WARM_LAMS)
        if n_nm > 0:
            res = np.concatenate([res, expand_all(*args, n_nm, seed)], axis=1)
    return children(S, level, pi, qs, res)


def children(S, level, pi, qs, res):
    """Child states of S for the legs res[i] (rows [beta, rpr, eta, T, dsm, lam]) from state pi[i] to planet qs[i].
    Per-state fields beyond the standard ones (plan, base, ...) are inherited from the parent."""
    ci, cj = np.where(np.isfinite(res[:, :, 4]))
    legs = res[ci, cj]
    par = pi[ci]
    q = qs[ci]
    m = len(par)
    rQ = np.empty((m, 3)); vQ = np.empty((m, 3)); vin = np.empty((m, 3))
    for k in range(m):
        b, rpr, eta, T, _, _ = legs[k]
        _, _, rQ[k], vQ[k], vin[k] = leg_eval(S.t[par[k]], S.p[par[k]], S.rP[par[k]], S.vP[par[k]],
                                              S.vin[par[k]], q[k], b, rpr, eta, T)
    x = S.x[par].copy()
    x[:, 3 + 4 * level: 7 + 4 * level] = legs[:, :4]
    seq = S.seq[par].copy()
    seq[:, level + 1] = q
    done = level == 5
    h = np.zeros(m) if done else capture_all(q, rQ, vQ, vin)
    C = States(dv=S.dv[par] + legs[:, 4], T=S.T[par] + legs[:, 3], t=S.t[par] + legs[:, 3], p=q,
               mask=S.mask[par] | (1 << q), rP=rQ, vP=vQ, vin=vin, h=h, x=x, seq=seq,
               lvl=np.full(m, level + 1))
    for k, v in S.__dict__.items():
        if k not in C.__dict__:
            setattr(C, k, v[par])
    return C


def run(seed=0, n_init=400000, per_bin=6, bin_w=50.0, n_nm=12, t0_range=(1240.0, 1530.0),
        first=(0, 1, 4, 5), log=print):
    """Global beam: random first legs, then every planet order, leg by leg."""
    rng = np.random.default_rng(seed)
    S = initial_states(n_init, rng, t0_range, first)
    S = select(S, False, bin_w, per_bin * 2)
    log(f'level 0: {len(S)} states')
    for level in range(6):
        C = step(S, level, n_nm, seed * 1000003 + level * 7919)
        S = select(C, level == 5, bin_w, per_bin)
        log(f'level {level + 1}: {len(C)} children -> {len(S)} states, '
            f'best T per 500 m/s: {[round(S.T[(S.dv >= a) & (S.dv < a + 500)].min(), 1) if np.any((S.dv >= a) & (S.dv < a + 500)) else None for a in range(0, 2500, 500)]}')
    return S


def chain_polish(x, from_leg=0, lam=8.0, w=2.0):
    """Re-polish legs from_leg..5 of a full vector x (34) in order, each by Nelder-Mead starting at its current
    values (T window +-w days), so downstream legs absorb upstream changes. Also moves legs off the Lambert
    singularity. Returns the new vector, or None if a leg cannot be made feasible."""
    x = np.array(x, float)
    seq = x[-7:].astype(np.int64)
    xc = x[:27].copy()
    f = first_legs(xc[0:1], xc[1:2], xc[2:3], seq[:1])[0]
    if not np.isfinite(f[0]) or f[1] > -1e5:
        return None
    t, rP, vP, vin = T_START + xc[2], f[2:5].copy(), f[5:8].copy(), f[8:11].copy()
    step = np.array([0.002, 0.01, 0.01, 0.1])
    for k in range(6):
        b, rpr, eta, T = xc[3 + 4 * k: 7 + 4 * k]
        if k >= from_leg:
            tlo, thi = max(5.0, T - w), min(2000.0, T + w)
            z0 = np.array([b / (2 * np.pi), np.log(rpr / 1.1) / RP_LN, (eta - 0.001) / 0.998, (T - tlo) / (thi - tlo)])
            z, c = nelder_mead(z0, step, t, seq[k], rP, vP, vin, seq[k + 1], tlo, thi, lam, 600)
            z, c = nelder_mead(z, step * 0.1, t, seq[k], rP, vP, vin, seq[k + 1], tlo, thi, lam, 600)
            if c >= PEN:
                return None
            b, rpr, eta, T = _z2x(z, tlo, thi)
            xc[3 + 4 * k: 7 + 4 * k] = b, rpr, eta, T
        dsm, iq, rP, vP, vin = leg_eval(t, seq[k], rP, vP, vin, seq[k + 1], b, rpr, eta, T)
        if not np.isfinite(dsm) or iq > -1e5:
            return None
        t += T
    return np.r_[xc, seq]


def run_local(X, seed=0, n_pert=200, per_bin=8, bin_w=25.0, n_nm=16, dT=(-30.0, 3.0), sig=0.003, warm=False,
              log=print):
    """Fixed-sequence beam seeded by perturbed first legs of the solutions X (n x 34). warm=True continues
    every leg from the base's own leg (plus n_nm exploration slots); otherwise legs are re-searched."""
    rng = np.random.default_rng(seed)
    X = np.asarray(X, float)
    S = initial_from(X, n_pert, rng, dT, sig)
    S = select(S, False, bin_w, per_bin * 2)
    log(f'local level 0: {len(S)} states')
    for level in range(6):
        C = step(S, level, n_nm, seed * 1000003 + level * 7919, XB=X if warm else None)
        S = select(C, level == 5, bin_w, per_bin)
        log(f'local level {level + 1}: {len(C)} children -> {len(S)} states')
    return S


def prefix_state(x, K):
    """The exact beam state of trajectory x (34) after its first K planet legs."""
    seq = np.asarray(x[-7:]).astype(np.int64)
    xc = np.asarray(x[:27], float)
    f = first_legs(xc[0:1], xc[1:2], xc[2:3], seq[:1])[0]
    t, rP, vP, vin, dv, T = T_START + xc[2], f[2:5].copy(), f[5:8].copy(), f[8:11].copy(), f[0], xc[2]
    for k in range(K):
        b, rpr, eta, TT = xc[3 + 4 * k: 7 + 4 * k]
        dsm, _, rP, vP, vin = leg_eval(t, seq[k], rP, vP, vin, seq[k + 1], b, rpr, eta, TT)
        t, T, dv = t + TT, T + TT, dv + dsm
    xx = np.full((1, 27), np.nan)
    xx[0, :3 + 4 * K] = xc[:3 + 4 * K]
    sq = np.full((1, 7), -1)
    sq[0, :K + 1] = seq[:K + 1]
    return States(dv=np.array([dv]), T=np.array([T]), t=np.array([t]), p=seq[K:K + 1], mask=np.array([sum(1 << int(q) for q in seq[:K + 1])]),
                  rP=rP[None], vP=vP[None], vin=vin[None], h=np.array([capture_period(seq[K], rP, vP, vin)]),
                  x=xx, seq=sq, lvl=np.array([K]))


def run_suffix(x, K, seed=0, win=300.0, bin_w=50.0, per_bin=2, n_nm=12, hfac=2.5, scan=False):
    """Keep the first K legs of x (where its luck is: leg 1's phasing window), re-search the remaining legs
    with free planet order in a small DV-binned beam. scan=True first maps leg K+1 to x's own next planet over
    durations 0.3-1.05x its current one (expand_scan), so powered shortcuts get explored. Returns final States."""
    S = prefix_state(x, K)
    dv_max = min(2500.0, S.dv[0] + win)
    for level in range(K, 6):
        if scan and level == K:
            Ts = x[6 + 4 * K] * np.linspace(0.3, 1.05, 30)
            C = step(S, level, n_nm, seed * 1000003 + level * 7919, scan=Ts, target=int(x[-6 + K]),
                     xs=np.asarray(x[3 + 4 * K: 7 + 4 * K], float))
        else:
            C = step(S, level, n_nm, seed * 1000003 + level * 7919)
        S = select(C, level == 5, bin_w, per_bin, dv_max=dv_max, hfac=hfac if level < 4 else 1.0)
        if not len(S):
            break
    return S


if __name__ == '__main__':
    import sys, time
    t = time.time()
    S = run(seed=int(sys.argv[1]) if len(sys.argv) > 1 else 0)
    print('time', time.time() - t)
    np.savez('runs/beam_%d.npz' % (int(sys.argv[1]) if len(sys.argv) > 1 else 0), x=S.x, seq=S.seq, dv=S.dv, T=S.T)
