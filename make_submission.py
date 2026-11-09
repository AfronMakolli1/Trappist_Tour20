"""Pool solution files, pick the max-hypervolume 100, verify with the original ESA UDP, write submission.json.

usage: python make_submission.py runs/*.npz
"""
import json
import sys
import numpy as np
import fast_eval as fe
import hv
import search

IQ_OK = -1e6  # demand >= 1000 km margin on the star-distance constraint


def load(paths):
    X = []
    for p in paths:
        d = np.load(p)
        X.append(np.c_[d['x'], d['seq']].astype(float))
    X = np.concatenate(X)
    X = X[~np.isnan(X).any(axis=1)]
    return np.unique(X, axis=0)


def min_sin(x):
    """Smallest |sin(transfer angle)| over the 7 Lambert arcs (0 = branch-flip singularity)."""
    xc, seq = x[:27], x[-7:].astype(np.int64)
    f = search.first_legs(xc[0:1], xc[1:2], xc[2:3], seq[:1])[0]
    th, ph = 2 * np.pi * xc[0], np.arccos(2 * xc[1] - 1) - np.pi / 2
    r0 = fe.R_START * np.array([np.cos(ph) * np.cos(th), np.cos(ph) * np.sin(th), np.sin(ph)])
    s = [search._sin_angle(r0, f[2:5])]
    t, rP, vP, vin = fe.T_START + xc[2], f[2:5], f[5:8], f[8:11]
    for k in range(6):
        b, rpr, eta, T = xc[3 + 4 * k: 7 + 4 * k]
        vout = fe.fb_prop(vin, vP, rpr * fe.EARTH_RADIUS, b, fe.MU_P[seq[k]])
        r, _, _ = fe.propagate(rP, vout, eta * T * fe.DAY, fe.MU)
        rQ, vQ = fe.eph(seq[k + 1], t + T)
        s.append(search._sin_angle(r, rQ))
        _, vin = fe.lambert(r, rQ, (1 - eta) * T * fe.DAY, fe.MU)  # advance as the UDP does, no search gate
        rP, vP = rQ, vQ
        t += T
    return min(s)


def stable(udp, x, f, rng, n=6, rel=1e-13):
    """No Lambert arc near its branch flip, and objectives respond smoothly to 1e-13 relative noise
    (chaotic legs amplify it to ~0.1 m/s; a flip or near-flip gives metres to km per second)."""
    if min_sin(x) < 1e-3:
        return False
    for _ in range(n):
        xs = x.copy()
        xs[:27] *= 1 + rel * rng.standard_normal(27)
        dv, T, eq, iq = udp.fitness(list(xs))
        if not (iq <= IQ_OK / 2 and abs(dv - f[0]) < 1.0 and abs(T - f[1]) < 1e-6):
            return False
    return True


def main(paths, out='submission.json', pool_out='front.npz'):
    # objectives and feasibility straight from the original evaluation code (pykep)
    import pygmo as pg
    from trappist_udp import udp
    X = load(paths)
    R = np.array([udp.fitness(list(x)) for x in X])
    lb, ub = map(np.array, udp.get_bounds())
    ok = (R[:, 2] == 0) & (R[:, 3] <= IQ_OK) & np.isfinite(R[:, 0]) & ((X >= lb) & (X <= ub)).all(1)
    X, F = X[ok], R[ok, :2]
    # chaotic legs amplify rounding: keep only vectors whose objectives survive 1e-13 relative noise
    rng = np.random.default_rng(0)
    robust = np.array([stable(udp, x, f, rng) for x, f in zip(X, F)])
    print(f'{robust.sum()} of {len(X)} feasible candidates are numerically robust')
    X, F = X[robust], F[robust]
    dev = np.abs(np.array([fe.full_fitness(x)[:2] for x in X]) - F).max()
    print(f'{len(X)} feasible candidates, pooled HV {hv.hv(F):.1f} (max numba/pykep deviation {dev:.2g})')
    sel = hv.best_subset(F, 100)
    X, F = X[sel], F[sel]
    np.savez(pool_out, x=X, F=F)
    score = pg.hypervolume(F[[pg.pareto_dominance(f, hv.REF) for f in F]]).compute(hv.REF)
    print(f'{len(X)} vectors, HV (pykep + pygmo) = {score:.1f}')
    with open(out, 'w') as f:
        json.dump([{'decisionVector': [list(map(float, x)) for x in X],
                    'problem': 'trappist-tour', 'challenge': 'spoc-trappist-tour'}], f)
    return score


if __name__ == '__main__':
    main(sys.argv[1:])
