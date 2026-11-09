"""Front-aware lottery over new first legs.

The remaining tour time after arriving at a planet is a tight multiple of the capture period h there (on the
pooled front: 3.1-4.0 h after leg 1, 3.2-3.8 h after leg 2, ...). So a (b arrival, leg 1 to c) node can be
judged before its tail is searched: it is worth a tail search only if T + rho * h beats the current front.
Each batch samples new arrivals at b, maps leg 1 to c over contiguous 2-day duration windows (deep periapsis-DSM
shortcuts included), keeps the nodes with potential, and completes each with a small beam of its own (free planet
order), pruning every state that cannot beat the front even with the best luck ever seen.

usage: python lottery.py OUT.npz SEED N_BATCHES N_ROOTS T0_LO T0_HI run files...
       python lottery.py            (self-check of the per-node selection)
"""
import sys
import time
import numpy as np
import hv
import refine
import search

TS = np.arange(40.0, 171.0, 2.0)  # leg-1 duration windows [d], +-1 d each
# remaining time after arriving at planet K, in units of the capture period h there (calibrated on the pool)
RHO_LOW = np.array([0, 3.07, 2.75, 2.43, 1.78, 0.85]) * 0.98  # best ever seen: prune what cannot win even so
RHO_MED = np.array([0, 3.72, 3.60, 2.98, 2.14, 1.04])  # typical on the front: ranking


def front_T(P, dv):
    """Time of the front P (sorted by DV) at each dv: T of its last point with DV <= dv."""
    i = np.searchsorted(P[:, 0], dv, side='right') - 1
    return np.where(i >= 0, P[np.maximum(i, 0), 1], np.inf)


def select(S, K, P, W, rho, margin=2.0):
    """States at planet K: drop those that cannot beat front P (T + rho * h, or T - margin for complete tours),
    then keep the W best per node by expected final time, one per 50 m/s DV bin."""
    done = K == 6
    exp = S.T + (0.0 if done else RHO_MED[K] * S.h)
    low = S.T - margin if done else S.T + rho * S.h
    i = np.where((S.dv < np.minimum(2500.0, S.dvmax)) & np.isfinite(exp) & (low < front_T(P, S.dv)))[0]
    if len(i) == 0:
        return S.take(i)
    key = S.node[i] * 64 + (S.dv[i] // 50).astype(np.int64)
    o = np.lexsort((exp[i], key))
    i, key = i[o], key[o]
    i = i[np.r_[True, key[1:] != key[:-1]]]  # best per (node, DV bin)
    i = i[np.lexsort((exp[i], S.node[i]))]
    first = np.r_[True, S.node[i][1:] != S.node[i][:-1]]
    rank = np.arange(len(i)) - np.maximum.accumulate(np.where(first, np.arange(len(i)), 0))
    return S.take(i[rank < W])


def batch(P, rng, seed, n_roots, t0, rho_sel=3.5, W=4, n_nm=12, win=300.0, log=print):
    """One lottery batch against front P. Returns the complete tours within `margin` days of P."""
    n = 10 * n_roots
    S = search._initial(rng.random(n), rng.uniform(0.48, 0.52, n), rng.uniform(*t0, n), np.zeros(n, np.int64))
    S = S.take(rng.permutation(np.where(S.h < 200)[0])[:n_roots])  # arrivals at b that the flyby can capture
    m, c = len(S), np.ones(len(S), np.int64)
    res = search.expand_scan_all(S.t, S.p, S.rP, S.vP, S.vin, c, np.full(m, 2000.0), np.tile(TS, (m, 1)), seed,
                                 np.full((m, 4), np.nan), 6)
    C = search.children(S, 0, np.arange(m), c, res)
    C.node, C.dvmax = np.arange(len(C)), C.dv + win
    S = select(C, 1, P, 1, rho_sel)
    log(f'  {m} roots -> {len(C)} leg-1 nodes -> {len(S)} with potential')
    for level in range(1, 6):
        if len(S) == 0:
            break
        C = search.step(S, level, n_nm, seed + level)
        S = select(C, level + 1, P, W, RHO_LOW[level + 1] if level < 5 else 0.0)
        log(f'  level {level + 1}: {len(C)} children -> {len(S)} states of {len(np.unique(S.node))} nodes')
    return S


if __name__ == '__main__':
    if len(sys.argv) == 1:
        # node 0: two tours share a DV bin (the faster wins), one more in the next bin; node 1: too slow / over 2500
        S = search.States(dv=np.array([10.0, 20.0, 60.0, 10.0, 3000.0]), T=np.array([100.0, 90.0, 95.0, 500.0, 50.0]),
                          h=np.zeros(5), node=np.array([0, 0, 0, 1, 1]), dvmax=np.full(5, 5000.0))
        assert sorted(select(S, 6, np.array([[0.0, 200.0]]), 2, 0.0).T.tolist()) == [90.0, 95.0]
        assert select(S, 6, np.array([[0.0, 200.0]]), 1, 0.0).T.tolist() == [90.0]
        assert front_T(np.array([[5.0, 9.0], [7.0, 8.0]]), np.array([1.0, 5.0, 6.0, 9.0])).tolist() == [np.inf, 9, 9, 8]
        sys.exit(print('ok'))
    out, seed, n_batches, n_roots = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    t0 = float(sys.argv[5]), float(sys.argv[6])
    _, F = refine.pool(sys.argv[7:])
    rng = np.random.default_rng(seed)
    X, G, H0 = np.empty((0, 34)), np.empty((0, 2)), hv.hv(F)
    for b in range(n_batches):
        t = time.time()
        A = np.r_[F, G]
        S = batch(A[hv.front(A)], rng, seed * 1000 + b * 10, n_roots, t0, log=lambda s: print(s, flush=True))
        if len(S) and S.lvl[0] == 6:
            X, G = np.r_[X, np.c_[S.x, S.seq]], np.r_[G, np.c_[S.dv, S.T]]
            np.savez(out, x=X[:, :27], seq=X[:, 27:].astype(int), dv=G[:, 0], T=G[:, 1])
        print(f'batch {b}: {time.time() - t:.0f} s, {len(G)} tours kept, pooled HV {H0:.0f} -> '
              f'{hv.hv(np.r_[F, G]):.0f}', flush=True)
