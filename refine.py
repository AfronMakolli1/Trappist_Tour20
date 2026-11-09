"""Refinement rounds around the best pooled trajectories (first nondominated layers); saves a new run.

usage: python refine.py MODE OUT.npz SEED N run files...
SEED: RNG seed; N: number of base trajectories taken from the first nondominated layers of the pooled runs
(near-duplicates skipped). MODE:
  local:DT   fixed-order beam, first legs shifted up to +-DT days, every leg re-searched from the flyby grid
  warm:DT    same, but every leg is continued from the base trajectory's own leg (cheap continuation)
  warmx:DT   warm + 6 exploration slots per leg
  suffix:K   keep the first K legs of each trajectory, re-search the rest with free planet order
  scan:K     as suffix, but leg K+1 is first mapped over durations 0.3-1.05x its own (powered shortcuts)

usage: python refine.py compact:N OUT.npz run files...   (keep the first nondominated layers, up to N points)
"""
import sys
import numpy as np
import hv
import search


def pool(paths):
    X, F = [], []
    for p in paths:
        d = np.load(p)
        X.append(np.c_[d['x'], d['seq']])
        F.append(np.c_[d['dv'], d['T']])
    X, F = np.concatenate(X), np.concatenate(F)
    ok = np.isfinite(F).all(1) & ~np.isnan(X).any(1)
    X, i = np.unique(X[ok], axis=0, return_index=True)
    return X, F[ok][i]


def layers(X, F, n):
    """Indices of the first nondominated layers, up to n points, skipping near-duplicate trajectories
    (same sequence and first-leg time within a day)."""
    left = np.arange(len(F))
    out, seen = [], set()
    while len(out) < n and len(left):
        f = hv.front(F[left])
        if len(f) == 0:
            break
        for i in left[f]:
            key = (tuple(X[i, -7:].astype(int)), round(X[i, 2]))
            if key not in seen:
                seen.add(key)
                out.append(i)
        left = np.delete(left, f)
    return np.array(out[:n])


def compact(X, F, n):
    """Indices of the first nondominated layers (all their points), up to n."""
    left, keep = np.arange(len(F)), []
    while len(keep) < n and len(left):
        f = hv.front(F[left])
        if len(f) == 0:
            break
        keep += left[f].tolist()
        left = np.delete(left, f)
    return np.array(keep[:n], dtype=int)


if __name__ == '__main__':
    mode, arg = sys.argv[1].split(':')
    if mode == 'compact':
        X, F = pool(sys.argv[3:])
        k = compact(X, F, int(arg))
        np.savez(sys.argv[2], x=X[k, :27], seq=X[k, 27:].astype(int), dv=F[k, 0], T=F[k, 1])
        sys.exit(print(f'{len(k)} of {len(F)} kept, HV {hv.hv(F[k]):.1f}'))
    out, seed, n = sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    X, F = pool(sys.argv[5:])
    print(f'pooled HV {hv.hv(F):.1f} from {len(F)} solutions', flush=True)
    idx = layers(X, F, n)
    log = lambda m: print(m, flush=True)
    if mode in ('suffix', 'scan'):
        K, R = int(arg), []
        seen = set()
        for i in idx:
            key = tuple(np.round(X[i, :3 + 4 * K], 6)) + tuple(X[i, -7:-6 + K])
            if key not in seen:
                seen.add(key)
                S = search.run_suffix(X[i], K, seed * 7919 + i, win=2500.0 if mode == 'scan' else 300.0,
                                      per_bin=3 if mode == 'scan' else 2, scan=mode == 'scan')
                if len(S) and S.lvl[0] == 6:
                    R.append(S)
        S = search.States(**{k: np.concatenate([getattr(r, k) for r in R]) for k in ('x', 'seq', 'dv', 'T')})
    else:
        dt = float(arg)
        S = search.run_local(X[idx], seed=seed, n_pert=max(20, 3200 // len(idx)), per_bin=8,
                             n_nm={'local': 12, 'warm': 0, 'warmx': 6}[mode], dT=(-dt, dt), sig=0.0015 * dt,
                             warm=mode != 'local', log=log)
    G = np.c_[S.dv, S.T]
    print(f'{mode}:{arg} HV {hv.hv(G):.1f}, pooled HV {hv.hv(np.r_[F, G]):.1f}', flush=True)
    np.savez(out, x=S.x, seq=S.seq, dv=S.dv, T=S.T)
