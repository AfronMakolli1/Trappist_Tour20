"""Refinement rounds around the best pooled trajectories (first nondominated layers); saves a new run.

usage: python refine.py MODE OUT.npz SEED N run files...
SEED: RNG seed; N: number of base trajectories taken from the first nondominated layers of the pooled runs
(near-duplicates skipped). MODE:
  local:DT   fixed-order beam, first legs shifted up to +-DT days, every leg re-searched from the flyby grid
  warm:DT    same, but every leg is continued from the base trajectory's own leg (cheap continuation)
  warmx:DT   warm + 6 exploration slots per leg
  suffix:K   keep the first K legs of each trajectory, re-search the rest with free planet order
  scan:K     as suffix, but leg K+1 is first mapped over durations 0.3-1.05x its own (powered shortcuts)

Options appended to MODE: ':lev' takes the bases in order of hypervolume leverage (front points next to the
largest empty DV x T rectangles first) instead of ascending DV; ':LO-HI' restricts them to that DV range [m/s].
E.g. suffix:1:lev:0-1000. No arguments: self-check of the base selection.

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


def leverage(F):
    """Per point: the largest empty rectangle (DV step x T step) between it and a neighbour on the front, i.e. the
    hypervolume a better tour next to it could still win; 0 off the front."""
    f = hv.front(F)
    lev = np.zeros(len(F))
    area = np.diff(F[f, 0]) * -np.diff(F[f, 1])
    lev[f[:-1]] = area
    lev[f[1:]] = np.maximum(lev[f[1:]], area)
    return lev


def layers(X, F, n, lever=False, dv=(0.0, np.inf)):
    """Indices of the first nondominated layers, up to n points, skipping near-duplicate trajectories
    (same sequence and first-leg time within a day). dv restricts the bases to a DV range; lever takes the
    front points in order of hypervolume leverage instead of ascending DV."""
    left = np.where((F[:, 0] >= dv[0]) & (F[:, 0] <= dv[1]))[0]
    lev = leverage(F) if lever else np.zeros(len(F))
    out, seen = [], set()
    while len(out) < n and len(left):
        f = hv.front(F[left])
        if len(f) == 0:
            break
        for i in left[f][np.argsort(-lev[left[f]], kind='stable')]:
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
    if len(sys.argv) == 1:  # self-check: the widest empty rectangle (between points 1 and 2) goes first
        F = np.array([[0.0, 100.0], [10.0, 90.0], [500.0, 20.0], [510.0, 19.0], [5.0, 200.0]])
        X = np.c_[np.zeros((5, 2)), np.arange(5.0), np.zeros((5, 31))]
        assert leverage(F).tolist() == [100.0, 34300.0, 34300.0, 10.0, 0.0]
        assert layers(X, F, 2, lever=True).tolist() == [1, 2] and layers(X, F, 2).tolist() == [0, 1]
        assert layers(X, F, 9, dv=(400.0, 600.0)).tolist() == [2, 3]
        sys.exit(print('ok'))
    mode, arg, *opts = sys.argv[1].split(':')
    lever = 'lev' in opts
    dv_range = next((tuple(map(float, o.split('-'))) for o in opts if '-' in o), (0.0, np.inf))
    if mode == 'compact':
        X, F = pool(sys.argv[3:])
        k = compact(X, F, int(arg))
        np.savez(sys.argv[2], x=X[k, :27], seq=X[k, 27:].astype(int), dv=F[k, 0], T=F[k, 1])
        sys.exit(print(f'{len(k)} of {len(F)} kept, HV {hv.hv(F[k]):.1f}'))
    out, seed, n = sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    X, F = pool(sys.argv[5:])
    print(f'pooled HV {hv.hv(F):.1f} from {len(F)} solutions', flush=True)
    idx = layers(X, F, n, lever, dv_range)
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
