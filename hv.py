"""2D hypervolume (minimisation) w.r.t. the challenge reference point, and best-k subset selection."""
import numpy as np

REF = (2500.0, 4000.0)


def front(F):
    """Indices of the nondominated points of F (n x 2), sorted by first objective."""
    F = np.asarray(F)
    idx = np.lexsort((F[:, 1], F[:, 0]))
    out, best = [], np.inf
    for i in idx:
        if F[i, 1] < best and F[i, 0] < REF[0] and F[i, 1] < REF[1]:
            out.append(i)
            best = F[i, 1]
    return np.array(out, dtype=int)


def hv(F):
    F = np.asarray(F)
    idx = front(F)
    pts = F[idx]
    xs = np.append(pts[:, 0], REF[0])
    return float(np.sum((xs[1:] - xs[:-1]) * (REF[1] - pts[:, 1])))


def best_subset(F, k=100):
    """Exact max-HV k-subset of the 2D front (O(k n^2) DP)."""
    F = np.asarray(F)
    idx = front(F)
    if len(idx) <= k:
        return idx
    P = F[idx]
    n = len(P)
    # dp[j][i]: best HV of a j-point subset whose leftmost chosen point is i (contribution to the right included)
    dp = np.full((k + 1, n), -np.inf)
    nxt = np.full((k + 1, n), -1)
    dp[1] = (REF[0] - P[:, 0]) * (REF[1] - P[:, 1])
    for j in range(2, k + 1):
        for i in range(n):
            # choose next chosen point l > i
            l = np.arange(i + 1, n)
            if len(l) == 0:
                continue
            vals = dp[j - 1, l] + (P[l, 0] - P[i, 0]) * (REF[1] - P[i, 1])
            m = np.argmax(vals)
            dp[j, i], nxt[j, i] = vals[m], l[m]
    i = int(np.argmax(dp[k]))
    sel, j = [], k
    while i >= 0 and j >= 1:
        sel.append(i)
        i, j = nxt[j, i], j - 1
    return idx[np.array(sel)]


if __name__ == '__main__':
    import itertools
    F = np.array([[0, 3000], [1000, 2000], [2000, 1000], [3000, 0]])
    assert hv(F) == 2500 * 1000 + 1000 * 1000 + 500 * 2000, hv(F)
    rng = np.random.default_rng(0)  # best_subset must match brute force on random fronts
    for _ in range(30):
        P = np.c_[np.sort(rng.uniform(0, 2400, 7)), np.sort(rng.uniform(0, 3900, 7))[::-1]]
        for k in range(1, 7):
            best = max(hv(P[list(c)]) for c in itertools.combinations(range(7), k))
            assert abs(hv(P[best_subset(P, k)]) - best) < 1e-6
    print('ok')
