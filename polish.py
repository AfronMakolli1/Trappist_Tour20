"""Chain-polish the best pooled trajectories (search.chain_polish) at several time weights; save as a new run.

usage: python polish.py OUT.npz N_BEST run files...
"""
import sys
import numpy as np
import fast_eval as fe
import refine
import search

if __name__ == '__main__':
    out, n = sys.argv[1], int(sys.argv[2])
    X, F = refine.pool(sys.argv[3:])
    Y = []
    for x in X[refine.layers(X, F, n)]:
        for lam in (0.0, 3.0, 8.0, 25.0):
            y = search.chain_polish(x, 0, lam)
            if y is not None and fe.full_fitness(y)[3] <= -1e6:
                Y.append(y)
    Y = np.array(Y)
    G = np.array([fe.full_fitness(y)[:2] for y in Y])
    np.savez(out, x=Y[:, :27], seq=Y[:, 27:].astype(int), dv=G[:, 0], T=G[:, 1])
    print(f'{len(Y)} polished vectors saved to {out}')
