"""MicroNN clustering (paper Algorithm 1): mini-batch k-means with a balance penalty.

Pure numpy, no SQL. The vector set X only has to provide len(X), X.sample(s)
and X.batches(). A comment "# 6:" marks the code for line 6 of Algorithm 1.
"""
import numpy as np


def distances(A, B):
    """Squared L2 distance from every row of A to every row of B."""
    return (A * A).sum(1)[:, None] - 2 * A @ B.T + (B * B).sum(1)[None, :]


def NEAREST(C, v, M, lam):
    """Nearest centroid for every x in M, within balance constraints:
    a cluster that already got more than its share of vectors looks farther away."""
    penalty = lam * v / max(v.mean(), 1)
    return np.argmin(distances(M, C) + penalty, axis=1)


def g(C, M):
    """Plain nearest centroid for every x in M."""
    return np.argmin(distances(M, C), axis=1)


def cluster(X, t, s, n, lam):
    """Input: vector set X, target cluster size t, mini-batch size s, iterations n,
    penalty strength lam. Output: centroids C, assignment P {asset_id: centroid}."""
    k = len(X) // t                              # number of clusters
    C = X.sample(k).copy()                       # each centroid starts at a random x
    v = np.zeros(k)                              # cluster sizes
    for i in range(n):
        M = X.sample(s)                          # s examples picked randomly from X
        d = NEAREST(C, v, M, lam)                # nearest centroid for each x in M
        for x, c in zip(M, d):
            v[c] += 1                            # per-center count
            eta = 1 / v[c]                       # per-center learning rate
            C[c] = (1 - eta) * C[c] + eta * x    # move the centroid towards x
    P = {}                                       # partition assignments
    for ids, B in X.batches():                   # for every x in X
        P.update(zip(ids, g(C, B).tolist()))     # assign the nearest centroid
    return C, P
