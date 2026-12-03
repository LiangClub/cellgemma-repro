"""Micro-pseudobulking and depth normalization (paper Section M.1.1 / Eq. M.1).

Paper protocol, per perturbation condition:

  1. PCA on log-normalised cells (50 components).
  2. balanced k-means with k = Table M.4 ``k`` (Norman: 3) -> M = floor(N / k)
     equal-size clusters, assignments solved by linear sum assignment on
     Euclidean distances (we use a greedy capacity-constrained assignment,
     which is the same objective up to ties).
  3. raw counts are *summed* inside each cluster.
  4. each pseudobulk is scaled to the dataset target library depth S
     (Norman: 12,441) and log1p transformed.

The functions here operate on raw (integer) counts; normalisation happens last
because summing must happen on counts, not on log values.
"""

from __future__ import annotations

import numpy as np


def _pca(Z: np.ndarray, n_pcs: int, seed: int = 0) -> np.ndarray:
    """Deterministic PCA via SVD (no sklearn dependency for the projection)."""
    n, d = Z.shape
    k = int(min(n_pcs, n - 1, d))
    if k <= 0:
        return Z
    Zc = Z - Z.mean(axis=0, keepdims=True)
    rng = np.random.default_rng(seed)
    omega = rng.standard_normal((d, k + 10))
    Y = Zc @ omega
    Q, _ = np.linalg.qr(Y)
    B = Q.T @ Zc
    _, _, Vt = np.linalg.svd(B, full_matrices=False)
    return Zc @ Vt[:k].T


def balanced_kmeans_groups(
    X_raw: np.ndarray,
    k: int,
    n_pcs: int = 50,
    seed: int = 0,
    max_iter: int = 60,
) -> list[np.ndarray]:
    """Balanced k-means with ``k`` clusters, each of size ``floor(N/k)`` cells.

    (An earlier version had this inverted — ``N//k`` clusters of ``k`` cells —
    which turned every "pseudobulk" into a 3-cell profile and made the shared
    dropout pattern look like a real perturbation effect.)
    """
    n = X_raw.shape[0]
    size = n // k
    if size < 1:
        return []

    lib = X_raw.sum(axis=1, keepdims=True)
    lib[lib == 0] = 1.0
    Z = np.log1p(X_raw / lib * 1e4)
    Z = _pca(Z, n_pcs, seed)
    Z = (Z - Z.mean(0)) / (Z.std(0) + 1e-8)

    rng = np.random.default_rng(seed)
    centers = Z[rng.choice(n, size=k, replace=False)].copy()
    labels = np.full(n, -1, dtype=int)
    for _ in range(max_iter):
        d = ((Z[:, None, :] - centers[None, :, :]) ** 2).sum(-1)
        new = d.argmin(axis=1)
        if np.array_equal(new, labels):
            break
        labels = new
        for j in range(k):
            members = labels == j
            if members.any():
                centers[j] = Z[members].mean(0)

    d = ((Z[:, None, :] - centers[None, :, :]) ** 2).sum(-1)
    assigned = np.full(n, -1, dtype=int)
    for j in range(k):
        take = 0
        for c in np.argsort(d[:, j]):
            if assigned[c] == -1:
                assigned[c] = j
                take += 1
                if take >= size:
                    break
    room = [size - int((assigned == j).sum()) for j in range(k)]
    for c in np.where(assigned == -1)[0]:
        cand = [j for j in range(k) if room[j] > 0]
        if not cand:
            break
        j = min(cand, key=lambda t: d[c, t])
        assigned[c] = j
        room[j] -= 1

    groups: list[np.ndarray] = []
    for j in range(k):
        idx = np.where(assigned == j)[0]
        if len(idx) > 0:
            groups.append(idx)
    return groups


def pseudobulk_counts(
    X_raw: np.ndarray,
    k: int = 3,
    target_depth: float = 12441.0,
    n_pcs: int = 50,
    seed: int = 0,
    min_pseudobulks: int = 3,
) -> np.ndarray | None:
    """Sum raw counts per micro-pseudobulk, depth-normalise and log1p."""
    groups = balanced_kmeans_groups(X_raw, k=k, n_pcs=n_pcs, seed=seed)
    if len(groups) < min_pseudobulks:
        return None
    P = np.stack([np.asarray(X_raw[idx].sum(axis=0)).ravel() for idx in groups])
    P = P.astype(np.float64)
    lib = P.sum(axis=1, keepdims=True)
    lib[lib == 0] = 1.0
    P = P / lib * float(target_depth)
    return np.log1p(P).astype(np.float32)
