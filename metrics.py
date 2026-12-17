"""Метрики качества кластеризации (numpy)."""
import numpy as np


def silhouette_samples(X, labels):
    X = np.asarray(X, dtype=float)
    labels = np.asarray(labels)
    uniq = np.unique(labels)
    n = len(X)
    if len(uniq) < 2:
        return np.zeros(n)
    D = np.sqrt(np.maximum(
        (X ** 2).sum(1)[:, None] - 2 * X @ X.T + (X ** 2).sum(1)[None, :], 0))
    s = np.zeros(n)
    for i in range(n):
        same = labels == labels[i]
        if same.sum() <= 1:
            continue  # s = 0 для одиночных кластеров
        a = D[i, same].sum() / (same.sum() - 1)
        b = min(D[i, labels == c].mean() for c in uniq if c != labels[i])
        s[i] = (b - a) / max(a, b)
    return s


def silhouette_score(X, labels):
    return float(silhouette_samples(X, labels).mean())


def davies_bouldin(X, labels, centroids):
    X = np.asarray(X, dtype=float)
    k = len(centroids)
    S = np.array([np.linalg.norm(X[labels == j] - centroids[j], axis=1).mean()
                  if (labels == j).any() else 0.0 for j in range(k)])
    M = np.linalg.norm(centroids[:, None] - centroids[None], axis=2)
    R = [max((S[i] + S[j]) / M[i, j] for j in range(k) if j != i) for i in range(k)]
    return float(np.mean(R))


def purity(labels, y_true):
    """Чистота кластеров, если известны истинные классы."""
    labels, y_true = np.asarray(labels), np.asarray(y_true)
    total = 0
    for c in np.unique(labels):
        _, counts = np.unique(y_true[labels == c], return_counts=True)
        total += counts.max()
    return total / len(labels)
