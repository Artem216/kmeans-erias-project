"""Пункт 5. Реализация алгоритма k-means (только numpy)."""
from __future__ import annotations

import numpy as np


class KMeans:
    """k-means: расстояния -> назначение -> пересчёт центроидов -> проверка остановки.

    Параметры
    ---------
    n_clusters : число кластеров k
    init       : 'kmeans++' или 'random'
    n_init     : число запусков с разной инициализацией (берётся лучший по inertia)
    max_iter   : максимум итераций в одном запуске
    tol        : порог остановки по сдвигу центроидов
    metric     : 'euclidean' или 'manhattan'
    random_state : seed для воспроизводимости
    """

    def __init__(self, n_clusters=3, init="kmeans++", n_init=10, max_iter=300,
                 tol=1e-4, metric="euclidean", random_state=None):
        if n_clusters < 1:
            raise ValueError("n_clusters должен быть >= 1")
        if init not in ("kmeans++", "random"):
            raise ValueError("init: 'kmeans++' или 'random'")
        if metric not in ("euclidean", "manhattan"):
            raise ValueError("metric: 'euclidean' или 'manhattan'")
        self.n_clusters = n_clusters
        self.init = init
        self.n_init = n_init
        self.max_iter = max_iter
        self.tol = tol
        self.metric = metric
        self.random_state = random_state

    # ---------- расстояния ----------
    def _distances(self, X, C):
        """Матрица расстояний (n_objects x k)."""
        if self.metric == "euclidean":
            d2 = (X ** 2).sum(1)[:, None] - 2 * X @ C.T + (C ** 2).sum(1)[None, :]
            return np.sqrt(np.maximum(d2, 0.0))
        return np.abs(X[:, None, :] - C[None, :, :]).sum(axis=2)

    # ---------- инициализация ----------
    def _init_centroids(self, X, rng):
        n = X.shape[0]
        k = self.n_clusters
        if self.init == "random":
            return X[rng.choice(n, k, replace=False)].copy()
        # k-means++
        C = [X[rng.integers(n)]]
        for _ in range(1, k):
            d = self._distances(X, np.array(C)).min(axis=1) ** 2
            total = d.sum()
            if total == 0:
                C.append(X[rng.integers(n)])
            else:
                C.append(X[rng.choice(n, p=d / total)])
        return np.array(C)

    # ---------- один запуск ----------
    def _run_once(self, X, rng):
        C = self._init_centroids(X, rng)
        history = []
        for it in range(1, self.max_iter + 1):
            D = self._distances(X, C)
            labels = D.argmin(axis=1)
            inertia = float((D[np.arange(len(X)), labels] ** 2).sum())
            history.append(inertia)

            C_new = C.copy()
            for j in range(self.n_clusters):
                members = X[labels == j]
                if len(members):
                    C_new[j] = (members.mean(axis=0) if self.metric == "euclidean"
                                else np.median(members, axis=0))
                else:
                    # пустой кластер: переносим центроид в самую удалённую точку
                    C_new[j] = X[D.min(axis=1).argmax()]
            shift = np.linalg.norm(C_new - C, axis=1).max()
            C = C_new
            if shift < self.tol:
                break
        D = self._distances(X, C)
        labels = D.argmin(axis=1)
        inertia = float((D[np.arange(len(X)), labels] ** 2).sum())
        return C, labels, inertia, it, history

    # ---------- публичный API ----------
    def fit(self, X):
        X = np.asarray(X, dtype=float)
        if X.ndim != 2:
            raise ValueError("X должен быть двумерным массивом")
        if np.isnan(X).any():
            raise ValueError("В данных есть NaN: сначала обработайте пропуски")
        if X.shape[0] < self.n_clusters:
            raise ValueError("Объектов меньше, чем кластеров")
        rng = np.random.default_rng(self.random_state)
        best = None
        for _ in range(self.n_init):
            res = self._run_once(X, rng)
            if best is None or res[2] < best[2]:
                best = res
        (self.centroids_, self.labels_, self.inertia_,
         self.n_iter_, self.inertia_history_) = best
        return self

    def predict(self, X):
        return self._distances(np.asarray(X, dtype=float), self.centroids_).argmin(axis=1)

    def fit_predict(self, X):
        return self.fit(X).labels_
