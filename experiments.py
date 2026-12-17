"""Пункт 7. Эксперименты: влияние k, локоть, силуэт, сравнение таблицей."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from kmeans import KMeans
from metrics import silhouette_score, davies_bouldin, purity
import visualization as viz


def k_sweep(X, k_range=range(2, 11), y_true=None, **km_kwargs):
    """Прогон k-means для разных k. Возвращает таблицу метрик."""
    rows = []
    for k in k_range:
        t = time.perf_counter()
        km = KMeans(n_clusters=k, **km_kwargs).fit(X)
        dt = time.perf_counter() - t
        row = {"k": k, "inertia": km.inertia_,
               "silhouette": silhouette_score(X, km.labels_),
               "davies_bouldin": davies_bouldin(X, km.labels_, km.centroids_),
               "iterations": km.n_iter_, "time_s": dt}
        if y_true is not None:
            row["purity"] = purity(km.labels_, y_true)
        rows.append(row)
    return pd.DataFrame(rows)


def compare_settings(X, k, y_true=None, seeds=range(10)):
    """Сравнение инициализаций и метрик расстояния (усреднение по seed)."""
    rows = []
    for init in ("random", "kmeans++"):
        for metric in ("euclidean", "manhattan"):
            inert, sil, its = [], [], []
            for s in seeds:
                km = KMeans(n_clusters=k, init=init, metric=metric, n_init=1,
                            random_state=s).fit(X)
                inert.append(km.inertia_)
                sil.append(silhouette_score(X, km.labels_))
                its.append(km.n_iter_)
            rows.append({"init": init, "metric": metric,
                         "inertia_mean": np.mean(inert), "inertia_std": np.std(inert),
                         "silhouette_mean": np.mean(sil), "iterations_mean": np.mean(its)})
    return pd.DataFrame(rows)


def run_all(X, out_dir, feature_names=None, y_true=None, k_range=range(2, 11), k_final=None):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    sweep = k_sweep(X, k_range, y_true=y_true, random_state=42)
    sweep.to_csv(out / "k_sweep.csv", index=False)
    viz.plot_elbow(list(sweep.k), list(sweep.inertia), out / "elbow.png")
    viz.plot_silhouette(list(sweep.k), list(sweep.silhouette), out / "silhouette.png")

    k_best = int(sweep.loc[sweep.silhouette.idxmax(), "k"])
    k_final = k_final or k_best
    for k in sorted({2, k_final, 4}):
        km = KMeans(n_clusters=k, random_state=42).fit(X)
        viz.plot_clusters(X, km.labels_, km.centroids_, feature_names,
                          title=f"k-means, k={k}", dims="pca" if X.shape[1] > 2 else (0, 1),
                          path=out / f"clusters_k{k}.png")
    km = KMeans(n_clusters=k_final, random_state=42).fit(X)
    viz.plot_convergence(km.inertia_history_, out / "convergence.png")
    comp = compare_settings(X, k_final)
    comp.to_csv(out / "compare_settings.csv", index=False)
    return sweep, comp, k_best, km
