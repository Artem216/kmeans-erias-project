"""Пункт 6. Визуализация и сохранение результатов."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def pca_2d(X, centroids=None):
    """Проекция на 2 главные компоненты (SVD), если признаков больше двух."""
    X = np.asarray(X, dtype=float)
    mu = X.mean(axis=0)
    _, _, Vt = np.linalg.svd(X - mu, full_matrices=False)
    W = Vt[:2].T
    Xp = (X - mu) @ W
    Cp = None if centroids is None else (np.asarray(centroids) - mu) @ W
    return Xp, Cp


def plot_clusters(X, labels, centroids, feature_names=None, title="Результат k-means",
                  path=None, dims=(0, 1)):
    """Диаграмма рассеяния с кластерами и центроидами.
    При >2 признаках: если dims не задан явно как пара признаков, используется PCA."""
    X = np.asarray(X)
    if X.shape[1] == 2 or dims is not None and X.shape[1] > 2 and dims != "pca":
        i, j = dims
        Xp, Cp = X[:, [i, j]], np.asarray(centroids)[:, [i, j]]
        names = feature_names or [f"x{i}", f"x{j}"]
        xl, yl = (names[i], names[j]) if feature_names else (f"x{i}", f"x{j}")
    else:
        Xp, Cp = pca_2d(X, centroids)
        xl, yl = "PC1", "PC2"
    fig, ax = plt.subplots(figsize=(7, 5))
    cmap = plt.get_cmap("tab10")
    for c in np.unique(labels):
        m = labels == c
        ax.scatter(Xp[m, 0], Xp[m, 1], s=28, color=cmap(c % 10), alpha=0.75,
                   label=f"Кластер {c} (n={m.sum()})")
    ax.scatter(Cp[:, 0], Cp[:, 1], marker="X", s=220, c="black",
               edgecolors="white", linewidths=1.5, label="Центроиды", zorder=5)
    ax.set_xlabel(xl); ax.set_ylabel(yl); ax.set_title(title)
    ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_elbow(ks, inertias, path=None):
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(ks, inertias, "o-")
    ax.set_xlabel("Число кластеров k"); ax.set_ylabel("Inertia (WCSS)")
    ax.set_title("Метод локтя"); ax.grid(alpha=0.3); ax.set_xticks(list(ks))
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_silhouette(ks, scores, path=None):
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(ks, scores, "s-", color="tab:green")
    best = ks[int(np.argmax(scores))]
    ax.axvline(best, ls="--", color="gray", label=f"максимум при k={best}")
    ax.set_xlabel("Число кластеров k"); ax.set_ylabel("Силуэтный коэффициент")
    ax.set_title("Силуэтный анализ"); ax.grid(alpha=0.3); ax.legend()
    ax.set_xticks(list(ks))
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_convergence(history, path=None):
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(range(1, len(history) + 1), history, "o-")
    ax.set_xlabel("Итерация"); ax.set_ylabel("Inertia")
    ax.set_title("Сходимость алгоритма"); ax.grid(alpha=0.3)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=200)
    plt.close(fig)


def save_results(out_dir, df_original, labels, centroids, feature_names, params=None,
                 metrics=None, centroids_original_scale=None):
    """Сохраняет метки, центроиды и метрики в out_dir."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    res = df_original.copy()
    res["cluster"] = labels
    res.to_csv(out / "labels.csv", index=False, encoding="utf-8-sig")

    C = centroids if centroids_original_scale is None else centroids_original_scale
    cdf = pd.DataFrame(C, columns=feature_names)
    cdf.index.name = "cluster"
    cdf.to_csv(out / "centroids.csv", encoding="utf-8-sig")

    summary = {"n_clusters": int(len(centroids)),
               "cluster_sizes": {int(c): int((labels == c).sum()) for c in np.unique(labels)}}
    if metrics:
        summary["metrics"] = {k: (float(v) if v is not None else None) for k, v in metrics.items()}
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                      encoding="utf-8")
