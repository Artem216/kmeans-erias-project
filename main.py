"""CLI-запуск k-means: python main.py data.csv -k 3 --out results"""
import argparse

import numpy as np

from data_loader import prepare, inverse_normalize
from kmeans import KMeans
from metrics import silhouette_score, davies_bouldin
import visualization as viz


def main():
    ap = argparse.ArgumentParser(description="Кластеризация методом k-means")
    ap.add_argument("path", help="CSV / XLSX / JSON файл")
    ap.add_argument("-k", "--clusters", type=int, default=3)
    ap.add_argument("--columns", nargs="*", help="Столбцы-признаки (по умолчанию все числовые)")
    ap.add_argument("--sep", default=",")
    ap.add_argument("--missing", default="mean", choices=["mean", "median", "drop"])
    ap.add_argument("--scaling", default="zscore", choices=["zscore", "minmax", "none"])
    ap.add_argument("--init", default="kmeans++", choices=["kmeans++", "random"])
    ap.add_argument("--metric", default="euclidean", choices=["euclidean", "manhattan"])
    ap.add_argument("--max-iter", type=int, default=300)
    ap.add_argument("--tol", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()

    df, names, X, params, report = prepare(a.path, a.columns, a.sep, a.missing, a.scaling)
    print(f"Объектов: {report['n_objects']}, признаков: {report['n_features']}, "
          f"пропусков: {report['missing_total']}")
    km = KMeans(a.clusters, a.init, 10, a.max_iter, a.tol, a.metric, a.seed).fit(X)
    sil = silhouette_score(X, km.labels_)
    dbi = davies_bouldin(X, km.labels_, km.centroids_)
    print(f"Итераций: {km.n_iter_}, inertia: {km.inertia_:.4f}, "
          f"silhouette: {sil:.4f}, Davies-Bouldin: {dbi:.4f}")

    from pathlib import Path
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    viz.plot_clusters(X, km.labels_, km.centroids_, names, path=out / "clusters.png",
                      dims="pca" if X.shape[1] > 2 else (0, 1))
    viz.plot_convergence(km.inertia_history_, out / "convergence.png")
    viz.save_results(out, df, km.labels_, km.centroids_, names,
                     metrics={"inertia": km.inertia_, "silhouette": sil,
                              "davies_bouldin": dbi, "iterations": km.n_iter_},
                     centroids_original_scale=inverse_normalize(km.centroids_, params))
    print(f"Результаты сохранены в {out}/")


if __name__ == "__main__":
    main()
