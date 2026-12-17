Модули:
- data_loader.py   — п.4: загрузка (CSV/XLSX/JSON), проверка, пропуски, нормализация
- kmeans.py        — п.5: класс KMeans (k-means++/random, euclidean/manhattan, max_iter, tol, n_init)
- metrics.py       — silhouette, Davies-Bouldin, purity
- visualization.py — п.6: графики, сохранение labels/centroids/summary
- experiments.py, run_experiments.py — п.7: подбор k, сравнение настроек
- main.py          — консольный запуск

Запуск:  python main.py iris.csv -k 3 --out results
Эксперименты:  python run_experiments.py
