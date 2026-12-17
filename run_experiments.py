"""Запуск экспериментов на датасете Iris (для отчёта, п.7)."""
import numpy as np
import pandas as pd
from sklearn.datasets import load_iris

from data_loader import normalize
import experiments as ex

iris = load_iris()
df = pd.DataFrame(iris.data, columns=["sepal_length", "sepal_width", "petal_length", "petal_width"])
df["species"] = [iris.target_names[i] for i in iris.target]
df.to_csv("iris.csv", index=False)

X, _ = normalize(iris.data, "zscore")
sweep, comp, k_best, km = ex.run_all(X, "results_iris", list(df.columns[:4]),
                                     y_true=iris.target, k_final=3)
pd.set_option("display.float_format", "{:.4f}".format, "display.width", 160)
print(sweep, "\n")
print(comp, "\n")
print("k по силуэту:", k_best)
