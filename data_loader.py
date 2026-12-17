"""Пункт 4. Загрузка, проверка и подготовка данных."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

SUPPORTED_FORMATS = {".csv", ".txt", ".xlsx", ".xls", ".json"}


def load_data(path: str, sep: str = ",") -> pd.DataFrame:
    """Загружает таблицу из CSV / Excel / JSON."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Файл не найден: {path}")
    ext = p.suffix.lower()
    if ext not in SUPPORTED_FORMATS:
        raise ValueError(
            f"Формат {ext} не поддерживается. Допустимо: {sorted(SUPPORTED_FORMATS)}"
        )
    if ext in {".csv", ".txt"}:
        df = pd.read_csv(p, sep=sep)
    elif ext in {".xlsx", ".xls"}:
        df = pd.read_excel(p)
    else:
        df = pd.read_json(p)
    if df.empty:
        raise ValueError("Файл не содержит данных")
    return df


def select_features(df: pd.DataFrame, columns: Optional[list[str]] = None) -> pd.DataFrame:
    """Оставляет числовые признаки. Если columns не задан, берутся все числовые столбцы."""
    if columns:
        missing = [c for c in columns if c not in df.columns]
        if missing:
            raise KeyError(f"Столбцы не найдены: {missing}")
        X = df[columns]
    else:
        X = df.select_dtypes(include=[np.number])
    non_numeric = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    if non_numeric:
        raise TypeError(f"Нечисловые признаки: {non_numeric}")
    if X.shape[1] < 2:
        raise ValueError("Для кластеризации нужно минимум 2 числовых признака")
    return X.copy()


def validate(X: pd.DataFrame, k_max: Optional[int] = None) -> dict:
    """Проверка данных: размер, пропуски, константные признаки, дубликаты."""
    report = {
        "n_objects": int(X.shape[0]),
        "n_features": int(X.shape[1]),
        "missing_total": int(X.isna().sum().sum()),
        "missing_by_column": X.isna().sum().to_dict(),
        "constant_features": [c for c in X.columns if X[c].nunique(dropna=True) <= 1],
        "duplicates": int(X.duplicated().sum()),
        "has_inf": bool(np.isinf(X.to_numpy(dtype=float)).any()),
    }
    if k_max is not None and X.shape[0] < k_max:
        raise ValueError(f"Объектов ({X.shape[0]}) меньше, чем кластеров ({k_max})")
    return report


def handle_missing(X: pd.DataFrame, strategy: str = "mean") -> pd.DataFrame:
    """Обработка пропусков: mean | median | drop."""
    X = X.replace([np.inf, -np.inf], np.nan)
    if strategy == "drop":
        return X.dropna().reset_index(drop=True)
    if strategy == "mean":
        return X.fillna(X.mean())
    if strategy == "median":
        return X.fillna(X.median())
    raise ValueError("strategy должен быть 'mean', 'median' или 'drop'")


def normalize(X: np.ndarray, method: str = "zscore") -> tuple[np.ndarray, dict]:
    """Нормализация признаков. Возвращает данные и параметры (для обратного преобразования)."""
    X = np.asarray(X, dtype=float)
    if method == "zscore":
        a, b = X.mean(axis=0), X.std(axis=0)
        b[b == 0] = 1.0
    elif method == "minmax":
        a = X.min(axis=0)
        b = X.max(axis=0) - a
        b[b == 0] = 1.0
    elif method == "none":
        return X, {"method": "none", "a": 0.0, "b": 1.0}
    else:
        raise ValueError("method должен быть 'zscore', 'minmax' или 'none'")
    return (X - a) / b, {"method": method, "a": a, "b": b}


def inverse_normalize(Xn: np.ndarray, params: dict) -> np.ndarray:
    """Возвращает данные (например, центроиды) в исходный масштаб."""
    return np.asarray(Xn) * params["b"] + params["a"]


def prepare(path: str, columns=None, sep=",", missing="mean", scaling="zscore"):
    """Полный конвейер: загрузка -> выбор признаков -> пропуски -> нормализация."""
    df = load_data(path, sep=sep)
    X = select_features(df, columns)
    report = validate(X)
    X = handle_missing(X, missing)
    Xn, params = normalize(X.to_numpy(), scaling)
    return df, list(X.columns), Xn, params, report
