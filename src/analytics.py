"""Корреляции и простые показатели связи сетевой активности и рынка."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats


@dataclass
class CorrelationReport:
    pearson_r: float
    pearson_p: float
    spearman_rho: float
    spearman_p: float


def correlation_report(
    df: pd.DataFrame,
    col_a: str,
    col_b: str,
) -> CorrelationReport:
    a = pd.to_numeric(df[col_a], errors="coerce")
    b = pd.to_numeric(df[col_b], errors="coerce")
    m = pd.DataFrame({"a": a, "b": b}).dropna()
    if len(m) < 5:
        return CorrelationReport(float("nan"), float("nan"), float("nan"), float("nan"))
    pr = stats.pearsonr(m["a"], m["b"])
    sr = stats.spearmanr(m["a"], m["b"])
    pr_r = float(pr.statistic if hasattr(pr, "statistic") else pr[0])
    pr_p = float(pr.pvalue if hasattr(pr, "pvalue") else pr[1])
    sr_r = float(sr.statistic if hasattr(sr, "statistic") else sr[0])
    sr_p = float(sr.pvalue if hasattr(sr, "pvalue") else sr[1])
    return CorrelationReport(pr_r, pr_p, sr_r, sr_p)


def rolling_correlation(
    df: pd.DataFrame,
    col_a: str,
    col_b: str,
    window: int = 30,
) -> pd.Series:
    a = pd.to_numeric(df[col_a], errors="coerce")
    b = pd.to_numeric(df[col_b], errors="coerce")
    return a.rolling(window).corr(b)


def lead_lag_correlation(
    df: pd.DataFrame,
    lead_col: str,
    lag_col: str,
    max_lag: int = 14,
) -> pd.DataFrame:
    """
    Кросс-корреляция: сдвиг lag_col относительно lead_col (положительный lag = lag_col позже).
    """
    x = pd.to_numeric(df[lead_col], errors="coerce").to_numpy()
    y = pd.to_numeric(df[lag_col], errors="coerce").to_numpy()
    valid = ~(np.isnan(x) | np.isnan(y))
    x, y = x[valid], y[valid]
    rows = []
    for k in range(-max_lag, max_lag + 1):
        if k == 0:
            xa, ya = x, y
        elif k > 0:
            xa, ya = x[:-k], y[k:]
        else:
            xa, ya = x[-k:], y[:k]
        if len(xa) < 10:
            continue
        r, p = stats.pearsonr(xa, ya)
        rows.append({"lag_days": k, "pearson_r": r, "p_value": p})
    return pd.DataFrame(rows)
