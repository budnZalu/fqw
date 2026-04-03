"""Прогнозирование: ARIMA по одному ряду и простая регрессия «активность → доходность»."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from statsmodels.tsa.arima.model import ARIMA


@dataclass
class ArimaForecast:
    history_dates: pd.DatetimeIndex
    history_values: np.ndarray
    fitted: np.ndarray
    forecast_dates: pd.DatetimeIndex
    forecast_values: np.ndarray


def arima_forecast(
    df: pd.DataFrame,
    value_col: str,
    date_col: str = "date",
    steps: int = 7,
    order: tuple[int, int, int] = (2, 1, 2),
) -> ArimaForecast:
    """
    Унивариантный прогноз ARIMA на `steps` дней вперёд.
    """
    d = df[[date_col, value_col]].copy()
    d[value_col] = pd.to_numeric(d[value_col], errors="coerce")
    d = d.dropna().sort_values(date_col)
    if len(d) < 40:
        raise ValueError("Недостаточно наблюдений для ARIMA (нужно ≥ 40 дней после очистки).")

    y = d[value_col].to_numpy(dtype=float)
    hist_dates = pd.to_datetime(d[date_col], utc=True)

    model = ARIMA(y, order=order)
    fit = model.fit()
    fc = fit.get_forecast(steps=steps)
    fc_vals = np.asarray(fc.predicted_mean, dtype=float)

    last = hist_dates.iloc[-1]
    fc_dates = pd.date_range(last + pd.Timedelta(days=1), periods=steps, freq="D", tz="UTC")

    fitted = np.asarray(fit.fittedvalues, dtype=float)

    return ArimaForecast(
        history_dates=pd.DatetimeIndex(hist_dates),
        history_values=y,
        fitted=fitted,
        forecast_dates=pd.DatetimeIndex(fc_dates),
        forecast_values=fc_vals,
    )


def activity_to_return_regression(
    df: pd.DataFrame,
    activity_col: str = "daily_fees_usd",
    return_col: str = "log_return",
) -> tuple[LinearRegression, dict[str, float]]:
    """
    Простая модель: лог-доходность ~ лог активности с лагом 1 день.
    """
    d = df[[activity_col, return_col]].copy()
    d["act_lag1"] = np.log(pd.to_numeric(d[activity_col], errors="coerce").clip(lower=1e-9)).shift(1)
    d = d.dropna()
    if len(d) < 30:
        raise ValueError("Недостаточно наблюдений для регрессии")

    X = d[["act_lag1"]].to_numpy(dtype=float)
    y = d[return_col].to_numpy(dtype=float)
    reg = LinearRegression()
    reg.fit(X, y)
    metrics = {"r2": float(reg.score(X, y)), "n": float(len(d))}
    return reg, metrics
