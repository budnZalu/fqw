"""Загрузка рыночных данных ETH через публичный API CoinGecko."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import requests

COINGECKO_MARKET_CHART = (
    "https://api.coingecko.com/api/v3/coins/ethereum/market_chart"
)


def fetch_eth_market_chart(days: int = 365, vs_currency: str = "usd") -> pd.DataFrame:
    """
    Возвращает дневные ряды: цена, рыночная капитализация, объём.
    """
    params: dict[str, Any] = {
        "vs_currency": vs_currency,
        "days": days,
        "interval": "daily",
    }
    r = requests.get(COINGECKO_MARKET_CHART, params=params, timeout=60)
    r.raise_for_status()
    data = r.json()

    def series_to_df(key: str, name: str) -> pd.DataFrame:
        rows = data.get(key) or []
        if not rows:
            return pd.DataFrame(columns=["date", name])
        df = pd.DataFrame(rows, columns=["ts_ms", name])
        df["date"] = pd.to_datetime(df["ts_ms"], unit="ms", utc=True).dt.normalize()
        return df.drop(columns=["ts_ms"])

    price = series_to_df("prices", "eth_price_usd")
    mcap = series_to_df("market_caps", "market_cap_usd")
    vol = series_to_df("total_volumes", "volume_usd")

    out = price.merge(mcap, on="date", how="outer").merge(vol, on="date", how="outer")
    out = out.sort_values("date").drop_duplicates("date")
    return out.reset_index(drop=True)


def add_returns(df: pd.DataFrame, price_col: str = "eth_price_usd") -> pd.DataFrame:
    """Дневная лог-доходность цены: ln(P_t / P_{t-1})."""
    out = df.copy()
    p = pd.to_numeric(out[price_col], errors="coerce")
    out["log_return"] = np.log(p / p.shift(1))
    return out
