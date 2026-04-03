"""Объединение рядов и подготовка данных для анализа."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.coingecko import add_returns, fetch_eth_market_chart
from src.defillama import fetch_ethereum_daily_fees


def build_dataset(days: int = 365) -> pd.DataFrame:
    """
    Единая таблица по дням: цена, объём, капитализация, суточные комиссии сети (прокси активности).
    """
    market = fetch_eth_market_chart(days=days)
    fees = fetch_ethereum_daily_fees()

    # Пересечение календарных дней
    merged = market.merge(fees, on="date", how="inner")
    merged = add_returns(merged)
    merged = merged.sort_values("date").reset_index(drop=True)

    # Нормализованная «интенсивность» комиссий (z-score по окну — для диплома можно упростить)
    f = merged["daily_fees_usd"].astype(float)
    merged["fees_log"] = np.log(f.clip(lower=1e-9))
    return merged
