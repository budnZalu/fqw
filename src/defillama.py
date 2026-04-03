"""Суточные комиссии сети Ethereum (USD) через DefiLlama — показатель нагрузки/активности."""

from __future__ import annotations

import pandas as pd
import requests

DEFILLAMA_FEES = "https://api.llama.fi/overview/fees/ethereum"


def fetch_ethereum_daily_fees() -> pd.DataFrame:
    """
    Исторический ряд суточных комиссий Ethereum в USD.
    totalDataChart: [[unix_ts, fees_usd], ...]
    """
    params = {
        "excludeTotalDataChart": "false",
        "excludeTotalDataChartBreakdown": "true",
    }
    r = requests.get(DEFILLAMA_FEES, params=params, timeout=120)
    r.raise_for_status()
    data = r.json()
    chart = data.get("totalDataChart") or []
    if not chart:
        return pd.DataFrame(columns=["date", "daily_fees_usd"])

    df = pd.DataFrame(chart, columns=["ts", "daily_fees_usd"])
    df["date"] = pd.to_datetime(df["ts"], unit="s", utc=True).dt.normalize()
    df = df.drop(columns=["ts"])
    df = df.sort_values("date").drop_duplicates("date")
    return df.reset_index(drop=True)
