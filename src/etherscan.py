"""Опционально: дневное число транзакций и газ через Etherscan (может требовать платный тариф)."""

from __future__ import annotations

import os
from typing import Any

import pandas as pd
import requests

ETHERSCAN_V2 = "https://api.etherscan.io/v2/api"


def _key() -> str | None:
    k = os.environ.get("ETHERSCAN_API_KEY", "").strip()
    return k or None


def fetch_daily_tx(
    start_date: str,
    end_date: str,
    chainid: int = 1,
) -> pd.DataFrame | None:
    """
    start_date, end_date: 'YYYY-MM-DD'.
    Возвращает None при отсутствии ключа или ошибке API.
    """
    api_key = _key()
    if not api_key:
        return None

    params: dict[str, Any] = {
        "chainid": chainid,
        "module": "stats",
        "action": "dailytx",
        "startdate": start_date,
        "enddate": end_date,
        "sort": "asc",
        "apikey": api_key,
    }
    try:
        r = requests.get(ETHERSCAN_V2, params=params, timeout=60)
        r.raise_for_status()
        data = r.json()
    except (requests.RequestException, ValueError):
        return None

    if data.get("status") != "1" or not data.get("result"):
        return None

    rows = data["result"]
    if isinstance(rows, str):
        return None

    df = pd.DataFrame(rows)
    if "UTCDate" not in df.columns:
        return None
    df["date"] = pd.to_datetime(df["UTCDate"], utc=True).dt.normalize()
    c = "transactionCount" if "transactionCount" in df.columns else df.columns[-1]
    df = df.rename(columns={c: "daily_tx_count"})
    return df[["date", "daily_tx_count"]].sort_values("date").reset_index(drop=True)
