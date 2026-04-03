#!/usr/bin/env python3
"""
Консольный запуск анализа (для отчёта / автоматизации).

  PYTHONPATH=. python3 run_analysis.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.analytics import correlation_report
from src.forecast import activity_to_return_regression, arima_forecast
from src.pipeline import build_dataset


def main() -> None:
    days = int(sys.argv[1]) if len(sys.argv) > 1 else 365
    df = build_dataset(days=days)
    print(f"Период: {df['date'].min().date()} — {df['date'].max().date()}, дней: {len(df)}")

    r1 = correlation_report(df, "daily_fees_usd", "eth_price_usd")
    r2 = correlation_report(df, "daily_fees_usd", "volume_usd")
    print(f"Pearson(комиссии, цена): r={r1.pearson_r:.4f}, p={r1.pearson_p:.2e}")
    print(f"Pearson(комиссии, объём): r={r2.pearson_r:.4f}, p={r2.pearson_p:.2e}")

    try:
        reg, met = activity_to_return_regression(df)
        print(f"Регрессия log_return ~ lag(log fees): R²={met['r2']:.4f}, n={int(met['n'])}")
    except Exception as e:
        print(f"Регрессия: {e}")

    try:
        fc = arima_forecast(df, "eth_price_usd", steps=7, order=(2, 1, 2))
        print("Прогноз ARIMA цены (7 дн.):", [f"{x:.2f}" for x in fc.forecast_values])
    except Exception as e:
        print(f"ARIMA: {e}")


if __name__ == "__main__":
    main()
