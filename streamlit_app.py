"""
Дипломное приложение: анализ и прогнозирование сетевой активности Ethereum
и оценка связи с рыночным трендом.

Запуск из корня репозитория:
  pip install -r requirements.txt
  streamlit run streamlit_app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

try:
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
except ImportError:
    pass

from src.analytics import (
    correlation_report,
    lead_lag_correlation,
    rolling_correlation,
)
from src.forecast import activity_to_return_regression, arima_forecast
from src.pipeline import build_dataset


st.set_page_config(
    page_title="Ethereum: сеть и рынок",
    page_icon="⟠",
    layout="wide",
)

st.title("Анализ сетевой активности Ethereum и рыночного тренда")
st.caption(
    "Источники: CoinGecko (цена, объём), DefiLlama (суточные комиссии сети в USD как показатель активности). "
    "Опционально — Etherscan API (переменная ETHERSCAN_API_KEY в `.env`)."
)

with st.sidebar:
    st.header("Параметры")
    days = st.slider("Глубина истории (дней)", min_value=90, max_value=730, value=365, step=30)
    roll_win = st.slider("Окно скользящей корреляции (дней)", 7, 90, 30)
    fc_steps = st.slider("Горизонт прогноза ARIMA (дней)", 3, 21, 7)
    arima_order = st.selectbox("Порядок ARIMA (p,d,q)", [(1, 1, 1), (2, 1, 2), (3, 1, 1)], index=1)

reload = st.button("Загрузить и пересчитать", type="primary")
need_load = (
    reload
    or "df" not in st.session_state
    or st.session_state.get("loaded_days") != days
)
if need_load:
    with st.spinner("Загрузка данных из API…"):
        try:
            st.session_state["df"] = build_dataset(days=days)
            st.session_state["loaded_days"] = days
            st.session_state["load_error"] = None
        except Exception as e:
            st.session_state["load_error"] = str(e)

if st.session_state.get("load_error"):
    st.error(f"Ошибка загрузки: {st.session_state['load_error']}")
    st.stop()

df: pd.DataFrame = st.session_state["df"]

st.subheader("Сводка данных")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Наблюдений (дней)", len(df))
c2.metric(
    "Последняя цена ETH (USD)",
    f"{df['eth_price_usd'].iloc[-1]:,.2f}" if len(df) else "—",
)
c3.metric(
    "Суточные комиссии сети (посл. день, USD)",
    f"{df['daily_fees_usd'].iloc[-1]:,.0f}" if len(df) else "—",
)
c4.metric(
    "Период",
    f"{df['date'].min().date()} — {df['date'].max().date()}" if len(df) else "—",
)

rep_price = correlation_report(df, "daily_fees_usd", "eth_price_usd")
rep_vol = correlation_report(df, "daily_fees_usd", "volume_usd")
st.subheader("Связь активности сети (комиссии) с рынком")
p1, p2 = st.columns(2)
with p1:
    st.markdown(
        f"**Корреляция комиссий и цены ETH:** Pearson r = {rep_price.pearson_r:.3f} "
        f"(p = {rep_price.pearson_p:.2e}), Spearman ρ = {rep_price.spearman_rho:.3f}"
    )
with p2:
    st.markdown(
        f"**Корреляция комиссий и объёма торгов:** Pearson r = {rep_vol.pearson_r:.3f} "
        f"(p = {rep_vol.pearson_p:.2e}), Spearman ρ = {rep_vol.spearman_rho:.3f}"
    )

fig1 = make_subplots(specs=[[{"secondary_y": True}]])
fig1.add_trace(
    go.Scatter(x=df["date"], y=df["eth_price_usd"], name="Цена ETH (USD)", line=dict(color="#627eea")),
    secondary_y=False,
)
fig1.add_trace(
    go.Scatter(
        x=df["date"],
        y=df["daily_fees_usd"],
        name="Суточные комиссии сети (USD)",
        line=dict(color="#ff7f0e"),
        opacity=0.85,
    ),
    secondary_y=True,
)
fig1.update_layout(
    height=420,
    legend=dict(orientation="h", yanchor="bottom", y=1.02),
    margin=dict(l=40, r=40, t=40, b=40),
)
fig1.update_yaxes(title_text="Цена ETH, USD", secondary_y=False)
fig1.update_yaxes(title_text="Комиссии сети, USD", secondary_y=True)
st.plotly_chart(fig1, use_container_width=True)

roll = rolling_correlation(df, "daily_fees_usd", "eth_price_usd", window=roll_win)
fig_roll = go.Figure()
fig_roll.add_trace(
    go.Scatter(
        x=df["date"],
        y=roll,
        name=f"Скользящий Pearson ρ ({roll_win} дн.)",
        line=dict(color="#2ca02c"),
    )
)
fig_roll.update_layout(
    height=300,
    yaxis_title="Корреляция",
    margin=dict(l=40, r=40, t=40, b=40),
)
st.plotly_chart(fig_roll, use_container_width=True)

st.subheader("Lead–lag: цена vs комиссии")
lag_df = lead_lag_correlation(df, "daily_fees_usd", "eth_price_usd", max_lag=14)
if len(lag_df):
    fig_lag = go.Figure()
    fig_lag.add_trace(
        go.Bar(x=lag_df["lag_days"], y=lag_df["pearson_r"], marker_color="#9467bd")
    )
    fig_lag.update_layout(
        height=360,
        xaxis_title="Лаг (дней): положительный — цена отстаёт от комиссий",
        yaxis_title="Pearson r",
    )
    st.plotly_chart(fig_lag, use_container_width=True)

st.subheader("Прогнозирование")
tab1, tab2 = st.tabs(["ARIMA: цена ETH", "Регрессия: активность → доходность"])

with tab1:
    try:
        fc = arima_forecast(df, "eth_price_usd", steps=fc_steps, order=arima_order)
        fig_fc = go.Figure()
        fig_fc.add_trace(
            go.Scatter(
                x=fc.history_dates,
                y=fc.history_values,
                name="Факт (цена)",
                line=dict(color="#627eea"),
            )
        )
        fig_fc.add_trace(
            go.Scatter(
                x=fc.forecast_dates,
                y=fc.forecast_values,
                name="Прогноз ARIMA",
                line=dict(color="#d62728", dash="dash"),
            )
        )
        fig_fc.update_layout(height=400, yaxis_title="USD", margin=dict(l=40, r=40, t=40, b=40))
        st.plotly_chart(fig_fc, use_container_width=True)
        st.caption(
            "ARIMA — иллюстративный унивариантный прогноз по цене; для торговых решений "
            "нужна валидация на отложенной выборке и учёт режимов рынка."
        )
    except Exception as e:
        st.warning(f"Не удалось построить ARIMA: {e}")

with tab2:
    try:
        reg, met = activity_to_return_regression(df)
        st.markdown(
            f"Линейная модель: лог-доходность ~ лог(комиссии) с лагом 1 день. "
            f"R² = {met['r2']:.4f}, n = {int(met['n'])}."
        )
        st.caption(
            "Отрицательное или низкое R² нормально: ряд доходностей близок к случайному блужданию; "
            "модель показывает, насколько сетевой показатель объясняет движение цены в простой постановке."
        )
    except Exception as e:
        st.warning(f"Регрессия не выполнена: {e}")

st.divider()
st.markdown(
    "**Для пояснительной записки:** комиссии отражают спрос на блок-пространство и часто движутся "
    "с рынком в одном режиме; для строгих выводов добавьте тесты стационарности, коинтеграцию "
    "и сравнение с бенчмарком (например, CAPM для криптоактивов)."
)
