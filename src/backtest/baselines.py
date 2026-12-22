"""
中短期基準策略模組
Baseline Strategies for Short-to-Medium Term Research (e.g., 2409 AUO)

所有函數皆回傳與 df.index 對齊的目標倉位序列（1=做多, 0=空手），
且僅使用當日及以前的資訊，由回測引擎統一於次日開盤成交。
"""
import pandas as pd
from ta.momentum import RSIIndicator
from ta.trend import SMAIndicator
from ta.volatility import BollingerBands


def buy_and_hold_signal(df: pd.DataFrame) -> pd.Series:
    """買進持有基準（Buy & Hold）。"""
    return pd.Series(1, index=df.index, dtype=int)


def ma_crossover_signal(
    df: pd.DataFrame,
    fast_window: int = 10,
    slow_window: int = 30,
) -> pd.Series:
    """均線趨勢策略：短均線 > 長均線時持倉。"""
    fast_ma = SMAIndicator(close=df["Close"], window=fast_window).sma_indicator()
    slow_ma = SMAIndicator(close=df["Close"], window=slow_window).sma_indicator()
    return (fast_ma > slow_ma).fillna(False).astype(int)


def rsi_mean_reversion_signal(
    df: pd.DataFrame,
    period: int = 14,
    entry_rsi: float = 35.0,
    exit_rsi: float = 65.0,
) -> pd.Series:
    """
    RSI 區間均值回歸策略（適合景氣循環/區間震盪股）：
    - RSI < entry_rsi 時進場做多
    - RSI > exit_rsi 時出場空手
    """
    rsi = RSIIndicator(close=df["Close"], window=period).rsi()
    pos = 0
    signals = []
    for val in rsi:
        if pd.isna(val):
            signals.append(0)
            continue
        if pos == 0 and val < entry_rsi:
            pos = 1
        elif pos == 1 and val > exit_rsi:
            pos = 0
        signals.append(pos)
    return pd.Series(signals, index=df.index, dtype=int)


def bollinger_reversion_signal(
    df: pd.DataFrame,
    window: int = 20,
    num_std: float = 2.0,
) -> pd.Series:
    """
    布林通道均值回歸策略：
    - 收盤跌破下軌進場
    - 收盤回到中軌（均線）以上出場
    """
    bb = BollingerBands(close=df["Close"], window=window, window_dev=num_std)
    lower = bb.bollinger_lband()
    middle = bb.bollinger_mavg()

    pos = 0
    signals = []
    for close, lo, mid in zip(df["Close"], lower, middle):
        if pd.isna(lo) or pd.isna(mid):
            signals.append(0)
            continue
        if pos == 0 and close < lo:
            pos = 1
        elif pos == 1 and close >= mid:
            pos = 0
        signals.append(pos)
    return pd.Series(signals, index=df.index, dtype=int)
