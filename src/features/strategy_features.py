"""
通用中短期策略特徵工程模組
Generic Short-to-Medium Term Strategy Feature Engineering

設計原則：
1. 全部特徵皆為「去量綱化」數值（報酬率、乖離率、Z-score、震盪指標），不直接輸入原始股價。
2. 嚴格僅使用 T 日及以前的歷史資訊，杜絕 Look-ahead Bias。
3. 自動偵測對齊資料集中的所有輔助資產（*_close），可直接套用到任意台股類股。
4. 目標標籤與特徵嚴格依 DataFrame index 對齊，不做截斷錯位。
"""
from typing import List, Tuple

import numpy as np
import pandas as pd
from ta.momentum import RSIIndicator, StochasticOscillator
from ta.volatility import AverageTrueRange, BollingerBands


def _rolling_zscore(series: pd.Series, window: int = 60) -> pd.Series:
    mean = series.rolling(window=window, min_periods=max(window // 2, 10)).mean()
    std = series.rolling(window=window, min_periods=max(window // 2, 10)).std()
    return (series - mean) / std.replace(0.0, np.nan)


def _rolling_pct_rank(series: pd.Series, window: int = 120) -> pd.Series:
    """滾動分位數排名映射到 [-1, +1]，抗極端值且免疫長期量級斷層（無未來函數）。"""
    min_p = max(window // 3, 20)
    pct = series.rolling(window=window, min_periods=min_p).rank(pct=True)
    return pct * 2.0 - 1.0


MACRO_ALIASES = {"twii", "sox", "nasdaq", "usdtwd"}


def build_strategy_features(
    df: pd.DataFrame,
    feature_set: str = "full",
) -> Tuple[pd.DataFrame, List[str]]:
    """
    從對齊後的市場資料建立通用中短期量化特徵。

    Args:
        df: MarketDataCollector.build_aligned_dataset 產出的 DataFrame，
            至少含 ['Date', 'Open', 'High', 'Low', 'Close', 'Volume']，
            以及任意數量的 '{alias}_close' 輔助資產欄位。
        feature_set:
            - 'full': 完整特徵組（含所有衍生特徵與籌碼面）
            - 'core': 純價量 + 宏觀 + 相對強弱正交核心特徵組（11 欄）
            - 'core_chips': core 11 欄 + 4 欄去量綱籌碼因子（15 欄）

    Returns:
        (features_df, feature_cols)
        features_df 保留原 df 所有欄位並附加特徵欄位（index 完全對齊）。
    """
    out = df.copy()
    feature_cols: List[str] = []

    close = out["Close"].astype(float)
    high = out["High"].astype(float)
    low = out["Low"].astype(float)
    volume = out["Volume"].astype(float)
    ret_1d = close.pct_change()

    # 1. 主標的自身動能與均線結構
    for lag in [1, 5, 10, 20, 60]:
        col = f"target_mom_{lag}d"
        out[col] = close.pct_change(lag)
        feature_cols.append(col)

    ma_map = {}
    for w in [5, 10, 20, 60]:
        ma = close.rolling(window=w).mean()
        ma_map[w] = ma
        col = f"dist_ma_{w}"
        out[col] = close / ma - 1.0
        feature_cols.append(col)

    out["ma5_vs_ma20"] = ma_map[5] / ma_map[20] - 1.0
    out["ma20_vs_ma60"] = ma_map[20] / ma_map[60] - 1.0
    out["drawdown_60d"] = close / close.rolling(window=60).max() - 1.0
    out["pos_days_ratio_20d"] = (ret_1d > 0).rolling(window=20).mean()
    feature_cols.extend(["ma5_vs_ma20", "ma20_vs_ma60", "drawdown_60d", "pos_days_ratio_20d"])

    # 2. 震盪、波動與量能指標
    out["rsi_14"] = RSIIndicator(close=close, window=14).rsi() / 100.0
    stoch = StochasticOscillator(high=high, low=low, close=close, window=9, smooth_window=3)
    out["stoch_k"] = stoch.stoch() / 100.0
    out["stoch_d"] = stoch.stoch_signal() / 100.0

    bb = BollingerBands(close=close, window=20, window_dev=2)
    out["bb_pct_b"] = bb.bollinger_pband()
    out["bb_width"] = bb.bollinger_wband()

    atr = AverageTrueRange(high=high, low=low, close=close, window=14).average_true_range()
    out["atr_pct_14"] = atr / close
    out["vol_20d"] = ret_1d.rolling(window=20).std() * np.sqrt(252)
    vol_ma20 = volume.rolling(window=20).mean().replace(0.0, np.nan)
    out["vol_ratio_5_20"] = volume.rolling(window=5).mean() / vol_ma20

    feature_cols.extend(
        [
            "rsi_14",
            "stoch_k",
            "stoch_d",
            "bb_pct_b",
            "bb_width",
            "atr_pct_14",
            "vol_20d",
            "vol_ratio_5_20",
        ]
    )

    # 3. 跨資產宏觀動能與相對強弱（自動偵測所有 *_close 欄位）
    aux_aliases = [c[:-6] for c in out.columns if c.endswith("_close")]
    for alias in aux_aliases:
        aux_close = out[f"{alias}_close"].astype(float)

        for w in [5, 20]:
            col = f"{alias}_mom_{w}d"
            out[col] = aux_close.pct_change(w)
            feature_cols.append(col)

        aux_ma60 = aux_close.rolling(window=60).mean()
        dist_col = f"{alias}_dist_ma60"
        out[dist_col] = aux_close / aux_ma60 - 1.0
        feature_cols.append(dist_col)

        # 相對強弱（Spread）與 60 日滾動 Z-score
        rel_col = f"rel_{alias}_20d"
        out[rel_col] = out["target_mom_20d"] - out[f"{alias}_mom_20d"]
        z_col = f"rel_{alias}_20d_z60"
        out[z_col] = _rolling_zscore(out[rel_col], window=60)
        feature_cols.extend([rel_col, z_col])

    # 聚合所有「非宏觀同業」為單一產業平均相對強弱（適用任意台股類股）
    peer_rel_cols = [
        f"rel_{alias}_20d"
        for alias in aux_aliases
        if alias not in MACRO_ALIASES and f"rel_{alias}_20d" in out.columns
    ]
    if peer_rel_cols:
        out["rel_peers_20d"] = out[peer_rel_cols].mean(axis=1)
        out["rel_peers_20d_z60"] = _rolling_zscore(out["rel_peers_20d"], window=60)

    # 4. 台股籌碼面特徵（滾動分位數排名 [-1, +1]，抗 ETF 換股尖峰、減資與量級斷層）
    chip_cols_added: List[str] = []
    if "foreign_net" in out.columns and "inst_net" in out.columns:
        vol_avg20 = volume.rolling(window=20, min_periods=5).mean().replace(0.0, np.nan)
        # 單日缺值以 0 處理，避免 1 天缺值造成連續 20 天 rolling 變 NaN
        f_net = pd.to_numeric(out["foreign_net"], errors="coerce").fillna(0.0)
        t_net = pd.to_numeric(out["trust_net"], errors="coerce").fillna(0.0)
        i_net = pd.to_numeric(out["inst_net"], errors="coerce").fillna(0.0)

        out["foreign_net_5d_vol"] = f_net.rolling(5, min_periods=3).sum() / (5.0 * vol_avg20)
        out["foreign_net_20d_vol"] = f_net.rolling(20, min_periods=10).sum() / (20.0 * vol_avg20)
        out["trust_net_20d_vol"] = t_net.rolling(20, min_periods=10).sum() / (20.0 * vol_avg20)
        out["inst_net_5d_vol"] = i_net.rolling(5, min_periods=3).sum() / (5.0 * vol_avg20)

        out["foreign_net_20d_rank"] = _rolling_pct_rank(out["foreign_net_20d_vol"], window=120)
        out["trust_net_20d_rank"] = _rolling_pct_rank(out["trust_net_20d_vol"], window=120)
        out["inst_net_5d_rank"] = _rolling_pct_rank(out["inst_net_5d_vol"], window=120)

        chip_cols_added.extend(
            [
                "foreign_net_5d_vol",
                "foreign_net_20d_vol",
                "trust_net_20d_vol",
                "inst_net_5d_vol",
                "foreign_net_20d_rank",
                "trust_net_20d_rank",
                "inst_net_5d_rank",
            ]
        )

    if "margin_balance" in out.columns and "short_balance" in out.columns:
        m_bal = pd.to_numeric(out["margin_balance"], errors="coerce").replace(0.0, np.nan).ffill()
        s_bal = pd.to_numeric(out["short_balance"], errors="coerce").ffill()
        out["margin_chg_20d"] = m_bal.pct_change(20, fill_method=None).clip(-0.5, 0.5)
        out["short_margin_ratio"] = (s_bal / m_bal).clip(0.0, 1.0)
        out["margin_chg_20d_rank"] = _rolling_pct_rank(out["margin_chg_20d"], window=120)
        out["short_margin_rank"] = _rolling_pct_rank(out["short_margin_ratio"], window=120)
        chip_cols_added.extend(
            ["margin_chg_20d", "short_margin_ratio", "margin_chg_20d_rank", "short_margin_rank"]
        )

    feature_cols.extend(chip_cols_added)

    core_candidates = [
        # 1. 自身波段位置與趨勢
        "drawdown_60d",
        "dist_ma_60",
        "rsi_14",
        # 2. 波動與量能狀態
        "vol_20d",
        "vol_ratio_5_20",
        # 3. 宏觀與資金風向
        "usdtwd_dist_ma60",
        "twii_dist_ma60",
        "sox_mom_20d",
        # 4. 跨資產相對強弱（正交化）
        "rel_peers_20d_z60",
        "rel_twii_20d_z60",
        "rel_sox_20d_z60",
    ]
    chip_core_candidates = [
        "trust_net_20d_rank",
        "inst_net_5d_rank",
    ]

    if feature_set == "core":
        selected_cols = [c for c in core_candidates if c in out.columns]
    elif feature_set == "core_chips":
        selected_cols = [c for c in core_candidates + chip_core_candidates if c in out.columns]
    elif feature_set == "full":
        selected_cols = feature_cols
    else:
        raise ValueError(f"不支援的 feature_set: {feature_set}（可用: full, core, core_chips）")

    # 將無限大轉為 NaN，避免模型報錯
    out[selected_cols] = out[selected_cols].replace([np.inf, -np.inf], np.nan)

    return out, selected_cols


def build_forward_target(
    df: pd.DataFrame,
    horizon_days: int = 10,
    return_threshold: float = 0.0,
) -> Tuple[pd.Series, pd.Series]:
    """
    建立與 df.index 嚴格對齊的未來 N 日分類標籤與報酬率。

    Args:
        df: 市場資料（含 Close）
        horizon_days: 往前看幾個交易日（如 10 或 20）
        return_threshold: 判定為正類 (1) 的最低報酬門檻（預設 0.0）

    Returns:
        (y_binary, fwd_return)
        最後 horizon_days 筆因無未來價格，皆為 NaN。
    """
    fwd_ret = df["Close"].shift(-horizon_days) / df["Close"] - 1.0
    y_binary = pd.Series(np.nan, index=df.index, dtype=float)
    valid_mask = fwd_ret.notna()
    y_binary.loc[valid_mask] = (fwd_ret.loc[valid_mask] > return_threshold).astype(float)
    return y_binary, fwd_ret
