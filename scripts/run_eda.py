"""
通用台股量化策略 EDA 腳本
Generic Quantitative Strategy EDA Script for Taiwan Stocks

預設讀取 config/config.yaml（2409.TW 友達），也可透過命令列套用到任意台股類股：
  python scripts/run_eda.py --symbol 2603.TW --peers 2609.TW 2615.TW
  python scripts/run_eda.py --symbol 2881.TW --peers 2882.TW 2891.TW
"""
import argparse
import os
import re
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data import MarketDataCollector, collect_from_config, resolve_auxiliary_assets
from src.utils.config_manager import get_config


def main():
    parser = argparse.ArgumentParser(description="通用台股中短期量化策略 EDA")
    parser.add_argument("--symbol", type=str, default=None, help="主標的代碼（預設讀 config.yaml，如 2409.TW）")
    parser.add_argument("--sector", type=str, default=None, help="類股 preset（如 panel, memory, shipping, finance）")
    parser.add_argument("--peers", nargs="*", default=None, help="同業股票代碼（如 2609.TW 2615.TW，優先於 sector）")
    parser.add_argument("--period", type=str, default=None, help="下載區間（預設讀 config.yaml，如 10y）")
    parser.add_argument("--refresh", action="store_true", help="強制重新下載最新資料")
    args = parser.parse_args()

    os.chdir(PROJECT_ROOT)

    if args.symbol is None and args.sector is None and args.peers is None and args.period is None:
        symbol = get_config("target.symbol", "2409.TW")
        df = collect_from_config(force_refresh=args.refresh)
    else:
        symbol = args.symbol or get_config("target.symbol", "2409.TW")
        period = args.period or get_config("target.period", "10y")
        sector = args.sector if args.sector is not None else get_config("target.sector")
        aux_assets = resolve_auxiliary_assets(
            target_symbol=symbol,
            peers=args.peers,
            sector=sector if args.peers is None else None,
        )
        collector = MarketDataCollector(raw_dir=get_config("paths.raw_data", "data/raw"))
        df = collector.build_aligned_dataset(
            target_symbol=symbol,
            auxiliary_assets=aux_assets,
            period=period,
            use_cache=True,
            force_refresh=args.refresh,
        )

    print(f"=== 1. 資料品質檢查: {symbol} ===")
    print(f"筆數: {len(df)} | 期間: {df['Date'].min().date()} ~ {df['Date'].max().date()}")
    missing = df.isna().sum()
    missing = missing[missing > 0]
    print(f"缺失值欄位: {missing.to_dict()}")
    print(
        f"單日最大漲幅: {df['ret_1d'].max()*100:+.2f}% | "
        f"單日最大跌幅: {df['ret_1d'].min()*100:+.2f}%"
    )

    print("\n=== 2. 未來中短期報酬分佈 (Forward Returns) ===")
    for h in [5, 10, 20]:
        fwd = df["Close"].shift(-h) / df["Close"] - 1.0
        df[f"fwd_{h}d"] = fwd
        valid = fwd.dropna()
        print(
            f"{h:2d}日: mean={valid.mean()*100:+.2f}%, median={valid.median()*100:+.2f}%, "
            f"std={valid.std()*100:.2f}%, "
            f">0%={(valid>0).mean()*100:.1f}%, >+2%={(valid>0.02).mean()*100:.1f}%, "
            f">+5%={(valid>0.05).mean()*100:.1f}%, <-5%={(valid<-0.05).mean()*100:.1f}%"
        )

    print("\n=== 3. 候選特徵對未來報酬的 Rank IC (Spearman) ===")
    feat_cols = []
    for lag in [1, 5, 10, 20, 60]:
        col = f"target_mom_{lag}d"
        df[col] = df["Close"].pct_change(lag)
        feat_cols.append(col)

    df["vol_20d"] = df["ret_1d"].rolling(20).std() * np.sqrt(252)
    df["vol_ratio_5_20"] = df["Volume"].rolling(5).mean() / df["Volume"].rolling(20).mean()
    df["dist_ma20"] = df["Close"] / df["Close"].rolling(20).mean() - 1.0
    df["dist_ma60"] = df["Close"] / df["Close"].rolling(60).mean() - 1.0
    feat_cols.extend(["vol_20d", "vol_ratio_5_20", "dist_ma20", "dist_ma60"])

    # 自動偵測所有輔助資產欄位（*_close），不寫死任何個股或類股
    aux_aliases = [c[:-6] for c in df.columns if c.endswith("_close")]
    for alias in aux_aliases:
        close_col = f"{alias}_close"
        for w in [5, 20]:
            col = f"{alias}_mom_{w}d"
            df[col] = df[close_col].pct_change(w)
            feat_cols.append(col)
        rel_col = f"rel_{alias}_20d"
        df[rel_col] = df["target_mom_20d"] - df[f"{alias}_mom_20d"]
        feat_cols.append(rel_col)

    # 若有籌碼面欄位，一併計算其 Rank IC
    if "foreign_net" in df.columns and "inst_net" in df.columns:
        vol_avg20 = df["Volume"].rolling(20, min_periods=5).mean().replace(0.0, np.nan)
        df["foreign_net_5d_vol"] = df["foreign_net"].rolling(5).sum() / (5.0 * vol_avg20)
        df["foreign_net_20d_vol"] = df["foreign_net"].rolling(20).sum() / (20.0 * vol_avg20)
        df["trust_net_20d_vol"] = df["trust_net"].rolling(20).sum() / (20.0 * vol_avg20)
        df["inst_net_5d_vol"] = df["inst_net"].rolling(5).sum() / (5.0 * vol_avg20)
        feat_cols.extend(
            ["foreign_net_5d_vol", "foreign_net_20d_vol", "trust_net_20d_vol", "inst_net_5d_vol"]
        )
    if "margin_balance" in df.columns and "short_balance" in df.columns:
        m_bal = df["margin_balance"].replace(0.0, np.nan)
        df["margin_chg_20d"] = m_bal.pct_change(20, fill_method=None).clip(-0.5, 0.5)
        df["short_margin_ratio"] = (df["short_balance"] / m_bal).clip(0.0, 1.0)
        feat_cols.extend(["margin_chg_20d", "short_margin_ratio"])

    ic = (
        df[feat_cols + ["fwd_5d", "fwd_10d", "fwd_20d"]]
        .corr(method="spearman")[["fwd_5d", "fwd_10d", "fwd_20d"]]
        .loc[feat_cols]
    )
    ic["abs_10d"] = ic["fwd_10d"].abs()
    ic_sorted = ic.sort_values("abs_10d", ascending=False).drop(columns=["abs_10d"])
    print(ic_sorted.round(4).to_string())

    print("\n=== 4. 年度報酬與波動率 (檢視景氣循環) ===")
    df["year"] = df["Date"].dt.year
    yearly = df.groupby("year").agg(
        days=("Close", "count"),
        yr_ret_pct=("Close", lambda s: (s.iloc[-1] / s.iloc[0] - 1.0) * 100.0),
        ann_vol_pct=("ret_1d", lambda s: s.std() * np.sqrt(252) * 100.0),
    )
    print(yearly.round(2).to_string())


if __name__ == "__main__":
    main()
