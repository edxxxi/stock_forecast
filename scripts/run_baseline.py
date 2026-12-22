"""
執行 2409 資料管線與中短期基準策略回測
Run 2409 Data Pipeline and Baseline Backtest Comparison
"""
import argparse
import os
import sys
from pathlib import Path

# 確保專案根目錄在 sys.path 中
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.backtest import (
    BacktestConfig,
    TaiwanBacktester,
    bollinger_reversion_signal,
    buy_and_hold_signal,
    format_comparison_table,
    ma_crossover_signal,
    rsi_mean_reversion_signal,
)
from src.data import collect_from_config
from src.utils.config_manager import get_config


def main():
    parser = argparse.ArgumentParser(description="收集資料並執行台股中短期基準策略回測")
    parser.add_argument("--refresh", action="store_true", help="強制重新從 yfinance 下載最新資料")
    parser.add_argument("--start-date", type=str, default=None, help="回測起始日 (YYYY-MM-DD)，可選")
    args = parser.parse_args()

    os.chdir(PROJECT_ROOT)

    target_cfg = get_config("target", {})
    symbol = target_cfg.get("symbol", "2409.TW")
    name = target_cfg.get("name", "")
    reports_dir = get_config("paths.reports", "reports")
    os.makedirs(reports_dir, exist_ok=True)

    print(f"=== 1. 收集並對齊市場資料: {symbol} ({name}) ===")
    market_df = collect_from_config(force_refresh=args.refresh)

    if args.start_date:
        market_df = market_df[market_df["Date"] >= args.start_date].reset_index(drop=True)

    print(
        f"資料區間: {market_df['Date'].iloc[0].date()} ~ {market_df['Date'].iloc[-1].date()} "
        f"(共 {len(market_df)} 個交易日, {market_df.shape[1]} 個欄位)"
    )
    print(f"欄位: {list(market_df.columns)}\n")

    print("=== 2. 執行台股基準策略回測 (隔日開盤成交 + 手續費/證交稅/滑價) ===")
    bt_config = BacktestConfig.from_yaml()
    backtester = TaiwanBacktester(bt_config)

    strategies = [
        ("Buy & Hold", buy_and_hold_signal(market_df)),
        ("MA Crossover (10/30)", ma_crossover_signal(market_df, fast_window=10, slow_window=30)),
        ("MA Crossover (5/20)", ma_crossover_signal(market_df, fast_window=5, slow_window=20)),
        ("RSI Reversion (35/65)", rsi_mean_reversion_signal(market_df, period=14, entry_rsi=35, exit_rsi=65)),
        ("Bollinger Reversion (20,2)", bollinger_reversion_signal(market_df, window=20, num_std=2.0)),
    ]

    results = []
    for strat_name, sig in strategies:
        res = backtester.run(market_df, sig, strategy_name=strat_name)
        results.append(res)

    summary_df = format_comparison_table(results)
    print(summary_df.to_string(index=False))

    summary_path = os.path.join(reports_dir, "baseline_comparison.csv")
    summary_df.to_csv(summary_path, index=False, encoding="utf-8-sig")
    print(f"\n回測比較表已儲存至: {summary_path}")


if __name__ == "__main__":
    main()
