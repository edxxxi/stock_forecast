"""
回測引擎與資料對齊單元測試
Unit tests for TaiwanBacktester and calendar alignment
"""
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.backtest import BacktestConfig, TaiwanBacktester


def test_next_open_execution_and_taiwan_fees():
    """驗證 T 日訊號於 T+1 開盤成交，且台股手續費、0.3% 證交稅與整張計算精確。"""
    df = pd.DataFrame(
        {
            "Date": pd.date_range("2025-01-01", periods=5, freq="B"),
            "Open": [10.0, 10.0, 11.0, 12.0, 12.0],
            "High": [10.5, 10.5, 11.5, 12.5, 12.5],
            "Low": [9.5, 9.5, 10.5, 11.5, 11.5],
            "Close": [10.0, 10.5, 11.5, 12.0, 12.0],
        }
    )
    # Day 0 收盤買進 -> Day 1 開盤 10.0 成交
    # Day 2 收盤賣出 -> Day 3 開盤 12.0 成交
    sig = pd.Series([1, 1, 0, 0, 0], index=df.index)
    cfg = BacktestConfig(
        initial_capital=100_000.0,
        commission_rate=0.001425,
        commission_discount=0.6,
        min_commission=20.0,
        tax_rate=0.003,
        slippage_rate=0.0,
        lot_size=1000,
    )
    res = TaiwanBacktester(cfg).run(df, sig, strategy_name="UnitTest")

    assert len(res.trades) == 1
    t = res.trades.iloc[0]
    assert t["entry_date"] == df["Date"].iloc[1]
    assert t["exit_date"] == df["Date"].iloc[3]
    assert t["entry_price"] == 10.0
    assert t["exit_price"] == 12.0
    assert t["holding_days"] == 2
    assert t["shares"] == 9000  # 10 萬買 10 元整張，扣手續費後最多買 9 張

    expected_buy_fee = max(20.0, round(90_000 * 0.001425 * 0.6))
    expected_sell_fee = max(20.0, round(108_000 * 0.001425 * 0.6))
    expected_tax = round(108_000 * 0.003)
    assert t["fees"] == expected_buy_fee + expected_sell_fee + expected_tax
    assert t["net_pnl"] == (108_000 - expected_sell_fee - expected_tax) - (90_000 + expected_buy_fee)


if __name__ == "__main__":
    test_next_open_execution_and_taiwan_fees()
    print("ALL TESTS PASSED")
