"""
回測引擎與資料對齊單元測試
Unit tests for TaiwanBacktester and calendar alignment
"""
import os
import sys
import tempfile
from pathlib import Path

import joblib
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.backtest import BacktestConfig, TaiwanBacktester, format_comparison_table
from src.models.walk_forward import WalkForwardResult
from src.utils.experiment_tracker import save_experiment_artifacts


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


def test_save_experiment_artifacts():
    """驗證實驗成果存檔能正確建立目錄、模型檔、逐筆交易明細、淨值曲線與總索引表。"""
    df = pd.DataFrame(
        {
            "Date": pd.date_range("2025-01-01", periods=5, freq="B"),
            "Open": [10.0, 10.0, 11.0, 12.0, 12.0],
            "High": [10.5, 10.5, 11.5, 12.5, 12.5],
            "Low": [9.5, 9.5, 10.5, 11.5, 11.5],
            "Close": [10.0, 10.5, 11.5, 12.0, 12.0],
        }
    )
    sig = pd.Series([1, 1, 0, 0, 0], index=df.index)
    bt_res = TaiwanBacktester(BacktestConfig(initial_capital=100_000.0)).run(df, sig, "LOGISTIC (0.55/0.45)")
    summary_df = format_comparison_table([bt_res])

    wf_res = WalkForwardResult(
        model_name="logistic",
        oos_probabilities=pd.Series([0.6, 0.6, 0.4, 0.4, 0.4], index=df.index),
        oos_metrics={"oos_samples": 5, "accuracy": 0.6, "roc_auc": 0.55, "brier_score": 0.24, "rank_ic": 0.08},
        feature_importance=pd.Series({"feat_a": 0.05, "feat_b": 0.01}),
        n_folds=2,
        latest_model={"dummy": "model"},
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        run_dir = save_experiment_artifacts(
            base_dir=tmpdir,
            symbol="2409.TW",
            horizon_days=10,
            feature_cols=["feat_a", "feat_b"],
            params={"entry_threshold": 0.55},
            oos_df=df,
            oos_proba_map={"logistic": wf_res.oos_probabilities},
            wf_results={"logistic": wf_res},
            bt_results=[bt_res],
            summary_df=summary_df,
            tag="unit_test",
        )
        expected_files = [
            "config_snapshot.json",
            "summary.csv",
            "oos_probabilities.csv",
            "equity_logistic__0.55_0.45.csv",
            "trades_logistic__0.55_0.45.csv",
            "feature_importance_logistic.csv",
            "model_logistic_latest.joblib",
        ]
        for fname in expected_files:
            assert os.path.exists(os.path.join(run_dir, fname)), f"Missing {fname}"

        loaded = joblib.load(os.path.join(run_dir, "model_logistic_latest.joblib"))
        assert loaded["symbol"] == "2409.TW"
        assert loaded["feature_cols"] == ["feat_a", "feat_b"]
        assert os.path.exists(os.path.join(tmpdir, "experiments", "index.csv"))


if __name__ == "__main__":
    test_next_open_execution_and_taiwan_fees()
    test_save_experiment_artifacts()
    print("ALL TESTS PASSED")
