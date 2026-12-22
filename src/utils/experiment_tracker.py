"""
實驗記錄與模型成果存檔模組
Experiment Tracking & Artifact Persistence Module

每次執行實驗自動建立獨立目錄：
  reports/experiments/YYYYMMDD_HHMMSS_<symbol>_<horizon>d[_<tag>]/
    ├── config_snapshot.json          # 實驗參數、特徵清單、OOS 指標與回測摘要
    ├── summary.csv                   # 策略回測比較表
    ├── oos_probabilities.csv         # 逐日樣本外預測機率（含收盤價）
    ├── trades_<strategy>.csv         # 逐筆進出明細
    ├── equity_<strategy>.csv         # 每日淨值曲線與持倉狀態
    ├── feature_importance_<model>.csv# Permutation Feature Importance
    └── model_<model>_latest.joblib   # 最後一個 Fold 訓練完成的模型本體

同時自動追加紀錄到總索引表：
  reports/experiments/index.csv
"""
import json
import os
import re
import subprocess
from datetime import datetime
from typing import Any, Dict, List, Optional

import joblib
import pandas as pd

from ..backtest.engine import BacktestResult
from ..models.walk_forward import WalkForwardResult


def _safe_name(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", text).strip("_").lower()


def _get_git_commit_short() -> Optional[str]:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return None


def save_experiment_artifacts(
    base_dir: str,
    symbol: str,
    horizon_days: int,
    feature_cols: List[str],
    params: Dict[str, Any],
    oos_df: pd.DataFrame,
    oos_proba_map: Dict[str, pd.Series],
    wf_results: Dict[str, WalkForwardResult],
    bt_results: List[BacktestResult],
    summary_df: pd.DataFrame,
    tag: Optional[str] = None,
) -> str:
    """將單次實驗的所有模型、預測、交易明細、淨值曲線與參數快照落地存檔。"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_sym = _safe_name(symbol)
    folder_name = f"{timestamp}_{safe_sym}_{horizon_days}d"
    if tag:
        folder_name = f"{folder_name}_{_safe_name(tag)}"

    exp_root = os.path.join(base_dir, "experiments")
    run_dir = os.path.join(exp_root, folder_name)
    os.makedirs(run_dir, exist_ok=True)

    # 1. 回測比較表
    summary_df.to_csv(os.path.join(run_dir, "summary.csv"), index=False, encoding="utf-8-sig")

    # 2. 逐日 OOS 預測機率
    proba_df = pd.DataFrame({"Date": oos_df["Date"], "Close": oos_df["Close"]})
    for m_name, p_series in oos_proba_map.items():
        proba_df[f"proba_{m_name}"] = p_series.values
    proba_df.to_csv(os.path.join(run_dir, "oos_probabilities.csv"), index=False, encoding="utf-8-sig")

    # 3. 各策略逐筆交易明細與每日淨值曲線
    bt_metrics_summary: Dict[str, Dict[str, float]] = {}
    for res in bt_results:
        sname = _safe_name(res.strategy_name)
        bt_metrics_summary[res.strategy_name] = res.metrics
        res.equity_curve.to_csv(
            os.path.join(run_dir, f"equity_{sname}.csv"),
            index=False,
            encoding="utf-8-sig",
        )
        if not res.trades.empty:
            res.trades.to_csv(
                os.path.join(run_dir, f"trades_{sname}.csv"),
                index=False,
                encoding="utf-8-sig",
            )

    # 4. 各模型 Feature Importance 與最新模型本體 (.joblib)
    wf_metrics_summary: Dict[str, Dict[str, Any]] = {}
    for m_name, wf_res in wf_results.items():
        wf_metrics_summary[m_name] = {
            "n_folds": wf_res.n_folds,
            **wf_res.oos_metrics,
        }
        if not wf_res.feature_importance.empty:
            imp_df = wf_res.feature_importance.reset_index()
            imp_df.columns = ["feature", "importance_mean"]
            imp_df.to_csv(
                os.path.join(run_dir, f"feature_importance_{_safe_name(m_name)}.csv"),
                index=False,
                encoding="utf-8-sig",
            )
        if wf_res.latest_model is not None:
            joblib.dump(
                {
                    "model": wf_res.latest_model,
                    "feature_cols": feature_cols,
                    "symbol": symbol,
                    "horizon_days": horizon_days,
                    "trained_at": timestamp,
                },
                os.path.join(run_dir, f"model_{_safe_name(m_name)}_latest.joblib"),
            )

    # 5. 完整設定與結果快照 JSON
    snapshot = {
        "timestamp": timestamp,
        "git_commit": _get_git_commit_short(),
        "symbol": symbol,
        "horizon_days": horizon_days,
        "tag": tag,
        "n_features": len(feature_cols),
        "feature_cols": feature_cols,
        "oos_start": str(oos_df["Date"].iloc[0].date()) if not oos_df.empty else None,
        "oos_end": str(oos_df["Date"].iloc[-1].date()) if not oos_df.empty else None,
        "oos_days": int(len(oos_df)),
        "params": params,
        "walk_forward_metrics": wf_metrics_summary,
        "backtest_metrics": bt_metrics_summary,
    }
    with open(os.path.join(run_dir, "config_snapshot.json"), "w", encoding="utf-8") as f:
        json.dump(snapshot, f, indent=2, ensure_ascii=False)

    # 6. 追加到總索引表 reports/experiments/index.csv
    index_rows = []
    bh_ret = bt_results[0].metrics.get("total_return", 0.0) if bt_results else 0.0
    for res in bt_results:
        if res.strategy_name.startswith("Buy & Hold"):
            continue
        m = res.metrics
        base_model_key = res.strategy_name.split(" ")[0].lower()
        auc = wf_metrics_summary.get(base_model_key, {}).get("roc_auc")
        rank_ic = wf_metrics_summary.get(base_model_key, {}).get("rank_ic")
        index_rows.append(
            {
                "timestamp": timestamp,
                "run_dir": folder_name,
                "symbol": symbol,
                "horizon_days": horizon_days,
                "tag": tag or "",
                "n_features": len(feature_cols),
                "strategy": res.strategy_name,
                "oos_auc": round(auc, 4) if auc is not None else "",
                "oos_rank_ic": round(rank_ic, 4) if rank_ic is not None else "",
                "total_return_pct": round(m["total_return"] * 100, 2),
                "bh_return_pct": round(bh_ret * 100, 2),
                "cagr_pct": round(m["cagr"] * 100, 2),
                "max_dd_pct": round(m["max_drawdown"] * 100, 2),
                "sharpe": round(m["sharpe_ratio"], 2),
                "win_rate_pct": round(m["win_rate"] * 100, 1),
                "trades": m["num_trades"],
                "fees_twd": round(m["total_fees"], 0),
            }
        )

    if index_rows:
        index_path = os.path.join(exp_root, "index.csv")
        new_df = pd.DataFrame(index_rows)
        if os.path.exists(index_path):
            old_df = pd.read_csv(index_path)
            combined = pd.concat([old_df, new_df], ignore_index=True)
        else:
            combined = new_df
        combined.to_csv(index_path, index=False, encoding="utf-8-sig")

    return run_dir
