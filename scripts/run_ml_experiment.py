"""
通用台股中短期 ML 策略 Walk-Forward 實驗與回測腳本
Generic Short-to-Medium Term ML Strategy Walk-Forward Experiment Runner

預設讀取 config/config.yaml（2409.TW 友達），也可透過命令列套用到任意台股類股：
  python scripts/run_ml_experiment.py
  python scripts/run_ml_experiment.py --horizons 10 20
  python scripts/run_ml_experiment.py --symbol 2603.TW --peers 2609.TW 2615.TW --horizons 10 20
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

from src.backtest import (
    BacktestConfig,
    TaiwanBacktester,
    buy_and_hold_signal,
    format_comparison_table,
)
from src.data import MarketDataCollector, collect_from_config
from src.features import build_forward_target, build_strategy_features
from src.models import DelayedOnlineValidator, WalkForwardValidator, probabilities_to_signals
from src.utils.config_manager import get_config
from src.utils.experiment_tracker import save_experiment_artifacts


def _symbol_to_alias(symbol: str) -> str:
    clean = re.sub(r"\.(TW|TWO)$", "", symbol.upper())
    clean = re.sub(r"[^A-Za-z0-9]", "", clean).lower()
    return f"peer_{clean}" if clean and clean[0].isdigit() else clean


def _build_auxiliary_list(peers: List[str]) -> List[Dict]:
    aux_list: List[Dict] = []
    for p in peers:
        aux_list.append({"symbol": p, "alias": _symbol_to_alias(p), "shift_days": 0})
    for item in get_config("auxiliary_assets", []):
        sym = item["symbol"]
        if sym.startswith("^") or sym.endswith("=X"):
            aux_list.append(item)
    return aux_list


def run_for_horizon(
    symbol: str,
    feat_df: pd.DataFrame,
    feature_cols: List[str],
    horizon_days: int,
    model_names: List[str],
    entry_threshold: float,
    exit_threshold: float,
    return_threshold: float,
    min_train_days: int,
    test_step_days: int,
    seed: int,
    bt_config: BacktestConfig,
    reports_dir: str,
    feature_set: str = "core",
    save_artifacts: bool = True,
    tag: str = None,
) -> pd.DataFrame:
    """針對單一預測週期（如 10 日或 20 日）執行 Walk-Forward 驗證與 OOS 回測。"""
    y, fwd_ret = build_forward_target(
        feat_df,
        horizon_days=horizon_days,
        return_threshold=return_threshold,
    )

    validator = WalkForwardValidator(
        min_train_days=min_train_days,
        test_step_days=test_step_days,
        purge_gap=horizon_days,
        seed=seed,
        compute_importance=True,
    )
    online_validator = DelayedOnlineValidator(
        min_train_days=min_train_days,
        horizon_days=horizon_days,
        seed=seed,
    )

    online_model_set = {"online_sgd", "online_decay"}
    base_models = [m for m in model_names if m != "ensemble"]
    wf_results = {}
    for m_name in base_models:
        if m_name.lower() in online_model_set:
            wf_results[m_name] = online_validator.evaluate(
                df=feat_df,
                feature_cols=feature_cols,
                y=y,
                fwd_returns=fwd_ret,
                model_name=m_name,
            )
        else:
            wf_results[m_name] = validator.evaluate(
                df=feat_df,
                feature_cols=feature_cols,
                y=y,
                fwd_returns=fwd_ret,
                model_name=m_name,
            )

    # 計算共同的樣本外（OOS）回測區間
    oos_masks = [res.oos_probabilities.notna() for res in wf_results.values()]
    common_oos_mask = pd.concat(oos_masks, axis=1).all(axis=1)
    oos_df = feat_df.loc[common_oos_mask].reset_index(drop=True)

    print(
        f"\n================ Horizon = {horizon_days} 日 "
        f"(OOS 期間: {oos_df['Date'].iloc[0].date()} ~ {oos_df['Date'].iloc[-1].date()}, "
        f"共 {len(oos_df)} 個交易日) ================"
    )

    # 1. 印出分類 / Rank IC 指標
    print("\n[樣本外預測品質]")
    for m_name, res in wf_results.items():
        m = res.oos_metrics
        print(
            f"  {m_name:<10} | Folds={res.n_folds:2d} | "
            f"AUC={m['roc_auc']:.4f} | Acc={m['accuracy']*100:.2f}% | "
            f"Brier={m['brier_score']:.4f} | RankIC={m['rank_ic']:+.4f}"
        )

    # 2. 轉為低換手交易訊號並送入台股回測引擎
    backtester = TaiwanBacktester(bt_config)
    bt_results = [
        backtester.run(oos_df, buy_and_hold_signal(oos_df), strategy_name="Buy & Hold (OOS)")
    ]

    oos_proba_map = {}
    for m_name, res in wf_results.items():
        proba_oos = res.oos_probabilities.loc[common_oos_mask].reset_index(drop=True)
        oos_proba_map[m_name] = proba_oos
        sig = probabilities_to_signals(
            proba_oos,
            entry_threshold=entry_threshold,
            exit_threshold=exit_threshold,
        )
        bt_results.append(
            backtester.run(
                oos_df,
                sig,
                strategy_name=f"{m_name.upper()} ({entry_threshold:.2f}/{exit_threshold:.2f})",
            )
        )

    if "ensemble" in model_names and len(oos_proba_map) >= 2:
        ens_proba = pd.concat(oos_proba_map.values(), axis=1).mean(axis=1)
        oos_proba_map["ensemble"] = ens_proba
        ens_sig = probabilities_to_signals(
            ens_proba,
            entry_threshold=entry_threshold,
            exit_threshold=exit_threshold,
        )
        bt_results.append(
            backtester.run(
                oos_df,
                ens_sig,
                strategy_name=f"ENSEMBLE ({entry_threshold:.2f}/{exit_threshold:.2f})",
            )
        )

    summary_df = format_comparison_table(bt_results)
    print("\n[樣本外台股回測績效（含手續費、0.3% 證交稅與滑價）]")
    print(summary_df.to_string(index=False))

    # 3. 印出主力樹模型（hgb 或第一個有 importance 的模型）前 10 大特徵
    for preferred in ["hgb", "rf", "logistic"]:
        if preferred in wf_results and not wf_results[preferred].feature_importance.empty:
            print(f"\n[Top 10 Permutation Feature Importance ({preferred.upper()}, 最後一個 OOS Fold)]")
            top10 = wf_results[preferred].feature_importance.head(10)
            for fname, val in top10.items():
                print(f"  {fname:<24} {val:+.5f}")
            break

    # 4. 實驗成果完整落地存檔
    if save_artifacts:
        run_dir = save_experiment_artifacts(
            base_dir=reports_dir,
            symbol=symbol,
            horizon_days=horizon_days,
            feature_cols=feature_cols,
            params={
                "feature_set": feature_set,
                "models": model_names,
                "entry_threshold": entry_threshold,
                "exit_threshold": exit_threshold,
                "return_threshold": return_threshold,
                "min_train_days": min_train_days,
                "test_step_days": test_step_days,
                "seed": seed,
            },
            oos_df=oos_df,
            oos_proba_map=oos_proba_map,
            wf_results=wf_results,
            bt_results=bt_results,
            summary_df=summary_df,
            tag=tag,
        )
        print(f"\n實驗成果已完整存檔至: {run_dir}")
        print(f"實驗總索引表已更新: {os.path.join(reports_dir, 'experiments', 'index.csv')}")

    return summary_df


def main():
    parser = argparse.ArgumentParser(description="通用台股中短期 ML Walk-Forward 實驗與回測")
    parser.add_argument("--symbol", type=str, default=None, help="主標的代碼（預設讀 config.yaml，即 2409.TW）")
    parser.add_argument("--peers", nargs="*", default=None, help="同業股票代碼（如 2609.TW 2615.TW）")
    parser.add_argument("--period", type=str, default=None, help="下載區間（預設讀 config.yaml，如 10y）")
    parser.add_argument("--horizons", nargs="+", type=int, default=[10, 20], help="預測持有天數列表（預設 10 20）")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["logistic", "online_sgd", "online_decay", "hgb", "rf", "ensemble"],
        help="要比較的模型（可選: logistic online_sgd online_decay tabpfn hgb rf lightgbm ensemble）",
    )
    parser.add_argument(
        "--feature-set",
        type=str,
        default="core",
        choices=["core", "full"],
        help="特徵組（core=11欄去共線核心因子, full=完整特徵組，預設 core）",
    )
    parser.add_argument("--entry-th", type=float, default=0.55, help="進場機率門檻（預設 0.55）")
    parser.add_argument("--exit-th", type=float, default=0.45, help="出場機率門檻（預設 0.45）")
    parser.add_argument("--ret-th", type=float, default=0.0, help="正類報酬門檻（預設 0.0）")
    parser.add_argument("--min-train-days", type=int, default=756, help="初始最短訓練交易日數（預設 756 ≈ 3 年）")
    parser.add_argument("--test-step-days", type=int, default=126, help="每次滾動測試交易日數（預設 126 ≈ 半年）")
    parser.add_argument("--tag", type=str, default=None, help="實驗標籤名稱（例如 core_12feat）")
    parser.add_argument("--no-save", action="store_true", help="不儲存實驗目錄與模型檔（僅印出結果）")
    parser.add_argument("--refresh", action="store_true", help="強制重新下載最新市場資料")
    args = parser.parse_args()

    os.chdir(PROJECT_ROOT)

    if args.symbol is None and args.peers is None and args.period is None:
        symbol = get_config("target.symbol", "2409.TW")
        market_df = collect_from_config(force_refresh=args.refresh)
    else:
        symbol = args.symbol or get_config("target.symbol", "2409.TW")
        period = args.period or get_config("target.period", "10y")
        aux_assets = (
            _build_auxiliary_list(args.peers)
            if args.peers is not None
            else get_config("auxiliary_assets", [])
        )
        collector = MarketDataCollector(raw_dir=get_config("paths.raw_data", "data/raw"))
        market_df = collector.build_aligned_dataset(
            target_symbol=symbol,
            auxiliary_assets=aux_assets,
            period=period,
            use_cache=True,
            force_refresh=args.refresh,
        )

    feat_df, feature_cols = build_strategy_features(market_df, feature_set=args.feature_set)
    print(
        f"=== 目標標的: {symbol} | 特徵組: {args.feature_set} ({len(feature_cols)} 欄) "
        f"| 總交易日: {len(feat_df)} ==="
    )
    print(f"特徵清單: {feature_cols}")

    bt_config = BacktestConfig.from_yaml()
    seed = int(get_config("training.seed", 42))
    reports_dir = get_config("paths.reports", "reports")
    os.makedirs(reports_dir, exist_ok=True)

    for h in args.horizons:
        run_for_horizon(
            symbol=symbol,
            feat_df=feat_df,
            feature_cols=feature_cols,
            horizon_days=h,
            model_names=args.models,
            entry_threshold=args.entry_th,
            exit_threshold=args.exit_th,
            return_threshold=args.ret_th,
            min_train_days=args.min_train_days,
            test_step_days=args.test_step_days,
            seed=seed,
            bt_config=bt_config,
            reports_dir=reports_dir,
            feature_set=args.feature_set,
            save_artifacts=not args.no_save,
            tag=args.tag,
        )


if __name__ == "__main__":
    main()
