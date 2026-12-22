"""
回測績效指標計算模組
Backtest Performance Metrics Module
"""
from typing import Dict

import numpy as np
import pandas as pd


def compute_metrics(
    equity_curve: pd.DataFrame,
    trades: pd.DataFrame,
    initial_capital: float,
    risk_free_rate: float = 0.015,
    trading_days_per_year: int = 252,
) -> Dict[str, float]:
    """
    從每日權益曲線與交易明細計算完整的量化績效指標。

    Args:
        equity_curve: 含 ['Date', 'equity', 'position'] 的 DataFrame
        trades: 已平倉交易明細 DataFrame
        initial_capital: 初始資金
        risk_free_rate: 無風險利率（年化，預設 1.5%）
        trading_days_per_year: 每年交易日數（台股約 242~252）

    Returns:
        績效指標字典
    """
    if equity_curve.empty:
        return {}

    equity = equity_curve["equity"].astype(float)
    daily_returns = equity.pct_change().dropna()

    final_equity = float(equity.iloc[-1])
    total_return = (final_equity / initial_capital) - 1.0

    # 年化報酬 (CAGR)
    n_days = max((equity_curve["Date"].iloc[-1] - equity_curve["Date"].iloc[0]).days, 1)
    years = n_days / 365.25
    cagr = (final_equity / initial_capital) ** (1.0 / years) - 1.0 if years > 0 and final_equity > 0 else 0.0

    # 波動率與風險調整報酬
    if len(daily_returns) > 1 and daily_returns.std() > 0:
        annual_vol = float(daily_returns.std() * np.sqrt(trading_days_per_year))
        daily_rf = risk_free_rate / trading_days_per_year
        excess = daily_returns - daily_rf
        sharpe = float(np.sqrt(trading_days_per_year) * excess.mean() / daily_returns.std())

        downside = excess[excess < 0]
        downside_std = float(np.sqrt((downside ** 2).mean())) if len(downside) > 0 else 0.0
        sortino = float(np.sqrt(trading_days_per_year) * excess.mean() / downside_std) if downside_std > 0 else 0.0
    else:
        annual_vol = 0.0
        sharpe = 0.0
        sortino = 0.0

    # 最大回撤 (Max Drawdown)
    running_max = equity.cummax()
    drawdown = (equity / running_max) - 1.0
    max_drawdown = float(drawdown.min())
    calmar = float(cagr / abs(max_drawdown)) if max_drawdown < 0 else 0.0

    # 持倉曝險比例
    exposure_pct = float((equity_curve["position"] > 0).mean())

    # 交易統計
    num_trades = int(len(trades))
    if num_trades > 0:
        wins = trades[trades["net_pnl"] > 0]
        losses = trades[trades["net_pnl"] <= 0]
        win_rate = float(len(wins) / num_trades)
        gross_profit = float(wins["net_pnl"].sum())
        gross_loss = float(abs(losses["net_pnl"].sum()))
        profit_factor = float(gross_profit / gross_loss) if gross_loss > 0 else (float("inf") if gross_profit > 0 else 0.0)
        avg_win_pct = float(wins["return_pct"].mean()) if len(wins) > 0 else 0.0
        avg_loss_pct = float(losses["return_pct"].mean()) if len(losses) > 0 else 0.0
        payoff_ratio = float(avg_win_pct / abs(avg_loss_pct)) if avg_loss_pct < 0 else 0.0
        avg_holding_days = float(trades["holding_days"].mean())
        total_fees = float(trades["fees"].sum())
    else:
        win_rate = 0.0
        profit_factor = 0.0
        avg_win_pct = 0.0
        avg_loss_pct = 0.0
        payoff_ratio = 0.0
        avg_holding_days = 0.0
        total_fees = 0.0

    return {
        "initial_capital": float(initial_capital),
        "final_equity": final_equity,
        "total_return": float(total_return),
        "cagr": float(cagr),
        "annual_volatility": annual_vol,
        "sharpe_ratio": sharpe,
        "sortino_ratio": sortino,
        "max_drawdown": max_drawdown,
        "calmar_ratio": calmar,
        "exposure_pct": exposure_pct,
        "num_trades": num_trades,
        "win_rate": win_rate,
        "profit_factor": profit_factor,
        "avg_win_pct": avg_win_pct,
        "avg_loss_pct": avg_loss_pct,
        "payoff_ratio": payoff_ratio,
        "avg_holding_days": avg_holding_days,
        "total_fees": total_fees,
    }
