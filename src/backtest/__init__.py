"""
台股策略回測模組
Taiwan Stock Backtesting Module
"""

from .baselines import (
    bollinger_reversion_signal,
    buy_and_hold_signal,
    ma_crossover_signal,
    rsi_mean_reversion_signal,
)
from .engine import BacktestConfig, BacktestResult, TaiwanBacktester, format_comparison_table
from .metrics import compute_metrics

__all__ = [
    "BacktestConfig",
    "BacktestResult",
    "TaiwanBacktester",
    "compute_metrics",
    "format_comparison_table",
    "buy_and_hold_signal",
    "ma_crossover_signal",
    "rsi_mean_reversion_signal",
    "bollinger_reversion_signal",
]
