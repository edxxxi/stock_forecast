"""
台股策略回測引擎
Taiwan Stock Backtesting Engine

設計原則：
1. 杜絕 Look-ahead Bias：T 日收盤產生的訊號，統一於 T+1 日開盤價成交。
2. 真實台股交易成本：
   - 買進手續費 = max(min_commission, round(金額 * 0.1425% * 折扣))
   - 賣出手續費 = max(min_commission, round(金額 * 0.1425% * 折扣))
   - 賣出證交稅 = round(金額 * 0.3%)
   - 單邊滑價 = slippage_rate
3. 支援台股整張（lot_size=1000）或零股（lot_size=1）模擬。
"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from ..utils.config_manager import get_config
from .metrics import compute_metrics


@dataclass
class BacktestConfig:
    """台股回測引擎參數設定。"""

    initial_capital: float = 1_000_000.0
    commission_rate: float = 0.001425
    commission_discount: float = 0.6
    min_commission: float = 20.0
    tax_rate: float = 0.003
    slippage_rate: float = 0.0005
    lot_size: int = 1000
    execution_price: str = "next_open"
    stop_loss_pct: Optional[float] = None      # 固定停損（如 0.10 = 跌破成本 -10% 次日開盤出場）
    trailing_stop_pct: Optional[float] = None  # 移動停利/停損（如 0.12 = 跌破持倉最高收盤 -12% 出場）
    trend_hold_ma: Optional[int] = None        # 趨勢續抱保護（如 20 = 收盤 > MA20 時忽略訊號賣出）

    @classmethod
    def from_yaml(cls) -> "BacktestConfig":
        cfg = get_config("backtest", {})
        sl = cfg.get("stop_loss_pct")
        ts = cfg.get("trailing_stop_pct")
        th = cfg.get("trend_hold_ma")
        return cls(
            initial_capital=float(cfg.get("initial_capital", 1_000_000.0)),
            commission_rate=float(cfg.get("commission_rate", 0.001425)),
            commission_discount=float(cfg.get("commission_discount", 0.6)),
            min_commission=float(cfg.get("min_commission", 20.0)),
            tax_rate=float(cfg.get("tax_rate", 0.003)),
            slippage_rate=float(cfg.get("slippage_rate", 0.0005)),
            lot_size=int(cfg.get("lot_size", 1000)),
            execution_price=str(cfg.get("execution_price", "next_open")),
            stop_loss_pct=float(sl) if sl is not None else None,
            trailing_stop_pct=float(ts) if ts is not None else None,
            trend_hold_ma=int(th) if th is not None else None,
        )


@dataclass
class BacktestResult:
    """回測輸出結果。"""

    strategy_name: str
    equity_curve: pd.DataFrame
    trades: pd.DataFrame
    metrics: Dict[str, float]
    config: BacktestConfig
    has_open_position: bool = False


class TaiwanBacktester:
    """台股單標的現股做多（Long-Only）回測引擎。"""

    def __init__(self, config: Optional[BacktestConfig] = None):
        self.config = config or BacktestConfig.from_yaml()

    def _calc_commission(self, notional: float) -> float:
        if notional <= 0:
            return 0.0
        raw_fee = round(notional * self.config.commission_rate * self.config.commission_discount)
        return float(max(self.config.min_commission, raw_fee))

    def _calc_tax(self, notional: float) -> float:
        if notional <= 0:
            return 0.0
        return float(round(notional * self.config.tax_rate))

    def _max_affordable_shares(self, cash: float, exec_price: float) -> int:
        """計算在扣除買進手續費後，最多可買入的股數（對齊 lot_size）。"""
        if exec_price <= 0 or cash <= self.config.min_commission:
            return 0
        lot = max(self.config.lot_size, 1)
        effective_rate = self.config.commission_rate * self.config.commission_discount
        approx_shares = int((cash / (exec_price * (1.0 + effective_rate))) // lot) * lot

        while approx_shares > 0:
            notional = approx_shares * exec_price
            fee = self._calc_commission(notional)
            if notional + fee <= cash:
                return approx_shares
            approx_shares -= lot
        return 0

    def run(
        self,
        df: pd.DataFrame,
        signals: pd.Series,
        strategy_name: str = "Strategy",
    ) -> BacktestResult:
        """
        執行回測。

        Args:
            df: 含 ['Date', 'Open', 'High', 'Low', 'Close'] 的市場資料（已按 Date 遞增排序）
            signals: 與 df.index 對齊的目標倉位序列（1=做多持倉, 0=空手現金）
            strategy_name: 策略名稱

        Returns:
            BacktestResult
        """
        required = {"Date", "Open", "High", "Low", "Close"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"市場資料缺少必要欄位: {missing}")

        data = df.reset_index(drop=True).copy()
        sig = pd.Series(signals).reindex(df.index).fillna(0).astype(int).reset_index(drop=True)
        sig = (sig > 0).astype(int)

        trend_ma = None
        if self.config.trend_hold_ma is not None and self.config.trend_hold_ma > 1:
            trend_ma = data["Close"].astype(float).rolling(self.config.trend_hold_ma).mean()

        cash = float(self.config.initial_capital)
        shares = 0
        entry_info: Optional[Dict] = None
        peak_close = 0.0
        pending_target: Optional[int] = None
        pending_reason: str = "signal"
        stopped_out_cooldown = False

        equity_records: List[Dict] = []
        trade_records: List[Dict] = []

        n = len(data)
        for i in range(n):
            row = data.iloc[i]
            date = row["Date"]
            open_price = float(row["Open"])
            close_price = float(row["Close"])

            # 1. 在當日開盤執行前一日收盤產生的委託單（杜絕 Look-ahead）
            if pending_target is not None:
                if pending_target == 1 and shares == 0:
                    exec_price = open_price * (1.0 + self.config.slippage_rate)
                    qty = self._max_affordable_shares(cash, exec_price)
                    if qty > 0:
                        notional = qty * exec_price
                        buy_fee = self._calc_commission(notional)
                        cash -= notional + buy_fee
                        shares = qty
                        peak_close = max(exec_price, close_price)
                        entry_info = {
                            "entry_idx": i,
                            "entry_date": date,
                            "entry_price": exec_price,
                            "shares": qty,
                            "buy_fee": buy_fee,
                            "cost_basis": notional + buy_fee,
                        }
                elif pending_target == 0 and shares > 0:
                    exec_price = open_price * (1.0 - self.config.slippage_rate)
                    notional = shares * exec_price
                    sell_fee = self._calc_commission(notional)
                    sell_tax = self._calc_tax(notional)
                    proceeds = notional - sell_fee - sell_tax
                    cash += proceeds

                    if entry_info is not None:
                        gross_pnl = (exec_price - entry_info["entry_price"]) * shares
                        total_fees = entry_info["buy_fee"] + sell_fee + sell_tax
                        net_pnl = proceeds - entry_info["cost_basis"]
                        ret_pct = net_pnl / entry_info["cost_basis"]
                        holding_days = i - entry_info["entry_idx"]
                        trade_records.append(
                            {
                                "entry_date": entry_info["entry_date"],
                                "exit_date": date,
                                "entry_price": entry_info["entry_price"],
                                "exit_price": exec_price,
                                "shares": shares,
                                "gross_pnl": gross_pnl,
                                "fees": total_fees,
                                "net_pnl": net_pnl,
                                "return_pct": ret_pct,
                                "holding_days": holding_days,
                                "exit_reason": pending_reason,
                            }
                        )
                    shares = 0
                    entry_info = None
                    peak_close = 0.0
                    if pending_reason in ("stop_loss", "trailing_stop"):
                        stopped_out_cooldown = True
                pending_target = None
                pending_reason = "signal"

            # 2. 以當日收盤價計算每日市值（Mark-to-Market）並更新持倉最高收盤
            if shares > 0:
                peak_close = max(peak_close, close_price)
            market_value = shares * close_price
            equity = cash + market_value
            equity_records.append(
                {
                    "Date": date,
                    "Close": close_price,
                    "cash": cash,
                    "shares": shares,
                    "position": 1 if shares > 0 else 0,
                    "equity": equity,
                }
            )

            # 3. 收盤後依據風控與訊號決定明日開盤是否換倉
            desired = int(sig.iloc[i])
            if desired == 0:
                # 訊號自然翻空後解除停損冷卻，避免停損隔天又馬上接回
                stopped_out_cooldown = False

            if shares > 0 and entry_info is not None:
                # 優先檢查固定停損與移動停利（嚴格收盤觸發、次日開盤成交）
                hit_sl = (
                    self.config.stop_loss_pct is not None
                    and close_price <= entry_info["entry_price"] * (1.0 - self.config.stop_loss_pct)
                )
                hit_ts = (
                    self.config.trailing_stop_pct is not None
                    and close_price <= peak_close * (1.0 - self.config.trailing_stop_pct)
                )
                if hit_sl:
                    pending_target = 0
                    pending_reason = "stop_loss"
                elif hit_ts:
                    pending_target = 0
                    pending_reason = "trailing_stop"
                elif desired == 0:
                    # 趨勢續抱保護：若收盤仍在均線之上，暫不因機率微降被洗出場
                    hold_by_trend = (
                        trend_ma is not None
                        and pd.notna(trend_ma.iloc[i])
                        and close_price > float(trend_ma.iloc[i])
                    )
                    if not hold_by_trend:
                        pending_target = 0
                        pending_reason = "signal"
            elif shares == 0:
                if desired == 1 and not stopped_out_cooldown:
                    pending_target = 1
                    pending_reason = "signal"

        equity_df = pd.DataFrame(equity_records)
        trades_df = pd.DataFrame(trade_records)
        metrics = compute_metrics(
            equity_curve=equity_df,
            trades=trades_df,
            initial_capital=self.config.initial_capital,
        )

        return BacktestResult(
            strategy_name=strategy_name,
            equity_curve=equity_df,
            trades=trades_df,
            metrics=metrics,
            config=self.config,
            has_open_position=shares > 0,
        )


def format_comparison_table(results: List[BacktestResult]) -> pd.DataFrame:
    """將多個回測結果整理為易讀的比較表。"""
    rows = []
    for res in results:
        m = res.metrics
        rows.append(
            {
                "Strategy": res.strategy_name,
                "Total Return": f"{m['total_return']*100:+.2f}%",
                "CAGR": f"{m['cagr']*100:+.2f}%",
                "Max DD": f"{m['max_drawdown']*100:.2f}%",
                "Sharpe": f"{m['sharpe_ratio']:.2f}",
                "Win Rate": f"{m['win_rate']*100:.1f}%",
                "Profit Factor": f"{m['profit_factor']:.2f}" if np.isfinite(m["profit_factor"]) else "inf",
                "Trades": m["num_trades"],
                "Avg Hold (d)": f"{m['avg_holding_days']:.1f}",
                "Exposure": f"{m['exposure_pct']*100:.1f}%",
                "Fees (TWD)": f"{m['total_fees']:,.0f}",
            }
        )
    return pd.DataFrame(rows)
