"""
台股籌碼面資料收集模組（三大法人買賣超 + 融資融券）
Taiwan Stock Chip Flow Collector (Institutional Investors & Margin/Short)

資料來源：FinMind 公開 API（免金鑰可使用，亦可透過環境變數 FINMIND_TOKEN 提升額度）。
單位說明：
- 三大法人買賣超（foreign_net, trust_net, dealer_net, inst_net）：股數
- 融資融券餘額與增減（margin_balance, margin_net, short_balance, short_net）：張數（1 張 = 1000 股）
- 公布時間：台股 T 日盤後公布，早於 T+1 日開盤，對齊 T 日無未來函數。
"""
import json
import os
import re
import urllib.parse
import urllib.request
from typing import Optional

import numpy as np
import pandas as pd

from ..utils.logger import setup_logger


def extract_tw_stock_id(symbol: str) -> Optional[str]:
    """從 '2409.TW' / '8069.TWO' 提取台股代碼；非台股回傳 None。"""
    m = re.match(r"^([0-9A-Za-z]+)\.(TW|TWO)$", symbol.strip().upper())
    return m.group(1) if m else None


class TaiwanChipCollector:
    """抓取並快取台股三大法人買賣超與融資融券日線資料。"""

    API_URL = "https://api.finmindtrade.com/api/v4/data"
    CHIP_COLS = [
        "Date",
        "foreign_net",
        "trust_net",
        "dealer_net",
        "inst_net",
        "margin_balance",
        "margin_net",
        "short_balance",
        "short_net",
    ]

    def __init__(self, raw_dir: str = "data/raw", token: Optional[str] = None):
        self.raw_dir = raw_dir
        self.token = token or os.environ.get("FINMIND_TOKEN")
        os.makedirs(self.raw_dir, exist_ok=True)
        self.logger = setup_logger("TaiwanChipCollector")

    def _fetch_finmind(self, dataset: str, stock_id: str, start_date: str) -> pd.DataFrame:
        params = {
            "dataset": dataset,
            "data_id": stock_id,
            "start_date": start_date,
        }
        if self.token:
            params["token"] = self.token

        url = f"{self.API_URL}?{urllib.parse.urlencode(params)}"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            payload = json.loads(resp.read().decode("utf-8"))

        if payload.get("status") != 200:
            raise RuntimeError(f"FinMind API 錯誤 ({dataset}): {payload.get('msg')}")

        rows = payload.get("data", [])
        return pd.DataFrame(rows) if rows else pd.DataFrame()

    def download_chip_data(
        self,
        symbol: str,
        start_date: str = "2016-01-01",
        use_cache: bool = True,
        force_refresh: bool = False,
    ) -> pd.DataFrame:
        """下載或載入快取的台股籌碼面資料。"""
        stock_id = extract_tw_stock_id(symbol)
        if not stock_id:
            self.logger.info(f"{symbol} 非台股個股格式，略過籌碼面抓取")
            return pd.DataFrame(columns=self.CHIP_COLS)

        cache_path = os.path.join(self.raw_dir, f"chips_{stock_id}.csv")
        if use_cache and not force_refresh and os.path.exists(cache_path):
            df = pd.read_csv(cache_path, parse_dates=["Date"])
            df["Date"] = pd.to_datetime(df["Date"]).dt.normalize()
            self.logger.info(
                f"[快取] 載入 {stock_id} 籌碼面: {len(df)} 筆 "
                f"({df['Date'].min().date()} ~ {df['Date'].max().date()})"
            )
            return df

        self.logger.info(f"[下載] FinMind {stock_id} 籌碼面 (start_date={start_date})")
        inst_raw = self._fetch_finmind(
            "TaiwanStockInstitutionalInvestorsBuySell", stock_id, start_date
        )
        margin_raw = self._fetch_finmind(
            "TaiwanStockMarginPurchaseShortSale", stock_id, start_date
        )

        # 1. 整理三大法人買賣超（依日期彙總）
        if not inst_raw.empty:
            inst_raw["Date"] = pd.to_datetime(inst_raw["date"]).dt.normalize()
            inst_raw["net"] = (
                pd.to_numeric(inst_raw["buy"], errors="coerce").fillna(0.0)
                - pd.to_numeric(inst_raw["sell"], errors="coerce").fillna(0.0)
            )
            pivot = inst_raw.pivot_table(
                index="Date", columns="name", values="net", aggfunc="sum", fill_value=0.0
            )
            inst_df = pd.DataFrame(index=pivot.index)
            inst_df["foreign_net"] = pivot.get("Foreign_Investor", 0.0) + pivot.get(
                "Foreign_Dealer_Self", 0.0
            )
            inst_df["trust_net"] = pivot.get("Investment_Trust", 0.0)
            inst_df["dealer_net"] = pivot.get("Dealer_self", 0.0) + pivot.get(
                "Dealer_Hedging", 0.0
            )
            inst_df["inst_net"] = (
                inst_df["foreign_net"] + inst_df["trust_net"] + inst_df["dealer_net"]
            )
            inst_df = inst_df.reset_index()
        else:
            inst_df = pd.DataFrame(
                columns=["Date", "foreign_net", "trust_net", "dealer_net", "inst_net"]
            )

        # 2. 整理融資融券餘額與單日變化
        if not margin_raw.empty:
            margin_raw["Date"] = pd.to_datetime(margin_raw["date"]).dt.normalize()
            margin_df = pd.DataFrame({"Date": margin_raw["Date"]})
            m_today = pd.to_numeric(margin_raw["MarginPurchaseTodayBalance"], errors="coerce")
            m_yest = pd.to_numeric(margin_raw["MarginPurchaseYesterdayBalance"], errors="coerce")
            s_today = pd.to_numeric(margin_raw["ShortSaleTodayBalance"], errors="coerce")
            s_yest = pd.to_numeric(margin_raw["ShortSaleYesterdayBalance"], errors="coerce")

            margin_df["margin_balance"] = m_today
            margin_df["margin_net"] = m_today - m_yest
            margin_df["short_balance"] = s_today
            margin_df["short_net"] = s_today - s_yest
            margin_df = margin_df.drop_duplicates(subset=["Date"], keep="last")
        else:
            margin_df = pd.DataFrame(
                columns=["Date", "margin_balance", "margin_net", "short_balance", "short_net"]
            )

        # 3. 合併兩張籌碼表
        if inst_df.empty and margin_df.empty:
            self.logger.warning(f"{stock_id} 查無任何籌碼面資料")
            return pd.DataFrame(columns=self.CHIP_COLS)

        merged = pd.merge(inst_df, margin_df, on="Date", how="outer").sort_values("Date")
        merged = merged.reset_index(drop=True)

        if use_cache and not merged.empty:
            merged.to_csv(cache_path, index=False, encoding="utf-8-sig")
            self.logger.info(f"[保存] {stock_id} 籌碼面 -> {cache_path} ({len(merged)} 筆)")

        return merged
