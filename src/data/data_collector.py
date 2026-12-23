"""
市場資料收集與對齊模組
Market Data Collector & Calendar-Aligned Multi-Asset Merger

設計原則：
1. 使用 yfinance auto_adjust=True 還原除權息與減資價格（如 2409 友達 2022 現金減資）。
2. 一律以主標的（台股）交易日為主軸，使用 merge_asof 對齊輔助資產，杜絕 outer join 假停盤日。
3. 美股與跨時區資產設定 shift_days=1（allow_exact_matches=False），確保 T 日只能看到嚴格早於 T 日的外部收盤價，杜絕未來函數。
"""
import os
import re
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import yfinance as yf

from ..utils.config_manager import get_config
from ..utils.logger import setup_logger
from .chip_collector import TaiwanChipCollector


def _sanitize_filename(symbol: str) -> str:
    """將股票/指數代碼轉為安全的檔名。"""
    return re.sub(r"[^A-Za-z0-9._-]", "_", symbol)


class MarketDataCollector:
    """單一與多資產市場資料收集器（支援本地 CSV 快取與嚴格時區對齊）。"""

    OHLCV_COLS = ["Open", "High", "Low", "Close", "Volume"]

    def __init__(self, raw_dir: str = "data/raw"):
        self.raw_dir = raw_dir
        os.makedirs(self.raw_dir, exist_ok=True)
        self.logger = setup_logger("MarketDataCollector")

    def download_ohlcv(
        self,
        symbol: str,
        period: str = "10y",
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        auto_adjust: bool = True,
        use_cache: bool = True,
        force_refresh: bool = False,
    ) -> pd.DataFrame:
        """
        下載單一標的還原 OHLCV 資料，並可快取為 CSV。

        Returns:
            欄位為 ['Date', 'Open', 'High', 'Low', 'Close', 'Volume'] 的 DataFrame，
            依 Date 遞增排序且無時區資訊。
        """
        cache_path = os.path.join(self.raw_dir, f"{_sanitize_filename(symbol)}.csv")

        if use_cache and not force_refresh and os.path.exists(cache_path):
            df = pd.read_csv(cache_path, parse_dates=["Date"])
            df = self._clean_ohlcv(df)
            self.logger.info(f"[快取] 載入 {symbol}: {len(df)} 筆 ({df['Date'].min().date()} ~ {df['Date'].max().date()})")
            return df

        self.logger.info(f"[下載] {symbol} (period={period}, start={start_date}, end={end_date})")
        ticker = yf.Ticker(symbol)
        if start_date:
            raw_df = ticker.history(start=start_date, end=end_date, auto_adjust=auto_adjust)
        else:
            raw_df = ticker.history(period=period, auto_adjust=auto_adjust)

        if raw_df is None or raw_df.empty:
            self.logger.warning(f"無法取得 {symbol} 的資料")
            return pd.DataFrame(columns=["Date"] + self.OHLCV_COLS)

        df = raw_df.reset_index()
        date_col = "Date" if "Date" in df.columns else df.columns[0]
        df = df.rename(columns={date_col: "Date"})

        # 移除時區並正規化至當日 00:00:00
        dates = pd.to_datetime(df["Date"])
        if getattr(dates.dt, "tz", None) is not None:
            dates = dates.dt.tz_localize(None)
        df["Date"] = dates.dt.normalize()

        available_cols = [c for c in self.OHLCV_COLS if c in df.columns]
        df = df[["Date"] + available_cols].copy()
        df = self._clean_ohlcv(df)

        if use_cache and not df.empty:
            df.to_csv(cache_path, index=False, encoding="utf-8-sig")
            self.logger.info(f"[保存] {symbol} -> {cache_path} ({len(df)} 筆)")

        return df

    @classmethod
    def _clean_ohlcv(cls, df: pd.DataFrame) -> pd.DataFrame:
        """基本清理：排序、去重、移除無效價格。"""
        if df.empty:
            return df
        df = df.copy()
        df["Date"] = pd.to_datetime(df["Date"]).dt.normalize()
        df = df.drop_duplicates(subset=["Date"], keep="last").sort_values("Date")
        for col in ["Open", "High", "Low", "Close"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        if "Volume" in df.columns:
            df["Volume"] = pd.to_numeric(df["Volume"], errors="coerce").fillna(0.0)
        df = df.dropna(subset=["Open", "High", "Low", "Close"])
        df = df[(df["Close"] > 0) & (df["Open"] > 0)]
        return df.reset_index(drop=True)

    def build_aligned_dataset(
        self,
        target_symbol: str,
        auxiliary_assets: Optional[List[Dict]] = None,
        period: str = "10y",
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        include_chips: bool = True,
        use_cache: bool = True,
        force_refresh: bool = False,
        save_path: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        以主標的交易日為主軸，合併所有輔助資產的收盤價與日報酬率。

        Args:
            target_symbol: 主標的代碼（如 '2409.TW'）
            auxiliary_assets: 輔助資產設定列表，每筆含 symbol, alias, shift_days (0 或 1)
            period: 下載區間
            start_date: 起始日期（優先於 period）
            end_date: 結束日期
            use_cache: 是否使用本地 CSV 快取
            force_refresh: 是否強制重新下載
            save_path: 合併後 CSV 儲存路徑（可選）

        Returns:
            對齊後的 DataFrame，行數與主標的交易日完全一致。
        """
        target_df = self.download_ohlcv(
            symbol=target_symbol,
            period=period,
            start_date=start_date,
            end_date=end_date,
            use_cache=use_cache,
            force_refresh=force_refresh,
        )
        if target_df.empty:
            raise RuntimeError(f"主標的 {target_symbol} 無可用資料")

        merged = target_df.copy()
        merged["ret_1d"] = merged["Close"].pct_change()

        for asset in auxiliary_assets or []:
            sym = asset["symbol"]
            alias = asset.get("alias", _sanitize_filename(sym).lower())
            shift_days = int(asset.get("shift_days", 0))

            aux_df = self.download_ohlcv(
                symbol=sym,
                period=period,
                start_date=start_date,
                end_date=end_date,
                use_cache=use_cache,
                force_refresh=force_refresh,
            )
            if aux_df.empty:
                self.logger.warning(f"跳過無資料的輔助資產: {sym}")
                continue

            aux_feat = aux_df[["Date", "Close"]].copy()
            aux_feat[f"{alias}_ret_1d"] = aux_feat["Close"].pct_change()
            aux_feat = aux_feat.rename(columns={"Close": f"{alias}_close"})
            aux_feat = aux_feat.sort_values("Date").reset_index(drop=True)

            # shift_days == 0: 允許同日對齊 (<= T)
            # shift_days >= 1: 嚴格早於 T (< T)，避免美股/跨時區未來函數
            allow_exact = shift_days == 0
            merged = pd.merge_asof(
                merged.sort_values("Date"),
                aux_feat,
                on="Date",
                direction="backward",
                allow_exact_matches=allow_exact,
            )
            self.logger.info(
                f"[對齊] {sym} ({alias}, shift_days={shift_days}) -> "
                f"有效筆數 {merged[f'{alias}_close'].notna().sum()}/{len(merged)}"
            )

        merged = merged.sort_values("Date").reset_index(drop=True)

        # 合併台股籌碼面（嚴格 left join 於主標的交易日，不增減交易日）
        if include_chips:
            try:
                chip_start = str(merged["Date"].min().date())
                chip_collector = TaiwanChipCollector(raw_dir=self.raw_dir)
                chip_df = chip_collector.download_chip_data(
                    symbol=target_symbol,
                    start_date=chip_start,
                    use_cache=use_cache,
                    force_refresh=force_refresh,
                )
                if not chip_df.empty:
                    merged = pd.merge(merged, chip_df, on="Date", how="left")
                    self.logger.info(
                        f"[對齊] {target_symbol} 籌碼面 -> "
                        f"有效筆數 {merged['foreign_net'].notna().sum()}/{len(merged)}"
                    )
            except Exception as exc:
                self.logger.warning(f"略過 {target_symbol} 籌碼面資料（抓取失敗）: {exc}")

        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            merged.to_csv(save_path, index=False, encoding="utf-8-sig")
            self.logger.info(f"[保存] 對齊資料集已寫入: {save_path} ({merged.shape})")

        return merged


def _symbol_to_peer_alias(symbol: str) -> str:
    clean = re.sub(r"\.(TW|TWO)$", "", symbol.strip().upper())
    clean = re.sub(r"[^A-Za-z0-9]", "", clean).lower()
    return f"peer_{clean}" if clean and clean[0].isdigit() else clean


def resolve_auxiliary_assets(
    target_symbol: str,
    peers: Optional[List[str]] = None,
    sector: Optional[str] = None,
) -> List[Dict]:
    """
    依 target_symbol、手動 peers 或 sector_presets 防呆組裝輔助資產清單：
    1. 自動排除與 target_symbol 相同的代碼（避免自我相關）。
    2. 若 target_symbol 不在指定 sector_presets 內且未手動給 peers，發出明確警告。
    3. 永遠附上 config.yaml 中的通用 macro_assets。
    """
    logger = setup_logger("MarketDataCollector")
    target_norm = target_symbol.strip().upper()
    presets = get_config("sector_presets", {})
    macro_assets = get_config("macro_assets", None)
    if macro_assets is None:
        # 向後相容舊版 auxiliary_assets
        macro_assets = [
            item
            for item in get_config("auxiliary_assets", [])
            if item["symbol"].startswith("^") or item["symbol"].endswith("=X")
        ]

    resolved_peers: List[str] = []
    if peers:
        resolved_peers = list(peers)
    elif sector:
        preset_list = presets.get(sector, [])
        if not preset_list:
            logger.warning(f"找不到類股 preset '{sector}'，將僅使用宏觀資產")
        else:
            if target_norm not in [s.strip().upper() for s in preset_list]:
                logger.warning(
                    f"[換股防呆警告] 目標標的 {target_symbol} 不在 sector='{sector}' 的預設清單 {preset_list} 中！"
                    "若已更換類股，請同步更新 target.sector 或 target.peers。"
                )
            resolved_peers = list(preset_list)

    aux_list: List[Dict] = []
    seen = {target_norm}
    for p in resolved_peers:
        p_norm = p.strip().upper()
        if p_norm in seen:
            continue
        seen.add(p_norm)
        aux_list.append(
            {
                "symbol": p,
                "alias": _symbol_to_peer_alias(p),
                "shift_days": 0,
            }
        )

    for m in macro_assets:
        m_norm = m["symbol"].strip().upper()
        if m_norm in seen:
            continue
        seen.add(m_norm)
        aux_list.append(m)

    return aux_list


def collect_from_config(force_refresh: bool = False) -> pd.DataFrame:
    """依據 config/config.yaml 收集並對齊主標的與輔助資產資料。"""
    target_cfg = get_config("target", {})
    paths_cfg = get_config("paths", {})

    symbol = target_cfg.get("symbol", "2409.TW")
    period = target_cfg.get("period", "10y")
    start_date = target_cfg.get("start_date")
    end_date = target_cfg.get("end_date")
    include_chips = bool(target_cfg.get("include_chips", True))
    peers = target_cfg.get("peers") or None
    sector = target_cfg.get("sector") or None

    aux_cfg = resolve_auxiliary_assets(target_symbol=symbol, peers=peers, sector=sector)

    raw_dir = paths_cfg.get("raw_data", "data/raw")
    processed_dir = paths_cfg.get("processed_data", "data/processed")
    save_path = os.path.join(processed_dir, f"{_sanitize_filename(symbol)}_market.csv")

    collector = MarketDataCollector(raw_dir=raw_dir)
    return collector.build_aligned_dataset(
        target_symbol=symbol,
        auxiliary_assets=aux_cfg,
        period=period,
        start_date=start_date,
        end_date=end_date,
        include_chips=include_chips,
        use_cache=True,
        force_refresh=force_refresh,
        save_path=save_path,
    )
