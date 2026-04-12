"""
技術指標計算模組 (使用 ta 庫)
Technical Indicators Module (using ta library)
"""
import os
import pandas as pd
import numpy as np
from ta.trend import SMAIndicator, EMAIndicator, MACD
from ta.momentum import RSIIndicator, StochasticOscillator
from ta.volatility import BollingerBands
from ta.volume import OnBalanceVolumeIndicator
from typing import Optional, List
from ..utils.logger import setup_logger
from ..utils.config_manager import get_config


class TechnicalIndicators:
    """技術指標計算器"""
    
    def __init__(self, config: Optional[dict] = None):
        """
        初始化技術指標計算器
        
        Args:
            config: 技術指標配置字典
        """
        self.logger = setup_logger("TechnicalIndicators")
        
        # 載入配置
        if config is None:
            config = get_config('technical_indicators', {})
        
        self.config = config
        self.logger.info("技術指標計算器初始化完成")
    
    def add_moving_averages(
        self,
        df: pd.DataFrame,
        price_column: str = "Close",
        periods: Optional[List[int]] = None
    ) -> pd.DataFrame:
        """
        添加移動平均線 (MA)
        
        Args:
            df: DataFrame
            price_column: 價格欄位
            periods: MA 週期列表
            
        Returns:
            添加 MA 欄位的 DataFrame
        """
        df = df.copy()
        
        if periods is None:
            periods = self.config.get('ma_periods', [5, 10, 20, 60])
        
        for period in periods:
            column_name = f'MA_{period}'
            indicator = SMAIndicator(close=df[price_column], window=period)
            df[column_name] = indicator.sma_indicator()
            self.logger.info(f"已添加 {column_name}")
        
        return df
    
    def add_exponential_moving_averages(
        self,
        df: pd.DataFrame,
        price_column: str = "Close",
        periods: Optional[List[int]] = None
    ) -> pd.DataFrame:
        """
        添加指數移動平均線 (EMA)
        
        Args:
            df: DataFrame
            price_column: 價格欄位
            periods: EMA 週期列表
            
        Returns:
            添加 EMA 欄位的 DataFrame
        """
        df = df.copy()
        
        if periods is None:
            periods = self.config.get('ema_periods', [12, 26])
        
        for period in periods:
            column_name = f'EMA_{period}'
            indicator = EMAIndicator(close=df[price_column], window=period)
            df[column_name] = indicator.ema_indicator()
            self.logger.info(f"已添加 {column_name}")
        
        return df
    
    def add_rsi(
        self,
        df: pd.DataFrame,
        price_column: str = "Close",
        period: Optional[int] = None
    ) -> pd.DataFrame:
        """
        添加相對強弱指標 (RSI)
        
        Args:
            df: DataFrame
            price_column: 價格欄位
            period: RSI 週期
            
        Returns:
            添加 RSI 欄位的 DataFrame
        """
        df = df.copy()
        
        if period is None:
            period = self.config.get('rsi_period', 14)
        
        # 計算 RSI
        indicator = RSIIndicator(close=df[price_column], window=period)
        df['RSI'] = indicator.rsi()
        
        self.logger.info(f"已添加 RSI (週期: {period})")
        
        return df
    
    def add_macd(
        self,
        df: pd.DataFrame,
        price_column: str = "Close",
        fast_period: Optional[int] = None,
        slow_period: Optional[int] = None,
        signal_period: Optional[int] = None
    ) -> pd.DataFrame:
        """
        添加 MACD 指標
        
        Args:
            df: DataFrame
            price_column: 價格欄位
            fast_period: 快速 EMA 週期
            slow_period: 慢速 EMA 週期
            signal_period: 訊號線週期
            
        Returns:
            添加 MACD 欄位的 DataFrame
        """
        df = df.copy()
        
        macd_config = self.config.get('macd', {})
        
        if fast_period is None:
            fast_period = macd_config.get('fast_period', 12)
        if slow_period is None:
            slow_period = macd_config.get('slow_period', 26)
        if signal_period is None:
            signal_period = macd_config.get('signal_period', 9)
        
        # 計算 MACD
        indicator = MACD(
            close=df[price_column],
            window_fast=fast_period,
            window_slow=slow_period,
            window_sign=signal_period
        )
        
        df['MACD'] = indicator.macd()
        df['MACD_Signal'] = indicator.macd_signal()
        df['MACD_Hist'] = indicator.macd_diff()
        
        self.logger.info(f"已添加 MACD (快速: {fast_period}, 慢速: {slow_period}, 訊號: {signal_period})")
        
        return df
    
    def add_bollinger_bands(
        self,
        df: pd.DataFrame,
        price_column: str = "Close",
        period: Optional[int] = None,
        std: Optional[float] = None
    ) -> pd.DataFrame:
        """
        添加布林通道 (Bollinger Bands)
        
        Args:
            df: DataFrame
            price_column: 價格欄位
            period: MA 週期
            std: 標準差倍數
            
        Returns:
            添加布林通道欄位的 DataFrame
        """
        df = df.copy()
        
        bb_config = self.config.get('bollinger_bands', {})
        
        if period is None:
            period = bb_config.get('period', 20)
        if std is None:
            std = bb_config.get('std', 2)
        
        # 計算布林通道
        indicator = BollingerBands(
            close=df[price_column],
            window=period,
            window_dev=std
        )
        
        df['BB_Upper'] = indicator.bollinger_hband()
        df['BB_Middle'] = indicator.bollinger_mavg()
        df['BB_Lower'] = indicator.bollinger_lband()
        df['BB_Width'] = indicator.bollinger_wband()
        
        self.logger.info(f"已添加布林通道 (週期: {period}, 標準差: {std})")
        
        return df
    
    def add_stochastic(
        self,
        df: pd.DataFrame,
        high_column: str = "High",
        low_column: str = "Low",
        close_column: str = "Close",
        k_period: Optional[int] = None,
        d_period: Optional[int] = None
    ) -> pd.DataFrame:
        """
        添加 KD 指標 (Stochastic Oscillator)
        
        Args:
            df: DataFrame
            high_column: 最高價欄位
            low_column: 最低價欄位
            close_column: 收盤價欄位
            k_period: K 值週期
            d_period: D 值週期
            
        Returns:
            添加 KD 欄位的 DataFrame
        """
        df = df.copy()
        
        kd_config = self.config.get('kd', {})
        
        if k_period is None:
            k_period = kd_config.get('k_period', 9)
        if d_period is None:
            d_period = kd_config.get('d_period', 3)
        
        # 計算 KD
        indicator = StochasticOscillator(
            high=df[high_column],
            low=df[low_column],
            close=df[close_column],
            window=k_period,
            smooth_window=d_period
        )
        
        df['K'] = indicator.stoch()
        df['D'] = indicator.stoch_signal()
        
        self.logger.info(f"已添加 KD 指標 (K: {k_period}, D: {d_period})")
        
        return df
    
    def add_volume_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        添加成交量相關指標
        
        Args:
            df: DataFrame
            
        Returns:
            添加成交量指標的 DataFrame
        """
        df = df.copy()
        
        if 'Volume' not in df.columns:
            self.logger.warning("缺少 Volume 欄位，跳過成交量指標")
            return df
        
        # 成交量移動平均
        df['Volume_MA_5'] = df['Volume'].rolling(window=5).mean()
        df['Volume_MA_20'] = df['Volume'].rolling(window=20).mean()
        
        # 成交量比率
        df['Volume_Ratio'] = df['Volume'] / df['Volume_MA_20']
        
        # OBV (On Balance Volume)
        indicator = OnBalanceVolumeIndicator(close=df['Close'], volume=df['Volume'])
        df['OBV'] = indicator.on_balance_volume()
        
        self.logger.info("已添加成交量指標")
        
        return df
    
    def add_all_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        添加所有技術指標
        
        Args:
            df: DataFrame
            
        Returns:
            添加所有技術指標的 DataFrame
        """
        self.logger.info("開始計算所有技術指標")
        
        df = self.add_moving_averages(df)
        df = self.add_exponential_moving_averages(df)
        df = self.add_rsi(df)
        df = self.add_macd(df)
        df = self.add_bollinger_bands(df)
        df = self.add_stochastic(df)
        df = self.add_volume_indicators(df)
        
        self.logger.info(f"所有技術指標計算完成，共 {len(df.columns)} 個欄位")
        
        return df
    
    def save_features(
        self,
        df: pd.DataFrame,
        stock_code: str,
        output_dir: str = "data/features"
    ) -> str:
        """
        儲存特徵資料
        
        Args:
            df: DataFrame
            stock_code: 股票代碼
            output_dir: 輸出目錄
            
        Returns:
            儲存的檔案路徑
        """
        os.makedirs(output_dir, exist_ok=True)
        
        filename = f"{stock_code}_features.csv"
        filepath = os.path.join(output_dir, filename)
        
        df.to_csv(filepath, index=False, encoding='utf-8-sig')
        
        self.logger.info(f"特徵資料已儲存至: {filepath}")
        
        return filepath


def main():
    """測試技術指標計算"""
    import sys
    sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
    
    from src.data.data_collector import StockDataCollector
    
    # 收集測試資料
    collector = StockDataCollector()
    df = collector.download_stock_data("2330", period="1y")
    
    if not df.empty:
        print(f"資料筆數: {len(df)}")
        print("\n原始資料:")
        print(df.head())
        
        # 計算技術指標
        indicators = TechnicalIndicators()
        df_with_features = indicators.add_all_indicators(df)
        
        print(f"\n添加技術指標後的欄位數: {len(df_with_features.columns)}")
        print("\n欄位列表:")
        print(df_with_features.columns.tolist())
        
        print("\n前 5 筆資料:")
        print(df_with_features.head())
        
        # 儲存特徵
        indicators.save_features(df_with_features, "2330")


if __name__ == "__main__":
    main()
