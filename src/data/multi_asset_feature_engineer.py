"""
多資產特徵工程器 - 支援分類目標
Multi-Asset Feature Engineer - Classification Support
"""
import os
import pandas as pd
import numpy as np
from typing import Optional, Tuple
from ta.trend import SMAIndicator, EMAIndicator, MACD
from ta.momentum import RSIIndicator
from ta.volatility import BollingerBands
from ..utils.logger import setup_logger
from ..utils.config_manager import get_config


class MultiAssetFeatureEngineer:
    """多資產特徵工程與分類標籤生成"""
    
    def __init__(self, primary_stock: str = "2330"):
        """
        初始化特徵工程器
        
        Args:
            primary_stock: 主股票代碼（用於生成預測標籤）
        """
        self.primary_stock = primary_stock
        self.logger = setup_logger("MultiAssetFeatureEngineer")
    
    def create_classification_target(
        self,
        df: pd.DataFrame,
        stock_code: str = "2330",
        price_column: str = "Close"
    ) -> np.ndarray:
        """
        建立分類標籤：隔天收盤 > 今天收盤 = 1（漲），否則 = 0（跌）
        
        Args:
            df: 包含價格資料的 DataFrame
            stock_code: 股票代碼
            price_column: 價格欄位名稱
            
        Returns:
            標籤陣列 (1=漲, 0=跌)
        """
        close_prices = df[price_column].values
        
        # 計算隔天價格
        next_close = np.roll(close_prices, -1)
        
        # 排除最後一行（沒有隔天價格）
        labels = (next_close[:-1] > close_prices[:-1]).astype(int)
        
        self.logger.info(
            f"分類標籤生成完成: {np.sum(labels)} 筆漲, "
            f"{len(labels) - np.sum(labels)} 筆跌"
        )
        
        return labels
    
    def engineer_multi_asset_features(
        self,
        merged_df: pd.DataFrame,
        primary_stock: str = "2330",
        external_indices: Optional[list] = None
    ) -> Tuple[pd.DataFrame, np.ndarray]:
        """
        為多資產生成技術指標特徵 + 分類標籤
        
        Args:
            merged_df: 合併後的多資產 DataFrame
            primary_stock: 主股票代碼
            external_indices: 外部指數代碼列表
            
        Returns:
            (特徵 DataFrame, 分類標籤)
        """
        if external_indices is None:
            external_indices = ['TSM', '^DJI', '^SOX']
        
        self.logger.info(f"開始生成多資產特徵，主股票: {primary_stock}")
        
        features_df = merged_df[['Date']].copy()
        
        # 主股票的技術指標
        self.logger.info(f"  計算 {primary_stock} 技術指標...")
        
        close_series = pd.Series(merged_df['Close'].values)
        
        # MA
        for period in [5, 10, 20, 60]:
            ma = SMAIndicator(close=close_series, window=period).sma_indicator()
            features_df[f'{primary_stock}_MA{period}'] = ma.values
        
        # EMA
        for period in [12, 26]:
            ema = EMAIndicator(close=close_series, window=period).ema_indicator()
            features_df[f'{primary_stock}_EMA{period}'] = ema.values
        
        # RSI
        rsi = RSIIndicator(close=close_series, window=14).rsi()
        features_df[f'{primary_stock}_RSI'] = rsi.values
        
        # MACD
        macd = MACD(close=close_series, window_fast=12, window_slow=26, window_sign=9)
        features_df[f'{primary_stock}_MACD'] = macd.macd().values
        features_df[f'{primary_stock}_Signal'] = macd.macd_signal().values
        
        # 布林通道
        bb = BollingerBands(close=close_series, window=20, window_dev=2)
        features_df[f'{primary_stock}_BB_Upper'] = bb.bollinger_hband().values
        features_df[f'{primary_stock}_BB_Middle'] = bb.bollinger_mavg().values
        features_df[f'{primary_stock}_BB_Lower'] = bb.bollinger_lband().values
        
        # 加入外部指數（直接使用收盤價作為特徵）
        self.logger.info("  加入外部指數特徵...")
        for index_code in external_indices:
            index_col = f'{index_code}_Close'
            if index_col in merged_df.columns:
                # 計算指數報酬率（變化百分比）
                index_close = merged_df[index_col].values
                index_returns = np.diff(index_close) / index_close[:-1] * 100
                index_returns = np.insert(index_returns, 0, 0)  # 首行為 0
                
                features_df[f'{index_code}_Returns'] = index_returns
                self.logger.info(f"    ✓ {index_code} 報酬率已加入")
        
        # 加入其他股票的收盤價變化
        self.logger.info("  加入其他股票特徵...")
        for col in merged_df.columns:
            if col.startswith('2337_Close'):
                other_stock = col.split('_')[0]
                other_close = merged_df[col].values
                other_returns = np.diff(other_close) / other_close[:-1] * 100
                other_returns = np.insert(other_returns, 0, 0)
                
                features_df[f'{other_stock}_Returns'] = other_returns
                self.logger.info(f"    ✓ {other_stock} 報酬率已加入")
        
        # 移除包含 NaN 的列
        features_df = features_df.dropna()
        
        self.logger.info(f"特徵工程完成: {features_df.shape[0]} 筆, {features_df.shape[1]-1} 個特徵")
        
        # 建立分類標籤
        self.logger.info("建立分類標籤...")
        labels = self.create_classification_target(
            merged_df,
            stock_code=primary_stock,
            price_column='Close'
        )
        
        # 標籤長度應與特徵對齊（去掉最後一筆）
        labels = labels[:len(features_df)]
        
        return features_df, labels


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="多資產特徵工程")
    parser.add_argument("--input", type=str, default="data/raw/merged_assets.csv")
    parser.add_argument("--output", type=str, default="data/features/multi_asset_features.csv")
    parser.add_argument("--primary", type=str, default="2330")
    
    args = parser.parse_args()
    
    # 載入合併資料
    merged_df = pd.read_csv(args.input)
    
    # 進行特徵工程
    engineer = MultiAssetFeatureEngineer(primary_stock=args.primary)
    features_df, labels = engineer.engineer_multi_asset_features(merged_df, args.primary)
    
    # 加入標籤
    features_df['Target'] = labels
    
    # 保存
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    features_df.to_csv(args.output, index=False, encoding='utf-8-sig')
    
    print(f"\n✓ 特徵資料已保存: {args.output}")
    print(f"  形狀: {features_df.shape}")
    print(f"\n標籤分佈:")
    print(f"  漲: {np.sum(labels)} ({np.sum(labels)/len(labels)*100:.1f}%)")
    print(f"  跌: {len(labels) - np.sum(labels)} ({(1-np.sum(labels)/len(labels))*100:.1f}%)")
    print(f"\n欄位:\n{features_df.columns.tolist()}")

