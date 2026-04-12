"""
多資產資料收集器 - 支援多支股票 + 外部指數
Multi-Asset Data Collector - Supports Multiple Stocks + External Indices
"""
import os
import pandas as pd
from typing import Optional, List, Dict
from datetime import datetime, timedelta
from ..utils.logger import setup_logger
from .data_collector import StockDataCollector


class MultiAssetCollector:
    """多資產資料收集與整合"""
    
    def __init__(self, save_dir: str = "data/raw"):
        """
        初始化多資產收集器
        
        Args:
            save_dir: 資料儲存目錄
        """
        self.collector = StockDataCollector(save_dir)
        self.logger = setup_logger("MultiAssetCollector")
        self.save_dir = save_dir
    
    def collect_stocks_and_indices(
        self,
        stock_codes: List[str],
        index_codes: List[str],
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        period: str = "5y"
    ) -> Dict[str, pd.DataFrame]:
        """
        收集多支股票和指數資料
        
        Args:
            stock_codes: 股票代碼列表 (例如: ['2330', '2337'])
            index_codes: 指數代碼列表 (例如: ['TSM', '^DJI', '^SOX'])
            start_date: 開始日期
            end_date: 結束日期
            period: 時間範圍
            
        Returns:
            字典，包含各資產的 DataFrame
        """
        results = {}
        
        self.logger.info(f"開始收集 {len(stock_codes)} 支股票 + {len(index_codes)} 個指數")
        
        # 下載股票資料
        for stock_code in stock_codes:
            self.logger.info(f"[股票] 下載 {stock_code}")
            df = self.collector.download_stock_data(
                stock_code=stock_code,
                start_date=start_date,
                end_date=end_date,
                period=period
            )
            
            if not df.empty:
                results[f"stock_{stock_code}"] = df
                self.collector.save_stock_data(df, stock_code)
                self.logger.info(f"✓ {stock_code} 已保存")
            else:
                self.logger.warning(f"✗ {stock_code} 無資料")
        
        # 下載指數資料
        for index_code in index_codes:
            self.logger.info(f"[指數] 下載 {index_code}")
            df = self.collector.download_index_data(
                index_code=index_code,
                start_date=start_date,
                end_date=end_date,
                period=period
            )
            
            if not df.empty:
                results[f"index_{index_code}"] = df
                self.logger.info(f"✓ {index_code} 已保存")
            else:
                self.logger.warning(f"✗ {index_code} 無資料")
        
        self.logger.info(f"資料收集完成: {len(results)} 個資產")
        return results
    
    def merge_all_assets(
        self,
        assets_dict: Dict[str, pd.DataFrame],
        primary_stock: str = "2330"
    ) -> pd.DataFrame:
        """
        將所有資產資料合併（基於日期）
        
        Args:
            assets_dict: 資產字典
            primary_stock: 主股票代碼（用作主表）
            
        Returns:
            合併後的 DataFrame
        """
        self.logger.info(f"開始合併資料，主股票: {primary_stock}")
        
        # 取主股票資料作為基礎
        primary_key = f"stock_{primary_stock}"
        if primary_key not in assets_dict:
            self.logger.error(f"主股票 {primary_stock} 不在資料中")
            return pd.DataFrame()
        
        merged_df = assets_dict[primary_key].copy()
        merged_df['Date'] = pd.to_datetime(merged_df['Date'])
        merged_df = merged_df.set_index('Date').sort_index()
        
        self.logger.info(f"基礎表: {primary_stock} ({len(merged_df)} 筆)")
        
        # 合併其他股票
        for key, df in assets_dict.items():
            if key == primary_key:
                continue
            
            df_copy = df.copy()
            df_copy['Date'] = pd.to_datetime(df_copy['Date'])
            
            if 'Stock_Code' in df_copy.columns:
                # 其他股票
                stock_code = df_copy['Stock_Code'].iloc[0]
                df_copy = df_copy.set_index('Date').sort_index()
                
                # 重新命名欄位，避免衝突
                rename_map = {
                    'Open': f'{stock_code}_Open',
                    'High': f'{stock_code}_High',
                    'Low': f'{stock_code}_Low',
                    'Close': f'{stock_code}_Close',
                    'Volume': f'{stock_code}_Volume'
                }
                df_copy = df_copy.rename(columns=rename_map)
                df_copy = df_copy.drop(['Stock_Code'], axis=1, errors='ignore')
                
                merged_df = merged_df.join(df_copy, how='outer')
                self.logger.info(f"  ✓ 合併股票 {stock_code} ({len(df_copy)} 筆)")
            
            elif 'Index_Code' in df_copy.columns:
                # 指數資料
                index_code = df_copy['Index_Code'].iloc[0]
                df_copy = df_copy.set_index('Date').sort_index()
                df_copy = df_copy.drop(['Index_Code'], axis=1, errors='ignore')
                
                merged_df = merged_df.join(df_copy, how='outer')
                self.logger.info(f"  ✓ 合併指數 {index_code} ({len(df_copy)} 筆)")
        
        # 向前填充缺失值（指數可能不在交易日）
        merged_df = merged_df.fillna(method='ffill')
        
        # 移除所有 NaN 列
        merged_df = merged_df.dropna()
        
        self.logger.info(f"合併完成: {len(merged_df)} 筆共同日期")
        
        # 重置索引
        merged_df = merged_df.reset_index()
        
        return merged_df


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="收集多支股票和指數資料")
    parser.add_argument(
        "--stocks",
        nargs='+',
        default=['2330', '2337'],
        help="股票代碼列表"
    )
    parser.add_argument(
        "--indices",
        nargs='+',
        default=['TSM', '^DJI', '^SOX'],
        help="指數代碼列表"
    )
    parser.add_argument(
        "--period",
        type=str,
        default="5y",
        help="時間範圍"
    )
    
    args = parser.parse_args()
    
    collector = MultiAssetCollector()
    
    assets = collector.collect_stocks_and_indices(
        stock_codes=args.stocks,
        index_codes=args.indices,
        period=args.period
    )
    
    merged = collector.merge_all_assets(assets, primary_stock=args.stocks[0])
    
    output_path = "data/raw/merged_assets.csv"
    merged.to_csv(output_path, index=False, encoding='utf-8-sig')
    print(f"\n✓ 合併資料已保存: {output_path}")
    print(f"  形狀: {merged.shape}")
    print(f"\n欄位:\n{merged.columns.tolist()}")
