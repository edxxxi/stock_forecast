"""
分類資料集準備模組
Classification Dataset Preparation Module
"""
import os
import numpy as np
import pandas as pd
from typing import Tuple, Optional
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from ..utils.logger import setup_logger
from ..utils.config_manager import get_config


class ClassificationDataset:
    """分類問題資料集生成器"""
    
    def __init__(
        self,
        sequence_length: int = 90,
        train_split: float = 0.7,
        val_split: float = 0.15,
        test_split: float = 0.15
    ):
        """
        初始化分類資料集生成器
        
        Args:
            sequence_length: 輸入序列長度
            train_split: 訓練集比例
            val_split: 驗證集比例
            test_split: 測試集比例
        """
        self.sequence_length = sequence_length
        self.train_split = train_split
        self.val_split = val_split
        self.test_split = test_split
        
        self.logger = setup_logger("ClassificationDataset")
        self.scaler = StandardScaler()  # 用 StandardScaler 更適合分類
        
        self.logger.info(
            f"分類資料集生成器初始化: 序列長度={sequence_length}, "
            f"分割={train_split}/{val_split}/{test_split}"
        )
    
    def load_features(self, filepath: str) -> pd.DataFrame:
        """
        載入特徵資料
        
        Args:
            filepath: 特徵檔案路徑
            
        Returns:
            DataFrame
        """
        try:
            df = pd.read_csv(filepath, encoding='utf-8-sig')
            self.logger.info(f"載入特徵資料: {filepath}, 共 {len(df)} 筆")
            return df
        except Exception as e:
            self.logger.error(f"載入特徵資料失敗: {str(e)}")
            return pd.DataFrame()
    
    def prepare_dataset(
        self,
        filepath: str,
        target_column: str = 'Target',
        drop_columns: Optional[list] = None,
        save_dir: str = None
    ) -> bool:
        """
        準備分類資料集
        
        Args:
            filepath: 特徵檔案路徑
            target_column: 目標欄位名稱
            drop_columns: 要排除的欄位
            save_dir: 保存目錄
            
        Returns:
            是否成功準備
        """
        # 載入資料
        df = self.load_features(filepath)
        if df.empty:
            return False
        
        # 移除非特徵欄位
        if drop_columns is None:
            drop_columns = ['Date']
        
        # 提取目標
        if target_column not in df.columns:
            self.logger.error(f"目標欄位 {target_column} 不存在")
            return False
        
        y = df[target_column].values
        
        # 準備特徵
        X_df = df.drop(columns=drop_columns + [target_column], errors='ignore')
        
        self.logger.info(f"特徵維度: {X_df.shape[1]}")
        self.logger.info(f"目標分佈: 正類={np.sum(y)}, 負類={len(y)-np.sum(y)}")
        
        # 正規化特徵
        X = self.scaler.fit_transform(X_df.values)
        
        # 建立序列
        X_seq = []
        y_seq = []
        
        for i in range(len(X) - self.sequence_length):
            X_seq.append(X[i:i+self.sequence_length])
            y_seq.append(y[i+self.sequence_length])
        
        X_seq = np.array(X_seq)
        y_seq = np.array(y_seq)
        
        self.logger.info(f"序列化完成: 樣本數={len(X_seq)}, 序列長度={self.sequence_length}")
        
        # 分割資料
        n_train = int(len(X_seq) * self.train_split)
        n_val = int(len(X_seq) * self.val_split)
        
        X_train = X_seq[:n_train]
        y_train = y_seq[:n_train]
        
        X_val = X_seq[n_train:n_train+n_val]
        y_val = y_seq[n_train:n_train+n_val]
        
        X_test = X_seq[n_train+n_val:]
        y_test = y_seq[n_train+n_val:]
        
        self.logger.info(f"訓練集: {X_train.shape}")
        self.logger.info(f"驗證集: {X_val.shape}")
        self.logger.info(f"測試集: {X_test.shape}")
        
        # 保存
        if save_dir is None:
            save_dir = "data/processed/classification"
        
        os.makedirs(save_dir, exist_ok=True)
        
        np.save(os.path.join(save_dir, 'X_train.npy'), X_train)
        np.save(os.path.join(save_dir, 'y_train.npy'), y_train)
        np.save(os.path.join(save_dir, 'X_val.npy'), X_val)
        np.save(os.path.join(save_dir, 'y_val.npy'), y_val)
        np.save(os.path.join(save_dir, 'X_test.npy'), X_test)
        np.save(os.path.join(save_dir, 'y_test.npy'), y_test)
        
        # 保存 scaler
        import joblib
        joblib.dump(self.scaler, os.path.join(save_dir, 'scaler.pkl'))
        
        self.logger.info(f"資料集已保存到: {save_dir}")
        
        return True


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="準備分類資料集")
    parser.add_argument("--input", type=str, default="data/features/multi_asset_features.csv")
    parser.add_argument("--output", type=str, default="data/processed/classification")
    parser.add_argument("--sequence-length", type=int, default=90)
    
    args = parser.parse_args()
    
    dataset_gen = ClassificationDataset(sequence_length=args.sequence_length)
    success = dataset_gen.prepare_dataset(args.input, save_dir=args.output)
    
    if success:
        print(f"\n✓ 分類資料集準備完成")
        print(f"  保存位置: {args.output}")
    else:
        print("✗ 資料集準備失敗")
