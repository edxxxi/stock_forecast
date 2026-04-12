"""
基礎模型類別
Base Model Class
"""
import os
import json
import numpy as np
import pandas as pd
from typing import Dict, Tuple, Optional
from sklearn.preprocessing import MinMaxScaler
from ..utils.logger import setup_logger


class BaseModel:
    """深度學習模型基類"""
    
    def __init__(self, model_name: str = "base_model", stock_code: str = "2330"):
        """
        初始化基礎模型
        
        Args:
            model_name: 模型名稱
            stock_code: 股票代碼
        """
        self.model_name = model_name
        self.stock_code = stock_code
        self.logger = setup_logger(model_name)
        self.model = None
        self.history = None
        self.scaler = MinMaxScaler()
        
    def load_data(self, data_dir: str) -> Dict:
        """
        載入訓練數據
        
        Args:
            data_dir: 數據目錄路徑
            
        Returns:
            包含訓練、驗證、測試數據的字典
        """
        self.logger.info(f"載入數據: {data_dir}")
        
        data = {}
        for split in ['train', 'val', 'test']:
            X_path = os.path.join(data_dir, f'X_{split}.npy')
            y_path = os.path.join(data_dir, f'y_{split}.npy')
            
            if os.path.exists(X_path) and os.path.exists(y_path):
                data[f'X_{split}'] = np.load(X_path)
                data[f'y_{split}'] = np.load(y_path)
                self.logger.info(f"  X_{split}: {data[f'X_{split}'].shape}")
                self.logger.info(f"  y_{split}: {data[f'y_{split}'].shape}")
            else:
                raise FileNotFoundError(f"數據文件不存在: {X_path} 或 {y_path}")
        
        # 載入配置
        config_path = os.path.join(data_dir, 'dataset_config.json')
        if os.path.exists(config_path):
            with open(config_path, 'r') as f:
                data['config'] = json.load(f)
        
        return data
    
    def prepare_callbacks(self, save_dir: str):
        """
        準備訓練回調函數
        
        Args:
            save_dir: 模型保存目錄
            
        Returns:
            回調函數列表
        """
        from tensorflow.keras.callbacks import (
            EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
        )

        save_dir = os.path.normpath(save_dir)

        if os.path.exists(save_dir) and not os.path.isdir(save_dir):
            raise NotADirectoryError(
                f"模型保存路徑不是目錄: {save_dir}。"
                "請刪除同名檔案後重試，例如 PowerShell: "
                f"Remove-Item \"{save_dir}\" -Force"
            )

        os.makedirs(save_dir, exist_ok=True)
        
        callbacks = [
            EarlyStopping(
                monitor='val_loss',
                patience=20,
                restore_best_weights=True,
                verbose=1
            ),
            ModelCheckpoint(
                os.path.join(save_dir, f'{self.model_name}_best.h5'),
                monitor='val_loss',
                save_best_only=True,
                verbose=0
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=10,
                min_lr=1e-6,
                verbose=1
            )
        ]
        
        return callbacks
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray,
              X_val: np.ndarray, y_val: np.ndarray,
              epochs: int = 100, batch_size: int = 32,
              save_dir: str = None):
        """
        訓練模型（應由子類覆蓋）
        
        Args:
            X_train: 訓練輸入
            y_train: 訓練目標
            X_val: 驗證輸入
            y_val: 驗證目標
            epochs: 訓練周期
            batch_size: 批次大小
            save_dir: 模型保存目錄
        """
        raise NotImplementedError("子類必須實現 train 方法")
    
    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict:
        """
        評估模型
        
        Args:
            X_test: 測試輸入
            y_test: 測試目標
            
        Returns:
            評估指標字典
        """
        if self.model is None:
            raise ValueError("模型未訓練，請先訓練模型")
        
        metrics = self.model.evaluate(X_test, y_test, verbose=0)
        
        if isinstance(metrics, list):
            result = {
                'loss': metrics[0],
                'accuracy': metrics[1] if len(metrics) > 1 else None,
            }
        else:
            result = {'loss': metrics}
        
        self.logger.info(f"測試結果: {result}")
        return result
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        進行預測
        
        Args:
            X: 輸入數據
            
        Returns:
            預測結果
        """
        if self.model is None:
            raise ValueError("模型未訓練，請先訓練模型")
        
        return self.model.predict(X, verbose=0)
    
    def save(self, filepath: str):
        """
        保存模型
        
        Args:
            filepath: 保存路徑
        """
        if self.model is None:
            raise ValueError("沒有模型可以保存")
        
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        self.model.save(filepath)
        self.logger.info(f"模型已保存: {filepath}")
    
    def load(self, filepath: str):
        """
        載入模型
        
        Args:
            filepath: 模型路徑
        """
        from tensorflow.keras.models import load_model
        
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"模型文件不存在: {filepath}")
        
        self.model = load_model(filepath)
        self.logger.info(f"模型已載入: {filepath}")
