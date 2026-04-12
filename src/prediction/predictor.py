"""
預測模組
Prediction Module
基於訓練好的模型進行股價預測
"""
import os
import numpy as np
from typing import Dict, Tuple
import tensorflow as tf
from ..utils.logger import setup_logger


class StockPredictor:
    """股票預測工具"""
    
    def __init__(self, model, scaler=None, stock_code: str = "2330"):
        """
        初始化預測工具
        
        Args:
            model: 訓練好的 Keras 模型
            scaler: 數據縮放器（用於逆轉換）
            stock_code: 股票代碼
        """
        self.model = model
        self.scaler = scaler
        self.stock_code = stock_code
        self.logger = setup_logger("StockPredictor")
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        進行預測
        
        Args:
            X: 輸入數據 (samples, sequence_length, n_features)
            
        Returns:
            預測結果 (samples, prediction_days)
        """
        self.logger.info(f"進行預測: 輸入形狀={X.shape}")
        
        predictions = self.model.predict(X, verbose=0)
        
        self.logger.info(f"預測完成: 輸出形狀={predictions.shape}")
        
        return predictions
    
    def predict_next_days(
        self,
        X_last: np.ndarray,
        days: int = 30
    ) -> np.ndarray:
        """
        預測未來 N 天的股價
        
        Args:
            X_last: 最後的輸入序列 (sequence_length, n_features)
            days: 預測天數（默認為訓練時配置的預測天數）
            
        Returns:
            未來 N 天的預測收盤價
        """
        # 添加 batch 維度
        X_input = np.expand_dims(X_last, axis=0)
        
        # 進行預測
        predictions = self.predict(X_input)
        
        # 移除 batch 維度
        return predictions[0][:days]
    
    def predict_with_confidence(
        self,
        X: np.ndarray,
        num_iterations: int = 10
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        通過多次預測估計置信度
        
        Args:
            X: 輸入數據
            num_iterations: 預測次數
            
        Returns:
            平均預測和標準差
        """
        self.logger.info(
            f"計算置信度: 迭代次數={num_iterations}"
        )
        
        if num_iterations < 2:
            raise ValueError("num_iterations 必須大於等於 2")

        X_tensor = tf.convert_to_tensor(X, dtype=tf.float32)

        predictions_list = []
        for _ in range(num_iterations):
            # 啟用 Dropout 以估計預測不確定性（MC Dropout）
            pred = self.model(X_tensor, training=True).numpy()
            predictions_list.append(pred)
        
        predictions_array = np.array(predictions_list)
        
        mean_pred = np.mean(predictions_array, axis=0)
        std_pred = np.std(predictions_array, axis=0)
        
        return mean_pred, std_pred
    
    def inverse_transform_predictions(
        self,
        predictions: np.ndarray,
        feature_index: int = 0
    ) -> np.ndarray:
        """
        將預測結果逆轉換回原始尺度
        
        Args:
            predictions: 預測結果
            feature_index: 特徵索引（用於多特徵縮放）
            
        Returns:
            原始尺度的預測結果
        """
        if self.scaler is None:
            self.logger.warning("沒有縮放器，返回原始預測")
            return predictions
        
        if feature_index < 0:
            raise ValueError("feature_index 必須為非負整數")

        predictions = np.asarray(predictions)
        original_shape = predictions.shape

        # 重塑以匹配縮放器期望的形狀
        n_features = self.scaler.scale_.shape[0]
        if feature_index >= n_features:
            raise ValueError(
                f"feature_index 超出範圍: {feature_index}, 可用範圍 0~{n_features - 1}"
            )
        flattened_predictions = predictions.reshape(-1)
        
        # 創建包含所有特徵的數組
        dummy_array = np.zeros((flattened_predictions.shape[0], n_features))
        dummy_array[:, feature_index] = flattened_predictions
        
        # 逆轉換
        inverse_predictions = self.scaler.inverse_transform(dummy_array)
        
        return inverse_predictions[:, feature_index].reshape(original_shape)


def load_model_for_prediction(
    model_path: str,
    stock_code: str = "2330"
) -> StockPredictor:
    """
    載入模型用於預測
    
    Args:
        model_path: 模型文件路徑
        stock_code: 股票代碼
        
    Returns:
        預測工具實例
    """
    from tensorflow.keras.models import load_model
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"模型文件不存在: {model_path}")
    
    logger = setup_logger("load_model_for_prediction")
    logger.info(f"載入模型: {model_path}")
    
    model = load_model(model_path)
    
    predictor = StockPredictor(
        model=model,
        stock_code=stock_code
    )
    
    logger.info("模型已載入並準備用於預測")
    
    return predictor


if __name__ == "__main__":
    print("""
    預測模組示例用法：
    
    from src.prediction.predictor import load_model_for_prediction
    import numpy as np
    
    # 載入模型
    predictor = load_model_for_prediction('models/2330/lstm_2330.h5')
    
    # 載入最後的輸入序列
    X = np.load('data/processed/2330/X_test.npy')
    
    # 進行預測
    predictions = predictor.predict(X)
    
    # 預測未來 30 天
    future_prices = predictor.predict_next_days(X[0])
    """)
