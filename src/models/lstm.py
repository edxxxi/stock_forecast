"""
LSTM 時間序列預測模型
LSTM Time Series Prediction Model
"""
import os
import json
import numpy as np
from typing import Optional
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from .base_model import BaseModel
from ..utils.config_manager import get_config


class LSTMModel(BaseModel):
    """LSTM 長短期記憶網路模型"""
    
    def __init__(
        self,
        sequence_length: int = 60,
        prediction_days: int = 30,
        lstm_units: Optional[int] = None,
        dropout_rate: Optional[float] = None,
        recurrent_dropout_rate: Optional[float] = None,
        learning_rate: Optional[float] = None,
        stock_code: str = "2330"
    ):
        """
        初始化 LSTM 模型
        
        Args:
            sequence_length: 輸入序列長度
            prediction_days: 預測天數
            lstm_units: LSTM 層的單元數
            dropout_rate: Dropout 比率
            recurrent_dropout_rate: 循環 Dropout 比率（避免 DirectML 走 CuDNN 核心）
            learning_rate: 學習率
            stock_code: 股票代碼
        """
        super().__init__("lstm", stock_code)

        lstm_config = get_config('model.lstm', {})
        config_units = lstm_config.get('units', 128)
        if isinstance(config_units, list):
            config_units = config_units[0] if config_units else 128
        
        self.sequence_length = sequence_length
        self.prediction_days = prediction_days
        self.lstm_units = int(lstm_units if lstm_units is not None else config_units)
        self.dropout_rate = float(
            dropout_rate if dropout_rate is not None else lstm_config.get('dropout', 0.2)
        )
        self.recurrent_dropout_rate = float(
            recurrent_dropout_rate
            if recurrent_dropout_rate is not None
            else lstm_config.get('recurrent_dropout', 0.1)
        )
        self.learning_rate = float(
            learning_rate if learning_rate is not None else lstm_config.get('learning_rate', 0.001)
        )
        
        self.logger.info(
            f"初始化 LSTM 模型: "
            f"序列長度={sequence_length}, "
            f"預測天數={prediction_days}, "
            f"LSTM 單元={self.lstm_units}, "
            f"Dropout={self.dropout_rate}, "
            f"RecurrentDropout={self.recurrent_dropout_rate}, "
            f"LearningRate={self.learning_rate}"
        )
    
    def build(self, n_features: int) -> Sequential:
        """
        構建 LSTM 模型架構
        
        Args:
            n_features: 特徵數量
            
        Returns:
            構建完成的 Keras 模型
        """
        self.logger.info(f"構建 LSTM 模型: 輸入特徵={n_features}")
        
        model = Sequential([
            # 第一層 LSTM
            LSTM(
                self.lstm_units,
                return_sequences=True,
                recurrent_dropout=self.recurrent_dropout_rate,
                input_shape=(self.sequence_length, n_features)
            ),
            Dropout(self.dropout_rate),
            
            # 第二層 LSTM
            LSTM(
                self.lstm_units // 2,
                return_sequences=True,
                recurrent_dropout=self.recurrent_dropout_rate
            ),
            Dropout(self.dropout_rate),
            
            # 第三層 LSTM
            LSTM(
                self.lstm_units // 4,
                return_sequences=False,
                recurrent_dropout=self.recurrent_dropout_rate
            ),
            Dropout(self.dropout_rate),
            
            # 全連接層
            Dense(64, activation='relu'),
            Dropout(self.dropout_rate),
            
            # 輸出層：二元分類（上漲/下跌）
            Dense(1, activation='sigmoid')
        ])
        
        model.compile(
            optimizer=Adam(learning_rate=self.learning_rate),
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
        
        self.model = model
        
        self.logger.info("LSTM 模型構建完成")
        self.logger.info(model.summary())
        
        return model
    
    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        epochs: int = 100,
        batch_size: int = 32,
        save_dir: str = None
    ):
        """
        訓練 LSTM 模型
        
        Args:
            X_train: 訓練輸入 (samples, sequence_length, n_features)
            y_train: 訓練目標 (samples, prediction_days)
            X_val: 驗證輸入
            y_val: 驗證目標
            epochs: 訓練周期
            batch_size: 批次大小
            save_dir: 模型保存目錄
            
        Returns:
            訓練歷史
        """
        if self.model is None:
            self.build(X_train.shape[2])
        
        if save_dir is None:
            save_dir = f"models/{self.stock_code}"
        
        self.logger.info("開始訓練 LSTM 模型")
        self.logger.info(
            f"訓練數據: X_train={X_train.shape}, y_train={y_train.shape}"
        )
        self.logger.info(
            f"驗證數據: X_val={X_val.shape}, y_val={y_val.shape}"
        )
        self.logger.info(f"訓練參數: epochs={epochs}, batch_size={batch_size}")
        
        callbacks = self.prepare_callbacks(save_dir)
        
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )
        
        self.logger.info("LSTM 模型訓練完成")
        
        # 保存最終模型
        final_model_path = os.path.join(save_dir, f'lstm_{self.stock_code}.h5')
        self.save(final_model_path)
        
        # 保存訓練歷史
        history_path = os.path.join(save_dir, f'lstm_{self.stock_code}_history.json')
        self._save_history(history_path)
        
        return self.history
    
    def _save_history(self, filepath: str):
        """
        保存訓練歷史
        
        Args:
            filepath: 保存路徑
        """
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        history_dict = {
            key: [float(val) for val in values]
            for key, values in self.history.history.items()
        }
        
        with open(filepath, 'w') as f:
            json.dump(history_dict, f, indent=2)
        
        self.logger.info(f"訓練歷史已保存: {filepath}")


def train_lstm_model(
    stock_code: str = "2330",
    data_dir: str = None,
    save_dir: str = None,
    epochs: int = 100,
    batch_size: int = 32
):
    """
    訓練 LSTM 模型的簡便函數
    
    Args:
        stock_code: 股票代碼
        data_dir: 數據目錄
        save_dir: 模型保存目錄
        epochs: 訓練周期
        batch_size: 批次大小
        
    Returns:
        訓練完成的 LSTM 模型實例
    """
    if data_dir is None:
        data_dir = f"data/processed/{stock_code}"
    
    if save_dir is None:
        save_dir = f"models/{stock_code}"
    
    # 載入數據
    temp_model = LSTMModel(stock_code=stock_code)
    data = temp_model.load_data(data_dir)

    # 根據資料自動對齊預測天數
    sequence_length = data['X_train'].shape[1]
    prediction_days = data['y_train'].shape[1]
    model = LSTMModel(
        stock_code=stock_code,
        sequence_length=sequence_length,
        prediction_days=prediction_days
    )
    
    # 構建模型
    model.build(data['X_train'].shape[2])
    
    # 訓練模型
    model.train(
        X_train=data['X_train'],
        y_train=data['y_train'],
        X_val=data['X_val'],
        y_val=data['y_val'],
        epochs=epochs,
        batch_size=batch_size,
        save_dir=save_dir
    )
    
    # 評估模型
    test_metrics = model.evaluate(data['X_test'], data['y_test'])
    
    print("\n" + "="*70)
    print("LSTM 模型訓練完成")
    print("="*70)
    print(f"\n測試集性能指標:")
    for metric_name, metric_value in test_metrics.items():
        if metric_value is not None:
            print(f"  {metric_name}: {metric_value:.6f}")
    print(f"\n模型已保存到: {save_dir}/")
    
    return model


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="訓練 LSTM 模型")
    parser.add_argument("--stock", type=str, default="2330", help="股票代碼")
    parser.add_argument("--data-dir", type=str, default=None, help="數據目錄")
    parser.add_argument("--save-dir", type=str, default=None, help="模型保存目錄")
    parser.add_argument("--epochs", type=int, default=100, help="訓練周期")
    parser.add_argument("--batch-size", type=int, default=32, help="批次大小")
    
    args = parser.parse_args()
    
    train_lstm_model(
        stock_code=args.stock,
        data_dir=args.data_dir,
        save_dir=args.save_dir,
        epochs=args.epochs,
        batch_size=args.batch_size
    )
