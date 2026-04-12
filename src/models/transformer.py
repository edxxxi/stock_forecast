"""
Transformer 時間序列預測模型
Transformer Time Series Prediction Model
"""
import os
import json
import numpy as np
from typing import Dict
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import (
    Input, MultiHeadAttention, LayerNormalization, Dense,
    Dropout, Add, Flatten
)
from tensorflow.keras.optimizers import Adam
from .base_model import BaseModel


def transformer_encoder_block(x, n_heads: int = 8, key_dim: int = 64, dropout_rate: float = 0.2):
    """
    Transformer 編碼器塊
    
    Args:
        x: 輸入張量
        n_heads: 注意力頭數
        key_dim: 每個頭的維度
        dropout_rate: Dropout 比率
        
    Returns:
        處理後的張量
    """
    # 多頭注意力
    attention_output = MultiHeadAttention(
        num_heads=n_heads,
        key_dim=key_dim,
        dropout=dropout_rate
    )(x, x)
    
    # 殘差連接和層歸一化
    x1 = Add()([x, attention_output])
    x1 = LayerNormalization(epsilon=1e-6)(x1)
    
    # 前向網路
    ffn_output = Dense(256, activation='relu')(x1)
    ffn_output = Dropout(dropout_rate)(ffn_output)
    ffn_output = Dense(x1.shape[-1])(ffn_output)
    
    # 殘差連接和層歸一化
    x2 = Add()([x1, ffn_output])
    x2 = LayerNormalization(epsilon=1e-6)(x2)
    
    return x2


class TransformerModel(BaseModel):
    """Transformer 注意力機制模型"""
    
    def __init__(
        self,
        sequence_length: int = 60,
        prediction_days: int = 30,
        n_heads: int = 8,
        n_layers: int = 2,
        d_model: int = 64,
        dropout_rate: float = 0.2,
        stock_code: str = "2330"
    ):
        """
        初始化 Transformer 模型
        
        Args:
            sequence_length: 輸入序列長度
            prediction_days: 預測天數
            n_heads: 注意力頭數
            n_layers: Transformer 層數
            d_model: 模型維度
            dropout_rate: Dropout 比率
            stock_code: 股票代碼
        """
        super().__init__("transformer", stock_code)
        
        self.sequence_length = sequence_length
        self.prediction_days = prediction_days
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.d_model = d_model
        self.dropout_rate = dropout_rate
        
        self.logger.info(
            f"初始化 Transformer 模型: "
            f"序列長度={sequence_length}, "
            f"預測天數={prediction_days}, "
            f"頭數={n_heads}, "
            f"層數={n_layers}"
        )
    
    def build(self, n_features: int) -> Model:
        """
        構建 Transformer 模型架構
        
        Args:
            n_features: 特徵數量
            
        Returns:
            構建完成的 Keras 模型
        """
        self.logger.info(f"構建 Transformer 模型: 輸入特徵={n_features}")
        
        # 輸入層
        inputs = Input(shape=(self.sequence_length, n_features))
        
        # 特徵投影到 d_model 維度
        x = Dense(self.d_model)(inputs)
        x = Dropout(self.dropout_rate)(x)
        
        # 堆疊 Transformer 編碼器塊
        for _ in range(self.n_layers):
            x = transformer_encoder_block(
                x,
                n_heads=self.n_heads,
                key_dim=self.d_model // self.n_heads,
                dropout_rate=self.dropout_rate
            )
        
        # 展平並通過全連接層
        x = Flatten()(x)
        
        # 全連接層
        x = Dense(256, activation='relu')(x)
        x = Dropout(self.dropout_rate)(x)
        x = Dense(128, activation='relu')(x)
        x = Dropout(self.dropout_rate)(x)
        
        # 輸出層：二元分類（上漲/下跌）
        outputs = Dense(1, activation='sigmoid')(x)
        
        model = Model(inputs=inputs, outputs=outputs)
        
        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
        
        self.model = model
        
        self.logger.info("Transformer 模型構建完成")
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
        訓練 Transformer 模型
        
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
        
        self.logger.info("開始訓練 Transformer 模型")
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
        
        self.logger.info("Transformer 模型訓練完成")
        
        # 保存最終模型
        final_model_path = os.path.join(save_dir, f'transformer_{self.stock_code}.h5')
        self.save(final_model_path)
        
        # 保存訓練歷史
        history_path = os.path.join(save_dir, f'transformer_{self.stock_code}_history.json')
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


def train_transformer_model(
    stock_code: str = "2330",
    data_dir: str = None,
    save_dir: str = None,
    epochs: int = 100,
    batch_size: int = 32
):
    """
    訓練 Transformer 模型的簡便函數
    
    Args:
        stock_code: 股票代碼
        data_dir: 數據目錄
        save_dir: 模型保存目錄
        epochs: 訓練周期
        batch_size: 批次大小
        
    Returns:
        訓練完成的 Transformer 模型實例
    """
    if data_dir is None:
        data_dir = f"data/processed/{stock_code}"
    
    if save_dir is None:
        save_dir = f"models/{stock_code}"
    
    # 載入數據
    temp_model = TransformerModel(stock_code=stock_code)
    data = temp_model.load_data(data_dir)

    # 根據資料自動對齊預測天數
    sequence_length = data['X_train'].shape[1]
    prediction_days = data['y_train'].shape[1]
    model = TransformerModel(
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
    print("Transformer 模型訓練完成")
    print("="*70)
    print(f"\n測試集性能指標:")
    for metric_name, metric_value in test_metrics.items():
        if metric_value is not None:
            print(f"  {metric_name}: {metric_value:.6f}")
    print(f"\n模型已保存到: {save_dir}/")
    
    return model


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="訓練 Transformer 模型")
    parser.add_argument("--stock", type=str, default="2330", help="股票代碼")
    parser.add_argument("--data-dir", type=str, default=None, help="數據目錄")
    parser.add_argument("--save-dir", type=str, default=None, help="模型保存目錄")
    parser.add_argument("--epochs", type=int, default=100, help="訓練周期")
    parser.add_argument("--batch-size", type=int, default=32, help="批次大小")
    
    args = parser.parse_args()
    
    train_transformer_model(
        stock_code=args.stock,
        data_dir=args.data_dir,
        save_dir=args.save_dir,
        epochs=args.epochs,
        batch_size=args.batch_size
    )
