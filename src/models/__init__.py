"""
模型定義與驗證模組
Models & Walk-Forward Validation Module

註：深度學習模型（lstm.py, gru.py, transformer.py）採延遲匯入，
避免執行 scikit-learn 策略研究時觸發 TensorFlow 初始化開銷。
"""

from .walk_forward import (
    WalkForwardResult,
    WalkForwardValidator,
    make_model_factory,
    probabilities_to_signals,
)

__all__ = [
    "WalkForwardResult",
    "WalkForwardValidator",
    "make_model_factory",
    "probabilities_to_signals",
]
