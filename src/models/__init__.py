"""
模型定義與驗證模組
Models & Walk-Forward / Online Validation Module

註：深度學習模型（lstm.py, gru.py, transformer.py）採延遲匯入，
避免執行策略研究時觸發 TensorFlow 初始化開銷。
"""

from .online_models import DelayedOnlineValidator
from .walk_forward import (
    WalkForwardResult,
    WalkForwardValidator,
    make_model_factory,
    probabilities_to_signals,
)

__all__ = [
    "DelayedOnlineValidator",
    "WalkForwardResult",
    "WalkForwardValidator",
    "make_model_factory",
    "probabilities_to_signals",
]
