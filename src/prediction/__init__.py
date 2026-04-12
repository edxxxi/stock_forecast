"""
預測模組
Prediction Module
"""

from .predictor import StockPredictor, load_model_for_prediction

__all__ = [
    'StockPredictor',
    'load_model_for_prediction',
]
