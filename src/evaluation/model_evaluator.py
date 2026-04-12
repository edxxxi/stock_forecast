"""
模型評估模組
Model Evaluation Module
"""
import os
import json
import numpy as np
import pandas as pd
from typing import Dict, Tuple
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from ..utils.logger import setup_logger
from ..models.base_model import BaseModel


class ModelEvaluator:
    """模型評估工具"""
    
    def __init__(self, stock_code: str = "2330"):
        """
        初始化評估工具
        
        Args:
            stock_code: 股票代碼
        """
        self.stock_code = stock_code
        self.logger = setup_logger("ModelEvaluator")
    
    @staticmethod
    def inverse_transform_targets(values: np.ndarray, target_scaler) -> np.ndarray:
        """
        將目標值從正規化空間還原到原始價格空間
        """
        values = np.asarray(values)
        original_shape = values.shape
        values_2d = values.reshape(-1, 1)
        inverse_values = target_scaler.inverse_transform(values_2d)
        return inverse_values.reshape(original_shape)

    @staticmethod
    def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict:
        """
        計算評估指標
        
        Args:
            y_true: 真實值
            y_pred: 預測值
            
        Returns:
            包含各種指標的字典
        """
        # 展平數組以計算整體指標
        y_true_flat = y_true.flatten()
        y_pred_flat = y_pred.flatten()
        
        mse = mean_squared_error(y_true_flat, y_pred_flat)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_true_flat, y_pred_flat)
        r2 = r2_score(y_true_flat, y_pred_flat)
        
        # MAPE (平均絕對百分比誤差)
        epsilon = 1e-10
        mape = np.mean(np.abs((y_true_flat - y_pred_flat) / (y_true_flat + epsilon))) * 100
        
        return {
            'mse': float(mse),
            'rmse': float(rmse),
            'mae': float(mae),
            'mape': float(mape),
            'r2': float(r2)
        }
    
    def evaluate_model(
        self,
        model,
        X_test: np.ndarray,
        y_test: np.ndarray,
        target_scaler=None
    ) -> Dict:
        """
        評估模型性能
        
        Args:
            model: 訓練好的模型
            X_test: 測試輸入
            y_test: 測試目標
            
        Returns:
            評估結果字典
        """
        self.logger.info("正在評估模型...")
        
        # 進行預測
        if isinstance(model, BaseModel):
            y_pred = model.predict(X_test)
        else:
            y_pred = model.predict(X_test, verbose=0)

        if y_pred.shape != y_test.shape:
            raise ValueError(
                f"預測形狀與標籤形狀不一致: y_pred={y_pred.shape}, y_test={y_test.shape}"
            )
        
        y_true_eval = y_test
        y_pred_eval = y_pred
        if target_scaler is not None:
            y_true_eval = self.inverse_transform_targets(y_test, target_scaler)
            y_pred_eval = self.inverse_transform_targets(y_pred, target_scaler)

        # 計算指標
        metrics = self.calculate_metrics(y_true_eval, y_pred_eval)
        
        self.logger.info(f"評估完成: {metrics}")
        
        return {
            'y_true': y_true_eval,
            'y_pred': y_pred_eval,
            'metrics': metrics
        }
    
    def compare_models(self, models_results: Dict[str, Dict]) -> pd.DataFrame:
        """
        比較多個模型的性能
        
        Args:
            models_results: 模型名稱 -> 評估結果的字典
            
        Returns:
            比較表格
        """
        comparison_data = []
        
        for model_name, result in models_results.items():
            metrics = result.get('metrics', {})
            comparison_data.append({
                'Model': model_name.upper(),
                'MSE': metrics.get('mse', np.nan),
                'RMSE': metrics.get('rmse', np.nan),
                'MAE': metrics.get('mae', np.nan),
                'MAPE': metrics.get('mape', np.nan),
                'R²': metrics.get('r2', np.nan)
            })
        
        df = pd.DataFrame(comparison_data)
        
        # 按 R² 降序排序（更高更好）
        df = df.sort_values('R²', ascending=False).reset_index(drop=True)
        
        return df
    
    def generate_report(
        self,
        models_results: Dict[str, Dict],
        save_path: str = None
    ) -> str:
        """
        生成評估報告
        
        Args:
            models_results: 模型評估結果
            save_path: 報告保存路徑
            
        Returns:
            報告文本
        """
        # 比較表格
        comparison_df = self.compare_models(models_results)
        
        # 構建報告
        report = []
        report.append("="*70)
        report.append("深度學習模型評估報告")
        report.append("="*70)
        report.append(f"\n股票代碼: {self.stock_code}")
        report.append(f"評估時間: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
        report.append("\n" + "-"*70)
        report.append("模型性能比較")
        report.append("-"*70)
        report.append("\n" + comparison_df.to_string(index=False))
        
        report.append("\n\n" + "-"*70)
        report.append("指標說明")
        report.append("-"*70)
        report.append("""
MSE (Mean Squared Error):
    平均平方誤差，數值越小越好。

RMSE (Root Mean Squared Error):
    均方根誤差，同 MSE 單位一致，便於理解。

MAE (Mean Absolute Error):
    平均絕對誤差，評估預測誤差的絕對大小。

MAPE (Mean Absolute Percentage Error):
    平均絕對百分比誤差，百分比形式，易於理解誤差比例。

R² (Coefficient of Determination):
    決定系數，範圍 [-∞, 1]，越接近 1 越好。
    - 1.0: 完美擬合
    - 0.0: 模型性能與均值預測相同
    - <0.0: 模型性能不如均值預測
        """)
        
        report.append("\n" + "-"*70)
        report.append("最佳模型")
        report.append("-"*70)
        best_model = comparison_df.iloc[0]
        report.append(f"\n最佳模型: {best_model['Model']}")
        report.append(f"  R² 分數: {best_model['R²']:.6f}")
        report.append(f"  RMSE: {best_model['RMSE']:.6f}")
        report.append(f"  MAE: {best_model['MAE']:.6f}")
        report.append(f"  MAPE: {best_model['MAPE']:.6f}%")
        
        report.append("\n" + "="*70)
        
        report_text = "\n".join(report)
        
        # 保存報告
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            with open(save_path, 'w', encoding='utf-8') as f:
                f.write(report_text)
            self.logger.info(f"報告已保存: {save_path}")
        
        return report_text


def evaluate_all_models(
    models_dict: Dict,
    X_test: np.ndarray,
    y_test: np.ndarray,
    stock_code: str = "2330",
    save_dir: str = None,
    target_scaler=None
) -> Tuple[pd.DataFrame, str]:
    """
    評估所有模型並生成報告
    
    Args:
        models_dict: 模型名稱 -> 模型實例的字典
        X_test: 測試輸入
        y_test: 測試目標
        stock_code: 股票代碼
        save_dir: 保存目錄
        
    Returns:
        比較表格和報告文本
    """
    evaluator = ModelEvaluator(stock_code)
    
    results = {}
    for model_name, model in models_dict.items():
        if model is None:
            continue
        results[model_name] = evaluator.evaluate_model(
            model,
            X_test,
            y_test,
            target_scaler=target_scaler
        )
    
    # 生成報告
    report_path = None
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        report_path = os.path.join(save_dir, 'model_evaluation_report.txt')
    
    report = evaluator.generate_report(results, report_path)
    
    # 保存詳細結果
    if save_dir:
        results_path = os.path.join(save_dir, 'evaluation_results.json')
        results_dict = {
            name: {
                'metrics': result.get('metrics', {})
            }
            for name, result in results.items()
        }
        with open(results_path, 'w') as f:
            json.dump(results_dict, f, indent=2)
    
    comparison_df = evaluator.compare_models(results)
    
    return comparison_df, report
