"""
可視化模組
Visualization Module
用於繪製股價預測結果和技術指標
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from typing import Dict, Tuple, Optional
from ..utils.logger import setup_logger


class PredictionVisualizer:
    """預測結果可視化工具"""
    
    def __init__(self, stock_code: str = "2330", style: str = "default"):
        """
        初始化可視化工具
        
        Args:
            stock_code: 股票代碼
            style: matplotlib 風格
        """
        self.stock_code = stock_code
        self.logger = setup_logger("PredictionVisualizer")
        plt.style.use(style)
    
    def plot_prediction_comparison(
        self,
        y_true: np.ndarray,
        y_pred_dict: Dict[str, np.ndarray],
        figsize: Tuple[int, int] = (14, 6),
        save_path: Optional[str] = None
    ):
        """
        繪製預測結果對比圖
        
        Args:
            y_true: 真實值
            y_pred_dict: 模型名稱 -> 預測值的字典
            figsize: 圖片大小
            save_path: 保存路徑
        """
        self.logger.info("繪製預測結果對比圖")
        
        fig, ax = plt.subplots(figsize=figsize)
        
        # 繪製真實值
        ax.plot(y_true, 'k-', linewidth=2, label='True', alpha=0.8)
        
        # 繪製預測值
        colors = ['b', 'r', 'g', 'm', 'c']
        for (model_name, predictions), color in zip(y_pred_dict.items(), colors):
            ax.plot(predictions, color=color, linestyle='--', linewidth=1.5,
                   label=model_name.upper(), alpha=0.7)
        
        ax.set_xlabel('Time (days)', fontsize=12)
        ax.set_ylabel('Stock Price', fontsize=12)
        ax.set_title(f'Stock {self.stock_code}: Prediction Comparison', fontsize=14)
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            fig.savefig(save_path, dpi=150, bbox_inches='tight')
            self.logger.info(f"圖片已保存: {save_path}")
        
        plt.tight_layout()
        return fig
    
    def plot_training_history(
        self,
        history_dict: Dict[str, Dict],
        figsize: Tuple[int, int] = (14, 5),
        save_path: Optional[str] = None
    ):
        """
        繪製訓練歷史
        
        Args:
            history_dict: 模型名稱 -> 歷史數據的字典
            figsize: 圖片大小
            save_path: 保存路徑
        """
        self.logger.info("繪製訓練歷史")
        
        n_models = len(history_dict)
        fig, axes = plt.subplots(1, n_models, figsize=figsize)
        
        if n_models == 1:
            axes = [axes]
        
        for ax, (model_name, history) in zip(axes, history_dict.items()):
            loss = history.get('loss', [])
            val_loss = history.get('val_loss', [])
            
            epochs = range(1, len(loss) + 1)
            
            ax.plot(epochs, loss, 'b-', label='Training Loss', linewidth=1.5)
            ax.plot(epochs, val_loss, 'r-', label='Validation Loss', linewidth=1.5)
            ax.set_xlabel('Epoch', fontsize=10)
            ax.set_ylabel('Loss', fontsize=10)
            ax.set_title(f'{model_name.upper()} Training History', fontsize=11)
            ax.legend(fontsize=9)
            ax.grid(True, alpha=0.3)
        
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            fig.savefig(save_path, dpi=150, bbox_inches='tight')
            self.logger.info(f"圖片已保存: {save_path}")
        
        plt.tight_layout()
        return fig
    
    def plot_error_distribution(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        model_name: str = "Model",
        figsize: Tuple[int, int] = (12, 5),
        save_path: Optional[str] = None
    ):
        """
        繪製誤差分佈
        
        Args:
            y_true: 真實值
            y_pred: 預測值
            model_name: 模型名稱
            figsize: 圖片大小
            save_path: 保存路徑
        """
        self.logger.info(f"繪製 {model_name} 誤差分佈")
        
        errors = y_pred.flatten() - y_true.flatten()
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
        
        # 誤差直方圖
        ax1.hist(errors, bins=30, edgecolor='black', alpha=0.7, color='steelblue')
        ax1.set_xlabel('Prediction Error', fontsize=11)
        ax1.set_ylabel('Frequency', fontsize=11)
        ax1.set_title(f'{model_name} Error Distribution', fontsize=12)
        ax1.axvline(x=0, color='red', linestyle='--', linewidth=2, label='Zero Error')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 誤差時間序列
        ax2.plot(errors, 'b-', alpha=0.7, linewidth=1)
        ax2.axhline(y=0, color='red', linestyle='--', linewidth=1)
        ax2.fill_between(range(len(errors)), errors, alpha=0.3)
        ax2.set_xlabel('Sample', fontsize=11)
        ax2.set_ylabel('Error', fontsize=11)
        ax2.set_title(f'{model_name} Error Over Time', fontsize=12)
        ax2.grid(True, alpha=0.3)
        
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            fig.savefig(save_path, dpi=150, bbox_inches='tight')
            self.logger.info(f"圖片已保存: {save_path}")
        
        plt.tight_layout()
        return fig
    
    def plot_interactive_prediction(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        model_name: str = "Model",
        save_path: Optional[str] = None
    ):
        """
        使用 Plotly 繪製互動式預測圖
        
        Args:
            y_true: 真實值
            y_pred: 預測值
            model_name: 模型名稱
            save_path: 保存路徑
        """
        self.logger.info(f"繪製互動式預測圖: {model_name}")
        
        fig = go.Figure()
        
        # 添加真實值
        fig.add_trace(go.Scatter(
            y=y_true.flatten(),
            name='True Values',
            mode='lines',
            line=dict(color='black', width=2)
        ))
        
        # 添加預測值
        fig.add_trace(go.Scatter(
            y=y_pred.flatten(),
            name='Predicted Values',
            mode='lines',
            line=dict(color='blue', width=2, dash='dash')
        ))
        
        fig.update_layout(
            title=f'Stock {self.stock_code}: {model_name} Prediction',
            xaxis_title='Time (days)',
            yaxis_title='Stock Price',
            hovermode='x unified',
            template='plotly_white',
            height=600,
            width=1000
        )
        
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            fig.write_html(save_path)
            self.logger.info(f"互動式圖表已保存: {save_path}")
        
        return fig
    
    def plot_model_comparison_bar(
        self,
        metrics_df: pd.DataFrame,
        figsize: Tuple[int, int] = (12, 6),
        save_path: Optional[str] = None
    ):
        """
        繪製模型性能對比柱狀圖
        
        Args:
            metrics_df: 評估指標 DataFrame
            figsize: 圖片大小
            save_path: 保存路徑
        """
        self.logger.info("繪製模型對比柱狀圖")
        
        fig, axes = plt.subplots(2, 2, figsize=figsize)
        
        metrics = ['RMSE', 'MAE', 'MAPE', 'R²']
        
        for ax, metric in zip(axes.flatten(), metrics):
            if metric in metrics_df.columns:
                values = metrics_df[metric].values
                models = metrics_df['Model'].values
                
                colors = ['green' if v == max(values) else 'steelblue' for v in values]
                if metric == 'R²':
                    colors = ['green' if v == max(values) else 'steelblue' for v in values]
                else:
                    colors = ['green' if v == min(values) else 'steelblue' for v in values]
                
                ax.bar(models, values, color=colors, alpha=0.7, edgecolor='black')
                ax.set_ylabel(metric, fontsize=11)
                ax.set_title(f'{metric} by Model', fontsize=12)
                ax.grid(True, alpha=0.3, axis='y')
                
                # 添加值標籤
                for i, v in enumerate(values):
                    ax.text(i, v, f'{v:.3f}', ha='center', va='bottom', fontsize=9)
        
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            fig.savefig(save_path, dpi=150, bbox_inches='tight')
            self.logger.info(f"圖片已保存: {save_path}")
        
        plt.tight_layout()
        return fig


if __name__ == "__main__":
    print("""
    可視化模組示例用法：
    
    from src.visualization.plot_results import PredictionVisualizer
    import numpy as np
    
    # 創建可視化工具
    viz = PredictionVisualizer('2330')
    
    # 加載預測結果
    y_true = np.load('models/2330/y_test.npy')
    y_pred = np.load('models/2330/lstm_pred.npy')
    
    # 繪製對比圖
    viz.plot_prediction_comparison(
        y_true[0],
        {'lstm': y_pred[0]},
        save_path='results/comparison.png'
    )
    """)
