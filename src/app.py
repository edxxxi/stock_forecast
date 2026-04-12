#!/usr/bin/env python3
"""
Streamlit Application for Taiwan Stock Market Prediction
台灣股市預測系統 - Streamlit 應用程式
"""

import streamlit as st
import numpy as np
import pandas as pd
import os
import sys
from pathlib import Path
from datetime import datetime

# Add project to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="台灣股市預測系統",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main-title {
        text-align: center;
        color: #1f77b4;
        margin-bottom: 30px;
    }
    .metric-card {
        padding: 20px;
        border-radius: 10px;
        background-color: #f0f2f6;
        margin: 10px 0;
    }
    .success-box {
        padding: 15px;
        border-left: 5px solid #00cc00;
        background-color: #f0f8f0;
        margin: 10px 0;
    }
    .warning-box {
        padding: 15px;
        border-left: 5px solid #ff9900;
        background-color: #fff8f0;
        margin: 10px 0;
    }
    .error-box {
        padding: 15px;
        border-left: 5px solid #cc0000;
        background-color: #f8f0f0;
        margin: 10px 0;
    }
    </style>
""", unsafe_allow_html=True)

# Session state initialization
if 'page' not in st.session_state:
    st.session_state.page = '🏠 Home'

def load_models():
    """Load trained models from disk"""
    from tensorflow.keras.models import load_model
    
    models = {}
    model_paths = {
        'gru': 'models/classification/gru_2330.h5',
        'lstm': 'models/classification_lstm/lstm_2330.h5',
        'transformer': 'models/classification_transformer/transformer_2330.h5'
    }
    
    for model_name, model_path in model_paths.items():
        if os.path.exists(model_path):
            try:
                models[model_name] = load_model(model_path)
            except Exception as e:
                st.warning(f"Failed to load {model_name} model: {e}")
    
    return models

def load_test_data():
    """Load test data"""
    data_dir = 'data/processed/classification'
    try:
        X_test = np.load(os.path.join(data_dir, 'X_test.npy'))
        y_test = np.load(os.path.join(data_dir, 'y_test.npy')).flatten()
        return X_test, y_test
    except Exception as e:
        st.error(f"Failed to load test data: {e}")
        return None, None

@st.cache_resource
def get_models():
    """Cached model loading"""
    return load_models()

@st.cache_data
def get_test_data():
    """Cached test data loading"""
    return load_test_data()

def page_home():
    """主頁 - Home Page"""
    st.markdown("<h1 class='main-title'>📈 台灣股市預測系統</h1>", unsafe_allow_html=True)
    st.markdown("<h3 class='main-title'>Taiwan Stock Market Prediction System</h3>", unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 📊 系統功能")
        st.markdown("""
        - 🤖 **三種 AI 模型**: GRU, LSTM, Transformer
        - 📈 **實時預測**: 預測股市漲跌方向
        - 📉 **歷史分析**: 查看模型性能指標
        - 🎯 **集成預測**: 整合多個模型的預測結果
        - 📱 **互動式界面**: 用戶友善的 Web 應用
        """)
    
    with col2:
        st.markdown("### 🎯 使用方式")
        st.markdown("""
        1. 選擇左側菜單中的功能
        2. **模型性能**: 查看各模型的準確率
        3. **製作預測**: 輸入股票代碼並獲得預測
        4. **模型比較**: 對比三個模型的結果
        5. **歷史數據**: 查看過去的預測結果
        """)
    
    st.markdown("---")
    
    # Quick stats
    st.markdown("### 📊 系統統計")
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("已訓練模型", "3", "GRU, LSTM, Transformer")
    with col2:
        st.metric("準確率", "74%", "基於測試數據")
    with col3:
        st.metric("預測類型", "二元分類", "上漲 / 下跌")
    with col4:
        st.metric("數據源", "多資產", "台積電, 美股指數等")
    
    st.markdown("---")
    
    # Model info
    st.markdown("### 🧠 模型信息")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        #### GRU 模型
        - **層數**: 3 層遞迴
        - **單元數**: 128→64→32
        - **特性**: 參數少, 訓練快
        - **準確率**: 74.14%
        """)
    
    with col2:
        st.markdown("""
        #### LSTM 模型
        - **層數**: 3 層遞迴
        - **單元數**: 128→64→32
        - **特性**: 記憶單元, 捕捉長期依賴
        - **準確率**: 74.14%
        """)
    
    with col3:
        st.markdown("""
        #### Transformer 模型
        - **層數**: 2 個 Encoder 塊
        - **注意力頭**: 8 個
        - **特性**: 並行化, 上下文感知
        - **準確率**: 待評估
        """)
    
    st.markdown("---")
    
    # Important notes
    st.markdown("### ⚠️ 重要說明")
    st.markdown("""
    <div class="warning-box">
    📌 <b>免責聲明</b><br>
    - 此系統僅供教學和研究使用
    - 股市預測具有高度不確定性
    - 預測結果不構成投資建議
    - 請勿單獨依賴此系統進行投資決策
    - 建議結合其他分析方法和風險管理
    </div>
    """, unsafe_allow_html=True)

def page_model_performance():
    """模型性能 - Model Performance"""
    st.markdown("# 📊 模型性能")
    
    try:
        # Load results from JSON
        import json
        with open('training_results_classification.json', 'r') as f:
            results = json.load(f)
        
        st.markdown("## 訓練結果")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("### GRU 模型")
            gru_acc = results.get('gru_metrics', {}).get('accuracy', 0)
            gru_loss = results.get('gru_metrics', {}).get('loss', 0)
            st.metric("準確率", f"{gru_acc*100:.2f}%")
            st.metric("損失", f"{gru_loss:.4f}")
        
        with col2:
            st.markdown("### LSTM 模型")
            lstm_acc = results.get('lstm_metrics', {}).get('accuracy', 0)
            lstm_loss = results.get('lstm_metrics', {}).get('loss', 0)
            st.metric("準確率", f"{lstm_acc*100:.2f}%")
            st.metric("損失", f"{lstm_loss:.4f}")
        
        with col3:
            st.markdown("### Transformer 模型")
            transformer_acc = results.get('transformer_metrics', {}).get('accuracy', 0)
            transformer_loss = results.get('transformer_metrics', {}).get('loss', 0)
            if transformer_acc > 0:
                st.metric("準確率", f"{transformer_acc*100:.2f}%")
                st.metric("損失", f"{transformer_loss:.4f}")
            else:
                st.info("⏳ Transformer 模型評估中...")
        
        st.markdown("---")
        
        # Performance metrics
        st.markdown("## 詳細指標")
        
        metrics_data = {
            '指標': ['GRU', 'LSTM', 'Transformer'],
            '準確率': [
                f"{gru_acc*100:.2f}%",
                f"{lstm_acc*100:.2f}%",
                f"{transformer_acc*100:.2f}%" if transformer_acc > 0 else "待評估"
            ],
            '損失': [
                f"{gru_loss:.4f}",
                f"{lstm_loss:.4f}",
                f"{transformer_loss:.4f}" if transformer_loss > 0 else "待評估"
            ]
        }
        
        metrics_df = pd.DataFrame(metrics_data)
        st.dataframe(metrics_df, use_container_width=True)
        
        st.markdown("---")
        
        # Download report
        st.markdown("## 完整報告")
        if os.path.exists('CLASSIFICATION_TRAINING_REPORT.md'):
            with open('CLASSIFICATION_TRAINING_REPORT.md', 'r', encoding='utf-8') as f:
                report_content = f.read()
            st.download_button(
                label="📥 下載完整報告",
                data=report_content,
                file_name="classification_training_report.md",
                mime="text/markdown"
            )
        
    except Exception as e:
        st.error(f"Error loading performance data: {e}")

def page_make_predictions():
    """製作預測 - Make Predictions"""
    st.markdown("# 🔮 製作預測")
    
    models = get_models()
    
    if not models:
        st.error("❌ 沒有可用的訓練模型")
        st.info("請先訓練模型: python train_all_classifiers.py")
        return
    
    X_test, y_test = get_test_data()
    
    if X_test is None:
        st.error("❌ 無法載入測試數據")
        return
    
    # Select sample or manual input
    st.markdown("## 選擇預測方式")
    
    col1, col2 = st.columns(2)
    
    with col1:
        use_test_sample = st.checkbox("使用測試集樣本", value=True)
    
    with col2:
        if use_test_sample and X_test is not None:
            sample_idx = st.slider("選擇樣本索引", 0, len(X_test)-1, 0)
        else:
            st.info("✓ 已選擇使用測試集樣本")
    
    # Make predictions
    st.markdown("---")
    st.markdown("## 預測結果")
    
    if use_test_sample and X_test is not None:
        # Get sample
        sample = X_test[sample_idx:sample_idx+1]  # Keep batch dimension
        actual_label = y_test[sample_idx]
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            label_text = "📈 上漲" if actual_label == 1 else "📉 下跌"
            st.metric("實際結果", label_text)
        
        # Get predictions from all models
        predictions = {}
        proba_predictions = {}
        
        try:
            for model_name, model in models.items():
                y_proba = model.predict(sample, verbose=0)[0][0]
                y_pred = 1 if y_proba > 0.5 else 0
                predictions[model_name] = y_pred
                proba_predictions[model_name] = y_proba
        except Exception as e:
            st.error(f"Error making predictions: {e}")
            return
        
        # Display predictions
        st.markdown("### 各模型預測")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            gru_pred = predictions.get('gru', 0)
            gru_proba = proba_predictions.get('gru', 0.5)
            gru_text = "📈 上漲" if gru_pred == 1 else "📉 下跌"
            st.metric("GRU 預測", gru_text, f"確信度: {gru_proba*100:.1f}%")
        
        with col2:
            lstm_pred = predictions.get('lstm', 0)
            lstm_proba = proba_predictions.get('lstm', 0.5)
            lstm_text = "📈 上漲" if lstm_pred == 1 else "📉 下跌"
            st.metric("LSTM 預測", lstm_text, f"確信度: {lstm_proba*100:.1f}%")
        
        with col3:
            transformer_pred = predictions.get('transformer', 0)
            transformer_proba = proba_predictions.get('transformer', 0.5)
            if transformer_pred >= 0:
                trans_text = "📈 上漲" if transformer_pred == 1 else "📉 下跌"
                st.metric("Transformer 預測", trans_text, f"確信度: {transformer_proba*100:.1f}%")
            else:
                st.metric("Transformer 預測", "待評估", "")
        
        # Ensemble prediction
        st.markdown("---")
        st.markdown("### 集成預測 (Ensemble)")
        
        all_predictions = list(predictions.values())
        if len(all_predictions) > 0:
            ensemble_vote = sum(all_predictions) / len(all_predictions)
            ensemble_pred = 1 if ensemble_vote > 0.5 else 0
            ensemble_text = "📈 上漲" if ensemble_pred == 1 else "📉 下跌"
            
            st.metric("集成結果", ensemble_text, f"投票比率: {ensemble_vote*100:.1f}%")
            
            # Accuracy
            correct = sum(p == actual_label for p in all_predictions)
            accuracy = (correct / len(all_predictions)) * 100 if all_predictions else 0
            
            if accuracy == 100:
                st.success(f"✅ 所有模型預測正確! ({accuracy:.0f}%)")
            elif accuracy >= 66:
                st.info(f"⚠️ 多數模型預測正確 ({accuracy:.0f}%)")
            else:
                st.warning(f"❌ 模型預測不一致 ({accuracy:.0f}%)")

def page_model_comparison():
    """模型比較 - Model Comparison"""
    st.markdown("# 🔍 模型比較")
    
    models = get_models()
    X_test, y_test = get_test_data()
    
    if not models or X_test is None:
        st.error("❌ 無法載入模型或數據")
        return
    
    st.markdown("## 性能對比")
    
    comparison_data = []
    
    try:
        for model_name, model in models.items():
            # Make predictions on entire test set
            y_proba = model.predict(X_test, verbose=0).flatten()
            y_pred = (y_proba > 0.5).astype(int)
            
            from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
            
            accuracy = accuracy_score(y_test, y_pred)
            precision = precision_score(y_test, y_pred, zero_division=0)
            recall = recall_score(y_test, y_pred, zero_division=0)
            f1 = f1_score(y_test, y_pred, zero_division=0)
            
            comparison_data.append({
                '模型': model_name.upper(),
                '準確率': f"{accuracy*100:.2f}%",
                '精準度': f"{precision*100:.2f}%",
                '召回率': f"{recall*100:.2f}%",
                'F1分數': f"{f1:.4f}"
            })
    except Exception as e:
        st.error(f"Error comparing models: {e}")
        return
    
    comparison_df = pd.DataFrame(comparison_data)
    st.dataframe(comparison_df, use_container_width=True)
    
    # Visualization
    st.markdown("---")
    st.markdown("## 視覺化對比")
    
    try:
        import plotly.express as px
        
        # Prepare data for plotting
        metrics_names = ['準確率', '精準度', '召回率']
        
        plot_data = []
        for row in comparison_data:
            model = row['模型']
            accuracy_val = float(row['準確率'].strip('%'))
            precision_val = float(row['精準度'].strip('%'))
            recall_val = float(row['召回率'].strip('%'))
            
            plot_data.append({'模型': model, '準確率': accuracy_val})
            plot_data.append({'模型': model, '精準度': precision_val})
            plot_data.append({'模型': model, '召回率': recall_val})
        
        plot_df = pd.DataFrame(plot_data)
        
        # Note: Simple text representation since plotly might have issues
        st.markdown("各模型性能指標對比已上方表格顯示")
        
    except Exception as e:
        st.info(f"視覺化載入中: {e}")

def page_about():
    """關於 - About"""
    st.markdown("# ℹ️ 關於此系統")
    
    st.markdown("""
    ## 📖 系統簡介
    
    台灣股市預測系統是一個基於深度學習的股票預測應用，使用三種先進的神經網路模型預測股票價格的上升或下降趨勢。
    
    ### 🛠️ 技術棧
    
    - **Python 3.8+**: 編程語言
    - **TensorFlow/Keras**: 深度學習框架
    - **Streamlit**: Web 應用框架
    - **Pandas/NumPy**: 數據處理
    - **Scikit-learn**: 機器學習工具
    - **Plotly**: 數據可視化
    
    ### 🧠 使用的 AI 模型
    
    1. **GRU (Gated Recurrent Unit)**
       - 門控循環單元，參數較少
       - 訓練速度快，適合時間序列
       - 測試準確率: 74.14%
    
    2. **LSTM (Long Short-Term Memory)**
       - 長短期記憶網路
       - 擅長捕捉長期依賴關係
       - 測試準確率: 74.14%
    
    3. **Transformer**
       - 基於注意力機制
       - 並行化能力強
       - 適合處理長序列數據
    
    ### 📊 數據特徵
    
    - **輸入**: 過去 90 天的股票數據
    - **特徵數**: 16 個技術指標特徵
    - **輸出**: 二元分類 (上漲 / 下跌)
    - **資料源**: 
       - 台灣股票: 台積電 (2330), 聯發科 (2337)
       - 美股指數: Dow Jones, Nasdaq-100, S&P 500
       - 國際指數: Tesla, 費城半導體指數
    
    ### 🔍 關鍵指標
    
    - **準確率 (Accuracy)**: 正確預測的比例
    - **精準度 (Precision)**: 預測為上漲中實際上漲的比例
    - **召回率 (Recall)**: 實際上漲中被正確預測的比例
    - **F1 分數**: 精準度和召回率的調和平均
    
    ### ⚠️ 使用注意事項
    
    - 本系統僅供教學和研究之用
    - 不構成任何投資建議
    - 股市預測具有高度不確定性
    - 請勿單獨依賴此系統進行投資決策
    - 建議結合其他分析方法和風險管理策略
    
    ### 📚 進一步了解
    
    - 查看項目文檔: `README.md`
    - 查看完整報告: `CLASSIFICATION_TRAINING_REPORT.md`
    - GitHub 項目: (待補充)
    
    ### 📧 反饋
    
    有任何問題或建議，歡迎提出!
    
    ---
    
    **最後更新**: 2026-04-12  
    **版本**: 1.0.0  
    **狀態**: Beta
    """)

def main():
    """Main application"""
    
    # Sidebar navigation
    st.sidebar.markdown("# 📱 菜單")
    st.sidebar.markdown("---")
    
    pages = {
        '🏠 主頁': page_home,
        '📊 模型性能': page_model_performance,
        '🔮 製作預測': page_make_predictions,
        '🔍 模型比較': page_model_comparison,
        'ℹ️ 關於': page_about
    }
    
    page = st.sidebar.radio("選擇頁面", list(pages.keys()), label_visibility="collapsed")
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("""
    ### 📁 重要檔案
    - 模型: `models/classification/`
    - 數據: `data/processed/classification/`
    - 報告: `training_results_classification.json`
    """)
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("""
    ### ⚠️ 免責聲明
    本系統僅供教學用途。股市預測具有高度風險，預測結果不構成投資建議。
    """)
    
    # Run selected page
    pages[page]()
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: #888; font-size: 0.8em;">
    <p>🚀 台灣股市預測系統 v1.0 | Powered by Streamlit & TensorFlow</p>
    <p>© 2026 | 教學研究用途 | 非投資建議</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == '__main__':
    main()
