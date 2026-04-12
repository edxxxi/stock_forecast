# 台灣股市預測系統 (Taiwan Stock Market Prediction System)

## 專案簡介
這是一個完整的台灣股市預測系統，使用深度學習模型（LSTM、GRU、Transformer）來預測未來30天的股價趨勢。系統提供友善的網頁界面，讓使用者可以輕鬆輸入股票代碼並查看預測結果。

## 主要功能
- 📊 自動抓取台灣股市歷史資料
- 📈 計算多種技術指標（MA、EMA、RSI、MACD、布林通道、KD指標）
- 🤖 三種深度學習模型比較（LSTM、GRU、Transformer）
- 🔮 預測未來30天股價趨勢
- 📉 互動式圖表展示
- 🌐 Streamlit 網頁界面

## 技術棧
- **Python**: 3.8+
- **深度學習**: TensorFlow/Keras
- **資料處理**: Pandas, NumPy
- **技術指標**: pandas-ta
- **資料來源**: yfinance
- **視覺化**: Plotly, Matplotlib
- **網頁框架**: Streamlit

## 安裝步驟

### 1. 克隆專案
```bash
cd "C:\Users\user\OneDrive\桌面\蔡一德 AI HW\ai application"
```

### 2. 建立虛擬環境（建議）
```bash
python -m venv venv
```

### 3. 啟動虛擬環境
Windows:
```bash
venv\Scripts\activate
```

### 4. 安裝依賴套件
```bash
pip install -r requirements.txt
```

## 專案結構
```
ai application/
├── config/              # 配置檔案
├── data/               # 資料儲存
│   ├── raw/           # 原始資料
│   ├── processed/     # 處理後的資料
│   └── features/      # 特徵資料
├── models/            # 訓練好的模型
├── notebooks/         # Jupyter notebooks
├── src/               # 原始碼
│   ├── data/         # 資料收集與處理
│   ├── features/     # 特徵工程
│   ├── models/       # 模型定義
│   ├── evaluation/   # 模型評估
│   ├── prediction/   # 預測模組
│   ├── visualization/# 視覺化
│   └── utils/        # 工具函數
├── requirements.txt   # Python 依賴
└── README.md         # 專案說明
```

## 使用方法

### 訓練模型
```bash
python src/models/train_lstm.py
python src/models/train_gru.py
python src/models/train_transformer.py
```

### 啟動網頁界面
```bash
streamlit run src/app.py
```

### 使用 Jupyter Notebook
```bash
jupyter notebook
```

## 開發中
本專案目前正在開發中，更多功能即將推出。

## 注意事項
- 股市預測具有高度不確定性，預測結果僅供參考
- 請勿將預測結果作為投資決策的唯一依據
- 建議結合其他分析方法與風險管理策略

## 授權
此專案僅供學習與研究使用。

## 作者
蔡一德
