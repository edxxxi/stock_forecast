# Stock Forecast & Strategy Research

量化與機器學習交易策略研究框架（重構中）。

## 專案結構

```
stock_forecast/
├── config/
│   └── config.yaml          # 模型、資料與指標參數設定
├── src/
│   ├── data/                # 資料收集、特徵整理與資料集切分
│   ├── features/            # 技術指標計算
│   ├── models/              # 模型定義（LSTM、GRU、Transformer）
│   └── utils/               # 設定、日誌、隨機種子管理
├── requirements.txt
└── README.md
```

## 環境安裝

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## 免責聲明

本專案僅供策略研究與學習用途，不構成任何投資建議。
