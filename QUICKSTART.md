# 🚀 快速開始指南 - Taiwan Stock Market Prediction System

## 📋 目錄
1. [系統要求](#系統要求)
2. [安裝步驟](#安裝步驟)
3. [訓練模型](#訓練模型)
4. [評估模型](#評估模型)
5. [啟動應用](#啟動應用)
6. [使用說明](#使用說明)

---

## 🖥️ 系統要求

| 項目 | 要求 |
|------|------|
| Python | 3.8 或更高版本 |
| 內存 | 至少 4GB |
| 存儲空間 | 至少 2GB |
| 操作系統 | Windows / macOS / Linux |

---

## 📦 安裝步驟

### 步驟 1: 打開終端/命令提示符

**Windows:**
```cmd
Windows + R → cmd → Enter
```

**macOS/Linux:**
```bash
Open Terminal
```

### 步驟 2: 導航到項目目錄

```bash
cd "C:\AI_project\ai application"
```

### 步驟 3: 建立虛擬環境（推薦）

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS/Linux
python3 -m venv venv
source venv/bin/activate
```

### 步驟 4: 安裝依賴

```bash
pip install -r requirements.txt
```

⏱️ **預計時間**: 3-5 分鐘

---

## 🧠 訓練模型

### 選項 1: 訓練所有模型（推薦）

```bash
python train_all_classifiers.py
```

✨ **功能**:
- 訓練 GRU 分類模型 (~8-15 分鐘)
- 訓練 LSTM 分類模型 (~10-20 分鐘)  
- 訓練 Transformer 分類模型 (~15-25 分鐘)
- 自動生成模型比較報告

⏱️ **預計時間**: 40-60 分鐘

### 選項 2: 快速訓練（如果已有部分模型）

```bash
python train_both_models.py
```

✨ **功能**:
- 只訓練 GRU 和 LSTM 模型
- 更快完成

⏱️ **預計時間**: 20-40 分鐘

### 選項 3: 完整管道（包含評估）

```bash
python run_full_pipeline.py
```

✨ **功能**:
- 訓練所有模型
- 自動評估和比較
- 生成完整報告

⏱️ **預計時間**: 60-90 分鐘

---

## 📊 評估模型

訓練完成後，評估模型性能：

```bash
python evaluate_models_final.py
```

📄 **輸出文件**:
- `models/evaluation/evaluation_report.txt` - 文本報告
- `models/evaluation/classification_evaluation.json` - 詳細指標

---

## 🌐 啟動應用

### 方法 1: 運行批處理文件（Windows）

```bash
run_streamlit_app.bat
```

### 方法 2: 命令行運行

```bash
streamlit run src/app.py
```

### 方法 3: Python 運行

```bash
python -m streamlit run src/app.py
```

✨ **應用將在以下地址打開**:
```
http://localhost:8501
```

---

## 💻 使用說明

### 🏠 主頁
- 查看系統概覽
- 了解三個 AI 模型
- 查看重要統計信息

### 📊 模型性能
- 查看 GRU、LSTM、Transformer 的訓練結果
- 對比準確率、損失等指標
- 下載完整訓練報告

### 🔮 製作預測
- 使用測試集樣本進行預測
- 查看每個模型的預測結果
- 查看集成預測結果
- 檢查預測的正確性

### 🔍 模型比較
- 在整個測試集上對比模型
- 查看精準度、召回率等詳細指標
- 視覺化模型性能

### ℹ️ 關於
- 了解系統技術細節
- 查看數據特徵說明
- 免責聲明

---

## 📁 項目結構

```
ai application/
├── config/                          # 配置文件
├── data/
│   ├── raw/                        # 原始數據
│   ├── features/                   # 特徵數據
│   └── processed/
│       └── classification/         # 分類任務數據
├── models/
│   ├── classification/             # GRU 分類模型
│   ├── classification_lstm/        # LSTM 分類模型
│   ├── classification_transformer/ # Transformer 模型
│   └── evaluation/                 # 評估結果
├── src/
│   ├── app.py                     # Streamlit 主應用 ⭐
│   ├── data/                      # 數據處理模塊
│   ├── features/                  # 特徵工程模塊
│   ├── models/                    # AI 模型定義
│   ├── evaluation/                # 評估模塊
│   └── utils/                     # 工具函數
├── logs/                          # 日誌文件
│
├── train_all_classifiers.py       # 訓練所有模型 ⭐
├── evaluate_models_final.py       # 評估模型
├── run_full_pipeline.py           # 完整管道
├── run_streamlit_app.bat          # 啟動應用 (Windows)
├── requirements.txt               # Python 依賴
├── README.md                      # 項目文檔
└── CLASSIFICATION_TRAINING_REPORT.md
```

---

## 🔧 常見問題

### Q: 如何確認 Python 已安裝？
```bash
python --version
```

### Q: 如何確認 TensorFlow 已安裝？
```bash
python -c "import tensorflow as tf; print(tf.__version__)"
```

### Q: 訓練中途出錯怎麼辦？
1. 檢查是否有足夠的內存
2. 嘗試減少 batch size: 在代碼中改 `batch_size=16`
3. 檢查數據文件是否完整: 
   ```bash
   ls data/processed/classification/
   ```

### Q: Streamlit 應用無法打開？
1. 檢查 Streamlit 是否已安裝:
   ```bash
   pip install streamlit
   ```
2. 檢查端口 8501 是否被占用
3. 嘗試指定不同端口:
   ```bash
   streamlit run src/app.py --server.port=8502
   ```

### Q: 如何停止 Streamlit 應用？
按 `Ctrl + C` 在終端中

### Q: 如何更新依賴？
```bash
pip install --upgrade -r requirements.txt
```

---

## 📊 預期結果

### 訓練完成後
```
✓ GRU 模型: 74.14% 準確率
✓ LSTM 模型: 74.14% 準確率
✓ Transformer 模型: ~74% 準確率 (待評估)
```

### 評估完成後
```
✓ 生成混淆矩陣
✓ 計算精準度、召回率、F1 分數
✓ 生成模型比較報告
```

### 應用啟動後
```
✓ Streamlit 應用在 http://localhost:8501 運行
✓ 可以進行實時預測
✓ 可以查看模型性能指標
```

---

## 🎯 完整工作流程

```
1. 安裝依賴
   ↓
2. 訓練模型 (40-60 分鐘)
   ├─ GRU 訓練
   ├─ LSTM 訓練
   └─ Transformer 訓練
   ↓
3. 評估模型 (2-3 分鐘)
   ├─ 計算性能指標
   ├─ 生成比較報告
   └─ 保存結果
   ↓
4. 啟動應用 
   ├─ 打開網頁界面
   ├─ 進行預測
   └─ 查看分析
```

⏱️ **總耗時**: 約 1-1.5 小時（首次運行）

---

## ⚠️ 重要提示

1. **首次運行會很慢**: 第一次運行 Streamlit 應用時需要加載模型，請耐心等待
2. **GPU 加速**: 如果有 NVIDIA GPU，安裝 CUDA 可大幅加快訓練
3. **數據安全**: 所有數據都保存在本地，不會上傳到雲端
4. **模型保存**: 訓練好的模型會自動保存，下次可直接使用

---

## 📞 獲取幫助

遇到問題？

1. 查看完整文檔: `README.md`
2. 查看訓練報告: `CLASSIFICATION_TRAINING_REPORT.md`
3. 檢查日誌文件: `logs/`
4. 查看代碼注釋: `src/` 目錄下的各個文件

---

## ✅ 檢查清單

開始前，請確認：

- [ ] Python 3.8+ 已安裝
- [ ] 項目文件已下載到正確位置
- [ ] 有足夠的磁盤空間 (>2GB)
- [ ] 有穩定的網絡連接（首次下載依賴需要）
- [ ] 已閱讀免責聲明

---

## 🚀 立即開始

```bash
# 1. 進入項目目錄
cd "C:\AI_project\ai application"

# 2. 安裝依賴
pip install -r requirements.txt

# 3. 訓練模型
python train_all_classifiers.py

# 4. 啟動應用
streamlit run src/app.py
```

祝您使用愉快！ 🎉

---

**最後更新**: 2026-04-12  
**版本**: 1.0.0  
**狀態**: ✅ 就緒
