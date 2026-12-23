# Taiwan Stock Strategy Research Framework

台股中短期量化策略研究框架。整合**多資產反未來函數資料管線**、**FinMind 籌碼面**、**台股真實交易成本回測引擎**、**Walk-Forward / Online Learning 驗證**與**自動化實驗存檔**，預設標的為 `2409.TW`（友達），可透過設定檔或命令列套用到任意台股類股。

---

## 專案結構

```
stock_forecast/
├── config/
│   └── config.yaml                  # 標的、類股同業 preset、宏觀資產與回測參數
├── scripts/
│   ├── run_eda.py                   # 通用量化 EDA（報酬分佈、跨資產與籌碼 Rank IC、年度循環）
│   ├── run_baseline.py              # 規則型基準策略回測（Buy & Hold、均線、RSI、布林）
│   └── run_ml_experiment.py         # Walk-Forward / Online Learning 實驗、回測與成果存檔
├── src/
│   ├── data/
│   │   ├── data_collector.py        # yfinance 還原價快取、merge_asof 跨時區防未來函數對齊
│   │   └── chip_collector.py        # FinMind 三大法人買賣超與融資融券收集器
│   ├── features/
│   │   └── strategy_features.py     # 去量綱特徵工程（core 11 欄 / core_chips 13 欄 / full）
│   ├── models/
│   │   ├── walk_forward.py          # 擴展視窗 Walk-Forward（含 Purge Gap）、TabPFN v2 封裝
│   │   └── online_models.py         # 嚴格延遲回饋 Online Learning（online_sgd, online_decay）
│   ├── backtest/
│   │   ├── engine.py                # 台股現股回測引擎（次日開盤成交、手續費/0.3%證交稅/滑價/風控）
│   │   ├── metrics.py               # CAGR、Sharpe、Sortino、Max DD、勝率、獲利因子等指標
│   │   └── baselines.py             # 規則型基準訊號
│   └── utils/
│       ├── config_manager.py        # YAML 設定讀取
│       ├── experiment_tracker.py    # 實驗目錄、模型 .joblib、交易明細與 index.csv 存檔
│       ├── logger.py                # 日誌工具
│       └── reproducibility.py       # 隨機種子設定
├── tests/
│   └── test_backtest_and_data.py    # 回測、手續費、風控、防呆與存檔單元測試
├── pyproject.toml                   # uv 專案依賴與 optional 群組設定
├── uv.lock                          # 鎖定套件版本（確保跨環境可重現）
└── README.md
```

---

## 環境安裝（使用 `uv`）

本專案全面使用 [`uv`](https://docs.astral.sh/uv/) 管理虛擬環境（`.venv`）與依賴鎖定檔（`uv.lock`）：

```bash
# 同步核心研究環境（會自動建立 .venv）
uv sync

# （選配）若要使用 TabPFN (TabFM) 或 LightGBM：
uv sync --extra tabfm
uv sync --extra lgbm
```

---

## 快速開始

### 1. 執行量化 EDA（檢視報酬分佈與 Rank IC）

```bash
# 預設讀取 config/config.yaml（2409.TW 友達 + 面板同業 + 宏觀 + 籌碼）
uv run python scripts/run_eda.py

# 套用到其他台股類股（例如 2344 華邦電 + 記憶體 preset）
uv run python scripts/run_eda.py --symbol 2344.TW --sector memory

# 自訂任意同業清單（例如航運股）
uv run python scripts/run_eda.py --symbol 2603.TW --peers 2609.TW 2615.TW
```

### 2. 執行規則型基準回測

```bash
uv run python scripts/run_baseline.py
```

### 3. 執行 Walk-Forward / Online Learning 實驗與樣本外回測

```bash
# 預設 2409.TW、core 11 欄特徵、10日與20日週期
uv run python scripts/run_ml_experiment.py --horizons 20 --tag baseline_20d

# 加入籌碼面精選特徵（13 欄）
uv run python scripts/run_ml_experiment.py --feature-set core_chips --horizons 20 --tag chips_20d

# 指定模型（可選: logistic, online_sgd, online_decay, tabpfn, hgb, rf, ensemble）
uv run python scripts/run_ml_experiment.py --horizons 20 --models logistic online_decay ensemble

# 測試固定停損 / 移動停利 / 趨勢續抱保護
uv run python scripts/run_ml_experiment.py --horizons 20 --stop-loss 0.12 --trailing-stop 0.15 --trend-hold-ma 20

# 換股實驗（2344 華邦電）
uv run python scripts/run_ml_experiment.py --symbol 2344.TW --sector memory --horizons 20 --tag winbond_20d
```

### 4. 執行單元測試

```bash
uv run python tests/test_backtest_and_data.py
```

---

## 更換分析標的（`config/config.yaml`）

在 `config/config.yaml` 中可透過兩種方式換股，系統會**自動排除目標股本身**並保留通用宏觀資產（`^TWII`、`^SOX`、`^IXIC`、`TWD=X`）：
1. 同時修改 `target.symbol` 與 `target.sector`（內建 `panel`、`memory`、`shipping`、`finance`、`ai_server` 五組同業清單；若標的與 preset 不符會發出警告）。
2. 或直接填寫 `target.peers: ["2609.TW", "2615.TW"]` 覆蓋預設同業。

---

## 實驗成果存檔

每次執行 `run_ml_experiment.py` 會自動在本機建立獨立實驗目錄（已加入 `.gitignore`，不會推上 GitHub）：

```
reports/experiments/
├── index.csv                                     # 跨實驗總索引表
└── YYYYMMDD_HHMMSS_<symbol>_<horizon>d_<tag>/
    ├── config_snapshot.json                      # 參數、git commit、特徵清單與完整指標
    ├── summary.csv                               # 策略回測比較表
    ├── oos_probabilities.csv                     # 逐日樣本外預測機率
    ├── equity_<strategy>.csv                     # 每日淨值曲線
    ├── trades_<strategy>.csv                     # 逐筆進出明細與出場原因
    ├── feature_importance_<model>.csv            # Permutation Feature Importance
    └── model_<model>_latest.joblib               # 最新 fold 訓練完成的模型本體
```

---

## 核心防洩漏設計與目前已知限制

### 已實作的防洩漏機制
- **跨時區對齊**：美股與匯率設定 `shift_days: 1`（`merge_asof(..., allow_exact_matches=False)`），T 日僅使用嚴格早於 T 日的外部收盤價。
- **除權息與減資還原**：採用 `yfinance` `auto_adjust=True`。
- **時序驗證隔離**：Walk-Forward 訓練與測試間保留 `purge_gap = horizon_days`；Online Learning 採嚴格延遲 `horizon_days` 標籤揭曉後才更新。
- **真實台股成交與成本**：T 日收盤訊號一律於 T+1 日開盤價成交，計入券商手續費折讓（低消 20 元）、賣出 0.3% 證交稅、滑價與整張股數。

### 目前已知限制（待研究改進）
- **尚無動態部位控管（Volatility Targeting）**：目前僅支援全倉（0% / 100%）進出，高波動股最大回撤仍偏高（`-45% ~ -52%`），且對單一機率門檻（`0.55 / 0.45`）敏感。
- **固定百分比停損易在高波動台股產生洗盤**：已實作可選停損／移動停利參數（預設關閉），實測顯示固定停損雖可壓低單筆極端虧損，但容易在震盪洗盤中被掃出場。
- **跨股風格差異大**：均值回歸股（如 2409 友達）與爆發趨勢股（如 2344 華邦電）適合的模型與出場邏輯差異顯著，尚無多股分散投資組合模組。

---

## 免責聲明

本專案僅供量化策略研究與學習用途，所有歷史回測績效不代表未來獲利，亦不構成任何投資建議。
