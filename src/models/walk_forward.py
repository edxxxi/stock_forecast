"""
Walk-Forward 滾動驗證與機器學習模型模組
Walk-Forward Validation & ML Models for Strategy Research

設計原則：
1. 嚴格時序擴展視窗（Expanding Window）+ Purge Gap（隔離期 = horizon_days），
   確保訓練集最後一筆的未來報酬標籤不會重疊到測試集，杜絕時間序列資料洩漏。
2. 所有縮放器與補值器皆包在 Pipeline 內，只在每個 fold 的訓練集 fit。
3. 內建線性基準（Logistic）、直方圖梯度提升樹（HistGradientBoosting / LightGBM 同架構）、
   隨機森林（RandomForest），以及多模型機率平均（Ensemble）。
4. 提供雙門檻滯後（Hysteresis）訊號轉換器，將模型機率轉為低換手率交易訊號。
"""
from dataclasses import dataclass
import os
from typing import Callable, Dict, List, Optional

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def make_model_factory(model_name: str, seed: int = 42) -> Callable[[], object]:
    """依名稱建立模型工廠函數。"""
    name = model_name.lower()

    if name == "logistic":
        return lambda: Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        C=0.5,
                        max_iter=1000,
                        class_weight="balanced",
                        random_state=seed,
                    ),
                ),
            ]
        )

    if name == "hgb":
        return lambda: HistGradientBoostingClassifier(
            max_depth=4,
            learning_rate=0.03,
            max_iter=200,
            min_samples_leaf=30,
            l2_regularization=1.0,
            random_state=seed,
        )

    if name == "rf":
        return lambda: Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=300,
                        max_depth=5,
                        min_samples_leaf=20,
                        class_weight="balanced_subsample",
                        random_state=seed,
                        n_jobs=-1,
                    ),
                ),
            ]
        )

    if name == "lightgbm":
        try:
            from lightgbm import LGBMClassifier
        except ImportError as exc:
            raise ImportError("尚未安裝 lightgbm，請先 pip install lightgbm 或改用 hgb") from exc

        return lambda: LGBMClassifier(
            n_estimators=200,
            learning_rate=0.03,
            max_depth=4,
            num_leaves=15,
            min_child_samples=30,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            class_weight="balanced",
            random_state=seed,
            verbose=-1,
        )

    if name == "tabpfn":
        return lambda: _TabPFNWindowWrapper(
            max_context_rows=1000,
            n_estimators=4,
            seed=seed,
        )

    raise ValueError(
        f"不支援的模型名稱: {model_name}（可用: logistic, hgb, rf, lightgbm, tabpfn）"
    )


class _TabPFNWindowWrapper:
    """
    TabPFN (Tabular Foundation Model) 封裝器：
    1. 將 skrub / tabpfn 模型快取導向專案內 data/cache/。
    2. 限制 In-Context 訓練視窗為最近 max_context_rows 筆（預設 1000 ≈ 4 年），
       兼顧 CPU 推論速度與市場景氣時效性。
    """

    def __init__(
        self,
        max_context_rows: int = 1000,
        n_estimators: int = 4,
        seed: int = 42,
    ):
        self.max_context_rows = max_context_rows
        self.n_estimators = n_estimators
        self.seed = seed
        self.imputer = SimpleImputer(strategy="median")
        self.model = None

    def fit(self, X, y):
        cache_root = os.path.abspath(os.path.join("data", "cache"))
        os.environ.setdefault("SKRUB_DATA_DIRECTORY", os.path.join(cache_root, "skrub"))
        os.environ.setdefault("TABPFN_MODEL_CACHE_DIR", os.path.join(cache_root, "tabpfn"))
        os.makedirs(os.environ["SKRUB_DATA_DIRECTORY"], exist_ok=True)
        os.makedirs(os.environ["TABPFN_MODEL_CACHE_DIR"], exist_ok=True)

        try:
            from tabpfn import TabPFNClassifier
            from tabpfn.constants import ModelVersion
        except ImportError as exc:
            raise ImportError("尚未安裝 tabpfn，請先執行: pip install tabpfn") from exc

        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y, dtype=int)
        if len(X_arr) > self.max_context_rows:
            X_arr = X_arr[-self.max_context_rows :]
            y_arr = y_arr[-self.max_context_rows :]

        X_imp = self.imputer.fit_transform(X_arr)
        self.model = TabPFNClassifier.create_default_for_version(
            ModelVersion.V2,
            n_estimators=self.n_estimators,
            device="auto",
            balance_probabilities=True,
            ignore_pretraining_limits=True,
            random_state=self.seed,
            show_progress_bar=False,
        )
        self.model.fit(X_imp, y_arr)
        return self

    def predict_proba(self, X):
        X_imp = self.imputer.transform(np.asarray(X, dtype=float))
        return self.model.predict_proba(X_imp)


@dataclass
class WalkForwardResult:
    """Walk-Forward 樣本外驗證結果。"""

    model_name: str
    oos_probabilities: pd.Series
    oos_metrics: Dict[str, float]
    feature_importance: pd.Series
    n_folds: int
    latest_model: Optional[object] = None


class WalkForwardValidator:
    """時序擴展視窗 Walk-Forward 驗證器（含 Purge Gap 防洩漏）。"""

    def __init__(
        self,
        min_train_days: int = 756,
        test_step_days: int = 126,
        purge_gap: int = 10,
        seed: int = 42,
        compute_importance: bool = True,
    ):
        """
        Args:
            min_train_days: 初始最短訓練樣本數（預設 756 ≈ 3 年台股交易日）
            test_step_days: 每次滾動測試視窗長度（預設 126 ≈ 半年）
            purge_gap: 訓練集尾端與測試集起點之間的隔離天數（應 >= horizon_days）
            seed: 隨機種子
            compute_importance: 是否在最後一個 fold 計算 Permutation Feature Importance
        """
        self.min_train_days = min_train_days
        self.test_step_days = test_step_days
        self.purge_gap = purge_gap
        self.seed = seed
        self.compute_importance = compute_importance

    def evaluate(
        self,
        df: pd.DataFrame,
        feature_cols: List[str],
        y: pd.Series,
        fwd_returns: pd.Series,
        model_name: str,
    ) -> WalkForwardResult:
        """
        執行 Walk-Forward 驗證並回傳連續樣本外（OOS）預測機率與統計指標。
        """
        factory = make_model_factory(model_name, seed=self.seed)

        n = len(df)
        oos_proba = pd.Series(np.nan, index=df.index, dtype=float)
        n_folds = 0
        latest_fitted_model = None
        last_model = None
        last_test_X = None
        last_test_y = None

        # 過濾掉特徵全為 NaN 的暖機列（例如前 60 天 MA60 尚未就緒）
        valid_feat_mask = df[feature_cols].notna().mean(axis=1) >= 0.8
        first_valid_pos = int(np.argmax(valid_feat_mask.values)) if valid_feat_mask.any() else 0

        test_start = first_valid_pos + self.min_train_days + self.purge_gap
        while test_start < n:
            test_end = min(test_start + self.test_step_days, n)
            train_end = test_start - self.purge_gap

            train_idx = df.index[first_valid_pos:train_end]
            test_idx = df.index[test_start:test_end]

            # 訓練集僅保留有明確標籤的樣本
            train_valid = y.loc[train_idx].notna()
            train_idx = train_idx[train_valid]

            if len(train_idx) < 100 or y.loc[train_idx].nunique() < 2:
                test_start = test_end
                continue

            X_train = df.loc[train_idx, feature_cols]
            y_train = y.loc[train_idx].astype(int)
            X_test = df.loc[test_idx, feature_cols]

            model = factory()
            model.fit(X_train, y_train)
            probs = model.predict_proba(X_test)[:, 1]
            oos_proba.loc[test_idx] = probs
            latest_fitted_model = model

            n_folds += 1
            test_y_valid = y.loc[test_idx].notna()
            if test_y_valid.sum() >= 20 and y.loc[test_idx[test_y_valid]].nunique() == 2:
                last_model = model
                last_test_X = X_test.loc[test_idx[test_y_valid]]
                last_test_y = y.loc[test_idx[test_y_valid]].astype(int)

            test_start = test_end

        # 計算整體樣本外分類與 Rank IC 指標
        eval_mask = oos_proba.notna() & y.notna() & fwd_returns.notna()
        if eval_mask.sum() > 0:
            y_true = y.loc[eval_mask].astype(int)
            p_pred = oos_proba.loc[eval_mask]
            r_true = fwd_returns.loc[eval_mask]

            acc = float(accuracy_score(y_true, (p_pred >= 0.5).astype(int)))
            auc = float(roc_auc_score(y_true, p_pred)) if y_true.nunique() == 2 else 0.5
            brier = float(brier_score_loss(y_true, p_pred))
            ic_val, _ = spearmanr(p_pred, r_true)
            rank_ic = float(ic_val) if np.isfinite(ic_val) else 0.0
        else:
            acc, auc, brier, rank_ic = 0.0, 0.5, 1.0, 0.0

        oos_metrics = {
            "oos_samples": int(eval_mask.sum()),
            "accuracy": acc,
            "roc_auc": auc,
            "brier_score": brier,
            "rank_ic": rank_ic,
        }

        # 計算特徵重要性（最後一個有效 OOS fold 的 Permutation Importance，避免訓練集偏誤）
        # TabPFN 在 CPU 上做 55 次重複推論較慢，預設跳過 permutation importance
        feat_imp = pd.Series(dtype=float)
        if (
            self.compute_importance
            and model_name.lower() != "tabpfn"
            and last_model is not None
            and last_test_X is not None
        ):
            perm = permutation_importance(
                last_model,
                last_test_X,
                last_test_y,
                scoring="roc_auc",
                n_repeats=5,
                random_state=self.seed,
            )
            feat_imp = pd.Series(perm.importances_mean, index=feature_cols).sort_values(ascending=False)

        return WalkForwardResult(
            model_name=model_name,
            oos_probabilities=oos_proba,
            oos_metrics=oos_metrics,
            feature_importance=feat_imp,
            n_folds=n_folds,
            latest_model=latest_fitted_model,
        )


def probabilities_to_signals(
    probabilities: pd.Series,
    entry_threshold: float = 0.55,
    exit_threshold: float = 0.45,
) -> pd.Series:
    """
    雙門檻滯後（Hysteresis）訊號轉換器：
    - 空手且機率 >= entry_threshold -> 進場做多 (1)
    - 持倉且機率 <= exit_threshold -> 出場空手 (0)
    - 介於兩門檻之間 -> 維持原倉位（降低換手率與台股手續費/證交稅）
    """
    pos = 0
    signals = []
    for p in probabilities:
        if pd.isna(p):
            signals.append(0)
            pos = 0
            continue
        if pos == 0 and p >= entry_threshold:
            pos = 1
        elif pos == 1 and p <= exit_threshold:
            pos = 0
        signals.append(pos)
    return pd.Series(signals, index=probabilities.index, dtype=int)
