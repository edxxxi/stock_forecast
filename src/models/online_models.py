"""
延遲回饋線上學習模組（Online Learning with Delayed Labels）
Delayed-Feedback Online Learning for Non-Stationary Financial Markets

設計原則：
1. 嚴格延遲回饋（Zero Look-Ahead）：
   預測未來 H 日報酬時，第 t 天的真實標籤 y[t] 要到第 t + H 天收盤才揭曉。
   因此第 t 天只能用 <= t - H 已揭曉的歷史標籤來更新模型。
2. 零額外編譯依賴，內建兩種針對景氣循環切換設計的線上模型：
   - online_sgd:   EWMA 線上標準化 + SGDClassifier(log_loss) 逐日 partial_fit
   - online_decay: 指數時間衰減權重（半衰期 1 年）+ 每月（21 交易日）滾動更新，
                   持續遺忘舊景氣時代、快速適應新盤勢。
"""
from typing import List

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import accuracy_score, brier_score_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

from .walk_forward import WalkForwardResult


class EWMAStandardizer:
    """指數移動平均線上標準化器（可隨市場波動狀態自動調整尺度）。"""

    def __init__(self, n_features: int, alpha: float = 0.01):
        self.alpha = alpha
        self.mean = np.zeros(n_features, dtype=float)
        self.var = np.ones(n_features, dtype=float)
        self.initialized = False

    def fit_initial(self, X: np.ndarray) -> np.ndarray:
        self.mean = np.nanmean(X, axis=0)
        self.var = np.nanvar(X, axis=0)
        self.var = np.where(self.var < 1e-8, 1.0, self.var)
        self.initialized = True
        return self.transform(X)

    def update_one(self, x: np.ndarray):
        x_clean = np.where(np.isfinite(x), x, self.mean)
        if not self.initialized:
            self.mean = x_clean.copy()
            self.var = np.ones_like(x_clean)
            self.initialized = True
            return
        delta = x_clean - self.mean
        self.mean += self.alpha * delta
        self.var = (1.0 - self.alpha) * (self.var + self.alpha * (delta ** 2))
        self.var = np.where(self.var < 1e-8, 1.0, self.var)

    def transform(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=float)
        X_clean = np.where(np.isfinite(X_arr), X_arr, self.mean)
        z = (X_clean - self.mean) / np.sqrt(self.var)
        return np.clip(z, -5.0, 5.0)


class DelayedOnlineValidator:
    """嚴格延遲回饋的線上學習驗證器（與 WalkForwardValidator 共用同一 OOS 起點）。"""

    def __init__(
        self,
        min_train_days: int = 756,
        horizon_days: int = 20,
        seed: int = 42,
        half_life_days: int = 252,
        decay_update_freq: int = 21,
    ):
        self.min_train_days = min_train_days
        self.horizon_days = horizon_days
        self.seed = seed
        self.half_life_days = half_life_days
        self.decay_update_freq = decay_update_freq

    def evaluate(
        self,
        df: pd.DataFrame,
        feature_cols: List[str],
        y: pd.Series,
        fwd_returns: pd.Series,
        model_name: str,
    ) -> WalkForwardResult:
        name = model_name.lower()
        if name == "online_sgd":
            return self._eval_online_sgd(df, feature_cols, y, fwd_returns)
        if name == "online_decay":
            return self._eval_online_decay(df, feature_cols, y, fwd_returns)
        raise ValueError(f"不支援的線上模型: {model_name}（可用: online_sgd, online_decay）")

    def _eval_online_sgd(
        self,
        df: pd.DataFrame,
        feature_cols: List[str],
        y: pd.Series,
        fwd_returns: pd.Series,
    ) -> WalkForwardResult:
        X_all = df[feature_cols].to_numpy(dtype=float)
        y_all = y.to_numpy(dtype=float)
        n = len(df)
        oos_proba = pd.Series(np.nan, index=df.index, dtype=float)

        valid_feat_mask = df[feature_cols].notna().mean(axis=1) >= 0.8
        first_valid_pos = int(np.argmax(valid_feat_mask.values)) if valid_feat_mask.any() else 0
        oos_start = first_valid_pos + self.min_train_days + self.horizon_days

        # 1. 暖機期：僅使用已揭曉標籤 [first_valid_pos, oos_start - horizon_days)
        warmup_end = min(oos_start - self.horizon_days, n)
        warm_X = X_all[first_valid_pos:warmup_end]
        warm_y = y_all[first_valid_pos:warmup_end]
        warm_mask = np.isfinite(warm_y)

        scaler = EWMAStandardizer(n_features=len(feature_cols), alpha=0.01)
        warm_X_scaled = scaler.fit_initial(warm_X[warm_mask])

        clf = SGDClassifier(
            loss="log_loss",
            penalty="l2",
            alpha=0.02,
            learning_rate="constant",
            eta0=0.01,
            random_state=self.seed,
        )
        # 暖機做幾個 epoch 讓初始權重收斂
        classes = np.array([0, 1])
        y_warm_int = warm_y[warm_mask].astype(int)
        for _ in range(5):
            clf.partial_fit(warm_X_scaled, y_warm_int, classes=classes)

        # 2. 樣本外逐日延遲更新 + 推論
        updates = 0
        for pos in range(oos_start, n):
            matured_pos = pos - self.horizon_days
            if matured_pos >= first_valid_pos and np.isfinite(y_all[matured_pos]):
                x_mat = X_all[matured_pos]
                scaler.update_one(x_mat)
                x_mat_z = scaler.transform(x_mat.reshape(1, -1))
                clf.partial_fit(x_mat_z, np.array([int(y_all[matured_pos])]))
                updates += 1

            x_cur_z = scaler.transform(X_all[pos].reshape(1, -1))
            oos_proba.iloc[pos] = float(clf.predict_proba(x_cur_z)[0, 1])

        return self._package_result(
            model_name="online_sgd",
            oos_proba=oos_proba,
            y=y,
            fwd_returns=fwd_returns,
            n_updates=updates,
            latest_model={"scaler": scaler, "clf": clf},
        )

    def _eval_online_decay(
        self,
        df: pd.DataFrame,
        feature_cols: List[str],
        y: pd.Series,
        fwd_returns: pd.Series,
    ) -> WalkForwardResult:
        X_all = df[feature_cols].to_numpy(dtype=float)
        y_all = y.to_numpy(dtype=float)
        n = len(df)
        oos_proba = pd.Series(np.nan, index=df.index, dtype=float)

        valid_feat_mask = df[feature_cols].notna().mean(axis=1) >= 0.8
        first_valid_pos = int(np.argmax(valid_feat_mask.values)) if valid_feat_mask.any() else 0
        oos_start = first_valid_pos + self.min_train_days + self.horizon_days

        decay_rate = np.log(2.0) / max(self.half_life_days, 1)
        updates = 0
        latest_bundle = None

        pos = oos_start
        while pos < n:
            step_end = min(pos + self.decay_update_freq, n)
            train_end = pos - self.horizon_days

            X_tr = X_all[first_valid_pos:train_end]
            y_tr = y_all[first_valid_pos:train_end]
            valid = np.isfinite(y_tr)
            X_tr = X_tr[valid]
            y_tr = y_tr[valid].astype(int)

            if len(y_tr) >= 100 and len(np.unique(y_tr)) == 2:
                # 越近期權重越高，指數衰減遺忘遠古景氣
                ages = np.arange(len(y_tr) - 1, -1, -1, dtype=float)
                weights = np.exp(-decay_rate * ages)

                imputer = SimpleImputer(strategy="median")
                scaler = StandardScaler()
                X_tr_proc = scaler.fit_transform(imputer.fit_transform(X_tr))

                clf = LogisticRegression(
                    C=0.5,
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=self.seed,
                )
                clf.fit(X_tr_proc, y_tr, sample_weight=weights)

                X_te_proc = scaler.transform(imputer.transform(X_all[pos:step_end]))
                oos_proba.iloc[pos:step_end] = clf.predict_proba(X_te_proc)[:, 1]

                updates += 1
                latest_bundle = {"imputer": imputer, "scaler": scaler, "clf": clf}

            pos = step_end

        return self._package_result(
            model_name="online_decay",
            oos_proba=oos_proba,
            y=y,
            fwd_returns=fwd_returns,
            n_updates=updates,
            latest_model=latest_bundle,
        )

    @staticmethod
    def _package_result(
        model_name: str,
        oos_proba: pd.Series,
        y: pd.Series,
        fwd_returns: pd.Series,
        n_updates: int,
        latest_model: object,
    ) -> WalkForwardResult:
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

        return WalkForwardResult(
            model_name=model_name,
            oos_probabilities=oos_proba,
            oos_metrics={
                "oos_samples": int(eval_mask.sum()),
                "accuracy": acc,
                "roc_auc": auc,
                "brier_score": brier,
                "rank_ic": rank_ic,
            },
            feature_importance=pd.Series(dtype=float),
            n_folds=n_updates,
            latest_model=latest_model,
        )
