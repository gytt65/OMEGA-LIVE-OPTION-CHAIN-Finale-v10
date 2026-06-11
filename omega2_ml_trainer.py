"""
OMEGA 2.0 ML Trainer
====================
Training pipeline for historical data from features.parquet.

Key improvements over frozen MLPricingCorrector:
- 23 clean features (no NIRV circularity), 20 active after dropping constants
- Recency decay 0.002 (0.020 starved LightGBM to 1 tree)
- MSE loss for LightGBM (Huber + temporal-CV early stopping stops at 1 iter)
- sklearn GBM fallback uses Huber loss
- No early stopping — full 200 estimators with strong regularization
- 8-combo hyperparam grid search with TimeSeriesSplit CV
- Tighter correction caps (±4% ATM, ±8% far OTM)
- Schema-versioned artifacts with p01/p99 feature bounds for drift detection
"""

import os
import time
import math
import warnings
import numpy as np
import pandas as pd
from typing import Dict, Optional, Tuple, Any

from omega2_ml_features import (
    Omega2FeatureBuilder,
    FEATURE_NAMES_V2,
    SCHEMA_VERSION,
)

# Optional imports with graceful degradation
try:
    import lightgbm as lgb
    HAS_LGBM = True
except ImportError:
    HAS_LGBM = False

try:
    from sklearn.ensemble import GradientBoostingRegressor
    from sklearn.model_selection import TimeSeriesSplit
    from sklearn.metrics import mean_absolute_error, mean_squared_error
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False

try:
    import joblib
    HAS_JOBLIB = True
except ImportError:
    HAS_JOBLIB = False

warnings.filterwarnings("ignore", category=UserWarning)

# ── Constants ────────────────────────────────────────────────────────────

LABEL_CLIP = 0.30           # clip residual_quote to ±30%
RECENCY_DECAY = 0.002       # exponential decay (0.020 too aggressive, starves LightGBM)
N_SPLITS = 5                # TimeSeriesSplit folds
EARLY_STOPPING_ROUNDS = 50  # LightGBM early stopping

# Hyperparam grid (8 combos)
PARAM_GRID = [
    {"max_depth": d, "learning_rate": lr, "colsample_bytree": cs}
    for d in [4, 6]
    for lr in [0.04, 0.08]
    for cs in [0.7, 0.9]
]

DEFAULT_LGBM_PARAMS = {
    "objective": "regression",  # MSE — Huber early-stops at 1 iter with temporal CV
    "n_estimators": 200,
    "num_leaves": 31,
    "min_child_samples": 20,
    "subsample": 0.8,
    "subsample_freq": 1,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "verbose": -1,
    "n_jobs": -1,
}


class Omega2Trainer:
    """Trains OMEGA 2.0 ML correction model on historical parquet data."""

    def __init__(self, data_dir: str = "omega_data"):
        self.data_dir = data_dir
        self.parquet_path = os.path.join(data_dir, "historical", "processed", "features.parquet")
        self.model = None
        self.scaler = None
        self.best_params = None
        self.train_meta: Dict[str, Any] = {}

    # ── Data Loading ───────────────────────────────────────────────────

    def prepare_dataset(self) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
        """
        Load parquet, filter, build features, return (X, y, metadata_df).

        Filters:
        - Drop rows where residual_quote is NaN
        - Drop rows where is_after_expiry == True
        - Clip residual_quote to ±LABEL_CLIP
        """
        if not os.path.exists(self.parquet_path):
            raise FileNotFoundError(f"Training data not found: {self.parquet_path}")

        df = pd.read_parquet(self.parquet_path)
        n_raw = len(df)

        # Filter out after-expiry rows
        if "is_after_expiry" in df.columns:
            df = df[df["is_after_expiry"] != True].copy()

        # Drop rows without target
        df = df.dropna(subset=["residual_quote"]).copy()
        n_usable = len(df)

        # Extract labels
        y = df["residual_quote"].clip(-LABEL_CLIP, LABEL_CLIP).values.astype(np.float64)

        # Build feature matrix (vectorized)
        X = Omega2FeatureBuilder.build_matrix_from_parquet(df)

        # Keep metadata for regime weighting and diagnostics
        meta = df[["timestamp", "strike_price", "underlying_spot_price", "option_type"]].copy()
        if "nirv_regime" in df.columns:
            meta["nirv_regime"] = df["nirv_regime"]
        else:
            meta["nirv_regime"] = "unknown"

        self.train_meta = {
            "n_raw": n_raw,
            "n_usable": n_usable,
            "n_features": X.shape[1],
            "label_std": float(np.std(y)),
            "label_mean": float(np.mean(y)),
        }

        print(f"[OMEGA2] Loaded {n_raw} rows → {n_usable} usable, {X.shape[1]} features")
        print(f"[OMEGA2] Label stats: mean={np.mean(y):.4f}, std={np.std(y):.4f}, "
              f"min={np.min(y):.4f}, max={np.max(y):.4f}")

        return X, y, meta

    # ── Sample Weighting ───────────────────────────────────────────────

    @staticmethod
    def _compute_sample_weights(n: int, regime_labels: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Compute sample weights with exponential recency decay.
        Newer samples get higher weight.
        """
        # Recency weights: w_i = exp(-decay * (n - 1 - i))
        indices = np.arange(n, dtype=np.float64)
        recency_w = np.exp(-RECENCY_DECAY * (n - 1 - indices))

        # Normalize to mean=1
        recency_w = recency_w / np.mean(recency_w)

        return recency_w

    # ── Training ───────────────────────────────────────────────────────

    def train_and_evaluate(
        self,
        X: Optional[np.ndarray] = None,
        y: Optional[np.ndarray] = None,
        meta: Optional[pd.DataFrame] = None,
    ) -> Dict[str, Any]:
        """
        Full training pipeline: prepare data (if not provided), grid search, evaluate.
        Returns metrics dict.
        """
        if X is None or y is None:
            X, y, meta = self.prepare_dataset()

        if not HAS_SKLEARN:
            raise ImportError("scikit-learn is required for OMEGA 2.0 training")

        # Identify and drop constant features (zero variance)
        feature_std = np.std(X, axis=0)
        active_mask = feature_std > 1e-10
        n_dropped = (~active_mask).sum()
        if n_dropped > 0:
            dropped_names = [FEATURE_NAMES_V2[i] for i in range(len(FEATURE_NAMES_V2)) if not active_mask[i]]
            print(f"[OMEGA2] Dropping {n_dropped} constant features: {dropped_names}")
            self._active_mask = active_mask
            self._active_features = [FEATURE_NAMES_V2[i] for i in range(len(FEATURE_NAMES_V2)) if active_mask[i]]
            X = X[:, active_mask]
        else:
            self._active_mask = active_mask
            self._active_features = list(FEATURE_NAMES_V2)

        # Clip extreme outliers per feature (winsorize at 1st/99th percentile)
        # Also persist bounds for live drift detection
        active_names = self._active_features
        self._feature_bounds: Dict[str, Tuple[float, float]] = {}
        for col_i in range(X.shape[1]):
            p1, p99 = np.percentile(X[:, col_i], [1, 99])
            self._feature_bounds[active_names[col_i]] = (float(p1), float(p99))
            X[:, col_i] = np.clip(X[:, col_i], p1, p99)

        # No scaler for tree models — trees are scale-invariant
        self.scaler = None

        # Sample weights
        regime_labels = meta["nirv_regime"].values if meta is not None and "nirv_regime" in meta.columns else None
        weights = self._compute_sample_weights(len(y), regime_labels)

        # TimeSeriesSplit — use last fold for final test metrics
        tscv = TimeSeriesSplit(n_splits=N_SPLITS)
        folds = list(tscv.split(X))

        if HAS_LGBM:
            results = self._train_lgbm(X, y, weights, folds)
        else:
            print("[OMEGA2] LightGBM not available, falling back to sklearn GBM")
            results = self._train_sklearn(X, y, weights, folds)

        return results

    def _train_lgbm(
        self,
        X: np.ndarray,
        y: np.ndarray,
        weights: np.ndarray,
        folds: list,
    ) -> Dict[str, Any]:
        """Train with LightGBM + hyperparam grid search (no early stopping)."""
        best_score = float("inf")
        best_params = None

        for params in PARAM_GRID:
            merged = {**DEFAULT_LGBM_PARAMS, **params}
            oof_preds = np.zeros(len(y))
            oof_counts = np.zeros(len(y))

            for train_idx, val_idx in folds:
                model = lgb.LGBMRegressor(**merged)
                model.fit(
                    X[train_idx], y[train_idx],
                    sample_weight=weights[train_idx],
                )
                oof_preds[val_idx] = model.predict(X[val_idx])
                oof_counts[val_idx] = 1

            # Evaluate OOF predictions (only on indices that were in validation)
            valid_mask = oof_counts > 0
            oof_mae = mean_absolute_error(y[valid_mask], oof_preds[valid_mask])

            if oof_mae < best_score:
                best_score = oof_mae
                best_params = params

        # Retrain best model on training fold, evaluate on last fold
        train_idx, test_idx = folds[-1]
        merged = {**DEFAULT_LGBM_PARAMS, **best_params}
        self.model = lgb.LGBMRegressor(**merged)
        self.model.fit(X[train_idx], y[train_idx], sample_weight=weights[train_idx])
        self.best_params = best_params

        # Test metrics on held-out last fold
        return self._compute_metrics(X, y, test_idx, "lgbm", best_params, best_score)

    def _train_sklearn(
        self,
        X: np.ndarray,
        y: np.ndarray,
        weights: np.ndarray,
        folds: list,
    ) -> Dict[str, Any]:
        """Fallback: sklearn GradientBoostingRegressor with Huber loss."""
        best_score = float("inf")
        best_params = None

        # Reduced grid for sklearn (slower)
        sklearn_grid = [
            {"max_depth": 4, "learning_rate": 0.04, "max_features": 0.7},
            {"max_depth": 4, "learning_rate": 0.08, "max_features": 0.9},
            {"max_depth": 6, "learning_rate": 0.04, "max_features": 0.9},
            {"max_depth": 6, "learning_rate": 0.08, "max_features": 0.7},
        ]

        for params in sklearn_grid:
            oof_preds = np.zeros(len(y))
            oof_counts = np.zeros(len(y))

            for train_idx, val_idx in folds:
                model = GradientBoostingRegressor(
                    loss="huber",
                    alpha=0.95,
                    n_estimators=300,
                    min_samples_leaf=20,
                    subsample=0.8,
                    **params,
                )
                model.fit(X[train_idx], y[train_idx], sample_weight=weights[train_idx])
                oof_preds[val_idx] = model.predict(X[val_idx])
                oof_counts[val_idx] = 1

            valid_mask = oof_counts > 0
            oof_mae = mean_absolute_error(y[valid_mask], oof_preds[valid_mask])

            if oof_mae < best_score:
                best_score = oof_mae
                best_params = params

        # Retrain on all-but-last fold
        train_idx, test_idx = folds[-1]
        self.model = GradientBoostingRegressor(
            loss="huber",
            alpha=0.95,
            n_estimators=300,
            min_samples_leaf=20,
            subsample=0.8,
            **best_params,
        )
        self.model.fit(X[train_idx], y[train_idx], sample_weight=weights[train_idx])
        self.best_params = best_params

        return self._compute_metrics(X, y, test_idx, "sklearn_gbm", best_params, best_score)

    # ── Evaluation ─────────────────────────────────────────────────────

    def _compute_metrics(
        self,
        X: np.ndarray,
        y: np.ndarray,
        test_idx: np.ndarray,
        engine: str,
        best_params: dict,
        oof_mae: float,
    ) -> Dict[str, Any]:
        """Compute test-set metrics."""
        y_test = y[test_idx]
        preds = self.model.predict(X[test_idx])

        mae = mean_absolute_error(y_test, preds)
        rmse = math.sqrt(mean_squared_error(y_test, preds))
        bias = float(np.mean(preds - y_test))

        # Direction hit rate: does prediction sign match label sign?
        nonzero_mask = y_test != 0
        if nonzero_mask.sum() > 0:
            direction_hits = np.sign(preds[nonzero_mask]) == np.sign(y_test[nonzero_mask])
            direction_hit_rate = float(np.mean(direction_hits))
        else:
            direction_hit_rate = 0.0

        # Signed correlation
        if len(y_test) > 2:
            signed_corr = float(np.corrcoef(preds, y_test)[0, 1])
            if math.isnan(signed_corr):
                signed_corr = 0.0
        else:
            signed_corr = 0.0

        # Feature importance (top 10) — use active feature names
        active_names = getattr(self, "_active_features", FEATURE_NAMES_V2)
        importance = {}
        if hasattr(self.model, "feature_importances_"):
            imp = self.model.feature_importances_
            top_idx = np.argsort(imp)[::-1][:10]
            importance = {active_names[i]: float(imp[i]) for i in top_idx if i < len(active_names)}

        results = {
            "engine": engine,
            "schema_version": SCHEMA_VERSION,
            "n_train": len(X) - len(test_idx),
            "n_test": len(test_idx),
            "best_params": best_params,
            "oof_mae": float(oof_mae),
            "mae_test": float(mae),
            "rmse_test": float(rmse),
            "bias_test": float(bias),
            "direction_hit_rate_test": direction_hit_rate,
            "signed_corr_test": signed_corr,
            "feature_importance_top10": importance,
            "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }

        self.train_meta.update(results)

        print(f"\n[OMEGA2] ═══ Training Results ({engine}) ═══")
        print(f"  Best params: {best_params}")
        print(f"  OOF MAE:     {oof_mae:.4f}")
        print(f"  Test MAE:    {mae:.4f}")
        print(f"  Test RMSE:   {rmse:.4f}")
        print(f"  Test Bias:   {bias:.6f}")
        print(f"  Direction hit rate: {direction_hit_rate:.1%}")
        print(f"  Signed correlation: {signed_corr:.4f}")
        print(f"  Top features: {list(importance.keys())[:5]}")

        return results

    # ── Persistence ────────────────────────────────────────────────────

    def save(self, path: Optional[str] = None) -> str:
        """Save model + scaler + metadata as joblib artifact."""
        if not HAS_JOBLIB:
            raise ImportError("joblib is required to save OMEGA 2.0 model")

        if self.model is None:
            raise ValueError("No trained model to save. Call train_and_evaluate() first.")

        if path is None:
            path = os.path.join(self.data_dir, "omega2_model.joblib")

        os.makedirs(os.path.dirname(path), exist_ok=True)

        artifact = {
            "model": self.model,
            "scaler": self.scaler,  # None for tree models
            "feature_names": FEATURE_NAMES_V2,
            "active_features": getattr(self, "_active_features", FEATURE_NAMES_V2),
            "active_mask": getattr(self, "_active_mask", np.ones(len(FEATURE_NAMES_V2), dtype=bool)).tolist(),
            "feature_bounds": getattr(self, "_feature_bounds", {}),  # p01/p99 for drift detection
            "schema_version": SCHEMA_VERSION,
            "best_params": self.best_params,
            "train_meta": self.train_meta,
            "engine": "lgbm" if HAS_LGBM else "sklearn_gbm",
            "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }

        joblib.dump(artifact, path)
        print(f"[OMEGA2] Model saved to {path}")
        return path

    @staticmethod
    def load(path: str = "omega_data/omega2_model.joblib") -> Dict[str, Any]:
        """Load and validate a saved model artifact."""
        if not HAS_JOBLIB:
            raise ImportError("joblib is required to load OMEGA 2.0 model")

        if not os.path.exists(path):
            raise FileNotFoundError(f"Model artifact not found: {path}")

        artifact = joblib.load(path)

        # Schema version check
        saved_version = artifact.get("schema_version", "unknown")
        if saved_version != SCHEMA_VERSION:
            raise ValueError(
                f"Schema mismatch: artifact has {saved_version}, "
                f"expected {SCHEMA_VERSION}. Retrain required."
            )

        # Feature name check
        saved_features = artifact.get("feature_names", [])
        if saved_features != FEATURE_NAMES_V2:
            raise ValueError(
                f"Feature mismatch: artifact has {len(saved_features)} features, "
                f"expected {len(FEATURE_NAMES_V2)}. Retrain required."
            )

        return artifact


# ── CLI entry point ──────────────────────────────────────────────────────

if __name__ == "__main__":
    trainer = Omega2Trainer()
    X, y, meta = trainer.prepare_dataset()
    results = trainer.train_and_evaluate(X, y, meta)
    trainer.save()
    print("\n[OMEGA2] Training complete.")
