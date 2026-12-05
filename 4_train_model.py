"""
Train a price-prediction model per market (Arasikere, Tiptur) using the
clean stationary feature table from step 3.

KEY DESIGN PRINCIPLES:
1. Stationarity & Scale Invariance:
   Target is log-return between tenders: log(Modal / modal_lag_1).
   Input features are log returns, rolling momentum sums, z-scores, intra-day
   spread skewness, cross-market freshness spreads, and INR-landed macro trends.

2. 4-Model SuperBlend Ensemble:
   Combines HuberRegressor (L1/L2 linear shrinkage), Ridge (L2 shrinkage),
   XGBRegressor (pseudo-Huber trees), and HistGradientBoostingRegressor
   (L1 absolute-error trees) with exponential time-decay sample weights.

3. Walk-Forward Cross-Validation & Calibrated Prediction Intervals:
   Evaluates across 5 expanding time windows (never shuffled) and computes
   empirical 80% prediction intervals from out-of-sample residuals.

OUTPUT:
  models/model_<market>.joblib       - trained SuperBlend model
  models/feature_cols_<market>.json  - exact feature list/order the model expects
  models/metrics_<market>.json       - validation MAE, MAPE, direction accuracy,
                                       and empirical interval quantiles
"""

import os
import json
import warnings
import numpy as np
import pandas as pd
import joblib

from model_utils import BlendRegressor, HAS_XGB

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FEATURES_CSV = os.path.join(BASE_DIR, "data", "features.csv")
MODELS_DIR = os.path.join(BASE_DIR, "models")

# Exclude raw absolute price levels, metadata, and raw dates from model inputs
EXCLUDE_COLS = {
    "Market", "Date", "Modal", "Min", "Max", "Arrivals", "target",
    "last_price", "modal_lag_1", "modal_lag_2", "modal_lag_3", "modal_lag_4", "modal_lag_5",
    "other_market_last_price", "year", "days_since_start", "day_of_week", "month",
    "is_tiptur_tenderday", "is_arsikere_tenderday", "arrivals_lag_1", "arrivals_roll_mean_4",
    "coconut_oil_price_usd_per_mt", "coconut_oil_price_change_1m", "usd_inr_rate",
    "rainfall_mm", "temp_c", "rainfall_roll_90"
}

N_CV_FOLDS = 5
MIN_TRAIN_FRACTION = 0.5


def load_features():
    return pd.read_csv(FEATURES_CSV, parse_dates=["Date"])


def get_feature_cols(df):
    return [c for c in df.columns if c not in EXCLUDE_COLS]


CANDIDATE_PARAMS = [
    {
        "ridge_alpha": 300.0,
        "huber_alpha": 50.0,
        "weights": (0.30, 0.25, 0.25, 0.20),
        "tree_params": {"max_depth": 2, "n_estimators": 150, "learning_rate": 0.03, "min_child_weight": 20},
    },
    {
        "ridge_alpha": 250.0,
        "huber_alpha": 40.0,
        "weights": (0.35, 0.30, 0.20, 0.15),
        "tree_params": {"max_depth": 2, "n_estimators": 140, "learning_rate": 0.025, "min_child_weight": 20},
    },
    {
        "ridge_alpha": 350.0,
        "huber_alpha": 60.0,
        "weights": (0.25, 0.20, 0.30, 0.25),
        "tree_params": {"max_depth": 3, "n_estimators": 120, "learning_rate": 0.03, "min_child_weight": 25},
    },
]


def walk_forward_cv(X, y, last_price, weights=None, n_folds=N_CV_FOLDS, min_train_frac=MIN_TRAIN_FRACTION, config=None):
    """
    Expanding-window walk-forward validation with exponential time-decay weighting.
    Returns per-fold metrics and out-of-sample log-return residuals.
    """
    n = len(X)
    start = int(n * min_train_frac)
    fold_edges = np.linspace(start, n, n_folds + 1).astype(int)

    results = []
    oos_resids = []
    for i in range(n_folds):
        train_end = fold_edges[i]
        test_end = fold_edges[i + 1]
        if train_end <= 25 or test_end <= train_end:
            continue

        X_train = X.iloc[:train_end].copy()
        med = X_train.median(numeric_only=True)
        X_train = X_train.fillna(med)
        X_test = X.iloc[train_end:test_end].fillna(med)

        y_train, y_test = y.iloc[:train_end], y.iloc[train_end:test_end]
        last_price_test = last_price.iloc[train_end:test_end]
        w_train = weights.iloc[:train_end] if weights is not None else None

        model = BlendRegressor(
            ridge_alpha=config.get("ridge_alpha", 300.0),
            huber_alpha=config.get("huber_alpha", 50.0),
            weights=config.get("weights", (0.30, 0.25, 0.25, 0.20)),
            tree_params=config.get("tree_params", {}),
        )
        model.fit(X_train, y_train, sample_weight=w_train)
        pred_log_return = model.predict(X_test)

        pred_price = last_price_test.values * np.exp(pred_log_return)
        actual_price = last_price_test.values * np.exp(y_test.values)

        mae = float(np.mean(np.abs(pred_price - actual_price)))
        mape = float(np.mean(np.abs((pred_price - actual_price) / actual_price)) * 100)
        naive_mape = float(np.mean(np.abs((last_price_test.values - actual_price) / actual_price)) * 100)

        nz = y_test.values != 0
        dir_acc = float((np.sign(pred_log_return[nz]) == np.sign(y_test.values[nz])).mean() * 100) if np.any(nz) else 50.0

        oos_resids.append(y_test.values - pred_log_return)
        results.append({
            "mae": mae,
            "mape": mape,
            "naive_mape": naive_mape,
            "dir_acc": dir_acc,
            "test_rows": len(X_test),
        })

    return results, oos_resids


def pick_best_config(X, y, last_price, weights=None):
    best_config, best_mape, best_results, best_resids = None, np.inf, None, None

    for config in CANDIDATE_PARAMS:
        results, resids = walk_forward_cv(X, y, last_price, weights=weights, config=config)
        avg_mape = float(np.mean([r["mape"] for r in results])) if results else np.inf
        print(
            f"    config: depth={config['tree_params']['max_depth']}, "
            f"ridge={config['ridge_alpha']}, weights={config['weights']} -> avg MAPE {avg_mape:.2f}%"
        )
        if avg_mape < best_mape:
            best_config, best_mape, best_results, best_resids = config, avg_mape, results, resids

    return best_config, best_results, best_resids


def train_one_market(df, market):
    g = df[df["Market"] == market].sort_values("Date").reset_index(drop=True)
    feature_cols = [c for c in get_feature_cols(g) if c in g.columns]

    valid = (
        g["modal_lag_1"].notna() & (g["modal_lag_1"] > 0) &
        g["Modal"].notna() & (g["Modal"] > 0) &
        g["target"].notna()
    )
    g = g[valid].reset_index(drop=True)

    X = g[feature_cols].copy()
    medians = X.median(numeric_only=True).to_dict()
    X = X.fillna(medians)

    y = g["target"]
    last_price = g["modal_lag_1"]

    # Exponential time-decay sample weights: recent regimes carry higher importance
    days_from_end = (g["Date"].max() - g["Date"]).dt.days
    weights = np.exp(-0.0003 * days_from_end)

    print(f"\n{market}: searching optimal SuperBlend configuration ({N_CV_FOLDS}-fold walk-forward CV)...")
    best_config, cv_results, oos_resids = pick_best_config(X, y, last_price, weights=weights)

    avg_mae = float(np.mean([r["mae"] for r in cv_results])) if cv_results else None
    avg_mape = float(np.mean([r["mape"] for r in cv_results])) if cv_results else None
    avg_naive = float(np.mean([r["naive_mape"] for r in cv_results])) if cv_results else None
    avg_dir = float(np.mean([r["dir_acc"] for r in cv_results])) if cv_results else None
    recent_mape = float(cv_results[-1]["mape"]) if cv_results else None

    print(f"  Best config: {best_config}")
    print(
        f"  Walk-forward avg over {len(cv_results)} folds: "
        f"MAE Rs {avg_mae:,.0f}, MAPE {avg_mape:.2f}% (vs naive {avg_naive:.2f}%), "
        f"Direction Accuracy {avg_dir:.1f}%"
    )
    for i, r in enumerate(cv_results):
        print(
            f"    fold {i+1}: MAE Rs {r['mae']:,.0f}, MAPE {r['mape']:.2f}% "
            f"(naive {r['naive_mape']:.2f}%), Dir {r['dir_acc']:.1f}% ({r['test_rows']} rows)"
        )

    # Calibrated empirical 80% prediction interval quantiles from recent OOS residuals
    residual_std = None
    resid_q10 = -0.04
    resid_q90 = 0.04
    if oos_resids:
        recent_resid = np.concatenate(oos_resids[-2:])  # most recent 2 folds (~last 3-4 years)
        if len(recent_resid) > 20:
            residual_std = float(np.std(recent_resid))
            resid_q10 = float(np.percentile(recent_resid, 10))
            resid_q90 = float(np.percentile(recent_resid, 90))

    # Final deployment model trained on full available history with time-decay weights
    final_model = BlendRegressor(
        ridge_alpha=best_config.get("ridge_alpha", 300.0),
        huber_alpha=best_config.get("huber_alpha", 50.0),
        weights=best_config.get("weights", (0.30, 0.25, 0.25, 0.20)),
        tree_params=best_config.get("tree_params", {}),
    )
    final_model.fit(X, y, sample_weight=weights)

    importances = getattr(final_model, "feature_importances_", None)
    top_features = []
    if importances is not None:
        order = np.argsort(importances)[::-1][:8]
        print("  Top features (final tree component):")
        for idx in order:
            feat_name = feature_cols[idx]
            imp_val = float(importances[idx])
            print(f"    {feat_name}: {imp_val:.3f}")
            top_features.append({"feature": feat_name, "importance": imp_val})

    model_label = "SuperBlend (Huber + Ridge + XGB + HGB)" if HAS_XGB else "SuperBlend (Huber + Ridge + RF + HGB)"

    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(final_model, os.path.join(MODELS_DIR, f"model_{market.lower()}.joblib"))
    with open(os.path.join(MODELS_DIR, f"feature_cols_{market.lower()}.json"), "w") as f:
        json.dump(feature_cols, f, indent=2)
    with open(os.path.join(MODELS_DIR, f"metrics_{market.lower()}.json"), "w") as f:
        json.dump({
            "model_type": model_label,
            "target": "log_return",
            "hyperparameters": best_config,
            "mae": avg_mae,
            "mape": avg_mape,
            "naive_mape": avg_naive,
            "recent_mape": recent_mape,
            "direction_accuracy": avg_dir,
            "residual_std_log_return": residual_std,
            "resid_q10": resid_q10,
            "resid_q90": resid_q90,
            "cv_folds": cv_results,
            "train_rows": len(X),
            "top_features": top_features,
            "trained_at": pd.Timestamp.now().isoformat(),
            "feature_medians": medians,
        }, f, indent=2)

    return final_model, feature_cols


def main():
    df = load_features()
    for market in sorted(df["Market"].unique()):
        train_one_market(df, market)

    print(f"\nAll models saved to {MODELS_DIR}/")


if __name__ == "__main__":
    main()
