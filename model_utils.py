"""
Shared model-building and inference feature-construction code used by:
  - 4_train_model.py (train/save models)
  - 5_generate_dashboard.py (dashboard forecasts)
  - 6_send_sms_forecast.py (SMS forecast)

Keeping BlendRegressor and build_next_tender_features in one shared module
guarantees that joblib deserialization works everywhere and that training and
inference compute the exact same stationary features with zero drift.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge, HuberRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

try:
    from xgboost import XGBRegressor
    HAS_XGB = True
except ImportError:
    HAS_XGB = False


# Core stationary trend, mean-reversion, spread, and calendar features
# used by the regularized linear models (Huber + Ridge)
CORE_LINEAR_FEATS = [
    "ret_lag_1", "ret_lag_2", "ret_sum_4", "ret_sum_12",
    "trend_gap_4", "trend_gap_12", "ewma_gap_6", "price_accel", "zscore_12",
    "spread_other", "spread_other_fresh", "other_ret_1", "other_ret_1_fresh",
    "other_ret_2", "range_pct_lag1", "modal_pos_lag1",
    "is_festival_window", "is_first_tender_of_week", "oil_inr_chg_30d"
]


class BlendRegressor:
    """
    4-model SuperBlend ensemble for stationary commodity return prediction:
      1. HuberRegressor (robust L1/L2 linear shrinkage on core signals)
      2. Ridge (L2 linear shrinkage on core signals)
      3. XGBRegressor (shallow regularized gradient boosted trees)
      4. HistGradientBoostingRegressor (L1 absolute-error boosted trees)

    Trains with target winsorization (1st-99th percentile) and sample weights
    so recent price regimes carry higher importance than distant years.
    """

    def __init__(self, ridge_alpha=300.0, huber_alpha=50.0,
                 weights=(0.30, 0.25, 0.25, 0.20), tree_params=None):
        self.ridge_alpha = ridge_alpha
        self.huber_alpha = huber_alpha
        self.weights = weights  # (huber, ridge, xgb, hgb)
        self.tree_params = tree_params or {}

        self.huber = make_pipeline(
            StandardScaler(),
            HuberRegressor(alpha=self.huber_alpha, max_iter=500, epsilon=1.35)
        )
        self.ridge = make_pipeline(
            StandardScaler(),
            Ridge(alpha=self.ridge_alpha)
        )

        if HAS_XGB:
            xgb_defaults = dict(
                n_estimators=150, max_depth=2, learning_rate=0.03,
                subsample=0.75, colsample_bytree=0.75, min_child_weight=20,
                reg_lambda=10.0, objective="reg:pseudohubererror", random_state=42
            )
            xgb_defaults.update(self.tree_params)
            self.xgb = XGBRegressor(**xgb_defaults)
        else:
            rf_defaults = dict(
                n_estimators=200, max_depth=4, min_samples_leaf=5,
                random_state=42, n_jobs=-1
            )
            self.xgb = RandomForestRegressor(**rf_defaults)

        hgb_depth = min(4, int(self.tree_params.get("max_depth", 2)) + 1)
        self.hgb = HistGradientBoostingRegressor(
            loss="absolute_error",
            max_iter=int(self.tree_params.get("n_estimators", 150)),
            max_depth=hgb_depth,
            learning_rate=float(self.tree_params.get("learning_rate", 0.03)),
            min_samples_leaf=int(self.tree_params.get("min_child_weight", 25)),
            l2_regularization=10.0,
            random_state=42,
        )

        self.feature_names_in_ = None
        self.core_feats = None

    def fit(self, X, y, sample_weight=None):
        if hasattr(X, "columns"):
            self.feature_names_in_ = list(X.columns)
            self.core_feats = [c for c in CORE_LINEAR_FEATS if c in X.columns]
            if not self.core_feats:
                self.core_feats = self.feature_names_in_
            X_df = X
        else:
            X_df = pd.DataFrame(X)
            self.feature_names_in_ = list(range(X_df.shape[1]))
            self.core_feats = self.feature_names_in_

        # Winsorize targets to [1%, 99%] to protect against extreme typo spikes
        y_arr = np.asarray(y, dtype=float)
        q_low, q_high = np.percentile(y_arr, 1), np.percentile(y_arr, 99)
        y_clipped = np.clip(y_arr, q_low, q_high)

        sw = np.asarray(sample_weight, dtype=float) if sample_weight is not None else None

        if sw is not None:
            self.huber.fit(X_df[self.core_feats], y_clipped, huberregressor__sample_weight=sw)
            self.ridge.fit(X_df[self.core_feats], y_clipped, ridge__sample_weight=sw)
            self.xgb.fit(X_df, y_clipped, sample_weight=sw)
            self.hgb.fit(X_df, y_clipped, sample_weight=sw)
        else:
            self.huber.fit(X_df[self.core_feats], y_clipped)
            self.ridge.fit(X_df[self.core_feats], y_clipped)
            self.xgb.fit(X_df, y_clipped)
            self.hgb.fit(X_df, y_clipped)

        return self

    def predict(self, X):
        if hasattr(X, "columns"):
            X_df = X
        else:
            X_df = pd.DataFrame(X, columns=self.feature_names_in_)

        w_hub, w_rid, w_xgb, w_hgb = self.weights
        p_hub = self.huber.predict(X_df[self.core_feats])
        p_rid = self.ridge.predict(X_df[self.core_feats])
        p_xgb = self.xgb.predict(X_df)
        p_hgb = self.hgb.predict(X_df)
        return w_hub * p_hub + w_rid * p_rid + w_xgb * p_xgb + w_hgb * p_hgb

    @property
    def feature_importances_(self):
        if hasattr(self.xgb, "feature_importances_"):
            return self.xgb.feature_importances_
        return np.ones(len(self.feature_names_in_)) / len(self.feature_names_in_)


class SeedEnsembleRegressor:
    """
    Kept for backward compatibility with previous saved models.
    """

    def __init__(self, params=None, n_seeds=5, base_seed=42):
        self.params = params or {}
        self.n_seeds = n_seeds
        self.base_seed = base_seed
        self.models = []

    def fit(self, X, y, sample_weight=None):
        self.models = []
        for i in range(self.n_seeds):
            p = dict(self.params)
            p["random_state"] = self.base_seed + i
            if HAS_XGB:
                defaults = dict(n_estimators=150, max_depth=3, learning_rate=0.03,
                                subsample=0.8, colsample_bytree=0.8)
                defaults.update(p)
                m = XGBRegressor(**defaults)
            else:
                defaults = dict(n_estimators=200, max_depth=5, min_samples_leaf=3, n_jobs=-1)
                defaults.update(p)
                m = RandomForestRegressor(**defaults)
            m.fit(X, y, sample_weight=sample_weight)
            self.models.append(m)
        return self

    def predict(self, X):
        preds = np.column_stack([m.predict(X) for m in self.models])
        return preds.mean(axis=1)

    @property
    def feature_importances_(self):
        return np.mean([m.feature_importances_ for m in self.models], axis=0)


def make_model(params=None):
    model_type = "SuperBlend (Huber + Ridge + XGB + HGB)" if HAS_XGB else "SuperBlend (Huber + Ridge + RF + HGB)"
    return BlendRegressor(tree_params=params), model_type


def build_next_tender_features(market, market_hist, other_hist, target_date,
                               festival_flag, feature_cols, metrics):
    """
    Canonical stationary feature builder shared across dashboard and SMS forecast.
    Mirrors 3_build_features.py feature definitions exactly so inference never
    diverges from training.
    """
    g = market_hist.sort_values("Date").reset_index(drop=True)
    medians = metrics.get("feature_medians", {})

    prices = g["Modal"].astype(float)
    lp = np.log(prices)
    r = lp.diff().dropna()

    # Recent log returns
    rets_list = r.tolist()
    ret_lag_1 = float(rets_list[-1]) if len(rets_list) >= 1 else 0.0
    ret_lag_2 = float(rets_list[-2]) if len(rets_list) >= 2 else 0.0
    ret_lag_3 = float(rets_list[-3]) if len(rets_list) >= 3 else 0.0
    ret_lag_4 = float(rets_list[-4]) if len(rets_list) >= 4 else 0.0
    ret_lag_5 = float(rets_list[-5]) if len(rets_list) >= 5 else 0.0

    ret_sum_4 = float(sum(rets_list[-4:])) if len(rets_list) >= 2 else 0.0
    ret_sum_12 = float(sum(rets_list[-12:])) if len(rets_list) >= 4 else 0.0
    vol_4 = float(np.std(rets_list[-4:], ddof=1)) if len(rets_list) >= 2 else 0.02
    vol_12 = float(np.std(rets_list[-12:], ddof=1)) if len(rets_list) >= 4 else 0.03

    last_lp = float(lp.iloc[-1])
    mean_4 = float(prices.tail(4).mean())
    mean_12 = float(prices.tail(12).mean())
    mean_26 = float(prices.tail(26).mean())
    trend_gap_4 = float(last_lp - np.log(mean_4))
    trend_gap_12 = float(last_lp - np.log(mean_12))
    trend_gap_26 = float(last_lp - np.log(mean_26))
    ewma_gap_6 = float(last_lp - lp.ewm(span=6, min_periods=2).mean().iloc[-1])

    price_accel = ret_lag_1 - ret_lag_2
    zscore_12 = trend_gap_12 / (vol_12 + 0.01)
    zscore_26 = trend_gap_26 / (vol_12 + 0.01)
    up_ratio_8 = float(np.mean([1.0 if x > 0 else 0.0 for x in rets_list[-8:]])) if len(rets_list) >= 3 else 0.5

    # Intra-day range & modal skewness from last tender
    last_modal = float(prices.iloc[-1])
    last_min = float(g["Min"].iloc[-1]) if "Min" in g and pd.notna(g["Min"].iloc[-1]) else last_modal
    last_max = float(g["Max"].iloc[-1]) if "Max" in g and pd.notna(g["Max"].iloc[-1]) else last_modal
    rng = max(0.0, last_max - last_min)
    range_pct_lag1 = rng / last_modal if last_modal > 0 else 0.0
    modal_pos_lag1 = float(np.clip((last_modal - last_min) / rng, 0.0, 1.0)) if rng > 0 else 0.5

    # Arrivals shock
    if "Arrivals" in g and len(g) >= 4:
        arr_log = np.log1p(g["Arrivals"].clip(lower=0).astype(float))
        arr_ratio = float(arr_log.iloc[-1] - arr_log.tail(12).mean())
        arr_chg_1 = float(arr_log.iloc[-1] - arr_log.iloc[-2]) if len(arr_log) >= 2 else 0.0
    else:
        arr_ratio, arr_chg_1 = 0.0, 0.0

    last_dt = g["Date"].iloc[-1].to_pydatetime()
    raw_gap = (target_date - last_dt).days
    # Normal tender cadence is 3 or 4 days; guard against stale snapshot gaps > 14 days
    gap_days = float(raw_gap) if 1 <= raw_gap <= 14 else (3.0 if target_date.weekday() in [3, 4] else 4.0)

    # Cross-market features
    if other_hist is not None and len(other_hist) >= 3:
        og = other_hist.sort_values("Date").reset_index(drop=True)
        other_prices = og["Modal"].astype(float)
        other_lp = np.log(other_prices)
        other_p = float(other_prices.iloc[-1])
        other_ret_1 = float(other_lp.diff(1).iloc[-1])
        other_ret_2 = float(other_lp.diff(2).iloc[-1])
        other_dt = og["Date"].iloc[-1].to_pydatetime()
        raw_other_age = (target_date - other_dt).days if raw_gap <= 14 else abs((last_dt - other_dt).days)
        other_age_days = float(np.clip(max(1, raw_other_age), 1, 14))
    else:
        other_p = last_modal
        other_ret_1 = 0.0
        other_ret_2 = 0.0
        other_age_days = 2.0

    spread_other = float(last_lp - np.log(other_p)) if other_p > 0 else 0.0
    freshness = float(np.exp(-other_age_days / 3.0))
    spread_other_fresh = spread_other * freshness
    other_ret_1_fresh = other_ret_1 * freshness

    def last_ext(col, default=0.0):
        if col in g and g[col].notna().any():
            return float(g[col].dropna().iloc[-1])
        return float(medians.get(col, default))

    row = {
        "ret_lag_1": ret_lag_1,
        "ret_lag_2": ret_lag_2,
        "ret_lag_3": ret_lag_3,
        "ret_lag_4": ret_lag_4,
        "ret_lag_5": ret_lag_5,
        "ret_sum_4": ret_sum_4,
        "ret_sum_12": ret_sum_12,
        "vol_4": vol_4,
        "vol_12": vol_12,
        "trend_gap_4": trend_gap_4,
        "trend_gap_12": trend_gap_12,
        "trend_gap_26": trend_gap_26,
        "ewma_gap_6": ewma_gap_6,
        "price_accel": price_accel,
        "zscore_12": zscore_12,
        "zscore_26": zscore_26,
        "up_ratio_8": up_ratio_8,
        "range_pct_lag1": range_pct_lag1,
        "modal_pos_lag1": modal_pos_lag1,
        "arr_ratio": arr_ratio,
        "arr_chg_1": arr_chg_1,
        "gap_days": gap_days,
        "is_first_tender_of_week": float(target_date.weekday() in [0, 1]),
        "month_sin": float(np.sin(2.0 * np.pi * target_date.month / 12.0)),
        "month_cos": float(np.cos(2.0 * np.pi * target_date.month / 12.0)),
        "spread_other": spread_other,
        "other_ret_1": other_ret_1,
        "other_ret_2": other_ret_2,
        "other_age_days": other_age_days,
        "spread_other_fresh": spread_other_fresh,
        "other_ret_1_fresh": other_ret_1_fresh,
        "oil_chg_30d": last_ext("oil_chg_30d"),
        "oil_chg_90d": last_ext("oil_chg_90d"),
        "fx_chg_30d": last_ext("fx_chg_30d"),
        "oil_inr_chg_30d": last_ext("oil_inr_chg_30d"),
        "rain_90d": last_ext("rain_90d"),
        "rain_30d": last_ext("rain_30d"),
        "is_festival_window": float(int(bool(festival_flag))),
    }

    for col in feature_cols:
        if col not in row or pd.isna(row[col]):
            row[col] = float(medians.get(col, 0.0))

    return pd.DataFrame([{c: row[c] for c in feature_cols}]), row
