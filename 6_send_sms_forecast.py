"""
Sends a Kannada-language SMS with:
  1. The predicted Modal price + 80% expected range for the NEXT Tiptur tender (Mon/Thu)
  2. Which month has historically been best to hold/sell in
  3. AI Market Advisory in Kannada (hold vs sell guidance)

Sent via "SMS Gateway for Android" (https://sms-gate.app).

USAGE
-----
    python 6_send_sms_forecast.py
"""

import os
import sys
import re
import json
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import joblib
import requests

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)
import model_utils
from ai_advisor import get_ai_market_advisory

# Ensure console handles Kannada unicode characters cleanly on Windows
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

try:
    import holidays
except ImportError:
    holidays = None

DATA_DIR = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")
FEATURES_CSV = os.path.join(DATA_DIR, "features.csv")

MARKET = "TIPTUR"
TENDER_DAYS = [0, 3]  # Monday, Thursday

SMS_GATEWAY_URL = "https://api.sms-gate.app/3rdparty/v1/message"

DAY_NAMES_KN = {0: "ಸೋಮವಾರ", 1: "ಮಂಗಳವಾರ", 2: "ಬುಧವಾರ", 3: "ಗುರುವಾರ",
                4: "ಶುಕ್ರವಾರ", 5: "ಶನಿವಾರ", 6: "ಭಾನುವಾರ"}
MONTH_NAMES_KN = {1: "ಜನವರಿ", 2: "ಫೆಬ್ರವರಿ", 3: "ಮಾರ್ಚ್", 4: "ಏಪ್ರಿಲ್", 5: "ಮೇ",
                   6: "ಜೂನ್", 7: "ಜುಲೈ", 8: "ಆಗಸ್ಟ್", 9: "ಸೆಪ್ಟೆಂಬರ್",
                   10: "ಅಕ್ಟೋಬರ್", 11: "ನವೆಂಬರ್", 12: "ಡಿಸೆಂಬರ್"}


def next_tender_date(from_date):
    for offset in range(1, 8):
        candidate = from_date + timedelta(days=offset)
        if candidate.weekday() in TENDER_DAYS:
            return candidate
    raise RuntimeError("no tender day found in the next week")


def is_festival_window_for(date):
    if holidays is None:
        return False, ""
    try:
        in_holidays = holidays.India(years=[date.year, date.year + 1])
        for hdate, name in in_holidays.items():
            hdate = pd.Timestamp(hdate)
            if hdate - timedelta(days=10) <= pd.Timestamp(date) <= hdate:
                return True, name
    except Exception:
        pass
    return False, ""


def compute_best_month(g):
    g = g.copy()
    g["year"] = g["Date"].dt.year
    yearly_mean = g.groupby("year")["Modal"].transform("mean")
    g["seasonal_ratio"] = g["Modal"] / yearly_mean
    by_month = g.groupby(g["Date"].dt.month)["seasonal_ratio"].agg(["mean", "count"])
    by_month = by_month[by_month["count"] >= 3]
    if by_month.empty:
        return None, None
    best_month = int(by_month["mean"].idxmax())
    best_pct = round((by_month["mean"].max() - 1.0) * 100.0, 1)
    return best_month, best_pct


def predict_next_tender():
    model = joblib.load(os.path.join(MODELS_DIR, f"model_{MARKET.lower()}.joblib"))
    with open(os.path.join(MODELS_DIR, f"feature_cols_{MARKET.lower()}.json")) as f:
        feature_cols = json.load(f)
    metrics = {}
    metrics_path = os.path.join(MODELS_DIR, f"metrics_{MARKET.lower()}.json")
    if os.path.exists(metrics_path):
        with open(metrics_path) as f:
            metrics = json.load(f)

    df = pd.read_csv(FEATURES_CSV, parse_dates=["Date"])
    g = df[df["Market"] == MARKET].sort_values("Date").reset_index(drop=True)
    other_g = df[df["Market"] == "ARSIKERE"].sort_values("Date").reset_index(drop=True)

    target_date = next_tender_date(datetime.now())
    festival_flag, festival_name = is_festival_window_for(target_date)

    X, raw_feat_dict = model_utils.build_next_tender_features(
        MARKET, g, other_g, target_date, festival_flag, feature_cols, metrics
    )
    last_p = float(g["Modal"].iloc[-1])
    pred_log_return = float(model.predict(X)[0])
    pred = round(last_p * np.exp(pred_log_return))

    q10 = float(metrics.get("resid_q10", -0.04))
    q90 = float(metrics.get("resid_q90", 0.04))
    low_price = round(last_p * np.exp(pred_log_return + q10))
    high_price = round(last_p * np.exp(pred_log_return + q90))
    change_pct = round((pred - last_p) / last_p * 100.0, 1) if last_p else 0.0

    advisory = get_ai_market_advisory(
        market=MARKET,
        current_price=last_p,
        pred_price=pred,
        change_pct=change_pct,
        target_date=target_date.strftime("%Y-%m-%d"),
        festival_name=festival_name,
        oil_inr_chg_30d=raw_feat_dict.get("oil_inr_chg_30d", 0.0),
        arr_ratio=raw_feat_dict.get("arr_ratio", 0.0),
        spread_other=raw_feat_dict.get("spread_other", 0.0),
        low_price=low_price,
        high_price=high_price,
        dir_acc=metrics.get("direction_accuracy"),
    )

    best_month, best_pct = compute_best_month(g)
    best_month_kn = MONTH_NAMES_KN.get(best_month, "")

    return {
        "target_date": target_date,
        "prediction": pred,
        "low_price": low_price,
        "high_price": high_price,
        "festival_flag": festival_flag,
        "festival_name": festival_name,
        "best_month_kn": best_month_kn,
        "best_pct": best_pct,
        "kannada_advice": advisory.get("kannada_advice", ""),
    }


def compose_message(info):
    date_str = info["target_date"].strftime("%d-%m-%Y")
    day_kn = DAY_NAMES_KN[info["target_date"].weekday()]

    lines = [
        "ಟಿಪ್ಟೂರು ಕೊಪ್ರಾ ಬೆಲೆ ಮುನ್ಸೂಚನೆ",
        f"ಮುಂದಿನ ಟೆಂಡರ್: {day_kn}, {date_str}",
        f"ನಿರೀಕ್ಷಿತ ಬೆಲೆ: ಸುಮಾರು ರೂ. {info['prediction']:,}/ಕ್ವಿಂಟಲ್ (ಶ್ರೇಣಿ: ರೂ. {info['low_price']:,}-{info['high_price']:,})",
    ]
    if info["best_month_kn"]:
        lines.append(
            f"ಮಾರಾಟಕ್ಕೆ/ಸಂಗ್ರಹಕ್ಕೆ ಉತ್ತಮ ತಿಂಗಳು: {info['best_month_kn']} "
            f"(ಸರಾಸರಿಗಿಂತ +{info['best_pct']}%)"
        )
    if info["festival_flag"]:
        lines.append(f"ಸೂಚನೆ: {info['festival_name']} ಹಬ್ಬದ ಬೇಡಿಕೆ ಅವಧಿ ಹತ್ತಿರದಲ್ಲಿದೆ")
    if info.get("kannada_advice"):
        lines.append(f"ಸಲಹೆ: {info['kannada_advice']}")
    lines.append("(ಇದು ಅಂದಾಜು ಬೆಲೆ, ಖಚಿತವಲ್ಲ)")

    return "\n".join(lines)


def send_sms(message):
    user = os.environ.get("SMS_GATEWAY_USER")
    password = os.environ.get("SMS_GATEWAY_PASS")
    father_phone = os.environ.get("FATHER_PHONE_NUMBER")
    extra_phones = os.environ.get("EXTRA_PHONE_NUMBERS", "")

    extra_list = [p.strip() for p in re.split(r"[,\n\s]+", extra_phones) if p.strip()]
    phones = [p.strip() for p in [father_phone] + extra_list if p and p.strip()]

    if not (user and password and phones):
        print("Missing SMS_GATEWAY_USER / SMS_GATEWAY_PASS / phone number "
              "environment variables - skipping actual send. Message would have been:")
        print(message)
        return

    resp = requests.post(
        SMS_GATEWAY_URL,
        auth=(user, password),
        json={"textMessage": {"text": message}, "phoneNumbers": phones},
        timeout=30,
    )
    print(f"SMS gateway response: {resp.status_code} {resp.text} (sent to {phones})")
    resp.raise_for_status()


def main():
    if not os.path.exists(FEATURES_CSV):
        print(f"{FEATURES_CSV} not found - run the earlier pipeline steps first.")
        return

    info = predict_next_tender()
    message = compose_message(info)
    print("Composed message:\n" + message + "\n")
    send_sms(message)


if __name__ == "__main__":
    main()
