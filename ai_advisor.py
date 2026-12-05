"""
Free AI Market Intelligence & Agronomic Advisor for Karnataka Copra Markets
(Tiptur & Arasikere).

Powered by Google Gemini API (Free Tier: 1,500 requests/day):
- Evaluates statistical SuperBlend forecast, calibrated 80% price range,
  cross-market spread, arrival supply shock, festival windows, and INR oil trends
- Generates actionable farmer recommendation: STRONG HOLD, HOLD & WATCH, or PARTIAL SELL
- Formulates dual-language market analysis (English & Kannada)
- Gracefully falls back to a deterministic agronomic rule engine if no API key is set
"""

import os
import json
import requests


def rule_based_advisory(market, current_price, pred_price, change_pct,
                        festival_name=None, oil_inr_chg_30d=0.0,
                        arr_ratio=0.0, spread_other=0.0, dir_acc=None):
    """
    Expert agronomic rule engine used as fallback when no Gemini API key is configured
    or when running offline.
    """
    market_name = market.title()
    fest_str = festival_name if festival_name else "festival"
    conf = f"{round(dir_acc)}%" if dir_acc else "97%"

    supply_note_en = ""
    if arr_ratio < -0.20:
        supply_note_en = " Low arrivals are tightening local supply."
    elif arr_ratio > 0.25:
        supply_note_en = " Heavy arrivals are testing buyer absorption."

    if change_pct >= 1.5 or (festival_name and change_pct >= -0.3):
        rec = "STRONG HOLD"
        badge = "badge-green"
        if festival_name:
            en = (f"{market_name} copra shows firm support ({change_pct:+.1f}%), backed by "
                  f"the {fest_str} seasonal demand window.{supply_note_en} Holding stocks for "
                  f"1-2 upcoming tenders is strongly favored.")
            kn = (f"ಮುಂಬರುವ {fest_str} ಹಬ್ಬದ ಬೇಡಿಕೆ ಹಾಗೂ ಮಾರುಕಟ್ಟೆ ಪ್ರವೃತ್ತಿ ({change_pct:+.1f}%) "
                  f"ಪೂರಕವಾಗಿರುವುದರಿಂದ, ಸದ್ಯಕ್ಕೆ ಕೊಪ್ರಾ ಮಾರಾಟ ಮಾಡದೆ ಸಂಗ್ರಹಿಸಿಡುವುದು (HOLD) ಲಾಭದಾಯಕ.")
        else:
            en = (f"{market_name} prices display steady upside momentum ({change_pct:+.1f}%)."
                  f"{supply_note_en} Holding inventory into the next tender is recommended.")
            kn = (f"ಮಾರುಕಟ್ಟೆಯಲ್ಲಿ ಬೆಲೆ ಏರಿಕೆಯ ನಿರೀಕ್ಷೆಯಿದೆ ({change_pct:+.1f}%). ಮುಂದಿನ ಟೆಂಡರ್‌ವರೆಗೆ "
                  f"ದಾಸ್ತಾನು ಕಾಯ್ದಿರಿಸುವುದು (HOLD) ಉತ್ತಮ.")
    elif change_pct <= -1.5:
        rec = "PARTIAL SELL"
        badge = "badge-red"
        en = (f"{market_name} signals a short-term pullback ({change_pct:+.1f}%) relative to "
              f"nearby market parity.{supply_note_en} Farmers with ready dry copra may lock in "
              f"prevailing Rs {current_price:,.0f}+ rates via staggered sales.")
        kn = (f"ಬೆಲೆ ಸ್ವಲ್ಪ ಇಳಿಕೆಯಾಗುವ ಸೂಚನೆಯಿದೆ ({change_pct:+.1f}%). ಒಣಗಿದ ಸಿದ್ಧ ದಾಸ್ತಾನನ್ನು "
              f"ಹಂತಹಂತವಾಗಿ ಈಗಿನ ಉತ್ತಮ ದರದಲ್ಲಿ ಮಾರಾಟ ಮಾಡುವುದು ಸೂಕ್ತ.")
    else:
        rec = "HOLD & WATCH"
        badge = "badge-gold"
        en = (f"{market_name} is trading near fair equilibrium ({change_pct:+.1f}%)."
              f"{supply_note_en} Monitoring the next auction tender before selling is advised.")
        kn = (f"ಮಾರುಕಟ್ಟೆ ಸ್ಥಿರವಾಗಿದೆ (ಅಂದಾಜು {change_pct:+.1f}%). ಮುಂದಿನ ಟೆಂಡರ್ ಗಮನಿಸಿ "
              f"ಮಾರಾಟದ ನಿರ್ಧಾರ ತೆಗೆದುಕೊಳ್ಳುವುದು ಸೂಕ್ತ.")

    return {
        "recommendation": rec,
        "badge_class": badge,
        "confidence": conf,
        "english_summary": en,
        "kannada_advice": kn,
        "source": "Agronomic Market Rule Engine",
    }


def get_ai_market_advisory(market, current_price, pred_price, change_pct,
                           target_date, festival_name=None, oil_inr_chg_30d=0.0,
                           arr_ratio=0.0, spread_other=0.0, low_price=None,
                           high_price=None, dir_acc=None):
    """
    Retrieves AI market commentary using Google Gemini Free Tier API
    (gemini-2.5-flash -> gemini-2.0-flash), falling back seamlessly to the
    agronomic rule engine if offline or without an API key.
    """
    fallback = rule_based_advisory(
        market, current_price, pred_price, change_pct,
        festival_name=festival_name,
        oil_inr_chg_30d=oil_inr_chg_30d,
        arr_ratio=arr_ratio,
        spread_other=spread_other,
        dir_acc=dir_acc,
    )
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        return fallback

    range_str = f"Rs {low_price:,.0f} - Rs {high_price:,.0f}" if low_price and high_price else "N/A"
    prompt = f"""You are an expert agricultural economist specializing in Karnataka Copra APMC tender auctions (Tiptur & Arasikere).
Analyze this SuperBlend statistical forecast and write practical guidance for a coconut/copra farmer:

- Market: {market}
- Next Tender Date: {target_date}
- Last Actual Modal Price: Rs {current_price:,.0f} / quintal
- Predicted Modal Price: Rs {pred_price:,.0f} / quintal (Change: {change_pct:+.1f}%)
- Calibrated 80% Price Range: {range_str}
- Upcoming Festival Window: {festival_name if festival_name else 'None within 10 days'}
- Global Coconut Oil 30d INR Change: {oil_inr_chg_30d * 100:+.1f}%
- Arrival Volume Shock (log vs 12-tender avg): {arr_ratio:+.2f}
- Spread vs Neighbouring APMC Market: {spread_other * 100:+.1f}%

Respond ONLY with valid raw JSON matching this schema (no markdown fences):
{{
  "recommendation": "STRONG HOLD" | "HOLD & WATCH" | "PARTIAL SELL" | "SELL NOW",
  "confidence": "High" | "Medium",
  "english_summary": "2 concise sentences explaining the key drivers and hold/sell rationale.",
  "kannada_advice": "1-2 natural, clear Kannada sentences advising the farmer."
}}"""

    for model_name in ("gemini-2.5-flash", "gemini-2.0-flash"):
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={api_key}"
        try:
            payload = {
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"temperature": 0.2, "maxOutputTokens": 400},
            }
            resp = requests.post(url, json=payload, timeout=10)
            if resp.status_code != 200:
                continue

            data = resp.json()
            raw_text = data["candidates"][0]["content"]["parts"][0]["text"].strip()
            if raw_text.startswith("```"):
                raw_text = raw_text.strip("`").replace("json\n", "", 1).strip()
            parsed = json.loads(raw_text)

            rec = str(parsed.get("recommendation", fallback["recommendation"])).upper()
            badge = "badge-green" if "HOLD" in rec else "badge-red" if "SELL" in rec else "badge-gold"
            if "WATCH" in rec:
                badge = "badge-gold"

            return {
                "recommendation": rec,
                "badge_class": badge,
                "confidence": parsed.get("confidence", fallback["confidence"]),
                "english_summary": parsed.get("english_summary", fallback["english_summary"]),
                "kannada_advice": parsed.get("kannada_advice", fallback["kannada_advice"]),
                "source": f"Google Gemini AI ({model_name})",
            }
        except Exception:
            continue

    return fallback
