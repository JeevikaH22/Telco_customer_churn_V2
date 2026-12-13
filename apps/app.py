import json
import os
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Customer Churn Prediction", page_icon="🫧", layout="wide")

# ----------------------------------------------------------------------------
# Model loading
# ----------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
MODEL_CANDIDATES = [
    os.getenv("CHURN_MODEL_PATH", ""),
    BASE_DIR / "churn_model.joblib",
    BASE_DIR / "models" / "churn_model.joblib",
    BASE_DIR.parent / "models" / "churn_model.joblib",
]
THRESHOLD_CANDIDATES = [
    os.getenv("CHURN_THRESHOLD_PATH", ""),
    BASE_DIR / "threshold.json",
    BASE_DIR / "models" / "threshold.json",
    BASE_DIR.parent / "models" / "threshold.json",
    BASE_DIR.parent / "notebooks" / "threshold.json",
]
DEFAULT_THRESHOLD = 0.3


def first_existing(paths):
    for p in paths:
        if p and Path(p).is_file():
            return Path(p)
    return None


@st.cache_resource(show_spinner=False)
def load_artifacts():
    model_path = first_existing(MODEL_CANDIDATES)
    if model_path is None:
        return None, DEFAULT_THRESHOLD
    model = joblib.load(model_path)
    threshold = DEFAULT_THRESHOLD
    threshold_path = first_existing(THRESHOLD_CANDIDATES)
    if threshold_path is not None:
        with open(threshold_path) as f:
            threshold = float(json.load(f)["threshold"])
    return model, threshold


# ----------------------------------------------------------------------------
# Styling – claymorphism
# ----------------------------------------------------------------------------
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Nunito:wght@400;600;700;800&display=swap');

:root {
  --bg-1: #e8e2f6;
  --bg-2: #f3e6ee;
  --bg-3: #e1ecf8;
  --clay: #efeaf8;
  --clay-deep: #e6e0f3;
  --text: #77718f;
  --text-soft: #9b96b3;
  --heading: #655f86;
  --accent: #b3a2ef;
  --accent-2: #9fb8f0;
  --shadow-dark: rgba(158, 146, 196, 0.38);
  --shadow-light: rgba(255, 255, 255, 0.9);
}

html, body, [class*="css"], .stApp, .stApp * {
  font-family: 'Nunito', 'Segoe UI', system-ui, sans-serif;
}

/* ---------- background with drifting soft blobs ---------- */
.stApp {
  background: linear-gradient(135deg, var(--bg-1) 0%, var(--bg-2) 50%, var(--bg-3) 100%);
  background-attachment: fixed;
  color: var(--text);
}
.stApp::before, .stApp::after {
  content: "";
  position: fixed;
  border-radius: 50%;
  filter: blur(40px);
  opacity: .55;
  z-index: 0;
  pointer-events: none;
}
.stApp::before {
  width: 420px; height: 420px; top: -120px; left: -100px;
  background: radial-gradient(circle at 30% 30%, #d6c9fa, #c4b6f3 60%, transparent 70%);
  animation: drift1 16s ease-in-out infinite alternate;
}
.stApp::after {
  width: 480px; height: 480px; bottom: -160px; right: -120px;
  background: radial-gradient(circle at 60% 40%, #f8d3de, #f3c4d4 55%, transparent 70%);
  animation: drift2 19s ease-in-out infinite alternate;
}
@keyframes drift1 { to { transform: translate(120px, 90px) scale(1.12); } }
@keyframes drift2 { to { transform: translate(-130px, -70px) scale(1.1); } }

header[data-testid="stHeader"] { background: transparent; }
#MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"] { display: none; }
.block-container { max-width: 1180px; padding-top: 2.2rem; padding-bottom: 3rem; position: relative; z-index: 1; }

/* ---------- title ---------- */
.title-wrap { display: flex; justify-content: center; margin: .6rem 0 2.2rem; }
.title-pill {
  padding: 1.05rem 2.6rem;
  border-radius: 36px;
  background: var(--clay);
  color: var(--heading);
  font-weight: 800;
  font-size: clamp(1.5rem, 3.2vw, 2.3rem);
  letter-spacing: .2px;
  box-shadow:
    14px 14px 30px var(--shadow-dark),
    -12px -12px 26px var(--shadow-light),
    inset 5px 5px 12px rgba(255,255,255,.75),
    inset -5px -5px 12px rgba(176,164,214,.28);
  animation: popIn .9s cubic-bezier(.2,.9,.3,1.25) both, bob 6s ease-in-out 1s infinite;
}
@keyframes popIn { from { opacity: 0; transform: translateY(-26px) scale(.9); } to { opacity: 1; transform: none; } }
@keyframes bob { 0%,100% { transform: translateY(0); } 50% { transform: translateY(-6px); } }

/* ---------- clay cards (containers with key="card_*") ---------- */
[class*="st-key-card"] {
  background: var(--clay);
  border-radius: 34px;
  padding: 1.7rem 1.8rem 1.4rem;
  margin-bottom: 1.4rem;
  box-shadow:
    16px 16px 34px var(--shadow-dark),
    -12px -12px 28px var(--shadow-light),
    inset 6px 6px 14px rgba(255,255,255,.7),
    inset -6px -6px 14px rgba(178,166,216,.22);
  animation: riseIn .8s cubic-bezier(.2,.8,.2,1) both;
  transition: transform .35s ease, box-shadow .35s ease;
}
[class*="st-key-card"]:hover { transform: translateY(-3px); }
.st-key-card_customer { animation-delay: .08s; }
.st-key-card_account  { animation-delay: .16s; }
.st-key-card_services { animation-delay: .24s; }
.st-key-card_result   { animation-delay: .32s; }
@keyframes riseIn { from { opacity: 0; transform: translateY(34px) scale(.97); } to { opacity: 1; transform: none; } }

.card-title {
  display: flex; align-items: center; gap: .7rem;
  color: var(--heading); font-weight: 800; font-size: 1.12rem;
  margin-bottom: 1rem;
}
.card-icon {
  width: 38px; height: 38px; display: grid; place-items: center;
  border-radius: 14px; font-size: 1.05rem;
  background: var(--clay);
  box-shadow: 5px 5px 10px var(--shadow-dark), -4px -4px 9px var(--shadow-light),
              inset 2px 2px 4px rgba(255,255,255,.7);
}

/* ---------- labels & inputs ---------- */
[data-testid="stWidgetLabel"] p {
  color: var(--text) !important;
  font-weight: 700; font-size: .86rem;
}
div[data-baseweb="select"] > div,
div[data-baseweb="input"],
div[data-baseweb="base-input"] {
  background: var(--clay-deep) !important;
  border: none !important;
  border-radius: 18px !important;
  box-shadow: inset 5px 5px 10px rgba(171,160,210,.35), inset -5px -5px 10px rgba(255,255,255,.85);
  color: var(--text) !important;
  transition: box-shadow .3s ease;
}
div[data-baseweb="select"] > div:focus-within,
div[data-baseweb="input"]:focus-within {
  box-shadow: inset 5px 5px 10px rgba(171,160,210,.45), inset -5px -5px 10px rgba(255,255,255,.9), 0 0 0 3px rgba(179,162,239,.35);
}
div[data-baseweb="select"] span, div[data-baseweb="select"] div,
input { color: var(--text) !important; font-weight: 600; }
div[data-baseweb="select"] svg { fill: var(--text-soft) !important; }
[data-testid="stNumberInput"] button {
  background: transparent !important; border: none !important; color: var(--text-soft) !important;
}

/* dropdown menu */
div[data-baseweb="popover"] > div { border-radius: 20px !important; background: var(--clay) !important;
  box-shadow: 10px 10px 24px var(--shadow-dark), -6px -6px 16px var(--shadow-light); border: none !important; }
ul[role="listbox"] { background: var(--clay) !important; border-radius: 20px; padding: .4rem; }
li[role="option"] { background: transparent !important; color: var(--text) !important; border-radius: 14px; font-weight: 600; }
li[role="option"]:hover, li[aria-selected="true"] { background: var(--clay-deep) !important; }

/* slider */
[data-testid="stSlider"] [role="slider"] {
  background: linear-gradient(145deg, #cdbff8, var(--accent)) !important;
  border: none !important; width: 24px; height: 24px;
  box-shadow: 4px 4px 9px var(--shadow-dark), -3px -3px 7px var(--shadow-light), inset 2px 2px 4px rgba(255,255,255,.6);
  transition: transform .2s ease;
}
[data-testid="stSlider"] [role="slider"]:hover { transform: scale(1.12); }
[data-testid="stSlider"] [data-testid="stSliderThumbValue"] { color: var(--heading) !important; font-weight: 800; }
[data-testid="stSliderTickBarMin"], [data-testid="stSliderTickBarMax"] { color: var(--text-soft) !important; }

/* ---------- predict button ---------- */
.stButton > button {
  width: 100%;
  border: none;
  border-radius: 24px;
  padding: .95rem 1rem;
  font-weight: 800; font-size: 1.02rem; letter-spacing: .3px;
  color: #fbf9ff;
  text-shadow: 0 1px 2px rgba(120,100,190,.35);
  background: linear-gradient(145deg, #c5b6f6, #a99ae9);
  box-shadow:
    9px 9px 20px var(--shadow-dark),
    -7px -7px 16px var(--shadow-light),
    inset 3px 3px 7px rgba(255,255,255,.45),
    inset -3px -3px 7px rgba(130,112,200,.3);
  transition: transform .25s ease, box-shadow .25s ease;
}
.stButton > button:hover { transform: translateY(-3px); color: #fff; }
.stButton > button:active {
  transform: translateY(1px) scale(.985);
  box-shadow: inset 5px 5px 12px rgba(120,100,190,.45), inset -4px -4px 10px rgba(255,255,255,.35);
}
.stButton > button:focus:not(:active) { color: #fff; box-shadow: 0 0 0 4px rgba(179,162,239,.35); }

/* sticky result column */
div[data-testid="stColumn"]:has(.sticky-marker),
div[data-testid="column"]:has(.sticky-marker) {
  position: sticky; top: 1.6rem; align-self: flex-start;
}

/* ---------- result ---------- */
.result { text-align: center; padding: 1.4rem 0 .4rem; }
.ring-wrap { position: relative; width: 210px; height: 210px; margin: 0 auto; }
.ring-wrap svg { width: 100%; height: 100%; transform: rotate(-90deg); overflow: visible; }
.ring-track { fill: none; stroke: var(--clay-deep); stroke-width: 13;
  filter: drop-shadow(2px 2px 3px rgba(171,160,210,.5)) drop-shadow(-2px -2px 3px rgba(255,255,255,.9)); }
.ring-prog { fill: none; stroke-width: 13; stroke-linecap: round;
  stroke-dasharray: 326.73; stroke-dashoffset: var(--off);
  animation: fillRing 1.5s cubic-bezier(.3,.8,.3,1) both;
  filter: drop-shadow(0 4px 6px rgba(150,130,210,.3)); }
@keyframes fillRing { from { stroke-dashoffset: 326.73; } }

.ring-center {
  position: absolute; inset: 24px; border-radius: 50%;
  display: grid; place-items: center; align-content: center;
  background: var(--clay);
  box-shadow: inset 6px 6px 12px rgba(255,255,255,.8), inset -6px -6px 12px rgba(176,164,214,.3),
              6px 6px 14px rgba(171,160,210,.25);
}
.pct { font-size: 2.7rem; font-weight: 800; color: var(--heading); line-height: 1; }
.pct small { font-size: 1.2rem; font-weight: 700; margin-left: 2px; color: var(--text-soft); }
.plabel { font-size: .78rem; font-weight: 700; color: var(--text-soft); margin-top: .35rem; }

@property --p { syntax: '<integer>'; inherits: false; initial-value: 0; }
.count { animation: countUp 1.5s cubic-bezier(.3,.8,.3,1) both; counter-reset: n var(--p); }
.count::after { content: counter(n); }
@keyframes countUp { from { --p: 0; } }

.verdict {
  display: inline-block; margin-top: 1.5rem; padding: .7rem 1.6rem;
  border-radius: 22px; font-weight: 800; font-size: 1rem;
  animation: popIn .8s cubic-bezier(.2,.9,.3,1.3) .9s both;
  box-shadow: 7px 7px 15px var(--shadow-dark), -5px -5px 12px var(--shadow-light),
              inset 3px 3px 6px rgba(255,255,255,.55);
}
.verdict.churn { background: linear-gradient(145deg, #f9d4d9, #f4bfc8); color: #b0707d; }
.verdict.stay  { background: linear-gradient(145deg, #cfeee3, #b9e5d6); color: #5e9d88; }
.idle .ring-prog { stroke-dashoffset: 326.73; animation: none; }
.idle .pct { color: var(--text-soft); }

@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after { animation: none !important; transition: none !important; }
}
</style>
"""

st.markdown(CSS, unsafe_allow_html=True)
st.markdown(
    '<div class="title-wrap"><div class="title-pill">Customer Churn Prediction</div></div>',
    unsafe_allow_html=True,
)

# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
model, threshold = load_artifacts()
if model is None:
    st.error(
        "Model file not found. Place `churn_model.joblib` (and `threshold.json`) next to app.py "
        "or in a `models/` folder, or set the CHURN_MODEL_PATH environment variable."
    )
    st.stop()

pre = model.named_steps["pre"]
cat_cols = list(pre.transformers_[0][2])
num_cols = list(pre.transformers_[1][2])
categories = dict(zip(cat_cols, pre.named_transformers_["cat"].categories_))
try:
    feature_order = list(model.feature_names_in_)
except AttributeError:
    feature_order = cat_cols + num_cols

LABELS = {
    "SeniorCitizen": "Senior citizen",
    "MonthlyCharges": "Monthly charges",
    "TotalCharges": "Total charges",
    "StreamingTV": "Streaming TV",
    "PaymentMethod": "Payment method",
    "PaperlessBilling": "Paperless billing",
}


def label(col):
    return LABELS.get(col, re.sub(r"(?<=[a-z])(?=[A-Z])", " ", col).capitalize())


def native(v):
    return v.item() if isinstance(v, np.generic) else v


def pick(col, key_prefix):
    opts = [native(c) for c in categories[col]]
    fmt = (lambda v: "Yes" if v == 1 else "No") if set(opts) <= {0, 1} else str
    return st.selectbox(label(col), opts, format_func=fmt, key=f"{key_prefix}_{col}")


ACCOUNT_CAT = ["Contract", "PaymentMethod", "PaperlessBilling"]
SERVICE_CAT = ["InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
               "TechSupport", "StreamingTV", "StreamingMovies"]
CUSTOMER_CAT = ["SeniorCitizen", "Partner", "Dependents"]
known = set(ACCOUNT_CAT + SERVICE_CAT + CUSTOMER_CAT + ["Tenure", "MonthlyCharges", "TotalCharges"])
extra_cat = [c for c in cat_cols if c not in known]
extra_num = [c for c in num_cols if c not in known]

values = {}

# ----------------------------------------------------------------------------
# Layout
# ----------------------------------------------------------------------------
left, right = st.columns([2.1, 1], gap="large")

with left:
    with st.container(key="card_customer"):
        st.markdown('<div class="card-title"><span class="card-icon">👤</span>Customer</div>',
                    unsafe_allow_html=True)
        cols = st.columns(3)
        for i, c in enumerate([c for c in CUSTOMER_CAT + extra_cat if c in categories]):
            with cols[i % 3]:
                values[c] = pick(c, "in")

    with st.container(key="card_account"):
        st.markdown('<div class="card-title"><span class="card-icon">🧾</span>Account &amp; billing</div>',
                    unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        with c1:
            if "Contract" in categories:
                values["Contract"] = pick("Contract", "in")
            if "Tenure" in num_cols:
                values["Tenure"] = st.slider("Tenure (months)", 0, 72, 12, key="in_Tenure")
            if "MonthlyCharges" in num_cols:
                values["MonthlyCharges"] = st.number_input(
                    "Monthly charges", min_value=0.0, max_value=500.0, value=70.0, step=0.5, key="in_Monthly")
        with c2:
            for c in ["PaymentMethod", "PaperlessBilling"]:
                if c in categories:
                    values[c] = pick(c, "in")
            if "TotalCharges" in num_cols:
                est = round(values.get("Tenure", 12) * values.get("MonthlyCharges", 70.0), 2)
                values["TotalCharges"] = st.number_input(
                    "Total charges", min_value=0.0, value=float(est), step=10.0)
        for c in extra_num:
            values[c] = st.number_input(label(c), value=0.0)

    with st.container(key="card_services"):
        st.markdown('<div class="card-title"><span class="card-icon">📡</span>Services</div>',
                    unsafe_allow_html=True)
        svc = [c for c in SERVICE_CAT if c in categories]
        cols = st.columns(3)
        for i, c in enumerate(svc):
            with cols[i % 3]:
                values[c] = pick(c, "in")

row = pd.DataFrame([values])[feature_order]
signature = row.iloc[0].to_dict()

with right:
    st.markdown('<div class="sticky-marker"></div>', unsafe_allow_html=True)
    with st.container(key="card_result"):
        clicked = st.button("Predict churn", key="predict")
        if clicked:
            prob = float(model.predict_proba(row)[:, 1][0])
            st.session_state["result"] = {"prob": prob, "sig": signature}

        res = st.session_state.get("result")
        if res and res["sig"] == signature:
            prob = res["prob"]
            churn = prob >= threshold
            pct = int(round(prob * 100))
            offset = 326.73 * (1 - prob)
            grad = ("#f6b3bd", "#f9cfae") if churn else ("#8fd9c0", "#b4e7d4")
            verdict = ("Likely to churn", "churn") if churn else ("Likely to stay", "stay")
            html = f"""
            <div class="result">
              <div class="ring-wrap">
                <svg viewBox="0 0 120 120">
                  <defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1">
                    <stop offset="0" stop-color="{grad[0]}"/><stop offset="1" stop-color="{grad[1]}"/>
                  </linearGradient></defs>
                  <circle class="ring-track" cx="60" cy="60" r="52"/>
                  <circle class="ring-prog" cx="60" cy="60" r="52" stroke="url(#g)" style="--off:{offset:.2f}"/>
                </svg>
                <div class="ring-center">
                  <div class="pct"><span class="count" style="--p:{pct}"></span><small>%</small></div>
                  <div class="plabel">Churn probability</div>
                </div>
              </div>
              <div class="verdict {verdict[1]}">{verdict[0]}</div>
            </div>"""
        else:
            html = """
            <div class="result idle">
              <div class="ring-wrap">
                <svg viewBox="0 0 120 120">
                  <circle class="ring-track" cx="60" cy="60" r="52"/>
                  <circle class="ring-prog" cx="60" cy="60" r="52" stroke="#d9d0f3" style="--off:326.73"/>
                </svg>
                <div class="ring-center">
                  <div class="pct">--<small>%</small></div>
                  <div class="plabel">Churn probability</div>
                </div>
              </div>
            </div>"""
        st.markdown(html, unsafe_allow_html=True)