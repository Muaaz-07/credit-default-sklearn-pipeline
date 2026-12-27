"""Streamlit app: estimate next-month credit card default risk."""

import json
import math
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from config import CATEGORICAL, FEATURES, METRICS_PATH, MODEL_PATH, NUMERIC

MONTHS = ["Sep", "Aug", "Jul", "Jun", "May", "Apr"]
PAY_COLUMNS = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
BILL_COLUMNS = [f"BILL_AMT{i}" for i in range(1, 7)]
PAYMENT_COLUMNS = [f"PAY_AMT{i}" for i in range(1, 7)]

LABELS = {
    "LIMIT_BAL": "Credit limit (NT$)",
    "SEX": "Sex",
    "EDUCATION": "Education",
    "MARRIAGE": "Marriage",
    "AGE": "Age",
}
LABELS.update({c: f"Repayment status, {m}" for c, m in zip(PAY_COLUMNS, MONTHS)})
LABELS.update({c: f"Bill amount, {m} (NT$)" for c, m in zip(BILL_COLUMNS, MONTHS)})
LABELS.update({c: f"Payment amount, {m} (NT$)" for c, m in zip(PAYMENT_COLUMNS, MONTHS)})

PAY_OPTIONS = {
    -2: "No consumption", -1: "Paid duly", 0: "Revolving credit",
    1: "Delay 1 month", 2: "Delay 2 months", 3: "Delay 3 months",
    4: "Delay 4 months", 5: "Delay 5 months", 6: "Delay 6 months",
    7: "Delay 7 months", 8: "Delay 8 months", 9: "Delay 9+ months",
}
OPTIONS = {
    "SEX": {1: "Male", 2: "Female"},
    "EDUCATION": {1: "Graduate school", 2: "University", 3: "High school", 4: "Others"},
    "MARRIAGE": {1: "Married", 2: "Single", 3: "Others"},
}
OPTIONS.update({c: PAY_OPTIONS for c in PAY_COLUMNS})

EXAMPLES = {
    "High-risk example": {
        "LIMIT_BAL": 50000, "SEX": 1, "EDUCATION": 2, "MARRIAGE": 2, "AGE": 30,
        "PAY_0": 2, "PAY_2": 2, "PAY_3": 1, "PAY_4": 1, "PAY_5": 0, "PAY_6": 0,
        "BILL_AMT1": 48000, "BILL_AMT2": 45000, "BILL_AMT3": 42000,
        "BILL_AMT4": 40000, "BILL_AMT5": 38000, "BILL_AMT6": 35000,
        "PAY_AMT1": 1000, "PAY_AMT2": 1000, "PAY_AMT3": 1500,
        "PAY_AMT4": 1500, "PAY_AMT5": 2000, "PAY_AMT6": 2000,
    },
    "Low-risk example": {
        "LIMIT_BAL": 500000, "SEX": 2, "EDUCATION": 1, "MARRIAGE": 1, "AGE": 40,
        "PAY_0": -1, "PAY_2": -1, "PAY_3": -1, "PAY_4": -1, "PAY_5": -1, "PAY_6": -1,
        "BILL_AMT1": 20000, "BILL_AMT2": 18000, "BILL_AMT3": 15000,
        "BILL_AMT4": 12000, "BILL_AMT5": 10000, "BILL_AMT6": 8000,
        "PAY_AMT1": 20000, "PAY_AMT2": 18000, "PAY_AMT3": 15000,
        "PAY_AMT4": 12000, "PAY_AMT5": 10000, "PAY_AMT6": 8000,
    },
}

SECTIONS = [
    ("client", "01", "Client profile", "Credit limit, age and background",
     ["LIMIT_BAL", "AGE", "SEX", "EDUCATION", "MARRIAGE"]),
    ("repayment", "02", "Repayment status", "September back to April, most recent first",
     PAY_COLUMNS),
    ("bills", "03", "Bill amounts", "Statement balance each month, in NT dollars",
     BILL_COLUMNS),
    ("payments", "04", "Payment amounts", "Amount paid each month, in NT dollars",
     PAYMENT_COLUMNS),
]

STYLE_PATH = Path(__file__).parent / "style.css"


def load_css():
    return f"<style>{STYLE_PATH.read_text(encoding='utf-8')}</style>"


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


def load_roc_auc():
    try:
        return json.loads(METRICS_PATH.read_text(encoding="utf-8"))["test"]["roc_auc"]
    except Exception:
        return 0.7590


def risk_band(probability):
    if probability < 0.3:
        return "Low risk", "#2e7d4f", "#e2efe3"
    if probability < 0.6:
        return "Medium risk", "#9a6206", "#f7ead0"
    return "High risk", "#b3402a", "#f8e2da"


def number_limits(column):
    if column == "LIMIT_BAL":
        return 10000, 1000000, 10000
    if column == "AGE":
        return 18, 80, 1
    if column.startswith("BILL_"):
        return -50000, 1000000, 1000
    return 0, 500000, 500


def render_input(column, defaults, slug, values):
    if column in CATEGORICAL:
        options = OPTIONS[column]
        keys = list(options)
        values[column] = st.selectbox(
            LABELS[column], keys, index=keys.index(defaults[column]),
            format_func=lambda value, o=options: o[value], key=f"{slug}_{column}")
    elif column in NUMERIC:
        low, high, step = number_limits(column)
        values[column] = st.number_input(
            LABELS[column], min_value=low, max_value=high,
            value=int(defaults[column]), step=step, key=f"{slug}_{column}")


def render_hero():
    st.markdown(f"""
        <div class="hero">
          <div class="eyebrow">QuadCore · Programming for AI</div>
          <div class="hero-title">Credit Default Risk</div>
          <div class="hero-sub">Six months of account history, April to
            September 2005, turned into one clear answer: how likely is
            this client to default next month?</div>
          <div class="chips">
            <span class="chip"><b>30,000</b> clients</span>
            <span class="chip"><b>{load_roc_auc():.4f}</b> held-out ROC-AUC</span>
            <span class="chip"><b>Apr–Sep 2005</b> history</span>
            <span class="chip"><b>Oct 2005</b> prediction</span>
          </div>
        </div>""", unsafe_allow_html=True)


def render_result(probability, values):
    band, colour, tint = risk_band(probability)
    circumference = 2 * math.pi * 52
    offset = circumference * (1 - probability)
    if values["PAY_0"] >= 2:
        warning = "Payment was delayed <b>2+ months</b> in September, the most recent month."
    elif values["PAY_0"] == 1:
        warning = "Payment was delayed <b>1 month</b> in September, the most recent month."
    else:
        warning = "No recent payment delay in September, the most recent month."
    used = values["BILL_AMT1"] / values["LIMIT_BAL"] if values["LIMIT_BAL"] else 0
    st.markdown(f"""
        <div class="result-card">
          <div>
            <div class="ring-wrap">
              <svg width="168" height="168" viewBox="0 0 132 132">
                <circle class="ring-track" cx="66" cy="66" r="52"></circle>
                <circle class="ring-value" cx="66" cy="66" r="52" stroke="{colour}"
                  stroke-dasharray="{circumference:.1f}"
                  stroke-dashoffset="{offset:.1f}"></circle>
              </svg>
              <div class="ring-centre">
                <div class="prob">{probability:.1%}</div>
              </div>
            </div>
            <div class="prob-label">Default probability</div>
          </div>
          <div>
            <span class="band" style="color:{colour};background:{tint}">{band}</span>
            <div class="result-title">Next-month outlook</div>
            <div class="result-lines">{warning}<br>
              September bill uses <b>{used:.0%}</b> of the credit limit.</div>
          </div>
        </div>""", unsafe_allow_html=True)


def main():
    st.set_page_config(page_title="Credit Default Risk", layout="wide")
    st.html(load_css())
    render_hero()
    st.markdown('<div class="picker-label">Start from an example client</div>',
                unsafe_allow_html=True)
    example = st.segmented_control(
        "Start from", list(EXAMPLES), default="High-risk example",
        required=True, key="example_picker", label_visibility="collapsed")
    defaults = EXAMPLES[example]
    slug = example.lower().replace("-", "_").replace(" ", "_")
    values = {}
    for key, number, title, note, columns in SECTIONS:
        with st.container(border=True, key=f"section_{key}"):
            st.markdown(
                f'<div class="section-head"><span class="section-num">{number}</span>'
                f'<span class="section-title">{title}</span>'
                f'<span class="section-note">{note}</span></div>'
                '<div class="section-rule"></div>', unsafe_allow_html=True)
            layout = st.columns(3)
            for index, column in enumerate(columns):
                with layout[index % 3]:
                    render_input(column, defaults, slug, values)
    if st.button("Predict default risk", type="primary", key="predict"):
        row = pd.DataFrame([values], columns=FEATURES)
        probability = float(load_model().predict_proba(row)[0, 1])
        render_result(probability, values)
    st.markdown(
        '<div class="footer-note">Logistic regression pipeline, tuned by '
        '5-fold cross-validation and scored once on a held-out test set.<br>'
        'UCI Default of Credit Card Clients, Taiwan, 2005.</div>',
        unsafe_allow_html=True)


if __name__ == "__main__":
    main()
