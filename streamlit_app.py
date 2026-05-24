from __future__ import annotations

from datetime import datetime
from io import BytesIO
from pathlib import Path
import base64
import json
import textwrap

import joblib
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyBboxPatch, Rectangle
import pandas as pd
import streamlit as st


PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "artifacts" / "best_credit_default_model.joblib"
METRICS_PATH = PROJECT_DIR / "artifacts" / "metrics.json"
IMPORTANCE_PATH = PROJECT_DIR / "artifacts" / "feature_importance.csv"

LOW_RISK_LIMIT = 0.35
DEFAULT_STATE = "CA"
DEFAULT_EMP_LENGTH = "10+ years"
DEFAULT_PURPOSE = "debt_consolidation"
DEFAULT_HOME = "MORTGAGE"


st.set_page_config(
    page_title="CreditGuard",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="collapsed",
)


st.markdown(
    """
    <style>
    :root {
        --brand: #174a7c;
        --brand-dark: #102a43;
        --ink: #1f2937;
        --muted: #667085;
        --line: #d9e2ec;
        --page: #f7f9fc;
        --card: #ffffff;
        --low: #157347;
        --medium: #b7791f;
        --high: #b42318;
    }
    .stApp {
        background: var(--page);
        color: var(--ink);
    }
    .main .block-container {
        max-width: 1180px;
        padding-top: 1.4rem;
        padding-bottom: 2rem;
    }
    h1, h2, h3 {
        color: var(--brand-dark);
        letter-spacing: 0;
    }
    .hero {
        background: linear-gradient(135deg, #ffffff 0%, #eef6ff 100%);
        border: 1px solid #c7def5;
        border-radius: 8px;
        padding: 26px 28px;
        margin-bottom: 18px;
        box-shadow: 0 1px 2px rgba(16, 24, 40, 0.04);
    }
    .hero-topline {
        color: var(--brand);
        font-size: 0.82rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        margin-bottom: 10px;
        text-transform: uppercase;
    }
    .hero h1 {
        font-size: clamp(2rem, 4vw, 3.1rem);
        line-height: 1;
        margin: 0 0 12px 0;
    }
    .hero p {
        color: #334155;
        max-width: 820px;
        margin: 0;
        font-size: 1rem;
    }
    .hero-badges {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
        margin-top: 16px;
    }
    .hero-badge {
        border: 1px solid #bdd7ee;
        background: #ffffff;
        border-radius: 999px;
        color: #174a7c;
        font-size: 0.82rem;
        font-weight: 600;
        padding: 6px 10px;
    }
    .panel {
        background: var(--card);
        border: 1px solid var(--line);
        border-radius: 8px;
        padding: 18px;
        margin-bottom: 16px;
        box-shadow: 0 1px 2px rgba(16, 24, 40, 0.04);
    }
    .risk-box {
        border-radius: 8px;
        padding: 18px;
        color: white;
        min-height: 118px;
    }
    .risk-box h3 {
        color: white;
        margin: 0 0 6px 0;
    }
    .low { background: var(--low); }
    .medium { background: var(--medium); }
    .high { background: var(--high); }
    .note {
        background: #eef6ff;
        border: 1px solid #c7def5;
        border-left: 4px solid var(--brand);
        border-radius: 8px;
        padding: 12px 14px;
        color: #17324d;
        margin: 10px 0 14px 0;
    }
    div[data-testid="stMetric"] {
        background: var(--card);
        border: 1px solid var(--line);
        border-radius: 8px;
        padding: 12px 14px;
    }
    div[data-testid="stMetric"] * {
        color: var(--ink) !important;
    }
    .feature-row {
        border-bottom: 1px solid #eef2f6;
        padding: 8px 0;
    }
    .feature-row:last-child {
        border-bottom: 0;
    }
    .backup-download {
        display: block;
        text-align: center;
        border: 1px solid var(--line);
        background: #ffffff;
        color: var(--brand);
        border-radius: 8px;
        padding: 10px 12px;
        margin-top: 8px;
        font-weight: 700;
        text-decoration: none;
    }
    .backup-download:hover {
        border-color: var(--brand);
        color: var(--brand-dark);
    }
    @media (max-width: 760px) {
        .hero, .panel {
            padding: 16px;
        }
        .main .block-container {
            padding-left: 1rem;
            padding-right: 1rem;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model_artifact() -> dict:
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_metrics() -> dict:
    if not METRICS_PATH.exists():
        return {}
    with open(METRICS_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


@st.cache_data
def load_importance() -> pd.DataFrame:
    if not IMPORTANCE_PATH.exists():
        return pd.DataFrame(columns=["feature", "importance"])
    return pd.read_csv(IMPORTANCE_PATH)


def feature_label(name: str) -> str:
    labels = {
        "loan_amnt": "Loan amount",
        "revenue": "Annual income",
        "dti_n": "Debt-to-income ratio",
        "fico_n": "FICO score",
        "experience_c": "Credit experience",
        "issue_year": "Application year",
        "issue_month": "Application month",
        "emp_length": "Employment length",
        "purpose": "Loan purpose",
        "home_ownership_n": "Home ownership",
        "addr_state": "State",
    }
    return labels.get(name, name.replace("_", " ").title())


def get_risk_level(probability: float, high_risk_limit: float) -> str:
    if probability < LOW_RISK_LIMIT:
        return "Low Risk"
    if probability < high_risk_limit:
        return "Medium Risk"
    return "High Risk"


def get_recommendation(risk_level: str) -> str:
    options = {
        "Low Risk": "Likely to repay.",
        "Medium Risk": "Manual review recommended.",
        "High Risk": "Strong default risk, review before approval.",
    }
    return options[risk_level]


def risk_css_class(risk_level: str) -> str:
    return {
        "Low Risk": "low",
        "Medium Risk": "medium",
        "High Risk": "high",
    }[risk_level]


def model_input_from_applicant(applicant: dict, artifact: dict) -> pd.DataFrame:
    row = {
        "revenue": applicant["annual_income"],
        "dti_n": applicant["dti_ratio"],
        "loan_amnt": applicant["loan_amount"],
        "fico_n": applicant["fico_score"],
        "experience_c": 1 if applicant["credit_history_years"] > 0 else 0,
        "issue_year": applicant["application_year"],
        "issue_month": applicant["application_month"],
        "emp_length": applicant["employment_length"],
        "purpose": applicant["loan_purpose"],
        "home_ownership_n": applicant["home_ownership"],
        "addr_state": applicant["state"],
    }
    return pd.DataFrame([row], columns=artifact["features"])


def score_applicant(applicant: dict, artifact: dict) -> dict:
    model_input = model_input_from_applicant(applicant, artifact)
    probability = float(artifact["model"].predict_proba(model_input)[0, 1])
    risk_level = get_risk_level(probability, float(artifact["threshold"]))
    return {
        "default_probability": probability,
        "risk_level": risk_level,
        "recommendation": get_recommendation(risk_level),
        "model_input": model_input,
    }


def explain_applicant(applicant: dict, importance: pd.DataFrame) -> list[str]:
    explanations = []
    loan_to_income = applicant["loan_amount"] / max(applicant["annual_income"], 1)

    if loan_to_income >= 0.35:
        explanations.append("Loan amount is high compared with annual income.")
    elif loan_to_income <= 0.12:
        explanations.append("Loan amount is low compared with annual income.")

    if applicant["dti_ratio"] >= 30:
        explanations.append("Debt-to-income ratio is high, which may reduce repayment capacity.")
    elif applicant["dti_ratio"] <= 12:
        explanations.append("Debt-to-income ratio is low, which supports repayment capacity.")

    if applicant["fico_score"] < 660:
        explanations.append("FICO score is below the stronger-credit range.")
    elif applicant["fico_score"] >= 720:
        explanations.append("FICO score is strong relative to many applicants.")

    if applicant["revolving_utilization"] >= 70:
        explanations.append("Revolving utilization is high. This is shown for review but not used by the current model.")

    if not importance.empty:
        for item in importance.head(4).itertuples():
            explanations.append(f"{feature_label(item.feature)} is one of the most important model features.")

    return explanations[:5]


def render_feature_importance(importance: pd.DataFrame) -> None:
    if importance.empty:
        st.info("Feature importance file not found.")
        return

    display = importance.head(7).copy()
    max_importance = display["importance"].abs().max() or 1
    for row in display.itertuples():
        percent = int(max(4, abs(row.importance) / max_importance * 100))
        st.markdown(
            f"""
            <div class="feature-row">
                <strong>{feature_label(row.feature)}</strong>
                <div style="height:8px;background:#edf2f7;border-radius:4px;margin-top:6px;">
                    <div style="height:8px;width:{percent}%;background:#174a7c;border-radius:4px;"></div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def build_pdf_report(applicant: dict, result: dict, explanations: list[str]) -> bytes:
    def add_box(ax, x, y, width, height, facecolor="#ffffff", edgecolor="#d9e2ec", linewidth=1.0):
        box = FancyBboxPatch(
            (x, y),
            width,
            height,
            boxstyle="round,pad=0.006,rounding_size=0.012",
            transform=ax.transAxes,
            facecolor=facecolor,
            edgecolor=edgecolor,
            linewidth=linewidth,
        )
        ax.add_patch(box)
        return box

    def add_text(ax, x, y, value, size=10, color="#1f2937", weight="normal", ha="left", va="top"):
        return ax.text(
            x,
            y,
            value,
            transform=ax.transAxes,
            fontsize=size,
            color=color,
            fontweight=weight,
            ha=ha,
            va=va,
            family="DejaVu Sans",
        )

    def add_wrapped_text(ax, x, y, value, width=82, size=9.5, color="#1f2937", line_height=0.021):
        current_y = y
        for line in textwrap.wrap(str(value), width=width):
            add_text(ax, x, current_y, line, size=size, color=color)
            current_y -= line_height
        return current_y

    risk_colors = {
        "Low Risk": "#157347",
        "Medium Risk": "#b7791f",
        "High Risk": "#b42318",
    }
    risk_color = risk_colors.get(result["risk_level"], "#174a7c")
    report_date = datetime.now().strftime("%Y-%m-%d %H:%M")
    probability = result["default_probability"]

    buffer = BytesIO()
    with PdfPages(buffer) as pdf:
        fig = plt.figure(figsize=(8.27, 11.69))
        fig.patch.set_facecolor("white")
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_axis_off()

        # Header
        ax.add_patch(Rectangle((0, 0.865), 1, 0.135, transform=ax.transAxes, facecolor="#102a43", edgecolor="none"))
        add_text(ax, 0.07, 0.955, "CreditGuard", size=25, color="white", weight="bold")
        add_text(ax, 0.07, 0.915, "Credit Risk Assessment Report", size=13, color="#dbeafe", weight="bold")
        add_text(ax, 0.07, 0.888, "Human decision support for loan default risk review", size=9.5, color="#bfdbfe")
        add_text(ax, 0.93, 0.947, f"Generated\n{report_date}", size=8.5, color="#dbeafe", ha="right")

        # Applicant identity strip
        add_box(ax, 0.07, 0.805, 0.86, 0.045, facecolor="#f8fafc", edgecolor="#d9e2ec")
        add_text(ax, 0.09, 0.833, "Applicant", size=8.5, color="#667085", weight="bold")
        add_text(ax, 0.09, 0.815, str(applicant["applicant_id"]), size=12, color="#102a43", weight="bold")
        add_text(ax, 0.64, 0.833, "Report Type", size=8.5, color="#667085", weight="bold")
        add_text(ax, 0.64, 0.815, "Loan Default Probability", size=11, color="#102a43", weight="bold")

        # Decision summary
        add_text(ax, 0.07, 0.775, "Decision Support Summary", size=15, color="#102a43", weight="bold")

        card_y = 0.665
        card_h = 0.088
        add_box(ax, 0.07, card_y, 0.25, card_h, facecolor="#ffffff", edgecolor="#d9e2ec")
        add_text(ax, 0.09, card_y + 0.064, "Default Probability", size=8.5, color="#667085", weight="bold")
        add_text(ax, 0.09, card_y + 0.039, f"{probability:.1%}", size=22, color="#102a43", weight="bold")

        add_box(ax, 0.34, card_y, 0.25, card_h, facecolor=risk_color, edgecolor=risk_color)
        add_text(ax, 0.36, card_y + 0.064, "Risk Level", size=8.5, color="white", weight="bold")
        add_text(ax, 0.36, card_y + 0.039, result["risk_level"], size=17, color="white", weight="bold")

        add_box(ax, 0.61, card_y, 0.32, card_h, facecolor="#f8fafc", edgecolor="#d9e2ec")
        add_text(ax, 0.63, card_y + 0.064, "Recommendation", size=8.5, color="#667085", weight="bold")
        add_wrapped_text(ax, 0.63, card_y + 0.041, result["recommendation"], width=36, size=10.5, color="#102a43", line_height=0.018)

        # Applicant information table
        add_text(ax, 0.07, 0.625, "Applicant Information", size=15, color="#102a43", weight="bold")
        add_box(ax, 0.07, 0.355, 0.86, 0.25, facecolor="#ffffff", edgecolor="#d9e2ec")
        ax.add_patch(Rectangle((0.07, 0.575), 0.86, 0.03, transform=ax.transAxes, facecolor="#eef6ff", edgecolor="none"))
        add_text(ax, 0.09, 0.596, "Field", size=8.5, color="#174a7c", weight="bold")
        add_text(ax, 0.34, 0.596, "Value", size=8.5, color="#174a7c", weight="bold")
        add_text(ax, 0.56, 0.596, "Field", size=8.5, color="#174a7c", weight="bold")
        add_text(ax, 0.78, 0.596, "Value", size=8.5, color="#174a7c", weight="bold")

        fields = [
            ("Applicant ID", applicant["applicant_id"]),
            ("Loan amount", f"${applicant['loan_amount']:,.0f}"),
            ("Annual income", f"${applicant['annual_income']:,.0f}"),
            ("Interest rate", f"{applicant['interest_rate']:.2f}%"),
            ("Employment length", applicant["employment_length"]),
            ("Home ownership", applicant["home_ownership"]),
            ("DTI ratio", f"{applicant['dti_ratio']:.2f}%"),
            ("Purpose", applicant["loan_purpose"]),
            ("FICO score", f"{applicant['fico_score']:.0f}"),
            ("Credit history", f"{applicant['credit_history_years']:.1f} years"),
            ("Revolving utilization", f"{applicant['revolving_utilization']:.1f}%"),
            ("State", applicant["state"]),
        ]

        left_rows = fields[:6]
        right_rows = fields[6:]
        row_y = 0.55
        row_step = 0.032
        for idx in range(6):
            if idx % 2 == 1:
                ax.add_patch(Rectangle((0.07, row_y - 0.019), 0.86, 0.028, transform=ax.transAxes, facecolor="#fbfdff", edgecolor="none"))
            label, value = left_rows[idx]
            add_text(ax, 0.09, row_y, label, size=8.8, color="#667085", weight="bold")
            add_text(ax, 0.34, row_y, str(value), size=9.4, color="#1f2937")
            if idx < len(right_rows):
                label, value = right_rows[idx]
                add_text(ax, 0.56, row_y, label, size=8.8, color="#667085", weight="bold")
                add_text(ax, 0.78, row_y, str(value), size=9.4, color="#1f2937")
            row_y -= row_step

        # Risk factors
        add_text(ax, 0.07, 0.315, "Main Risk Factors", size=15, color="#102a43", weight="bold")
        add_box(ax, 0.07, 0.17, 0.86, 0.125, facecolor="#ffffff", edgecolor="#d9e2ec")
        factor_y = 0.275
        if not explanations:
            explanations = ["No major explanatory notes were generated for this applicant."]
        for idx, explanation in enumerate(explanations[:5], start=1):
            add_text(ax, 0.09, factor_y, f"{idx}.", size=9.8, color="#174a7c", weight="bold")
            factor_y = add_wrapped_text(ax, 0.125, factor_y, explanation, width=94, size=9.4, color="#1f2937", line_height=0.018)
            factor_y -= 0.004

        # Governance note
        add_text(ax, 0.07, 0.135, "Governance Note", size=13, color="#102a43", weight="bold")
        add_box(ax, 0.07, 0.065, 0.86, 0.055, facecolor="#fff8e6", edgecolor="#f3d38b")
        disclaimer = (
            "CreditGuard supports human decision-making only. This report should not automatically "
            "approve or reject applicants and should be reviewed with policy, documentation, and compliance controls."
        )
        add_wrapped_text(ax, 0.09, 0.103, disclaimer, width=112, size=8.8, color="#6f4e00", line_height=0.016)

        # Footer
        ax.add_patch(Rectangle((0.07, 0.035), 0.86, 0.0015, transform=ax.transAxes, facecolor="#d9e2ec", edgecolor="none"))
        add_text(ax, 0.07, 0.025, "CreditGuard | Confidential decision-support output", size=7.8, color="#667085")
        add_text(ax, 0.93, 0.025, "Page 1 of 1", size=7.8, color="#667085", ha="right")

        pdf.savefig(fig)
        plt.close(fig)

    buffer.seek(0)
    return buffer.getvalue()


def render_backup_pdf_link(pdf_bytes: bytes, filename: str) -> None:
    encoded_pdf = base64.b64encode(pdf_bytes).decode("utf-8")
    st.markdown(
        f"""
        <a class="backup-download"
           href="data:application/pdf;base64,{encoded_pdf}"
           download="{filename}">
           Backup link: save PDF report
        </a>
        """,
        unsafe_allow_html=True,
    )


def sample_batch_template() -> bytes:
    sample = pd.DataFrame(
        [
            {
                "applicant_id": "APP-001",
                "loan_amount": 10000,
                "annual_income": 65000,
                "employment_length": DEFAULT_EMP_LENGTH,
                "home_ownership": DEFAULT_HOME,
                "dti_ratio": 15,
                "loan_purpose": DEFAULT_PURPOSE,
                "fico_score": 690,
                "credit_history_years": 6,
                "state": DEFAULT_STATE,
            },
            {
                "applicant_id": "APP-002",
                "loan_amount": 24000,
                "annual_income": 48000,
                "employment_length": "< 1 year",
                "home_ownership": "RENT",
                "dti_ratio": 34,
                "loan_purpose": "debt_consolidation",
                "fico_score": 640,
                "credit_history_years": 1,
                "state": "TX",
            },
        ]
    )
    return sample.to_csv(index=False).encode("utf-8")


def sample_batch_dataframe() -> pd.DataFrame:
    return pd.read_csv(BytesIO(sample_batch_template()))


def normalize_batch(df: pd.DataFrame, base_applicant: dict, artifact: dict) -> tuple[pd.DataFrame, pd.Series]:
    rename_map = {
        "loan_amount": "loan_amnt",
        "annual_income": "revenue",
        "income": "revenue",
        "dti_ratio": "dti_n",
        "fico_score": "fico_n",
        "employment_length": "emp_length",
        "loan_purpose": "purpose",
        "home_ownership": "home_ownership_n",
        "state": "addr_state",
    }
    data = df.rename(columns={column: rename_map.get(column, column) for column in df.columns}).copy()
    defaults = model_input_from_applicant(base_applicant, artifact).iloc[0].to_dict()

    if "experience_c" not in data.columns:
        if "credit_history_years" in data.columns:
            data["experience_c"] = pd.to_numeric(data["credit_history_years"], errors="coerce").fillna(0).gt(0).astype(int)
        else:
            data["experience_c"] = defaults["experience_c"]

    model_rows = pd.DataFrame(index=data.index)
    for feature in artifact["features"]:
        model_rows[feature] = data[feature] if feature in data.columns else defaults[feature]

    for column in artifact["numeric_features"]:
        model_rows[column] = pd.to_numeric(model_rows[column], errors="coerce").fillna(defaults[column])

    for column in artifact["categorical_features"]:
        model_rows[column] = model_rows[column].fillna(defaults[column]).astype(str)

    applicant_ids = data["applicant_id"] if "applicant_id" in data.columns else pd.Series(range(1, len(data) + 1))
    return model_rows, applicant_ids


def applicant_form(choices: dict) -> dict:
    with st.container(border=True):
        with st.form("applicant_form"):
            st.subheader("Applicant Details")
            top = st.columns(3)
            applicant_id = top[0].text_input("Applicant ID", value="APP-001")
            loan_amount = top[1].number_input("Loan amount", min_value=500.0, value=10000.0, step=500.0)
            annual_income = top[2].number_input("Annual income", min_value=0.0, value=65000.0, step=1000.0)

            middle = st.columns(3)
            dti_ratio = middle[0].number_input("DTI ratio (%)", min_value=0.0, max_value=80.0, value=15.0, step=0.5)
            fico_score = middle[1].number_input("FICO score", min_value=300.0, max_value=850.0, value=690.0, step=5.0)
            interest_rate = middle[2].number_input("Interest rate (%)", min_value=0.0, max_value=45.0, value=12.5, step=0.1)

            lower = st.columns(3)
            emp_index = choices["emp_length"].index(DEFAULT_EMP_LENGTH) if DEFAULT_EMP_LENGTH in choices["emp_length"] else 0
            home_index = choices["home_ownership_n"].index(DEFAULT_HOME) if DEFAULT_HOME in choices["home_ownership_n"] else 0
            purpose_index = choices["purpose"].index(DEFAULT_PURPOSE) if DEFAULT_PURPOSE in choices["purpose"] else 0
            employment_length = lower[0].selectbox("Employment length", choices["emp_length"], index=emp_index)
            home_ownership = lower[1].selectbox("Home ownership", choices["home_ownership_n"], index=home_index)
            loan_purpose = lower[2].selectbox("Loan purpose", choices["purpose"], index=purpose_index)

            last = st.columns(4)
            credit_history_years = last[0].number_input("Credit history length (years)", min_value=0.0, max_value=60.0, value=6.0, step=0.5)
            revolving_utilization = last[1].number_input("Revolving utilization (%)", min_value=0.0, max_value=150.0, value=35.0, step=1.0)
            state_index = choices["addr_state"].index(DEFAULT_STATE) if DEFAULT_STATE in choices["addr_state"] else 0
            state = last[2].selectbox("State", choices["addr_state"], index=state_index)
            application_year = last[3].number_input("Application year", min_value=2000, max_value=2030, value=2016, step=1)
            application_month = st.number_input("Application month", min_value=1, max_value=12, value=3, step=1)

            submitted = st.form_submit_button("Assess Risk", type="primary", width="stretch")

    return {
        "submitted": submitted,
        "applicant_id": applicant_id,
        "loan_amount": loan_amount,
        "interest_rate": interest_rate,
        "annual_income": annual_income,
        "employment_length": employment_length,
        "home_ownership": home_ownership,
        "dti_ratio": dti_ratio,
        "loan_purpose": loan_purpose,
        "fico_score": fico_score,
        "credit_history_years": credit_history_years,
        "revolving_utilization": revolving_utilization,
        "state": state,
        "application_year": application_year,
        "application_month": application_month,
    }


if not MODEL_PATH.exists():
    st.error("Model file not found. Run `python src/train_model.py` first.")
    st.stop()

artifact = load_model_artifact()
metrics = load_metrics()
importance = load_importance()
choices = artifact["categorical_choices"]

st.markdown(
    """
    <div class="hero">
        <div class="hero-topline">Credit risk decision support</div>
        <h1>CreditGuard</h1>
        <p>CreditGuard helps lending teams estimate loan default probability,
        classify applicant risk, explain the main drivers, and create a simple
        PDF assessment report for review.</p>
        <div class="hero-badges">
            <span class="hero-badge">Applicant scoring</span>
            <span class="hero-badge">Batch CSV scoring</span>
            <span class="hero-badge">PDF report</span>
            <span class="hero-badge">Human review support</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

metric_cols = st.columns(3)
metric_cols[0].metric("Model", artifact.get("model_name", "Trained model"))
metric_cols[1].metric("High Risk Threshold", f"{float(artifact['threshold']):.0%}")
metric_cols[2].metric("Low Risk Limit", f"{LOW_RISK_LIMIT:.0%}")

page = st.radio(
    "Navigation",
    ["Assess Applicant", "Batch Scoring", "Model Info"],
    horizontal=True,
    label_visibility="collapsed",
)

st.caption("Decision support only. Final approval should include human review.")

if page == "Assess Applicant":
    applicant = applicant_form(choices)
    clean_applicant = {key: value for key, value in applicant.items() if key != "submitted"}

    if applicant["submitted"] or "latest_result" not in st.session_state:
        st.session_state["latest_applicant"] = clean_applicant
        st.session_state["latest_result"] = score_applicant(clean_applicant, artifact)

    applicant = st.session_state["latest_applicant"]
    result = st.session_state["latest_result"]
    explanations = explain_applicant(applicant, importance)

    st.subheader("Risk Assessment")
    result_left, result_right = st.columns([1, 1])
    with result_left:
        st.metric("Default Probability", f"{result['default_probability']:.1%}")
        st.metric("Risk Level", result["risk_level"])
    with result_right:
        st.markdown(
            f"""
            <div class="risk-box {risk_css_class(result['risk_level'])}">
                <h3>{result['risk_level']}</h3>
                <p>{result['recommendation']}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with st.container(border=True):
        st.subheader("Why This Result?")
        for explanation in explanations:
            st.write(f"- {explanation}")

    st.markdown(
        """
        <div class="note">
        Interest rate, credit history length, and revolving utilization are collected for a more realistic
        credit review screen. The current trained model does not directly use interest rate or revolving
        utilization because those fields were not included in the saved training features.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.session_state["latest_pdf_report"] = build_pdf_report(applicant, result, explanations)
    st.session_state["latest_pdf_filename"] = f"creditguard_report_{applicant['applicant_id']}.pdf"
    st.download_button(
        "Download PDF Report",
        data=st.session_state["latest_pdf_report"],
        file_name=st.session_state["latest_pdf_filename"],
        mime="application/pdf",
        type="primary",
        on_click="ignore",
        width="stretch",
    )
    render_backup_pdf_link(
        st.session_state["latest_pdf_report"],
        st.session_state["latest_pdf_filename"],
    )

elif page == "Batch Scoring":
    st.subheader("Batch Scoring")
    st.write("Upload a CSV of applicants and download scored results.")

    with st.container(border=True):
        st.markdown("#### 1. Download or copy the CSV format")
        st.write("Start with this template, then replace the rows with your applicants.")
        st.download_button(
            "Download CSV Template",
            data=sample_batch_template(),
            file_name="creditguard_batch_template.csv",
            mime="text/csv",
            on_click="ignore",
            width="stretch",
        )
        st.dataframe(sample_batch_dataframe(), hide_index=True, width="stretch")

    with st.container(border=True):
        st.markdown("#### 2. Upload applicant CSV")
        uploaded_file = st.file_uploader("Applicant CSV", type=["csv"], label_visibility="collapsed")

    if uploaded_file is None:
        st.info("Upload a CSV using the example format above. Extra columns are allowed and ignored if the trained model does not use them.")
    else:
        try:
            batch = pd.read_csv(uploaded_file)
        except Exception as exc:
            st.error(f"Could not read the CSV file: {exc}")
            st.stop()

        if batch.empty:
            st.error("The uploaded CSV is empty. Please upload at least one applicant row.")
            st.stop()

        base_applicant = st.session_state.get(
            "latest_applicant",
            {
                "applicant_id": "BASE",
                "loan_amount": 10000.0,
                "interest_rate": 12.5,
                "annual_income": 65000.0,
                "employment_length": DEFAULT_EMP_LENGTH,
                "home_ownership": DEFAULT_HOME,
                "dti_ratio": 15.0,
                "loan_purpose": DEFAULT_PURPOSE,
                "fico_score": 690.0,
                "credit_history_years": 6.0,
                "revolving_utilization": 35.0,
                "state": DEFAULT_STATE,
                "application_year": 2016,
                "application_month": 3,
            },
        )
        model_rows, applicant_ids = normalize_batch(batch, base_applicant, artifact)
        probabilities = artifact["model"].predict_proba(model_rows)[:, 1]
        levels = [get_risk_level(float(prob), float(artifact["threshold"])) for prob in probabilities]

        output = pd.DataFrame(
            {
                "applicant_id": applicant_ids.astype(str),
                "default_probability": probabilities,
                "risk_level": levels,
                "recommendation": [get_recommendation(level) for level in levels],
            }
        )

        count_cols = st.columns(4)
        count_cols[0].metric("Applicants", len(output))
        count_cols[1].metric("Average Probability", f"{output['default_probability'].mean():.1%}")
        count_cols[2].metric("High Risk", int((output["risk_level"] == "High Risk").sum()))
        count_cols[3].metric("Manual Review", int((output["risk_level"] == "Medium Risk").sum()))

        st.dataframe(
            output.assign(default_probability=output["default_probability"].map(lambda value: f"{value:.1%}")),
            hide_index=True,
            width="stretch",
        )
        st.download_button(
            "Download Results CSV",
            data=output.to_csv(index=False).encode("utf-8"),
            file_name="creditguard_scores.csv",
            mime="text/csv",
            on_click="ignore",
            width="stretch",
        )

else:
    st.subheader("Model Info")
    info_left, info_right = st.columns([1, 1])
    with info_left:
        with st.container(border=True):
            st.markdown("#### Performance")
            if metrics:
                rows = []
                for model_name, values in metrics.items():
                    rows.append(
                        {
                            "model": model_name,
                            "accuracy": round(values.get("accuracy", 0), 3),
                            "precision": round(values.get("precision", 0), 3),
                            "recall": round(values.get("recall", 0), 3),
                            "f1": round(values.get("f1", 0), 3),
                            "roc_auc": round(values.get("roc_auc", 0), 3),
                        }
                    )
                st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
            else:
                st.info("No metrics file found.")

    with info_right:
        with st.container(border=True):
            st.markdown("#### Important Features")
            render_feature_importance(importance)

    with st.container(border=True):
        st.markdown("#### Governance Notes")
        st.write("- Use only application-time features to avoid data leakage.")
        st.write("- Do not use this system to automatically reject applicants.")
        st.write("- Review model outcomes for fairness and compliance before real-world use.")
        st.write("- Final lending decisions should include human review, policy rules, and documentation checks.")
