import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt
from pathlib import Path

st.set_page_config(page_title="Diabetes Risk Predictor",
                   page_icon="🏥", layout="wide")

FEATURES = ['Pregnancies','Glucose','BloodPressure','SkinThickness',
            'Insulin','BMI','DiabetesPedigreeFunction','Age']

# Load model + scaler once, cache so it doesn't reload on every interaction
@st.cache_resource
def load_artifacts():
    base = Path(__file__).parent.parent / "models"
    model = joblib.load(base / "diabetes_model.pkl")
    scaler = joblib.load(base / "scaler.pkl")
    return model, scaler

model, scaler = load_artifacts()

st.title("Diabetes Risk Predictor")
st.markdown("Enter patient clinical values to generate a risk assessment "
            "with an explanation of the contributing factors.")

# ---- Input sliders (two columns) ----
st.subheader("Patient clinical values")
c1, c2 = st.columns(2)
with c1:
    pregnancies = st.number_input("Pregnancies", 0, 20, 2)
    glucose     = st.slider("Glucose (mg/dL)", 50, 250, 110)
    bp          = st.slider("Blood pressure (mmHg)", 30, 130, 72)
    skin        = st.slider("Skin thickness (mm)", 0, 100, 25)
with c2:
    insulin     = st.slider("Insulin (μU/mL)", 0, 900, 80)
    bmi         = st.slider("BMI", 10.0, 70.0, 28.0)
    dpf         = st.slider("Diabetes pedigree function", 0.0, 2.5, 0.47)
    age         = st.slider("Age", 18, 90, 35)

# Assemble patient, scale, predict ----
patient = pd.DataFrame([[pregnancies, glucose, bp, skin,
                         insulin, bmi, dpf, age]], columns=FEATURES)
patient_scaled = scaler.transform(patient)
prob = model.predict_proba(patient_scaled)[0][1]

# Clinical operating threshold chosen in Phase 3
THRESHOLD = 0.30
flagged = prob >= THRESHOLD

st.divider()

# ---- Result display ----
r1, r2 = st.columns([1, 1])
with r1:
    st.subheader("Risk assessment")
    color = "#D85A30" if flagged else "#1D9E75"
    label = "Elevated risk — recommend follow-up testing" if flagged \
            else "Lower risk"
    st.markdown(f"""
    <div style='text-align:center; padding:1.5rem; border-radius:12px;
                border:1px solid {color};'>
      <p style='font-size:13px; color:gray; margin:0;'>Predicted diabetes probability</p>
      <p style='font-size:44px; font-weight:600; color:{color}; margin:6px 0;'>{prob:.1%}</p>
      <p style='font-size:15px; color:{color}; margin:0;'>{label}</p>
    </div>
    """, unsafe_allow_html=True)
    st.caption(f"Flagging threshold: {THRESHOLD:.0%} "
               "(tuned to prioritise catching true cases in screening).")

with r2:
    st.subheader("What's driving this prediction")
    explainer = shap.LinearExplainer(model, scaler.transform(
        pd.DataFrame(np.zeros((1, 8)), columns=FEATURES)))
    sv = explainer.shap_values(patient_scaled)[0]

    contrib = sorted(zip(FEATURES, sv), key=lambda x: abs(x[1]), reverse=True)
    fig, ax = plt.subplots(figsize=(6, 4))
    names = [c[0] for c in contrib]
    vals = [c[1] for c in contrib]
    colors = ['#D85A30' if v > 0 else '#1D9E75' for v in vals]
    ax.barh(names[::-1], vals[::-1], color=colors[::-1])
    ax.axvline(0, color='gray', lw=0.8)
    ax.set_xlabel("← lowers risk   |   raises risk →")
    ax.set_title("Feature contributions")
    plt.tight_layout()
    st.pyplot(fig)

st.divider()
st.caption("Model: Logistic Regression · AUC ≈ 0.81 · Educational use only, "
           "not a diagnostic device.")