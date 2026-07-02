# Diabetes Risk Prediction — Explainable ML Model

An end-to-end machine learning project that predicts diabetes risk from clinical
features and **explains every prediction** using SHAP. Built with a clinician's eye
for what makes a medical model trustworthy: not just accuracy, but interpretability
and a screening-appropriate decision threshold.

**Live app:** _add your Streamlit Cloud link here_

---

## Overview

Given eight routine clinical measurements, the model estimates a patient's probability
of diabetes and shows which factors drove that estimate. The interactive app lets a
clinician enter patient values and receive both a risk score and a per-patient
explanation of the contributing features.

The emphasis throughout is on **responsible medical ML**: choosing an evaluation
metric that isn't fooled by class imbalance, tuning the decision threshold to
prioritise catching true cases, and validating the model's reasoning against clinical
knowledge rather than trusting a single accuracy number.

## Features

- Diabetes risk prediction from 8 clinical inputs
- Per-patient SHAP explanation showing what raised or lowered the risk
- Screening-tuned decision threshold (0.30) to minimise missed cases
- Interactive Streamlit interface with live-updating predictions

## Tech Stack

- **Python 3.12**
- **scikit-learn** — modelling, preprocessing pipeline, evaluation
- **XGBoost** — compared as a candidate model
- **SHAP** — model explainability
- **Pandas / NumPy** — data handling
- **Matplotlib** — visualisation
- **Streamlit** — interactive prediction app
- **joblib** — model serialisation

## Dataset

Pima Indians Diabetes Database — 768 female patients, 8 clinical features
(pregnancies, glucose, blood pressure, skin thickness, insulin, BMI, diabetes
pedigree function, age) and a binary diabetes outcome. Class distribution is
imbalanced at roughly 65% negative / 35% positive.

## Methodology

**Preprocessing.** Physiologically impossible zero values were treated as missing and
median-imputed. Features were standardised (mean 0, std 1). Critically, the scaler was
fit on the training set only and applied to the test set — preventing data leakage.

**Model selection.** Four models were compared with 5-fold cross-validation, scored on
ROC-AUC (chosen over accuracy because the target is imbalanced). Logistic Regression
gave the best and most stable performance (CV AUC ~ 0.84), outperforming XGBoost — a
reminder that simpler models often win on small, largely linear datasets, while also
being the most interpretable choice for a clinical tool.

**Threshold tuning.** Rather than accept the default 0.5 cutoff, the precision-recall
tradeoff was analysed across thresholds. A threshold of **0.30** was selected as the
operating point: it recovers most true diabetics (higher recall) without an excessive
false-alarm rate — the appropriate balance for a screening context, where a missed
diagnosis is far costlier than an unnecessary follow-up test.

**Explainability.** SHAP (LinearExplainer) confirmed the model reasons in clinically
sensible terms: glucose and BMI are the dominant drivers, consistent with established
diabetes risk factors. This validates that the model is right for the right reasons,
not exploiting spurious correlations.

## Results

- Cross-validated ROC-AUC ~ 0.84 (Logistic Regression)
- Held-out test ROC-AUC ~ 0.81 (healthy generalisation, minimal overfitting)
- At the 0.30 screening threshold, the model catches ~80% of true diabetics
- SHAP confirms glucose and BMI as the leading predictors — clinically coherent

## Project Structure

```
diabetes-prediction/
├── data/
│   └── diabetes_clean.csv
├── notebooks/
│   └── 02_modeling.ipynb        # full modelling workflow
├── models/
│   ├── diabetes_model.pkl       # trained model
│   └── scaler.pkl               # fitted scaler (travels with the model)
├── app/
│   └── prediction_app.py        # Streamlit prediction app
├── visuals/                     # exported charts (ROC, PR, SHAP)
├── requirements.txt
└── README.md
```

## Setup & Usage

```bash
git clone https://github.com/Josekariuki/Diabetes-prediction.git
cd Diabetes-prediction

conda create -n ds python=3.12 -y
conda activate ds
pip install -r requirements.txt

streamlit run app/prediction_app.py
```

The app opens at `http://localhost:8501`.

## Key Takeaways

This project demonstrates the full applied ML workflow — but its distinguishing
feature is **judgement**: selecting metrics appropriate to an imbalanced medical
problem, tuning the decision threshold to real clinical consequences, and using
explainability to verify the model's reasoning. The combination of data science
execution with clinical domain knowledge is the core value here.

## Disclaimer

Educational project only. Not a medical device and not intended for clinical use.

---

*Author: Joseph Kariuki — Clinical Medicine graduate building a data science portfolio,
focused on the intersection of healthcare and machine learning.*
