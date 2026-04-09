"""
=============================================================
  LOAN APPROVAL PREDICTOR — FLASK BACKEND  (app.py)
  Place this file in the SAME folder as:
    - loan_model.pkl
    - scaler.pkl
    - label_encoders.pkl
    - loan_predictor_frontend.html
  Run: python app.py
  Visit: http://localhost:5000
=============================================================
"""

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import joblib
import numpy as np
import pandas as pd
import os

app = Flask(__name__)
CORS(app)   # Allow the HTML page (different port) to call this API

# ── Load trained model files ──────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

print("Loading model files...", end=" ")
model          = joblib.load(os.path.join(BASE_DIR, "loan_model.pkl"))
scaler         = joblib.load(os.path.join(BASE_DIR, "scaler.pkl"))
label_encoders = joblib.load(os.path.join(BASE_DIR, "label_encoders.pkl"))
print("Done")

# Feature order must match exactly what was used during training
FEATURE_COLS = [
    "Age", "Gender", "Marital_Status", "Dependents",
    "Education", "Employment_Status", "Annual_Income",
    "Years_Employed", "Loan_Amount", "Loan_Tenure_Months",
    "Loan_Purpose", "Credit_Score", "Existing_Loans",
    "Existing_EMI_Monthly", "Property_Owned",
    "DTI_Ratio", "Loan_to_Income_Ratio"
]

CATEGORICAL_COLS = [
    "Gender", "Marital_Status", "Education",
    "Employment_Status", "Loan_Purpose", "Property_Owned"
]

# Models that were trained on scaled data
SCALED_MODELS = {"LogisticRegression", "KNeighborsClassifier"}
model_name = type(model).__name__
USE_SCALER = model_name in SCALED_MODELS
print(f"Model type : {model_name}  |  Use scaler: {USE_SCALER}")


# ── Serve the HTML frontend ───────────────────────────────────
@app.route("/")
def index():
    """Serve the HTML file directly from the same folder."""
    return send_from_directory(BASE_DIR, "loan_predictor_frontend_connected.html")


# ── Prediction endpoint ───────────────────────────────────────
@app.route("/predict", methods=["POST"])
def predict():
    """
    Expects JSON body with these fields:
      Age, Gender, Marital_Status, Dependents,
      Education, Employment_Status, Annual_Income,
      Years_Employed, Loan_Amount, Loan_Tenure_Months,
      Loan_Purpose, Credit_Score, Existing_Loans,
      Existing_EMI_Monthly, Property_Owned
    Returns:
      { approved: bool, confidence: float, probability: float,
        risk_score: int, emi: float, dti: float, lti: float, model: str }
    """
    try:
        data = request.get_json(force=True)

        # ── Validate required fields ──
        required = [
            "Age", "Gender", "Marital_Status", "Dependents",
            "Education", "Employment_Status", "Annual_Income",
            "Years_Employed", "Loan_Amount", "Loan_Tenure_Months",
            "Loan_Purpose", "Credit_Score", "Existing_Loans",
            "Existing_EMI_Monthly", "Property_Owned"
        ]
        missing = [f for f in required if f not in data]
        if missing:
            return jsonify({"error": f"Missing fields: {', '.join(missing)}"}), 400

        # ── Build input row ──
        row = {k: data[k] for k in required}

        # Derived features (same as training)
        monthly_income = float(row["Annual_Income"]) / 12
        emi_new        = float(row["Loan_Amount"]) / float(row["Loan_Tenure_Months"])
        total_emi      = emi_new + float(row["Existing_EMI_Monthly"])
        dti            = round(total_emi / (monthly_income + 1), 4)
        lti            = round(float(row["Loan_Amount"]) / (float(row["Annual_Income"]) + 1), 4)
        row["DTI_Ratio"]            = dti
        row["Loan_to_Income_Ratio"] = lti

        df_row = pd.DataFrame([row])

        # ── Encode categorical columns ──
        for col in CATEGORICAL_COLS:
            le = label_encoders.get(col)
            if le is None:
                df_row[col] = 0
                continue
            val = str(df_row[col].values[0])
            if val in le.classes_:
                df_row[col] = le.transform([val])[0]
            else:
                # Unseen label → use closest or 0
                df_row[col] = 0

        # ── Enforce feature order & dtypes ──
        df_row = df_row[FEATURE_COLS].astype(float)

        # ── Scale if needed ──
        X = scaler.transform(df_row) if USE_SCALER else df_row.values

        # ── Run model ──
        pred  = int(model.predict(X)[0])
        proba = model.predict_proba(X)[0]           # [P(reject), P(approve)]
        prob_approve = float(proba[1])
        confidence   = float(proba[pred])           # confidence in the predicted class

        # ── Simple interpretability risk score (0–100) ──
        #    Mirrors the JS scoring in the HTML for consistency
        credit = float(row["Credit_Score"])
        risk = 0
        if credit >= 750:  risk += 32
        elif credit >= 700: risk += 26
        elif credit >= 650: risk += 18
        elif credit >= 550: risk += 8

        if dti < 0.30:    risk += 24
        elif dti < 0.45:  risk += 16
        elif dti < 0.60:  risk += 7

        emp = str(row["Employment_Status"])
        emp_pts = {
            "Govt_Salaried":14,"Pvt_Salaried":13,"Business_Owner":11,
            "Self_Employed":9,"Freelancer":6,"Retired":5,"Unemployed":0,
            # also handle frontend-style values
            "Salaried — Government":14,"Salaried — Private Sector":13,
            "Business Owner / Proprietor":11,"Self-Employed Professional":9,
            "Freelancer / Consultant":6,"Retired / Pensioner":5,
            "Unemployed / Homemaker":0,
        }
        risk += emp_pts.get(emp, 5)

        if lti <= 2:     risk += 12
        elif lti <= 4:   risk += 8
        elif lti <= 7:   risk += 4

        if str(row["Property_Owned"]) in ("Yes","yes"): risk += 6
        if int(row["Existing_Loans"]) > 4: risk -= 8
        elif int(row["Existing_Loans"]) > 2: risk -= 3
        risk = max(0, min(100, risk))

        response = {
            "approved":    pred == 1,
            "probability": round(prob_approve, 4),
            "confidence":  round(confidence, 4),
            "risk_score":  risk,
            "emi":         round(emi_new, 2),
            "dti":         dti,
            "lti":         lti,
            "model":       model_name,
        }
        return jsonify(response), 200

    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ── Health check ──────────────────────────────────────────────
@app.route("/health")
def health():
    return jsonify({"status": "ok", "model": model_name}), 200


if __name__ == "__main__":
    print("\n" + "="*50)
    print("  NexaBank Loan Predictor API is running")
    print("  Open:  http://localhost:8000")
    print("  API:   http://localhost:8000/predict  [POST]")
    print("="*50 + "\n")
    app.run(debug=True, host="0.0.0.0", port=8000)
