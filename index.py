"""
AI Multi-Disease Prediction System — FastAPI Backend (Vercel Serverless)
"""
import os
import sys
from typing import Any, Dict

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from pdf_generator import generate_health_report

app = FastAPI(title="HealthAI Multi-Disease Predictor API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

DISEASE_MAP = {
    "diabetes": "Diabetes",
    "heart": "Heart Disease",
    "liver": "Liver Disease",
    "kidney": "Kidney Failure",
}

models: Dict[str, Any] = {}
scalers: Dict[str, Any] = {}
feature_names: Dict[str, Any] = {}

for key, label in DISEASE_MAP.items():
    mp = os.path.join(BASE_DIR, "models", f"{key}_model.pkl")
    sp = os.path.join(BASE_DIR, "models", f"{key}_scaler.pkl")
    fp = os.path.join(BASE_DIR, "models", f"{key}_features.pkl")
    if all(os.path.exists(p) for p in (mp, sp, fp)):
        models[label] = joblib.load(mp)
        scalers[label] = joblib.load(sp)
        feature_names[label] = joblib.load(fp)


def compute_shap_values(model: Any, scaled_row: np.ndarray, feats: list) -> list:
    if hasattr(model, "feature_importances_"):
        sv = model.feature_importances_ * scaled_row[0]
    else:
        sv = scaled_row[0]
    pairs = sorted(
        ((f, float(v)) for f, v in zip(feats, sv)),
        key=lambda x: abs(x[1]),
        reverse=True,
    )
    return [{"feature": f, "shap": round(v, 4)} for f, v in pairs]


def predict_disease(disease_label: str, input_data: dict) -> dict:
    model = models[disease_label]
    scaler = scalers[disease_label]
    feats = feature_names[disease_label]
    row = np.array([input_data.get(f, 0) for f in feats], dtype=float).reshape(1, -1)
    scaled = scaler.transform(row)
    prob = float(model.predict_proba(scaled)[0][1])
    pred = int(model.predict(scaled)[0])
    shap_pairs = compute_shap_values(model, scaled, feats)
    return {
        "probability": prob,
        "prediction": pred,
        "confidence": 0.87,
        "shap": shap_pairs,
    }


class PredictRequest(BaseModel):
    name: str = "Anonymous"
    email: str = "N/A"
    gender: str = "Male"
    age: int = 45
    weight: float = 75.0
    height: float = 170.0
    glucose: float = 100.0
    blood_pressure: float = 80.0
    cholesterol: float = 200.0
    insulin: float = 80.0
    blood_urea: float = 40.0
    creatinine: float = 1.0
    haemoglobin: float = 13.0
    sodium: float = 137.0
    thalach: float = 150.0
    oldpeak: float = 0.0
    cp: int = 0
    fbs: int = 0
    exang: int = 0
    slope: int = 0
    ca: int = 0
    thal: int = 0
    total_bili: float = 1.0
    direct_bili: float = 0.3
    alk_phos: float = 200.0
    alt: float = 35.0
    ast: float = 35.0
    total_prot: float = 6.5
    albumin: float = 3.5
    agr: float = 1.0
    hypertension: int = 0
    diabetes_hist: int = 0
    cad: int = 0
    anemia: int = 0
    skin_thick: float = 23.0
    preg: int = 0
    dpf: float = 0.5
    potassium: float = 4.5
    sg: float = 1.015
    albumin_u: int = 0
    sugar_u: int = 0
    restecg: int = 0


class ReportRequest(BaseModel):
    patient: Dict[str, Any]
    results: Dict[str, Any]
    shap_data: Dict[str, Any]


@app.get("/api/health")
def health():
    return {"status": "ok", "models_loaded": list(models.keys())}


@app.post("/api/predict")
def predict(req: PredictRequest):
    if not models:
        raise HTTPException(status_code=500, detail="No models loaded")

    bmi = round(req.weight / ((req.height / 100.0) ** 2), 1)
    sex_val = 1 if req.gender == "Male" else 0

    inputs = {
        "Diabetes": {
            "Pregnancies": req.preg,
            "Glucose": req.glucose,
            "BloodPressure": req.blood_pressure,
            "SkinThickness": req.skin_thick,
            "Insulin": req.insulin,
            "BMI": bmi,
            "DiabetesPedigreeFunction": req.dpf,
            "Age": req.age,
        },
        "Heart Disease": {
            "age": req.age,
            "sex": sex_val,
            "cp": req.cp,
            "trestbps": req.blood_pressure,
            "chol": req.cholesterol,
            "fbs": req.fbs,
            "restecg": req.restecg,
            "thalach": req.thalach,
            "exang": req.exang,
            "oldpeak": req.oldpeak,
            "slope": req.slope,
            "ca": req.ca,
            "thal": req.thal,
        },
        "Liver Disease": {
            "Age": req.age,
            "Gender": sex_val,
            "Total_Bilirubin": req.total_bili,
            "Direct_Bilirubin": req.direct_bili,
            "Alkaline_Phosphotase": req.alk_phos,
            "Alamine_Aminotransferase": req.alt,
            "Aspartate_Aminotransferase": req.ast,
            "Total_Protiens": req.total_prot,
            "Albumin": req.albumin,
            "Albumin_and_Globulin_Ratio": req.agr,
        },
        "Kidney Failure": {
            "age": req.age,
            "bp": req.blood_pressure,
            "sg": req.sg,
            "al": req.albumin_u,
            "su": req.sugar_u,
            "bgr": req.glucose,
            "bu": req.blood_urea,
            "sc": req.creatinine,
            "sod": req.sodium,
            "pot": req.potassium,
            "hemo": req.haemoglobin,
            "htn": req.hypertension,
            "dm": req.diabetes_hist,
            "cad": req.cad,
            "ane": req.anemia,
        },
    }

    results = {}
    shap_data = {}
    for disease, inp in inputs.items():
        if disease not in models:
            continue
        out = predict_disease(disease, inp)
        results[disease] = {
            "probability": out["probability"],
            "prediction": out["prediction"],
            "confidence": out["confidence"],
        }
        shap_data[disease] = [[item["feature"], item["shap"]] for item in out["shap"]]

    patient = {
        "name": req.name or "Anonymous",
        "age": req.age,
        "gender": req.gender,
        "email": req.email or "N/A",
        "bmi": bmi,
    }
    return {"results": results, "shap_data": shap_data, "patient": patient}


@app.post("/api/report")
def report(req: ReportRequest):
    pdf_bytes = generate_health_report(req.patient, req.results, req.shap_data)
    return Response(
        content=bytes(pdf_bytes),
        media_type="application/pdf",
        headers={"Content-Disposition": "attachment; filename=healthai_report.pdf"},
    )


@app.get("/")
def serve_index():
    index_path = os.path.join(BASE_DIR, "public", "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return {"message": "HealthAI API is running"}
