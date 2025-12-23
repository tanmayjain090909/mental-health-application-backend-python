from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import numpy as np
from pathlib import Path

# Base directory (importantor Render)
BASE_DIR = Path(__file__).resolve().parent

# Load model & encoders safely
try:
    model = joblib.load(BASE_DIR / "model" / "stress_model.pkl")
    mood_encoder = joblib.load(BASE_DIR / "model" / "mood_encoder.pkl")
    pressure_encoder = joblib.load(BASE_DIR / "model" / "pressure_encoder.pkl")
    stress_encoder = joblib.load(BASE_DIR / "model" / "stress_encoder.pkl")
except Exception as e:
    raise RuntimeError(f"Failed to load ML models: {e}")

app = FastAPI(title="Stress Prediction API")

# Health check (VERY IMPORTANT for Render)
@app.get("/health")
def health():
    return {"status": "ok"}

class StressInput(BaseModel):
    mood: str
    sleepHours: float
    studyHours: float
    screenTime: float
    energyLevel: int
    academicPressure: str

@app.post("/predict")
def predict_stress(data: StressInput):
    try:
        # Encode categorical inputs
        mood_encoded = mood_encoder.transform([data.mood])[0]
        pressure_encoded = pressure_encoder.transform(
            [data.academicPressure]
        )[0]

        X = np.array([[
            mood_encoded,
            data.sleepHours,
            data.studyHours,
            data.screenTime,
            data.energyLevel,
            pressure_encoded
        ]])

        probs = model.predict_proba(X)[0]
        stress_index = int(np.argmax(probs))

        stress_label = stress_encoder.inverse_transform(
            [stress_index]
        )[0]
        confidence = float(probs[stress_index])

        suggestions = {
            "Low": "Maintain healthy habits and balance.",
            "Moderate": "Take breaks and manage workload carefully.",
            "High": "Seek support and reduce academic pressure."
        }

        return {
            "stressLevel": stress_label,
            "confidence": round(confidence, 2),
            "suggestion": suggestions.get(
                stress_label,
                "Maintain balance and healthy routines."
            )
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(e)}"
        )
