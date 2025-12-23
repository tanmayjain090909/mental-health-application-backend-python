import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import joblib
from pathlib import Path

# Base directory
BASE_DIR = Path(__file__).resolve().parent

# ---------------------------
# 1️⃣ Load dataset
# ---------------------------
data_path = BASE_DIR / "data" / "stress_data.csv"
df = pd.read_csv(data_path)

# ---------------------------
# 2️⃣ Encode categorical features
# ---------------------------
mood_encoder = LabelEncoder()
pressure_encoder = LabelEncoder()
stress_encoder = LabelEncoder()

df["mood"] = mood_encoder.fit_transform(df["mood"])
df["pressure"] = pressure_encoder.fit_transform(df["pressure"])
df["stress"] = stress_encoder.fit_transform(df["stress"])

# ---------------------------
# 3️⃣ Feature matrix & target
# ---------------------------
FEATURE_COLUMNS = [
    "mood",
    "sleep",
    "study",
    "screen",
    "energy",
    "pressure",
]

X = df[FEATURE_COLUMNS]
y = df["stress"]

# ---------------------------
# 4️⃣ Train–Test Split
# ---------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ---------------------------
# 5️⃣ Train model
# ---------------------------
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# ---------------------------
# 6️⃣ Evaluation
# ---------------------------
y_pred = model.predict(X_test)

print("\n📊 MODEL EVALUATION RESULTS")
print("----------------------------")
print(f"Accuracy: {accuracy_score(y_test, y_pred):.2f}")
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# ---------------------------
# 7️⃣ Save model & encoders
# ---------------------------
model_dir = BASE_DIR / "model"
model_dir.mkdir(parents=True, exist_ok=True)

joblib.dump(model, model_dir / "stress_model.pkl")
joblib.dump(mood_encoder, model_dir / "mood_encoder.pkl")
joblib.dump(pressure_encoder, model_dir / "pressure_encoder.pkl")
joblib.dump(stress_encoder, model_dir / "stress_encoder.pkl")

# ---------------------------
# 8️⃣ Log encoder mappings (IMPORTANT)
# ---------------------------
print("\n🔐 Encoder mappings:")
print("Mood:", dict(zip(mood_encoder.classes_, mood_encoder.transform(mood_encoder.classes_))))
print("Pressure:", dict(zip(pressure_encoder.classes_, pressure_encoder.transform(pressure_encoder.classes_))))
print("Stress:", dict(zip(stress_encoder.classes_, stress_encoder.transform(stress_encoder.classes_))))

print("\n✅ Model trained and saved successfully")
