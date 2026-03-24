from flask import Blueprint, request, jsonify, render_template
import pandas as pd
import joblib
import os

main = Blueprint('main', __name__)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Charger votre modèle et vos transformateurs
MODEL_PATH = os.path.join(BASE_DIR, "models", "best_model_sub.pkl")
SCALER_PATH = os.path.join(BASE_DIR, "models", "scaler_sub.pkl")
model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

@main.route('/')
def home():
    return render_template('index.html')

@main.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json
        df = pd.DataFrame([data])
        df_scaled = scaler.transform(df)
        prediction = model.predict_proba(df_scaled)[:,1]
        return jsonify({"churn_probability": float(prediction[0])})
    except Exception as e:
        print("Erreur prédiction:", e)
        return jsonify({"error": str(e)}), 500