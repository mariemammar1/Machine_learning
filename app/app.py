from flask import Flask, render_template, request, jsonify
import joblib
import pandas as pd

app = Flask(__name__)

# Load the saved pipeline
model = joblib.load("../notebooks/models/best_model_sub.pkl")

selected_features = [
    "Recency", "Frequency", "MonetaryTotal", "MonetaryAvg",
    "CustomerTenureDays", "SatisfactionScore",
    "ReturnRatio", "Age"
]

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        try:
            # Collect form data
            input_data = {f: float(request.form[f]) for f in selected_features}
            df = pd.DataFrame([input_data])
            
            # Make prediction
            pred = model.predict(df)[0]
            proba = model.predict_proba(df)[0, 1]
            
            result = {
                "ChurnPrediction": int(pred),
                "ChurnProbability": round(float(proba), 2)
            }
            return render_template("index.html", result=result, input_data=input_data)
        except Exception as e:
            return render_template("index.html", error=str(e))
    
    return render_template("index.html")

if __name__ == "__main__":
    app.run(debug=True)