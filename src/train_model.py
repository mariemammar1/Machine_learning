from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
import joblib
import os

selected_features = [
    "Recency", "Frequency", "MonetaryTotal", "MonetaryAvg",
    "CustomerTenureDays", "SatisfactionScore",
    "ReturnRatio", "Age"
]

# Subset your training data
X_train_sub = X_train[selected_features]

pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),  # ✅ Fitted during pipeline.fit
    ("scaler", StandardScaler()),
    ("classifier", RandomForestClassifier(random_state=42))
])

# Train the pipeline
pipeline.fit(X_train_sub, y_train)

# Save the entire pipeline
os.makedirs("../models", exist_ok=True)
joblib.dump(pipeline, "../models/best_model_sub.pkl")
print("✅ Pipeline trained and saved successfully!")