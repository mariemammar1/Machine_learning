# utils.py
import os
import joblib

def save_object(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(obj, path)
    print(f"✅ Saved object to {path}")

def load_object(path):
    return joblib.load(path)

def check_features(df, features):
    missing = [f for f in features if f not in df.columns]
    if missing:
        raise ValueError(f"Missing features in dataframe: {missing}")