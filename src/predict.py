import joblib

def load_model(model_path):
    """Load the full pipeline (imputer + scaler + model)"""
    model = joblib.load(model_path)
    return model

def predict(model, df, selected_features):
    """
    Make predictions on input DataFrame
    model: full pipeline
    """
    X = df[selected_features]  # just subset features
    y_pred = model.predict(X)       # pipeline handles imputer & scaler
    y_proba = model.predict_proba(X)[:, 1]
    return y_pred, y_proba