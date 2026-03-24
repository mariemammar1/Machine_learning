# preprocessing.py
import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

def preprocess_features(df, selected_features=None, scaler=None, imputer=None, fit=True):
    """
    Preprocess dataframe:
    - Select features
    - Impute missing values
    - Scale features
    Returns processed numpy array and fitted scaler & imputer if fit=True
    """
    if selected_features:
        df = df[selected_features]

    # Impute missing values
    if not imputer:
        imputer = SimpleImputer(strategy="median")
        X_imputed = imputer.fit_transform(df) if fit else imputer.transform(df)
    else:
        X_imputed = imputer.transform(df)

    # Scale features
    if not scaler:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_imputed) if fit else scaler.transform(X_imputed)
    else:
        X_scaled = scaler.transform(X_imputed)

    return X_scaled, scaler, imputer