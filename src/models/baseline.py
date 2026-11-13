"""
Baseline Model Pipeline Module.
Implements the existing baseline approach using ONLY flight schedule features without weather integration or SMOTE balancing.
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from imblearn.over_sampling import RandomOverSampler
from src.feature_engineering.pipeline import get_feature_columns, add_temporal_features, compute_historical_rates, chronological_split
from src.evaluation.metrics import calculate_metrics

def train_baseline_models(df_flights_raw: pd.DataFrame, test_size=0.2, seed=42):
    """
    Trains baseline models on Flight-only features.
    """
    # Feature engineering
    df = add_temporal_features(df_flights_raw)
    
    # Chronological 70/15/15 split by distinct calendar date.
    df = df.sort_values(by='flight_date').reset_index(drop=True)
    train_df, validation_df, test_df, split_metadata = chronological_split(df)
    
    # Compute non-leaking historical delay rates
    train_df, validation_df, _ = compute_historical_rates(train_df, validation_df)
    _, test_df, _ = compute_historical_rates(pd.concat([train_df, validation_df]), test_df)
    
    num_cols, cat_cols = get_feature_columns(include_weather=False)
    
    X_train = train_df[num_cols + cat_cols]
    y_train = train_df['is_delayed'].values
    X_test = test_df[num_cols + cat_cols]
    y_test = test_df['is_delayed'].values
    X_validation = validation_df[num_cols + cat_cols]
    y_validation = validation_df['is_delayed'].values
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), num_cols),
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat_cols)
        ]
    )
    
    models = {
        "Baseline Logistic Regression": LogisticRegression(max_iter=1000, random_state=seed),
        "Baseline Random Forest": RandomForestClassifier(n_estimators=100, random_state=seed, max_depth=10),
        "Baseline XGBoost": XGBClassifier(n_estimators=100, learning_rate=0.05, max_depth=6, random_state=seed, eval_metric='logloss')
    }
    
    # Match the proposed system's class balancing while keeping val/test untouched.
    X_train_proc = preprocessor.fit_transform(X_train)
    X_validation_proc = preprocessor.transform(X_validation)
    X_test_proc = preprocessor.transform(X_test)
    X_train_balanced, y_train_balanced = RandomOverSampler(random_state=seed).fit_resample(X_train_proc, y_train)
    print(f"[BASELINE] Random oversampling on training only: {np.bincount(y_train)} -> {np.bincount(y_train_balanced)}")

    results = {}
    fitted_pipelines = {}
    
    for name, clf in models.items():
        clf.fit(X_train_balanced, y_train_balanced)
        pipe = Pipeline(steps=[('preprocessor', preprocessor), ('classifier', clf)])
        validation_pred = clf.predict(X_validation_proc)
        validation_prob = clf.predict_proba(X_validation_proc)[:, 1]
        validation_metrics = calculate_metrics(y_validation, validation_pred, validation_prob)
        y_pred = clf.predict(X_test_proc)
        y_prob = clf.predict_proba(X_test_proc)[:, 1] if hasattr(clf, "predict_proba") else None
        
        metrics = calculate_metrics(y_test, y_pred, y_prob)
        results[name] = {
            "metrics": metrics,
            "validation_metrics": validation_metrics,
            "y_test": y_test,
            "y_pred": y_pred,
            "y_prob": y_prob
        }
        fitted_pipelines[name] = pipe
        print(f"[BASELINE] {name} -> F1: {metrics['F1-Score']}, AUC: {metrics['ROC-AUC']}")
        
    return results, fitted_pipelines, (X_test, y_test)
