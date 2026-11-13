"""
Proposed Model Pipeline Module.
Implements weather-enhanced models with fixed parameters and training-only random oversampling.
"""

import os
import joblib
from datetime import datetime, timezone
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from imblearn.over_sampling import RandomOverSampler
from src.feature_engineering.pipeline import get_feature_columns, add_temporal_features, compute_historical_rates, chronological_split
from src.evaluation.metrics import calculate_metrics

def balance_training_data(X: np.ndarray, y: np.ndarray, random_state: int = 42):
    """Randomly oversample training rows without corrupting one-hot categories."""
    return RandomOverSampler(random_state=random_state).fit_resample(X, y)

def train_proposed_models(df_merged: pd.DataFrame, test_size=0.2, seed=42):
    """
    Trains proposed models with fixed parameters; no hyperparameter search is claimed.
    """
    # 1. Feature Engineering
    df = add_temporal_features(df_merged)
    df = df.sort_values(by='flight_date').reset_index(drop=True)
    
    # 2. Chronological train/validation/test split by unique dates.
    train_df, validation_df, test_df, split_metadata = chronological_split(df)
    
    # 3. Non-leaking Historical Rates
    train_df, validation_df, _ = compute_historical_rates(train_df, validation_df)
    history_df = pd.concat([train_df, validation_df], ignore_index=True)
    _, test_df, (airport_rates, carrier_rates, overall_mean) = compute_historical_rates(history_df, test_df)
    
    num_cols, cat_cols = get_feature_columns(include_weather=True)
    
    X_train_raw = train_df[num_cols + cat_cols]
    y_train = train_df['is_delayed'].values
    X_test_raw = test_df[num_cols + cat_cols]
    y_test = test_df['is_delayed'].values
    X_validation_raw = validation_df[num_cols + cat_cols]
    y_validation = validation_df['is_delayed'].values
    
    # 4. Preprocessor fit strictly on training set
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), num_cols),
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat_cols)
        ]
    )
    
    X_train_proc = preprocessor.fit_transform(X_train_raw)
    X_test_proc = preprocessor.transform(X_test_raw)
    X_validation_proc = preprocessor.transform(X_validation_raw)
    
    # Extract feature names post-one-hot encoding
    encoded_cat_names = list(preprocessor.named_transformers_['cat'].get_feature_names_out(cat_cols))
    all_feature_names = num_cols + encoded_cat_names
    
    # 5. Duplicate minority training rows only; never alter the held-out set.
    X_train_balanced, y_train_balanced = balance_training_data(X_train_proc, y_train, random_state=seed)
    print(f"[PROPOSED] Random oversampling on training only: {np.bincount(y_train)} -> {np.bincount(y_train_balanced)}")
    print(f"[PROPOSED] Test Set remains untouched: {np.bincount(y_test)}")
    
    models = {
        "Proposed Logistic Regression": LogisticRegression(max_iter=1000, random_state=seed),
        "Proposed Random Forest": RandomForestClassifier(n_estimators=150, max_depth=12, random_state=seed),
        "Proposed Gradient Boosting": GradientBoostingClassifier(n_estimators=100, learning_rate=0.08, random_state=seed),
        "Proposed LightGBM": LGBMClassifier(n_estimators=150, learning_rate=0.05, max_depth=8, random_state=seed, verbose=-1),
        "Proposed XGBoost": XGBClassifier(n_estimators=150, learning_rate=0.05, max_depth=6, random_state=seed, eval_metric='logloss')
    }
    
    results = {}
    fitted_models = {}
    
    best_model_name = None
    best_f1 = -1.0
    best_clf = None
    
    for name, clf in models.items():
        clf.fit(X_train_balanced, y_train_balanced)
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
            "y_prob": y_prob,
            "model": clf
        }
        fitted_models[name] = clf
        print(f"[PROPOSED] {name} -> F1: {metrics['F1-Score']}, AUC: {metrics['ROC-AUC']}")
        
        if validation_metrics['F1-Score'] > best_f1:
            best_f1 = validation_metrics['F1-Score']
            best_model_name = name
            best_clf = clf

    # Artifact Serialization
    artifacts_dir = "models"
    os.makedirs(artifacts_dir, exist_ok=True)
    
    pipeline_artifact = {
        "model": best_clf,
        "preprocessor": preprocessor,
        "num_cols": num_cols,
        "cat_cols": cat_cols,
        "all_feature_names": all_feature_names,
        "airport_rates": airport_rates,
        "carrier_rates": carrier_rates,
        "overall_mean_delay": overall_mean,
        "best_model_name": best_model_name,
        "decision_threshold": 0.5,
        "model_version": "1.0.0",
        "balancing_strategy": "RandomOverSampler on training partition only",
        "best_model_params": best_clf.get_params(deep=False),
        "trained_at_utc": datetime.now(timezone.utc).isoformat()
    }
    
    save_path = os.path.join(artifacts_dir, "proposed_model.joblib")
    joblib.dump(pipeline_artifact, save_path)
    print(f"[SAVED] Final best proposed pipeline saved -> {save_path}")

    return results, pipeline_artifact, (X_test_proc, y_test, all_feature_names)
