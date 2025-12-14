"""Model training and selection."""
import os
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.model_selection import GridSearchCV
from imblearn.over_sampling import SMOTE
from sklearn.pipeline import Pipeline

def train_models(X_train, y_train, use_smote=True, random_state=42, cv=3, n_jobs=1):
    models = {}
    # Optionally apply SMOTE inside a pipeline
    if use_smote:
        smote = SMOTE(random_state=random_state)
        X_train_res, y_train_res = smote.fit_resample(X_train, y_train)
    else:
        X_train_res, y_train_res = X_train, y_train

    # Random Forest baseline
    rf = RandomForestClassifier(n_jobs=n_jobs, random_state=random_state, class_weight='balanced')
    rf_params = {'n_estimators': [100], 'max_depth': [6, 10]}
    rf_grid = GridSearchCV(rf, rf_params, cv=cv, scoring='roc_auc', n_jobs=n_jobs)
    rf_grid.fit(X_train_res, y_train_res)
    models['random_forest'] = rf_grid.best_estimator_

    # XGBoost
    xgb = XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=random_state, n_jobs=n_jobs)
    xgb_params = {'n_estimators': [100], 'max_depth': [3,6]}
    xgb_grid = GridSearchCV(xgb, xgb_params, cv=cv, scoring='roc_auc', n_jobs=n_jobs)
    xgb_grid.fit(X_train_res, y_train_res)
    models['xgboost'] = xgb_grid.best_estimator_

    return models

def save_model(model, path='outputs/best_model.pkl'):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(model, path)
    return path
