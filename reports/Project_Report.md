# Credit Card Fraud Detection — Project Report

## Problem Statement
Credit card fraud is a critical issue for financial institutions. Detecting fraudulent transactions quickly reduces financial losses and protects customers. The task is to build a model that identifies fraudulent transactions (binary classification) using historical transaction data.

## Data Summary
- Source: Kaggle 'Credit Card Fraud Detection' dataset.
- Observations: ~284,807 transactions.
- Fraud cases: ~492 (~0.17% of data) — highly imbalanced.
- Features: V1...V28 (PCA components), Time, Amount, Class (target).

## Key Challenges
- Severe class imbalance (requires appropriate sampling or class weighting).
- Low prevalence of fraud makes accuracy a poor metric — focus on recall, precision, PR-AUC, ROC-AUC.
- Potential concept drift in production (fraud patterns evolve).

## Approach
1. **Data Loading & EDA**: check missing values, class distribution, feature statistics.
2. **Preprocessing**: scale 'Time' and 'Amount'; keep PCA components as-is.
3. **Handling Imbalance**: experiment with SMOTE oversampling and class-weighted models.
4. **Models**: Random Forest and XGBoost as strong baseline classifiers; compare using ROC-AUC and PR-AUC.
5. **Evaluation**: use precision, recall, F1, confusion matrix, ROC and PR curves.
6. **Deployment**: serialize model with `joblib`. For production consider an inference API and monitoring.

## Results & Interpretation
- Use PR-AUC to judge practical performance.
- Investigate false positives and false negatives; high recall reduces missed frauds but increases false alarms.

## Next Steps
- Use time-based splitting (train on older transactions, test on newer) to simulate real deployment.
- Calibrate probabilities and set operational thresholds based on business costs (false negative cost >> false positive cost).
- Add feature engineering using domain signals (merchant ID, transaction velocity, device info).
- Implement monitoring for model drift and periodic retraining.
