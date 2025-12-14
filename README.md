# Credit Card Fraud Detection — End-to-End Project

## Project Overview
This repository contains an end-to-end credit card fraud detection project. The goal is to build a robust pipeline that ingests transaction data, performs exploratory data analysis and feature engineering, trains machine learning models that handle class imbalance, evaluates model performance using appropriate metrics, and saves the final model for deployment.

**Key components:**
- Data ingestion and preprocessing (`src/data_prep.py`)
- Model training and selection (`src/train.py`)
- Model evaluation and reporting (`src/evaluate.py`)
- End-to-end demo script (`demo.py`)
- A detailed project report (`reports/Project_Report.md`)
- `requirements.txt` with necessary packages

## Dataset
This project expects the Kaggle "Credit Card Fraud Detection" dataset (`creditcard.csv`) to be placed in the `data/` directory. Download here (requires Kaggle account): https://www.kaggle.com/mlg-ulb/creditcardfraud

Place the CSV file at `data/creditcard.csv` before running the demo.

## How to run
1. Create virtualenv and install dependencies:
   ```bash
   python -m venv venv
   source venv/bin/activate   # macOS / Linux
   venv\Scripts\activate    # Windows
   pip install -r requirements.txt
   ```

2. Run full demo (will create `outputs/` with models, plots, and a report):
   ```bash
   python demo.py
   ```

## Files
- `src/data_prep.py` — load data, basic EDA, train/test split, scaling, and optional undersample/oversample (SMOTE) helpers.
- `src/train.py` — train models (Random Forest and XGBoost), hyperparameter grid search, and save the best model.
- `src/evaluate.py` — compute metrics (precision, recall, F1, ROC AUC, PR AUC), confusion matrix, classification report, and plotting utilities.
- `demo.py` — runs the pipeline end-to-end and saves outputs to `outputs/`.
- `reports/Project_Report.md` — detailed explanation, findings, and interpretation.
- `requirements.txt` — Python package dependencies.

## Notes
- The dataset is highly imbalanced (fraud cases ~0.17%). We use stratified splitting, class-weighted models, and SMOTE to handle imbalance.
- For production, consider:
  - Calibrating probability outputs.
  - Monitoring model drift and periodically retraining.
  - Feature provenance and pipeline reproducibility (use MLflow or similar).
  - Privacy and compliance when handling financial and PII data.
