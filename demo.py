"""Demo script to run the Credit Card Fraud Detection pipeline end-to-end."""
import os
from src.data_prep import load_data, basic_eda, prepare_features, train_test_split_stratified
from src.train import train_models, save_model
from src.evaluate import evaluate_model
import json

OUTPUT_DIR = 'outputs'
os.makedirs(OUTPUT_DIR, exist_ok=True)

def main():
    print('Loading data...')
    df = load_data('data/creditcard.csv')
    eda = basic_eda(df)
    with open(os.path.join(OUTPUT_DIR, 'eda_summary.json'), 'w') as f:
        json.dump(eda, f, indent=2, default=str)
    print('Preparing features...')
    X, y, scaler = prepare_features(df, scale=True)
    X_train, X_test, y_train, y_test = train_test_split_stratified(X, y, test_size=0.2)
    print(f'Training models on {len(X_train)} samples...')
    models = train_models(X_train, y_train, use_smote=True, n_jobs=1)
    best_name, best_model = None, None
    # Evaluate and pick best by ROC AUC on test set
    best_score = -1
    for name, model in models.items():
        print(f'Evaluating {name}...')
        metrics = evaluate_model(model, X_test, y_test, output_dir=OUTPUT_DIR, model_name=name)
        print(f"{name} metrics: {metrics}")
        if metrics['roc_auc'] > best_score:
            best_score = metrics['roc_auc']
            best_name, best_model = name, model
    print(f'Saving best model: {best_name} (roc_auc={best_score:.4f})')
    save_model(best_model, path=os.path.join(OUTPUT_DIR, 'best_model.pkl'))

if __name__ == '__main__':
    main()
