"""Evaluation utilities: metrics and plotting."""
import os
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.metrics import (confusion_matrix, classification_report, roc_auc_score,
                             precision_recall_curve, auc, precision_score, recall_score, f1_score)

def evaluate_model(model, X_test, y_test, output_dir='outputs', model_name='model'):
    os.makedirs(output_dir, exist_ok=True)
    y_proba = model.predict_proba(X_test)[:,1]
    y_pred = model.predict(X_test)

    roc_auc = roc_auc_score(y_test, y_proba)
    precision, recall, _ = precision_recall_curve(y_test, y_proba)
    pr_auc = auc(recall, precision)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    # Save metrics
    metrics = {
        'roc_auc': float(roc_auc),
        'pr_auc': float(pr_auc),
        'precision': float(prec),
        'recall': float(rec),
        'f1': float(f1)
    }
    with open(os.path.join(output_dir, f"{model_name}_metrics.json"), 'w') as f:
        import json
        json.dump(metrics, f, indent=2)

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title(f'Confusion Matrix - {model_name}')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"{model_name}_confusion_matrix.png"))
    plt.close()

    # ROC Curve
    from sklearn.metrics import roc_curve
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    plt.figure(figsize=(6,5))
    plt.plot(fpr, tpr)
    plt.plot([0,1],[0,1],'--')
    plt.title(f'ROC Curve - {model_name} (AUC={roc_auc:.3f})')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"{model_name}_roc.png"))
    plt.close()

    # Precision-Recall curve
    plt.figure(figsize=(6,5))
    plt.plot(recall, precision)
    plt.title(f'Precision-Recall Curve - {model_name} (AUC={pr_auc:.3f})')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"{model_name}_pr_curve.png"))
    plt.close()

    # Return metrics
    return metrics
