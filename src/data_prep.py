"""Data preparation utilities for Credit Card Fraud Detection project."""
import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def load_data(path='data/creditcard.csv'):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Data file not found: {path}. Please download the Kaggle dataset and place it in data/creditcard.csv")
    df = pd.read_csv(path)
    return df

def basic_eda(df, n=5):
    info = {
        'shape': df.shape,
        'dtypes': df.dtypes.astype(str).to_dict(),
        'missing_values': df.isnull().sum().to_dict(),
        'head': df.head(n).to_dict(orient='list')
    }
    return info

def prepare_features(df, scale=True):
    # The Kaggle dataset already has PCA components (V1..V28), 'Time', 'Amount', and 'Class' (target)
    X = df.drop(columns=['Class'])
    y = df['Class']
    # Optionally scale 'Amount' and 'Time'
    if scale:
        scaler = StandardScaler()
        X[['Time', 'Amount']] = scaler.fit_transform(X[['Time', 'Amount']])
        return X, y, scaler
    else:
        return X, y, None

def train_test_split_stratified(X, y, test_size=0.2, random_state=42):
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=random_state)
