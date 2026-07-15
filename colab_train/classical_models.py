# colab_train/classical_models.py
"""
Classical ML models for SMS phishing detection.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import cross_val_score
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score
)
import xgboost as xgb
import pickle
import os
from typing import Dict, Any
import warnings
warnings.filterwarnings('ignore')


class ClassicalModels:
    def __init__(self):
        self.models = {}
        self.trained_models = {}
        self.results = {}
        self._initialize_models()
    
    def _initialize_models(self):
        self.models['logistic_regression'] = LogisticRegression(
            max_iter=1000, random_state=42, C=1.0, solver='lbfgs'
        )
        
        self.models['linear_svm'] = CalibratedClassifierCV(
            LinearSVC(max_iter=2000, random_state=42, C=1.0), cv=3
        )
        
        self.models['random_forest'] = RandomForestClassifier(
            n_estimators=200, max_depth=None, min_samples_split=2,
            min_samples_leaf=1, random_state=42, n_jobs=-1
        )
        
        self.models['xgboost'] = xgb.XGBClassifier(
            n_estimators=200, max_depth=6, learning_rate=0.1,
            random_state=42, use_label_encoder=False,
            eval_metric='logloss', n_jobs=-1
        )
    
    def train(self, model_name: str, X_train: np.ndarray, y_train: np.ndarray) -> None:
        if model_name not in self.models:
            raise ValueError(f"Unknown model: {model_name}")
        
        print(f"\nTraining {model_name}...")
        model = self.models[model_name]
        model.fit(X_train, y_train)
        self.trained_models[model_name] = model
        print(f"✓ {model_name} trained")
    
    def train_all(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        for model_name in self.models:
            self.train(model_name, X_train, y_train)
    
    def predict(self, model_name: str, X: np.ndarray) -> np.ndarray:
        if model_name not in self.trained_models:
            raise ValueError(f"Model {model_name} not trained!")
        return self.trained_models[model_name].predict(X)
    
    def predict_proba(self, model_name: str, X: np.ndarray) -> np.ndarray:
        if model_name not in self.trained_models:
            raise ValueError(f"Model {model_name} not trained!")
        return self.trained_models[model_name].predict_proba(X)
    
    def evaluate(self, model_name: str, X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, float]:
        y_pred = self.predict(model_name, X_test)
        y_proba = self.predict_proba(model_name, X_test)[:, 1]
        
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred),
            'recall': recall_score(y_test, y_pred),
            'f1_score': f1_score(y_test, y_pred),
            'roc_auc': roc_auc_score(y_test, y_proba)
        }
        
        self.results[model_name] = metrics
        
        print(f"\n{'='*50}")
        print(f"Results for {model_name}:")
        print(f"{'='*50}")
        for metric, value in metrics.items():
            print(f"{metric}: {value:.4f}")
        
        print(f"\nConfusion Matrix:")
        print(confusion_matrix(y_test, y_pred))
        
        print(f"\nClassification Report:")
        print(classification_report(y_test, y_pred, target_names=['Legitimate', 'Phishing']))
        
        return metrics
    
    def evaluate_all(self, X_test: np.ndarray, y_test: np.ndarray) -> pd.DataFrame:
        for model_name in self.trained_models:
            self.evaluate(model_name, X_test, y_test)
        
        results_df = pd.DataFrame(self.results).T
        results_df = results_df.round(4)
        
        print(f"\n{'='*60}")
        print("MODEL COMPARISON")
        print(f"{'='*60}")
        print(results_df.to_string())
        
        return results_df
    
    def save_models(self, dirpath: str = "models/classical") -> None:
        os.makedirs(dirpath, exist_ok=True)
        for model_name, model in self.trained_models.items():
            filepath = os.path.join(dirpath, f"{model_name}.pkl")
            with open(filepath, 'wb') as f:
                pickle.dump(model, f)
            print(f"✓ Saved {model_name}")
    
    def load_models(self, dirpath: str = "models/classical") -> None:
        for filename in os.listdir(dirpath):
            if filename.endswith('.pkl'):
                model_name = filename.replace('.pkl', '')
                filepath = os.path.join(dirpath, filename)
                with open(filepath, 'rb') as f:
                    self.trained_models[model_name] = pickle.load(f)
                print(f"✓ Loaded {model_name}")
