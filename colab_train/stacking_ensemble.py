# colab_train/stacking_ensemble.py
"""
Stacking Ensemble model for SMS phishing detection.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import cross_val_predict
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


class StackingEnsemble:
    def __init__(self, cv_folds: int = 5, random_state: int = 42):
        self.cv_folds = cv_folds
        self.random_state = random_state
        self.base_models = {}
        self.meta_model = None
        self.trained_base_models = {}
        self.is_fitted = False
        self._initialize_models()
    
    def _initialize_models(self):
        self.base_models = {
            'random_forest': RandomForestClassifier(
                n_estimators=200, max_depth=20, min_samples_split=2,
                random_state=self.random_state, n_jobs=-1
            ),
            'xgboost': xgb.XGBClassifier(
                n_estimators=200, max_depth=6, learning_rate=0.1,
                random_state=self.random_state, use_label_encoder=False,
                eval_metric='logloss', n_jobs=-1
            ),
            'linear_svm': CalibratedClassifierCV(
                LinearSVC(max_iter=2000, random_state=self.random_state, C=1.0), cv=3
            ),
            'logistic_regression': LogisticRegression(
                max_iter=1000, random_state=self.random_state, C=1.0
            )
        }
        
        self.meta_model = LogisticRegression(
            max_iter=1000, random_state=self.random_state, C=1.0
        )
    
    def _get_oof_predictions(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        n_samples = X.shape[0]
        n_models = len(self.base_models)
        meta_features = np.zeros((n_samples, n_models))
        
        print(f"\nGenerating out-of-fold predictions ({self.cv_folds}-fold CV)...")
        
        for i, (name, model) in enumerate(self.base_models.items()):
            print(f"  Processing {name}...")
            oof_preds = cross_val_predict(
                model, X, y, cv=self.cv_folds, method='predict_proba', n_jobs=-1
            )
            meta_features[:, i] = oof_preds[:, 1]
        
        return meta_features
    
    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> 'StackingEnsemble':
        print("\n" + "="*60)
        print("TRAINING STACKING ENSEMBLE")
        print("="*60)
        
        meta_train = self._get_oof_predictions(X_train, y_train)
        
        print("\nTraining meta-learner...")
        self.meta_model.fit(meta_train, y_train)
        
        print("\nTraining base models on full data...")
        for name, model in self.base_models.items():
            print(f"  Training {name}...")
            model.fit(X_train, y_train)
            self.trained_base_models[name] = model
        
        self.is_fitted = True
        print("\n✓ Stacking ensemble training complete!")
        
        return self
    
    def _get_meta_features(self, X: np.ndarray) -> np.ndarray:
        n_samples = X.shape[0]
        n_models = len(self.trained_base_models)
        meta_features = np.zeros((n_samples, n_models))
        
        for i, (name, model) in enumerate(self.trained_base_models.items()):
            proba = model.predict_proba(X)[:, 1]
            meta_features[:, i] = proba
        
        return meta_features
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise ValueError("Ensemble not fitted!")
        meta_features = self._get_meta_features(X)
        return self.meta_model.predict(meta_features)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise ValueError("Ensemble not fitted!")
        meta_features = self._get_meta_features(X)
        return self.meta_model.predict_proba(meta_features)
    
    def get_base_predictions(self, X: np.ndarray) -> Dict[str, np.ndarray]:
        predictions = {}
        for name, model in self.trained_base_models.items():
            predictions[name] = model.predict(X)
        return predictions
    
    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, Any]:
        print("\n" + "="*60)
        print("STACKING ENSEMBLE EVALUATION")
        print("="*60)
        
        y_pred = self.predict(X_test)
        y_proba = self.predict_proba(X_test)[:, 1]
        
        stacking_metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred),
            'recall': recall_score(y_test, y_pred),
            'f1_score': f1_score(y_test, y_pred),
            'roc_auc': roc_auc_score(y_test, y_proba)
        }
        
        print("\n--- STACKING ENSEMBLE ---")
        for metric, value in stacking_metrics.items():
            print(f"{metric}: {value:.4f}")
        
        print(f"\nConfusion Matrix:")
        print(confusion_matrix(y_test, y_pred))
        
        print(f"\nClassification Report:")
        print(classification_report(y_test, y_pred, target_names=['Legitimate', 'Phishing']))
        
        all_results = {'stacking_ensemble': stacking_metrics}
        
        print("\n--- BASE MODEL COMPARISON ---")
        for name, model in self.trained_base_models.items():
            y_pred_base = model.predict(X_test)
            y_proba_base = model.predict_proba(X_test)[:, 1]
            
            base_metrics = {
                'accuracy': accuracy_score(y_test, y_pred_base),
                'precision': precision_score(y_test, y_pred_base),
                'recall': recall_score(y_test, y_pred_base),
                'f1_score': f1_score(y_test, y_pred_base),
                'roc_auc': roc_auc_score(y_test, y_proba_base)
            }
            all_results[name] = base_metrics
            
            print(f"\n{name}: Acc={base_metrics['accuracy']:.4f}, "
                  f"F1={base_metrics['f1_score']:.4f}, AUC={base_metrics['roc_auc']:.4f}")
        
        results_df = pd.DataFrame(all_results).T.round(4)
        
        print("\n" + "="*60)
        print("FINAL COMPARISON")
        print("="*60)
        print(results_df.to_string())
        
        best_base_f1 = max([all_results[m]['f1_score'] for m in self.trained_base_models])
        improvement = (stacking_metrics['f1_score'] - best_base_f1) * 100
        print(f"\n✓ Stacking F1 improvement: {improvement:+.2f}%")
        
        return {
            'stacking_metrics': stacking_metrics,
            'all_results': all_results,
            'results_df': results_df
        }
    
    def save(self, dirpath: str = "models/stacking") -> None:
        os.makedirs(dirpath, exist_ok=True)
        
        for name, model in self.trained_base_models.items():
            filepath = os.path.join(dirpath, f"base_{name}.pkl")
            with open(filepath, 'wb') as f:
                pickle.dump(model, f)
        
        meta_path = os.path.join(dirpath, "meta_model.pkl")
        with open(meta_path, 'wb') as f:
            pickle.dump(self.meta_model, f)
        
        config_path = os.path.join(dirpath, "config.pkl")
        with open(config_path, 'wb') as f:
            pickle.dump({
                'cv_folds': self.cv_folds,
                'random_state': self.random_state,
                'base_model_names': list(self.trained_base_models.keys())
            }, f)
        
        print(f"✓ Stacking ensemble saved to {dirpath}")
    
    def load(self, dirpath: str = "models/stacking") -> None:
        config_path = os.path.join(dirpath, "config.pkl")
        with open(config_path, 'rb') as f:
            config = pickle.load(f)
        
        self.cv_folds = config['cv_folds']
        self.random_state = config['random_state']
        
        for name in config['base_model_names']:
            filepath = os.path.join(dirpath, f"base_{name}.pkl")
            with open(filepath, 'rb') as f:
                self.trained_base_models[name] = pickle.load(f)
        
        meta_path = os.path.join(dirpath, "meta_model.pkl")
        with open(meta_path, 'rb') as f:
            self.meta_model = pickle.load(f)
        
        self.is_fitted = True
        print(f"✓ Stacking ensemble loaded from {dirpath}")
