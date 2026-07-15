# colab_train/advanced_ensemble.py
"""
Advanced Ensemble Methods for SMS Phishing Detection.
Novel stacking approaches combining classical ML, deep learning, and transformers.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, VotingClassifier, GradientBoostingClassifier
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score
)
import xgboost as xgb
from lightgbm import LGBMClassifier
import pickle
import os
from typing import Dict, List, Any, Tuple
import warnings
warnings.filterwarnings('ignore')


class AdvancedStackingEnsemble:
    """
    Advanced Multi-Level Stacking Ensemble.
    
    Novel approach:
    - Level 1: Classical ML (RF, XGBoost, LightGBM, GBM)
    - Level 2: Meta-learner combines Level 1 predictions
    
    Can also incorporate deep learning predictions as additional features.
    """
    
    def __init__(self, cv_folds: int = 5, random_state: int = 42):
        self.cv_folds = cv_folds
        self.random_state = random_state
        self.level1_models = {}
        self.meta_model = None
        self.trained_models = {}
        self.is_fitted = False
        self._initialize_models()
    
    def _initialize_models(self):
        """Initialize diverse base models for better ensemble"""
        
        self.level1_models = {
            'random_forest': RandomForestClassifier(
                n_estimators=300,
                max_depth=15,
                min_samples_split=5,
                random_state=self.random_state,
                n_jobs=-1
            ),
            'xgboost': xgb.XGBClassifier(
                n_estimators=300,
                max_depth=8,
                learning_rate=0.1,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=self.random_state,
                use_label_encoder=False,
                eval_metric='logloss',
                n_jobs=-1
            ),
            'lightgbm': LGBMClassifier(
                n_estimators=300,
                max_depth=10,
                learning_rate=0.1,
                num_leaves=31,
                random_state=self.random_state,
                n_jobs=-1,
                verbose=-1
            ),
            'gradient_boosting': GradientBoostingClassifier(
                n_estimators=200,
                max_depth=6,
                learning_rate=0.1,
                random_state=self.random_state
            )
        }
        
        # Meta-learner with regularization
        self.meta_model = LogisticRegression(
            C=0.5,
            max_iter=1000,
            random_state=self.random_state
        )
    
    def _get_oof_predictions(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Generate out-of-fold predictions"""
        n_samples = X.shape[0]
        n_models = len(self.level1_models)
        meta_features = np.zeros((n_samples, n_models))
        
        print(f"\nGenerating OOF predictions ({self.cv_folds}-fold CV)...")
        
        for i, (name, model) in enumerate(self.level1_models.items()):
            print(f"  {name}...")
            oof_preds = cross_val_predict(
                model, X, y, cv=self.cv_folds,
                method='predict_proba', n_jobs=-1
            )
            meta_features[:, i] = oof_preds[:, 1]
        
        return meta_features
    
    def fit(self, X_train: np.ndarray, y_train: np.ndarray,
            deep_predictions: np.ndarray = None) -> 'AdvancedStackingEnsemble':
        """
        Fit the advanced stacking ensemble.
        
        Args:
            X_train: TF-IDF features
            y_train: Labels
            deep_predictions: Optional predictions from deep learning models
        """
        print("\n" + "="*60)
        print("TRAINING ADVANCED STACKING ENSEMBLE")
        print("="*60)
        
        # Get OOF predictions from Level 1 models
        meta_train = self._get_oof_predictions(X_train, y_train)
        
        # Add deep learning predictions if provided
        if deep_predictions is not None:
            print("  Adding deep learning predictions to meta-features...")
            meta_train = np.column_stack([meta_train, deep_predictions])
        
        # Train meta-learner
        print("\nTraining meta-learner...")
        self.meta_model.fit(meta_train, y_train)
        
        # Train Level 1 models on full data
        print("\nTraining Level 1 models on full data...")
        for name, model in self.level1_models.items():
            print(f"  Training {name}...")
            model.fit(X_train, y_train)
            self.trained_models[name] = model
        
        self.is_fitted = True
        print("\n✓ Advanced stacking ensemble training complete!")
        
        return self
    
    def _get_meta_features(self, X: np.ndarray,
                           deep_predictions: np.ndarray = None) -> np.ndarray:
        """Generate meta-features for prediction"""
        n_models = len(self.trained_models)
        meta_features = np.zeros((X.shape[0], n_models))
        
        for i, (name, model) in enumerate(self.trained_models.items()):
            meta_features[:, i] = model.predict_proba(X)[:, 1]
        
        if deep_predictions is not None:
            meta_features = np.column_stack([meta_features, deep_predictions])
        
        return meta_features
    
    def predict(self, X: np.ndarray, deep_predictions: np.ndarray = None) -> np.ndarray:
        if not self.is_fitted:
            raise ValueError("Ensemble not fitted!")
        meta_features = self._get_meta_features(X, deep_predictions)
        return self.meta_model.predict(meta_features)
    
    def predict_proba(self, X: np.ndarray, deep_predictions: np.ndarray = None) -> np.ndarray:
        if not self.is_fitted:
            raise ValueError("Ensemble not fitted!")
        meta_features = self._get_meta_features(X, deep_predictions)
        return self.meta_model.predict_proba(meta_features)
    
    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray,
                 deep_predictions: np.ndarray = None) -> Dict:
        
        y_pred = self.predict(X_test, deep_predictions)
        y_proba = self.predict_proba(X_test, deep_predictions)[:, 1]
        
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred),
            'recall': recall_score(y_test, y_pred),
            'f1_score': f1_score(y_test, y_pred),
            'roc_auc': roc_auc_score(y_test, y_proba)
        }
        
        print(f"\n{'='*50}")
        print("ADVANCED STACKING ENSEMBLE Results:")
        print(f"{'='*50}")
        for metric, value in metrics.items():
            print(f"{metric}: {value:.4f}")
        
        print(f"\nConfusion Matrix:")
        print(confusion_matrix(y_test, y_pred))
        
        # Compare with base models
        print("\n--- Base Model Comparison ---")
        all_results = {'advanced_stacking': metrics}
        
        for name, model in self.trained_models.items():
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
            print(f"{name}: Acc={base_metrics['accuracy']:.4f}, F1={base_metrics['f1_score']:.4f}")
        
        return {'metrics': metrics, 'all_results': all_results}
    
    def save(self, dirpath: str = "models/advanced_stacking"):
        os.makedirs(dirpath, exist_ok=True)
        
        for name, model in self.trained_models.items():
            with open(os.path.join(dirpath, f"{name}.pkl"), 'wb') as f:
                pickle.dump(model, f)
        
        with open(os.path.join(dirpath, "meta_model.pkl"), 'wb') as f:
            pickle.dump(self.meta_model, f)
        
        with open(os.path.join(dirpath, "config.pkl"), 'wb') as f:
            pickle.dump({
                'cv_folds': self.cv_folds,
                'random_state': self.random_state,
                'model_names': list(self.trained_models.keys())
            }, f)
        
        print(f"✓ Advanced stacking saved to {dirpath}")


class HybridDeepMLEnsemble:
    """
    Novel Hybrid Ensemble combining:
    - Classical ML models (TF-IDF based)
    - Deep Learning models (Sequence based)
    - Transformer models (BERT based)
    
    Uses weighted voting or stacking to combine all predictions.
    """
    
    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.classical_models = {}
        self.deep_predictions = None
        self.bert_predictions = None
        self.meta_model = None
        self.weights = None
        self.is_fitted = False
    
    def fit(self, X_train_tfidf: np.ndarray, y_train: np.ndarray,
            classical_model_preds: Dict[str, np.ndarray],
            deep_model_preds: Dict[str, np.ndarray] = None,
            bert_model_preds: Dict[str, np.ndarray] = None):
        """
        Fit hybrid ensemble using predictions from all model types.
        
        Args:
            X_train_tfidf: TF-IDF features (not used directly, for reference)
            y_train: Training labels
            classical_model_preds: Dict of {model_name: probability_predictions}
            deep_model_preds: Optional deep learning predictions
            bert_model_preds: Optional BERT predictions
        """
        print("\n" + "="*60)
        print("TRAINING HYBRID DEEP-ML ENSEMBLE")
        print("="*60)
        
        # Combine all predictions
        all_preds = []
        all_names = []
        
        print("\nCombining predictions from:")
        for name, preds in classical_model_preds.items():
            all_preds.append(preds.reshape(-1, 1) if preds.ndim == 1 else preds[:, 1:2])
            all_names.append(f"classical_{name}")
            print(f"  - Classical: {name}")
        
        if deep_model_preds:
            for name, preds in deep_model_preds.items():
                all_preds.append(preds.reshape(-1, 1) if preds.ndim == 1 else preds[:, 1:2])
                all_names.append(f"deep_{name}")
                print(f"  - Deep: {name}")
        
        if bert_model_preds:
            for name, preds in bert_model_preds.items():
                all_preds.append(preds.reshape(-1, 1) if preds.ndim == 1 else preds[:, 1:2])
                all_names.append(f"bert_{name}")
                print(f"  - BERT: {name}")
        
        # Stack all predictions
        meta_features = np.hstack(all_preds)
        print(f"\nMeta-feature shape: {meta_features.shape}")
        
        # Train meta-learner
        print("\nTraining meta-learner...")
        self.meta_model = LogisticRegression(
            C=1.0, max_iter=1000, random_state=self.random_state
        )
        self.meta_model.fit(meta_features, y_train)
        
        # Store feature names and weights
        self.feature_names = all_names
        self.weights = self.meta_model.coef_[0]
        
        print("\nModel weights in ensemble:")
        for name, weight in zip(all_names, self.weights):
            print(f"  {name}: {weight:.4f}")
        
        self.is_fitted = True
        print("\n✓ Hybrid ensemble training complete!")
        
        return self
    
    def predict(self, classical_preds: Dict, deep_preds: Dict = None,
                bert_preds: Dict = None) -> np.ndarray:
        """Predict using all model predictions"""
        meta_features = self._combine_predictions(classical_preds, deep_preds, bert_preds)
        return self.meta_model.predict(meta_features)
    
    def predict_proba(self, classical_preds: Dict, deep_preds: Dict = None,
                      bert_preds: Dict = None) -> np.ndarray:
        meta_features = self._combine_predictions(classical_preds, deep_preds, bert_preds)
        return self.meta_model.predict_proba(meta_features)
    
    def _combine_predictions(self, classical_preds, deep_preds, bert_preds):
        all_preds = []
        
        for name, preds in classical_preds.items():
            all_preds.append(preds.reshape(-1, 1) if preds.ndim == 1 else preds[:, 1:2])
        
        if deep_preds:
            for name, preds in deep_preds.items():
                all_preds.append(preds.reshape(-1, 1) if preds.ndim == 1 else preds[:, 1:2])
        
        if bert_preds:
            for name, preds in bert_preds.items():
                all_preds.append(preds.reshape(-1, 1) if preds.ndim == 1 else preds[:, 1:2])
        
        return np.hstack(all_preds)
    
    def evaluate(self, y_test: np.ndarray, classical_preds: Dict,
                 deep_preds: Dict = None, bert_preds: Dict = None) -> Dict:
        
        y_pred = self.predict(classical_preds, deep_preds, bert_preds)
        y_proba = self.predict_proba(classical_preds, deep_preds, bert_preds)[:, 1]
        
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred),
            'recall': recall_score(y_test, y_pred),
            'f1_score': f1_score(y_test, y_pred),
            'roc_auc': roc_auc_score(y_test, y_proba)
        }
        
        print(f"\n{'='*50}")
        print("HYBRID DEEP-ML ENSEMBLE Results:")
        print(f"{'='*50}")
        for metric, value in metrics.items():
            print(f"{metric}: {value:.4f}")
        
        return metrics
    
    def save(self, filepath: str = "models/hybrid_ensemble.pkl"):
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'wb') as f:
            pickle.dump({
                'meta_model': self.meta_model,
                'feature_names': self.feature_names,
                'weights': self.weights
            }, f)
        print(f"✓ Hybrid ensemble saved to {filepath}")


class WeightedVotingEnsemble:
    """
    Weighted Voting Ensemble with optimized weights.
    Uses validation performance to determine optimal weights.
    """
    
    def __init__(self):
        self.weights = None
        self.model_names = None
    
    def fit(self, model_predictions: Dict[str, np.ndarray], y_true: np.ndarray):
        """
        Find optimal weights based on individual model performance.
        
        Args:
            model_predictions: Dict of {model_name: probability_predictions}
            y_true: True labels
        """
        from scipy.optimize import minimize
        
        self.model_names = list(model_predictions.keys())
        preds_matrix = np.column_stack([
            model_predictions[name] for name in self.model_names
        ])
        
        # Optimize weights using F1 score
        def objective(weights):
            weights = np.abs(weights) / np.sum(np.abs(weights))  # Normalize
            weighted_pred = np.dot(preds_matrix, weights)
            y_pred = (weighted_pred > 0.5).astype(int)
            return -f1_score(y_true, y_pred)  # Negative because we minimize
        
        # Initial weights (uniform)
        n_models = len(self.model_names)
        initial_weights = np.ones(n_models) / n_models
        
        # Optimize
        result = minimize(objective, initial_weights, method='Nelder-Mead')
        
        # Normalize final weights
        self.weights = np.abs(result.x) / np.sum(np.abs(result.x))
        
        print("\nOptimized Weights:")
        for name, weight in zip(self.model_names, self.weights):
            print(f"  {name}: {weight:.4f}")
        
        return self
    
    def predict(self, model_predictions: Dict[str, np.ndarray]) -> np.ndarray:
        preds_matrix = np.column_stack([
            model_predictions[name] for name in self.model_names
        ])
        weighted_pred = np.dot(preds_matrix, self.weights)
        return (weighted_pred > 0.5).astype(int)
    
    def predict_proba(self, model_predictions: Dict[str, np.ndarray]) -> np.ndarray:
        preds_matrix = np.column_stack([
            model_predictions[name] for name in self.model_names
        ])
        weighted_pred = np.dot(preds_matrix, self.weights)
        return np.column_stack([1 - weighted_pred, weighted_pred])
