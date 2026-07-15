# colab_train/bert_models.py
"""
BERT-based models for SMS Phishing Detection.
Includes BERT, DistilBERT, and RoBERTa fine-tuning.
"""

import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score
)
import os
from typing import Dict, List, Tuple
import pickle


class BERTPhishingDetector:
    """
    BERT-based classifier for phishing detection.
    Uses Hugging Face transformers library.
    """
    
    def __init__(self, model_name: str = 'bert-base-uncased', max_length: int = 128):
        self.model_name = model_name
        self.max_length = max_length
        self.tokenizer = None
        self.model = None
        self.history = None
    
    def setup(self):
        """Initialize BERT tokenizer and model"""
        from transformers import BertTokenizer, TFBertForSequenceClassification
        
        print(f"Loading {self.model_name}...")
        self.tokenizer = BertTokenizer.from_pretrained(self.model_name)
        self.model = TFBertForSequenceClassification.from_pretrained(
            self.model_name,
            num_labels=2
        )
        
        # Compile with appropriate settings for fine-tuning
        optimizer = tf.keras.optimizers.Adam(learning_rate=2e-5)
        loss = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)
        
        self.model.compile(optimizer=optimizer, loss=loss, metrics=['accuracy'])
        print(f"✓ {self.model_name} loaded and compiled")
    
    def encode_texts(self, texts: List[str]) -> Dict:
        """Tokenize texts for BERT"""
        return self.tokenizer(
            texts,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='tf'
        )
    
    def train(self, X_train: List[str], y_train: np.ndarray,
              X_val: List[str] = None, y_val: np.ndarray = None,
              epochs: int = 3, batch_size: int = 16,
              model_path: str = "models/bert"):
        
        if self.model is None:
            self.setup()
        
        os.makedirs(model_path, exist_ok=True)
        
        # Encode texts
        print("Encoding training data...")
        train_encodings = self.encode_texts(list(X_train))
        train_dataset = tf.data.Dataset.from_tensor_slices((
            dict(train_encodings), y_train
        )).shuffle(1000).batch(batch_size)
        
        val_dataset = None
        if X_val is not None and y_val is not None:
            print("Encoding validation data...")
            val_encodings = self.encode_texts(list(X_val))
            val_dataset = tf.data.Dataset.from_tensor_slices((
                dict(val_encodings), y_val
            )).batch(batch_size)
        
        # Class weights
        n_pos = sum(y_train)
        n_neg = len(y_train) - n_pos
        class_weight = {0: len(y_train)/(2*n_neg), 1: len(y_train)/(2*n_pos)}
        
        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor='val_loss' if val_dataset else 'loss',
                patience=2, restore_best_weights=True
            ),
            tf.keras.callbacks.ModelCheckpoint(
                os.path.join(model_path, 'best_model'),
                save_best_only=True,
                save_weights_only=True
            )
        ]
        
        print(f"\nTraining BERT ({self.model_name})...")
        self.history = self.model.fit(
            train_dataset,
            validation_data=val_dataset,
            epochs=epochs,
            class_weight=class_weight,
            callbacks=callbacks
        )
        
        return self.history.history
    
    def predict(self, X: List[str]) -> np.ndarray:
        encodings = self.encode_texts(list(X))
        logits = self.model.predict(dict(encodings), verbose=0).logits
        return np.argmax(logits, axis=1)
    
    def predict_proba(self, X: List[str]) -> np.ndarray:
        encodings = self.encode_texts(list(X))
        logits = self.model.predict(dict(encodings), verbose=0).logits
        return tf.nn.softmax(logits, axis=1).numpy()
    
    def evaluate(self, X_test: List[str], y_test: np.ndarray) -> Dict[str, float]:
        print("Evaluating BERT model...")
        y_pred = self.predict(X_test)
        y_proba = self.predict_proba(X_test)[:, 1]
        
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred),
            'recall': recall_score(y_test, y_pred),
            'f1_score': f1_score(y_test, y_pred),
            'roc_auc': roc_auc_score(y_test, y_proba)
        }
        
        print(f"\n{'='*50}")
        print(f"BERT ({self.model_name}) Results:")
        print(f"{'='*50}")
        for metric, value in metrics.items():
            print(f"{metric}: {value:.4f}")
        
        print(f"\nConfusion Matrix:")
        print(confusion_matrix(y_test, y_pred))
        
        return metrics
    
    def save(self, dirpath: str):
        os.makedirs(dirpath, exist_ok=True)
        self.model.save_pretrained(dirpath)
        self.tokenizer.save_pretrained(dirpath)
        print(f"✓ Model saved to {dirpath}")
    
    def load(self, dirpath: str):
        from transformers import BertTokenizer, TFBertForSequenceClassification
        self.tokenizer = BertTokenizer.from_pretrained(dirpath)
        self.model = TFBertForSequenceClassification.from_pretrained(dirpath)
        print(f"✓ Model loaded from {dirpath}")


class DistilBERTPhishingDetector:
    """
    DistilBERT classifier - Faster and lighter than BERT.
    Good for deployment scenarios.
    """
    
    def __init__(self, max_length: int = 128):
        self.model_name = 'distilbert-base-uncased'
        self.max_length = max_length
        self.tokenizer = None
        self.model = None
        self.history = None
    
    def setup(self):
        from transformers import DistilBertTokenizer, TFDistilBertForSequenceClassification
        
        print(f"Loading DistilBERT...")
        self.tokenizer = DistilBertTokenizer.from_pretrained(self.model_name)
        self.model = TFDistilBertForSequenceClassification.from_pretrained(
            self.model_name,
            num_labels=2
        )
        
        optimizer = tf.keras.optimizers.Adam(learning_rate=2e-5)
        loss = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)
        self.model.compile(optimizer=optimizer, loss=loss, metrics=['accuracy'])
        print("✓ DistilBERT loaded")
    
    def encode_texts(self, texts: List[str]) -> Dict:
        return self.tokenizer(
            texts,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='tf'
        )
    
    def train(self, X_train: List[str], y_train: np.ndarray,
              X_val: List[str] = None, y_val: np.ndarray = None,
              epochs: int = 3, batch_size: int = 16,
              model_path: str = "models/distilbert"):
        
        if self.model is None:
            self.setup()
        
        os.makedirs(model_path, exist_ok=True)
        
        print("Encoding training data...")
        train_encodings = self.encode_texts(list(X_train))
        train_dataset = tf.data.Dataset.from_tensor_slices((
            dict(train_encodings), y_train
        )).shuffle(1000).batch(batch_size)
        
        val_dataset = None
        if X_val is not None:
            val_encodings = self.encode_texts(list(X_val))
            val_dataset = tf.data.Dataset.from_tensor_slices((
                dict(val_encodings), y_val
            )).batch(batch_size)
        
        n_pos = sum(y_train)
        n_neg = len(y_train) - n_pos
        class_weight = {0: len(y_train)/(2*n_neg), 1: len(y_train)/(2*n_pos)}
        
        callbacks = [
            tf.keras.callbacks.EarlyStopping(patience=2, restore_best_weights=True)
        ]
        
        print("\nTraining DistilBERT...")
        self.history = self.model.fit(
            train_dataset,
            validation_data=val_dataset,
            epochs=epochs,
            class_weight=class_weight,
            callbacks=callbacks
        )
        
        return self.history.history
    
    def predict(self, X: List[str]) -> np.ndarray:
        encodings = self.encode_texts(list(X))
        logits = self.model.predict(dict(encodings), verbose=0).logits
        return np.argmax(logits, axis=1)
    
    def predict_proba(self, X: List[str]) -> np.ndarray:
        encodings = self.encode_texts(list(X))
        logits = self.model.predict(dict(encodings), verbose=0).logits
        return tf.nn.softmax(logits, axis=1).numpy()
    
    def evaluate(self, X_test: List[str], y_test: np.ndarray) -> Dict[str, float]:
        y_pred = self.predict(X_test)
        y_proba = self.predict_proba(X_test)[:, 1]
        
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred),
            'recall': recall_score(y_test, y_pred),
            'f1_score': f1_score(y_test, y_pred),
            'roc_auc': roc_auc_score(y_test, y_proba)
        }
        
        print(f"\n{'='*50}")
        print("DistilBERT Results:")
        print(f"{'='*50}")
        for metric, value in metrics.items():
            print(f"{metric}: {value:.4f}")
        
        return metrics
    
    def save(self, dirpath: str):
        os.makedirs(dirpath, exist_ok=True)
        self.model.save_pretrained(dirpath)
        self.tokenizer.save_pretrained(dirpath)


class RoBERTaPhishingDetector:
    """
    RoBERTa classifier - Robustly optimized BERT approach.
    Often achieves better results than BERT.
    """
    
    def __init__(self, max_length: int = 128):
        self.model_name = 'roberta-base'
        self.max_length = max_length
        self.tokenizer = None
        self.model = None
        self.history = None
    
    def setup(self):
        from transformers import RobertaTokenizer, TFRobertaForSequenceClassification
        
        print(f"Loading RoBERTa...")
        self.tokenizer = RobertaTokenizer.from_pretrained(self.model_name)
        self.model = TFRobertaForSequenceClassification.from_pretrained(
            self.model_name,
            num_labels=2
        )
        
        optimizer = tf.keras.optimizers.Adam(learning_rate=2e-5)
        loss = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)
        self.model.compile(optimizer=optimizer, loss=loss, metrics=['accuracy'])
        print("✓ RoBERTa loaded")
    
    def encode_texts(self, texts: List[str]) -> Dict:
        return self.tokenizer(
            texts,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='tf'
        )
    
    def train(self, X_train: List[str], y_train: np.ndarray,
              X_val: List[str] = None, y_val: np.ndarray = None,
              epochs: int = 3, batch_size: int = 16,
              model_path: str = "models/roberta"):
        
        if self.model is None:
            self.setup()
        
        os.makedirs(model_path, exist_ok=True)
        
        print("Encoding training data...")
        train_encodings = self.encode_texts(list(X_train))
        train_dataset = tf.data.Dataset.from_tensor_slices((
            dict(train_encodings), y_train
        )).shuffle(1000).batch(batch_size)
        
        val_dataset = None
        if X_val is not None:
            val_encodings = self.encode_texts(list(X_val))
            val_dataset = tf.data.Dataset.from_tensor_slices((
                dict(val_encodings), y_val
            )).batch(batch_size)
        
        n_pos = sum(y_train)
        n_neg = len(y_train) - n_pos
        class_weight = {0: len(y_train)/(2*n_neg), 1: len(y_train)/(2*n_pos)}
        
        callbacks = [
            tf.keras.callbacks.EarlyStopping(patience=2, restore_best_weights=True)
        ]
        
        print("\nTraining RoBERTa...")
        self.history = self.model.fit(
            train_dataset,
            validation_data=val_dataset,
            epochs=epochs,
            class_weight=class_weight,
            callbacks=callbacks
        )
        
        return self.history.history
    
    def predict(self, X: List[str]) -> np.ndarray:
        encodings = self.encode_texts(list(X))
        logits = self.model.predict(dict(encodings), verbose=0).logits
        return np.argmax(logits, axis=1)
    
    def predict_proba(self, X: List[str]) -> np.ndarray:
        encodings = self.encode_texts(list(X))
        logits = self.model.predict(dict(encodings), verbose=0).logits
        return tf.nn.softmax(logits, axis=1).numpy()
    
    def evaluate(self, X_test: List[str], y_test: np.ndarray) -> Dict[str, float]:
        y_pred = self.predict(X_test)
        y_proba = self.predict_proba(X_test)[:, 1]
        
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred),
            'recall': recall_score(y_test, y_pred),
            'f1_score': f1_score(y_test, y_pred),
            'roc_auc': roc_auc_score(y_test, y_proba)
        }
        
        print(f"\n{'='*50}")
        print("RoBERTa Results:")
        print(f"{'='*50}")
        for metric, value in metrics.items():
            print(f"{metric}: {value:.4f}")
        
        return metrics
    
    def save(self, dirpath: str):
        os.makedirs(dirpath, exist_ok=True)
        self.model.save_pretrained(dirpath)
        self.tokenizer.save_pretrained(dirpath)


def train_all_bert_models(X_train_text, y_train, X_test_text, y_test,
                          train_bert=True, train_distilbert=True, train_roberta=False):
    """
    Train all BERT variants and return results.
    
    Note: RoBERTa is optional as it requires more memory.
    """
    results = {}
    models = {}
    
    # Split for validation
    from sklearn.model_selection import train_test_split
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train_text, y_train, test_size=0.1, random_state=42, stratify=y_train
    )
    
    if train_bert:
        print("\n" + "="*60)
        print("TRAINING BERT")
        print("="*60)
        bert = BERTPhishingDetector()
        bert.train(list(X_tr), y_tr, list(X_val), y_val, epochs=3, batch_size=16)
        results['bert'] = bert.evaluate(list(X_test_text), y_test)
        models['bert'] = bert
        bert.save("models/bert")
    
    if train_distilbert:
        print("\n" + "="*60)
        print("TRAINING DistilBERT")
        print("="*60)
        distilbert = DistilBERTPhishingDetector()
        distilbert.train(list(X_tr), y_tr, list(X_val), y_val, epochs=3, batch_size=16)
        results['distilbert'] = distilbert.evaluate(list(X_test_text), y_test)
        models['distilbert'] = distilbert
        distilbert.save("models/distilbert")
    
    if train_roberta:
        print("\n" + "="*60)
        print("TRAINING RoBERTa")
        print("="*60)
        roberta = RoBERTaPhishingDetector()
        roberta.train(list(X_tr), y_tr, list(X_val), y_val, epochs=3, batch_size=16)
        results['roberta'] = roberta.evaluate(list(X_test_text), y_test)
        models['roberta'] = roberta
        roberta.save("models/roberta")
    
    return models, results
