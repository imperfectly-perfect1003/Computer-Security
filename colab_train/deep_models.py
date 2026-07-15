# colab_train/deep_models.py
"""
Deep learning models for SMS phishing detection.
Updated with better regularization to prevent overfitting.
"""

import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Embedding, LSTM, Bidirectional, Dense, Dropout, Conv1D,
    SpatialDropout1D, BatchNormalization
)
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.regularizers import l2
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score
)
import os
from typing import Dict


class LSTMModel:
    def __init__(self, vocab_size: int = 10000, embedding_dim: int = 128,
                 max_length: int = 100, lstm_units: int = 64):
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.max_length = max_length
        self.lstm_units = lstm_units
        self.model = None
        self.history = None
    
    def build_lstm(self):
        """Build standard LSTM with regularization"""
        model = Sequential([
            Embedding(self.vocab_size, self.embedding_dim, input_length=self.max_length),
            SpatialDropout1D(0.3),  # Dropout on embedding dimensions
            LSTM(self.lstm_units, return_sequences=True,
                 dropout=0.3, recurrent_dropout=0.2,
                 kernel_regularizer=l2(0.01)),
            LSTM(self.lstm_units // 2,
                 dropout=0.3, recurrent_dropout=0.2,
                 kernel_regularizer=l2(0.01)),
            BatchNormalization(),
            Dense(32, activation='relu', kernel_regularizer=l2(0.01)),
            Dropout(0.5),
            Dense(1, activation='sigmoid')
        ])
        
        model.compile(
            optimizer=Adam(learning_rate=0.0005),  # Lower learning rate
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
        
        self.model = model
        return model
    
    def build_bilstm(self):
        """
        Build Bidirectional LSTM with strong regularization.
        
        Regularization techniques:
        1. SpatialDropout1D on embeddings
        2. Recurrent dropout in LSTM layers
        3. L2 kernel regularization
        4. BatchNormalization
        5. Higher dropout before dense layers
        """
        model = Sequential([
            # Embedding with spatial dropout
            Embedding(self.vocab_size, self.embedding_dim, input_length=self.max_length),
            SpatialDropout1D(0.4),  # Drop entire embedding dimensions
            
            # First BiLSTM with regularization
            Bidirectional(LSTM(
                self.lstm_units,
                return_sequences=True,
                dropout=0.3,              # Dropout on inputs
                recurrent_dropout=0.2,    # Dropout on recurrent connections
                kernel_regularizer=l2(0.01)
            )),
            BatchNormalization(),
            
            # Second BiLSTM
            Bidirectional(LSTM(
                self.lstm_units // 2,
                dropout=0.3,
                recurrent_dropout=0.2,
                kernel_regularizer=l2(0.01)
            )),
            BatchNormalization(),
            
            # Dense layers with higher dropout
            Dense(32, activation='relu', kernel_regularizer=l2(0.01)),
            Dropout(0.5),
            Dense(1, activation='sigmoid')
        ])
        
        model.compile(
            optimizer=Adam(learning_rate=0.0005),  # Lower learning rate
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
        
        self.model = model
        return model
    
    def build_cnn_lstm(self):
        """Build CNN-LSTM hybrid with regularization"""
        model = Sequential([
            Embedding(self.vocab_size, self.embedding_dim, input_length=self.max_length),
            SpatialDropout1D(0.3),
            Conv1D(128, 5, activation='relu', kernel_regularizer=l2(0.01)),
            BatchNormalization(),
            Dropout(0.3),
            LSTM(self.lstm_units, dropout=0.3, recurrent_dropout=0.2,
                 kernel_regularizer=l2(0.01)),
            BatchNormalization(),
            Dense(32, activation='relu', kernel_regularizer=l2(0.01)),
            Dropout(0.5),
            Dense(1, activation='sigmoid')
        ])
        
        model.compile(
            optimizer=Adam(learning_rate=0.0005),
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
        
        self.model = model
        return model
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray,
              X_val: np.ndarray = None, y_val: np.ndarray = None,
              epochs: int = 20, batch_size: int = 32,
              model_path: str = "models/deep/lstm_best.keras") -> Dict:
        
        if self.model is None:
            raise ValueError("Model not built. Call build_lstm() or build_bilstm() first.")
        
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        
        n_samples = len(y_train)
        n_positive = sum(y_train)
        n_negative = n_samples - n_positive
        class_weight = {
            0: n_samples / (2 * n_negative),
            1: n_samples / (2 * n_positive)
        }
        
        # IMPORTANT: Always monitor val_loss to prevent overfitting!
        callbacks = [
            EarlyStopping(
                monitor='val_loss',       # Monitor validation loss
                patience=5,               # Stop if no improvement for 5 epochs
                restore_best_weights=True,
                verbose=1,
                mode='min'                # Lower val_loss is better
            ),
            ReduceLROnPlateau(
                monitor='val_loss',       # Reduce LR based on val_loss
                factor=0.5,
                patience=2,               # More aggressive LR reduction
                min_lr=1e-6,
                verbose=1,
                mode='min'
            ),
            ModelCheckpoint(
                model_path,
                monitor='val_loss',       # Save best based on val_loss
                save_best_only=True,
                verbose=1,
                mode='min'
            )
        ]
        
        print(f"\nTraining model...")
        print(f"Class weights: {class_weight}")
        print(f"Monitoring: val_loss (early stopping patience=5)")
        
        if X_val is not None and y_val is not None:
            validation_data = (X_val, y_val)
            self.history = self.model.fit(
                X_train, y_train,
                validation_data=validation_data,
                epochs=epochs,
                batch_size=batch_size,
                class_weight=class_weight,
                callbacks=callbacks,
                verbose=1
            )
        else:
            # Always use validation split
            self.history = self.model.fit(
                X_train, y_train,
                validation_split=0.15,    # 15% for validation
                epochs=epochs,
                batch_size=batch_size,
                class_weight=class_weight,
                callbacks=callbacks,
                verbose=1
            )
        
        # Print best epoch info
        if 'val_loss' in self.history.history:
            best_epoch = np.argmin(self.history.history['val_loss']) + 1
            best_val_loss = min(self.history.history['val_loss'])
            best_val_acc = self.history.history['val_accuracy'][best_epoch - 1]
            print(f"\n✓ Best epoch: {best_epoch}")
            print(f"  Best val_loss: {best_val_loss:.4f}")
            print(f"  Best val_accuracy: {best_val_acc:.4f}")
        
        return self.history.history
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        proba = self.model.predict(X, verbose=0)
        return (proba > 0.5).astype(int).flatten()
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        proba = self.model.predict(X, verbose=0).flatten()
        return proba  # Return single probability for positive class
    
    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, float]:
        y_pred = self.predict(X_test)
        y_proba = self.predict_proba(X_test)
        
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred),
            'recall': recall_score(y_test, y_pred),
            'f1_score': f1_score(y_test, y_pred),
            'roc_auc': roc_auc_score(y_test, y_proba)
        }
        
        print(f"\n{'='*50}")
        print("BiLSTM Model Results:")
        print(f"{'='*50}")
        for metric, value in metrics.items():
            print(f"{metric}: {value:.4f}")
        
        print(f"\nConfusion Matrix:")
        print(confusion_matrix(y_test, y_pred))
        
        print(f"\nClassification Report:")
        print(classification_report(y_test, y_pred, target_names=['Legitimate', 'Phishing']))
        
        return metrics
    
    def save(self, filepath: str) -> None:
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        self.model.save(filepath)
        print(f"✓ Model saved to {filepath}")
    
    def load(self, filepath: str) -> None:
        self.model = tf.keras.models.load_model(filepath)
        print(f"✓ Model loaded from {filepath}")
