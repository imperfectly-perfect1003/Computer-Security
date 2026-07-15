# colab_train/advanced_models.py
"""
Advanced Deep Learning Models for SMS Phishing Detection.
Includes BERT, DistilBERT, RoBERTa, Attention-LSTM, and Hybrid models.
"""

import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input, Embedding, LSTM, Bidirectional, Dense, Dropout,
    Conv1D, GlobalMaxPooling1D, GlobalAveragePooling1D,
    Concatenate, Multiply, Permute, RepeatVector, Flatten,
    Layer, MultiHeadAttention, LayerNormalization, Add,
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
from typing import Dict, Tuple
import pickle


# ============================================
# 1. ATTENTION LAYER (Custom)
# ============================================
class AttentionLayer(Layer):
    """
    Custom Attention Layer for sequence models.
    Implements Bahdanau-style attention mechanism.
    """
    def __init__(self, **kwargs):
        super(AttentionLayer, self).__init__(**kwargs)
    
    def build(self, input_shape):
        self.W = self.add_weight(
            name='attention_weight',
            shape=(input_shape[-1], input_shape[-1]),
            initializer='glorot_uniform',
            trainable=True
        )
        self.b = self.add_weight(
            name='attention_bias',
            shape=(input_shape[-1],),
            initializer='zeros',
            trainable=True
        )
        self.u = self.add_weight(
            name='attention_context',
            shape=(input_shape[-1],),
            initializer='glorot_uniform',
            trainable=True
        )
        super(AttentionLayer, self).build(input_shape)
    
    def call(self, x):
        # Attention mechanism
        uit = tf.tanh(tf.tensordot(x, self.W, axes=1) + self.b)
        ait = tf.tensordot(uit, self.u, axes=1)
        ait = tf.nn.softmax(ait)
        ait = tf.expand_dims(ait, -1)
        weighted = x * ait
        return tf.reduce_sum(weighted, axis=1)
    
    def get_config(self):
        return super(AttentionLayer, self).get_config()


# ============================================
# 2. BiLSTM with Attention
# ============================================
class AttentionBiLSTM:
    """
    Bidirectional LSTM with Attention mechanism.
    Novel approach for capturing important words in phishing detection.
    """
    
    def __init__(self, vocab_size: int = 10000, embedding_dim: int = 128,
                 max_length: int = 100, lstm_units: int = 64):
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.max_length = max_length
        self.lstm_units = lstm_units
        self.model = None
        self.history = None
    
    def build(self) -> Model:
        """Build BiLSTM with Attention and regularization"""
        inputs = Input(shape=(self.max_length,))
        
        # Embedding with spatial dropout
        x = Embedding(self.vocab_size, self.embedding_dim)(inputs)
        x = SpatialDropout1D(0.4)(x)
        
        # Bidirectional LSTM with regularization
        x = Bidirectional(LSTM(
            self.lstm_units, return_sequences=True,
            dropout=0.3, recurrent_dropout=0.2,
            kernel_regularizer=l2(0.01)
        ))(x)
        x = BatchNormalization()(x)
        
        # Attention layer
        x = AttentionLayer()(x)
        
        # Dense layers with regularization
        x = Dense(32, activation='relu', kernel_regularizer=l2(0.01))(x)
        x = Dropout(0.5)(x)
        outputs = Dense(1, activation='sigmoid')(x)
        
        self.model = Model(inputs=inputs, outputs=outputs)
        self.model.compile(
            optimizer=Adam(learning_rate=0.0005),  # Lower learning rate
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
        
        return self.model
    
    def train(self, X_train, y_train, epochs=15, batch_size=32,
              model_path="models/deep/attention_bilstm.keras"):
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        
        n_pos = sum(y_train)
        n_neg = len(y_train) - n_pos
        class_weight = {0: len(y_train)/(2*n_neg), 1: len(y_train)/(2*n_pos)}
        
        # Monitor val_loss to prevent overfitting
        callbacks = [
            EarlyStopping(
                monitor='val_loss', patience=5,
                restore_best_weights=True, verbose=1, mode='min'
            ),
            ReduceLROnPlateau(
                monitor='val_loss', factor=0.5, patience=2,
                min_lr=1e-6, verbose=1, mode='min'
            ),
            ModelCheckpoint(
                model_path, monitor='val_loss',
                save_best_only=True, verbose=1, mode='min'
            )
        ]
        
        print(f"Training Attention-BiLSTM...")
        print(f"Monitoring: val_loss (early stopping patience=5)")
        
        self.history = self.model.fit(
            X_train, y_train,
            validation_split=0.15,
            epochs=epochs, batch_size=batch_size,
            class_weight=class_weight,
            callbacks=callbacks, verbose=1
        )
        
        # Print best epoch
        best_epoch = np.argmin(self.history.history['val_loss']) + 1
        print(f"\n✓ Best epoch: {best_epoch}, val_loss: {min(self.history.history['val_loss']):.4f}")
        
        return self.history.history
    
    def predict(self, X):
        return (self.model.predict(X, verbose=0) > 0.5).astype(int).flatten()
    
    def predict_proba(self, X):
        proba = self.model.predict(X, verbose=0).flatten()
        return np.column_stack([1-proba, proba])
    
    def evaluate(self, X_test, y_test):
        y_pred = self.predict(X_test)
        y_proba = self.predict_proba(X_test)[:, 1]
        
        return {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred),
            'recall': recall_score(y_test, y_pred),
            'f1_score': f1_score(y_test, y_pred),
            'roc_auc': roc_auc_score(y_test, y_proba)
        }
    
    def save(self, filepath):
        self.model.save(filepath)


# ============================================
# 3. Hybrid CNN-BiLSTM with Attention
# ============================================
class HybridCNNBiLSTMAttention:
    """
    Novel Hybrid architecture combining:
    - CNN for local feature extraction
    - BiLSTM for sequential patterns
    - Attention for focusing on important parts
    """
    
    def __init__(self, vocab_size=10000, embedding_dim=128,
                 max_length=100, cnn_filters=64, lstm_units=64):
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.max_length = max_length
        self.cnn_filters = cnn_filters
        self.lstm_units = lstm_units
        self.model = None
        self.history = None
    
    def build(self) -> Model:
        inputs = Input(shape=(self.max_length,))
        
        # Embedding with spatial dropout
        embedding = Embedding(self.vocab_size, self.embedding_dim)(inputs)
        embedding = SpatialDropout1D(0.4)(embedding)
        
        # CNN Branch - Multiple filter sizes with regularization
        conv_outputs = []
        for ks in [2, 3, 4, 5]:
            conv = Conv1D(self.cnn_filters // 2, ks, activation='relu',
                          padding='same', kernel_regularizer=l2(0.01))(embedding)
            conv = GlobalMaxPooling1D()(conv)
            conv_outputs.append(conv)
        
        cnn_features = Concatenate()(conv_outputs)
        cnn_features = BatchNormalization()(cnn_features)
        cnn_features = Dropout(0.4)(cnn_features)
        
        # BiLSTM Branch with Attention and regularization
        lstm_out = Bidirectional(LSTM(
            self.lstm_units, return_sequences=True,
            dropout=0.3, recurrent_dropout=0.2,
            kernel_regularizer=l2(0.01)
        ))(embedding)
        lstm_out = BatchNormalization()(lstm_out)
        lstm_attention = AttentionLayer()(lstm_out)
        
        # Combine CNN and LSTM features
        combined = Concatenate()([cnn_features, lstm_attention])
        combined = BatchNormalization()(combined)
        
        # Classification layers with regularization
        x = Dense(64, activation='relu', kernel_regularizer=l2(0.01))(combined)
        x = Dropout(0.5)(x)
        x = Dense(32, activation='relu', kernel_regularizer=l2(0.01))(x)
        x = Dropout(0.5)(x)
        outputs = Dense(1, activation='sigmoid')(x)
        
        self.model = Model(inputs=inputs, outputs=outputs)
        self.model.compile(
            optimizer=Adam(learning_rate=0.0005),  # Lower learning rate
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
        
        return self.model
    
    def train(self, X_train, y_train, epochs=15, batch_size=32,
              model_path="models/deep/hybrid_cnn_bilstm.keras"):
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        
        n_pos = sum(y_train)
        n_neg = len(y_train) - n_pos
        class_weight = {0: len(y_train)/(2*n_neg), 1: len(y_train)/(2*n_pos)}
        
        # Monitor val_loss to prevent overfitting
        callbacks = [
            EarlyStopping(
                monitor='val_loss', patience=5,
                restore_best_weights=True, verbose=1, mode='min'
            ),
            ReduceLROnPlateau(
                monitor='val_loss', factor=0.5, patience=2,
                min_lr=1e-6, verbose=1, mode='min'
            ),
            ModelCheckpoint(
                model_path, monitor='val_loss',
                save_best_only=True, verbose=1, mode='min'
            )
        ]
        
        print(f"Training Hybrid CNN-BiLSTM-Attention...")
        print(f"Monitoring: val_loss (early stopping patience=5)")
        
        self.history = self.model.fit(
            X_train, y_train,
            validation_split=0.15,
            epochs=epochs, batch_size=batch_size,
            class_weight=class_weight,
            callbacks=callbacks, verbose=1
        )
        
        best_epoch = np.argmin(self.history.history['val_loss']) + 1
        print(f"\n✓ Best epoch: {best_epoch}, val_loss: {min(self.history.history['val_loss']):.4f}")
        
        return self.history.history
    
    def predict(self, X):
        return (self.model.predict(X, verbose=0) > 0.5).astype(int).flatten()
    
    def predict_proba(self, X):
        proba = self.model.predict(X, verbose=0).flatten()
        return np.column_stack([1-proba, proba])
    
    def evaluate(self, X_test, y_test):
        y_pred = self.predict(X_test)
        y_proba = self.predict_proba(X_test)[:, 1]
        
        return {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred),
            'recall': recall_score(y_test, y_pred),
            'f1_score': f1_score(y_test, y_pred),
            'roc_auc': roc_auc_score(y_test, y_proba)
        }
    
    def save(self, filepath):
        self.model.save(filepath)


# ============================================
# 4. Transformer Encoder (Custom Implementation)
# ============================================
class TransformerBlock(Layer):
    """Custom Transformer Encoder Block"""
    
    def __init__(self, embed_dim, num_heads, ff_dim, rate=0.1, **kwargs):
        super(TransformerBlock, self).__init__(**kwargs)
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.ff_dim = ff_dim
        self.rate = rate
        
        self.att = MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim)
        self.ffn = tf.keras.Sequential([
            Dense(ff_dim, activation="relu"),
            Dense(embed_dim),
        ])
        self.layernorm1 = LayerNormalization(epsilon=1e-6)
        self.layernorm2 = LayerNormalization(epsilon=1e-6)
        self.dropout1 = Dropout(rate)
        self.dropout2 = Dropout(rate)
    
    def call(self, inputs, training=False):
        attn_output = self.att(inputs, inputs)
        attn_output = self.dropout1(attn_output, training=training)
        out1 = self.layernorm1(inputs + attn_output)
        
        ffn_output = self.ffn(out1)
        ffn_output = self.dropout2(ffn_output, training=training)
        return self.layernorm2(out1 + ffn_output)
    
    def get_config(self):
        config = super().get_config()
        config.update({
            "embed_dim": self.embed_dim,
            "num_heads": self.num_heads,
            "ff_dim": self.ff_dim,
            "rate": self.rate
        })
        return config


class PositionalEmbedding(Layer):
    """Positional Embedding for Transformer"""
    
    def __init__(self, maxlen, vocab_size, embed_dim, **kwargs):
        super(PositionalEmbedding, self).__init__(**kwargs)
        self.maxlen = maxlen
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.token_emb = Embedding(input_dim=vocab_size, output_dim=embed_dim)
        self.pos_emb = Embedding(input_dim=maxlen, output_dim=embed_dim)
    
    def call(self, x):
        maxlen = tf.shape(x)[-1]
        positions = tf.range(start=0, limit=maxlen, delta=1)
        positions = self.pos_emb(positions)
        x = self.token_emb(x)
        return x + positions
    
    def get_config(self):
        config = super().get_config()
        config.update({
            "maxlen": self.maxlen,
            "vocab_size": self.vocab_size,
            "embed_dim": self.embed_dim
        })
        return config


class TransformerClassifier:
    """
    Custom Transformer-based classifier.
    Novel approach using self-attention for SMS classification.
    """
    
    def __init__(self, vocab_size=10000, max_length=100, embed_dim=64,
                 num_heads=4, ff_dim=128, num_blocks=2):
        self.vocab_size = vocab_size
        self.max_length = max_length
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.ff_dim = ff_dim
        self.num_blocks = num_blocks
        self.model = None
        self.history = None
    
    def build(self) -> Model:
        inputs = Input(shape=(self.max_length,))
        
        # Positional embedding
        x = PositionalEmbedding(self.max_length, self.vocab_size, self.embed_dim)(inputs)
        x = SpatialDropout1D(0.3)(x)  # Add dropout after embedding
        
        # Transformer blocks
        for _ in range(self.num_blocks):
            x = TransformerBlock(self.embed_dim, self.num_heads, self.ff_dim, rate=0.3)(x)
        
        # Global pooling
        x = GlobalAveragePooling1D()(x)
        x = BatchNormalization()(x)
        
        # Classification head with regularization
        x = Dropout(0.5)(x)
        x = Dense(32, activation='relu', kernel_regularizer=l2(0.01))(x)
        x = Dropout(0.5)(x)
        outputs = Dense(1, activation='sigmoid')(x)
        
        self.model = Model(inputs=inputs, outputs=outputs)
        self.model.compile(
            optimizer=Adam(learning_rate=0.0001),
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
        
        return self.model
    
    def train(self, X_train, y_train, epochs=15, batch_size=32,
              model_path="models/deep/transformer.keras"):
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        
        n_pos = sum(y_train)
        n_neg = len(y_train) - n_pos
        class_weight = {0: len(y_train)/(2*n_neg), 1: len(y_train)/(2*n_pos)}
        
        # Monitor val_loss to prevent overfitting
        callbacks = [
            EarlyStopping(
                monitor='val_loss', patience=5,
                restore_best_weights=True, verbose=1, mode='min'
            ),
            ReduceLROnPlateau(
                monitor='val_loss', factor=0.5, patience=2,
                min_lr=1e-7, verbose=1, mode='min'
            ),
            ModelCheckpoint(
                model_path, monitor='val_loss',
                save_best_only=True, verbose=1, mode='min'
            )
        ]
        
        print(f"Training Transformer...")
        print(f"Monitoring: val_loss (early stopping patience=5)")
        
        self.history = self.model.fit(
            X_train, y_train,
            validation_split=0.15,
            epochs=epochs, batch_size=batch_size,
            class_weight=class_weight,
            callbacks=callbacks, verbose=1
        )
        
        best_epoch = np.argmin(self.history.history['val_loss']) + 1
        print(f"\n✓ Best epoch: {best_epoch}, val_loss: {min(self.history.history['val_loss']):.4f}")
        
        return self.history.history
    
    def predict(self, X):
        return (self.model.predict(X, verbose=0) > 0.5).astype(int).flatten()
    
    def predict_proba(self, X):
        proba = self.model.predict(X, verbose=0).flatten()
        return np.column_stack([1-proba, proba])
    
    def evaluate(self, X_test, y_test):
        y_pred = self.predict(X_test)
        y_proba = self.predict_proba(X_test)[:, 1]
        
        return {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred),
            'recall': recall_score(y_test, y_pred),
            'f1_score': f1_score(y_test, y_pred),
            'roc_auc': roc_auc_score(y_test, y_proba)
        }
    
    def save(self, filepath):
        self.model.save(filepath)


# ============================================
# 5. Multi-Channel CNN (TextCNN)
# ============================================
class MultiChannelCNN:
    """
    Multi-Channel CNN (TextCNN) for text classification.
    Uses multiple filter sizes to capture different n-gram patterns.
    """
    
    def __init__(self, vocab_size=10000, embedding_dim=128,
                 max_length=100, num_filters=128):
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.max_length = max_length
        self.num_filters = num_filters
        self.model = None
        self.history = None
    
    def build(self) -> Model:
        inputs = Input(shape=(self.max_length,))
        embedding = Embedding(self.vocab_size, self.embedding_dim)(inputs)
        embedding = SpatialDropout1D(0.4)(embedding)  # Dropout on embeddings
        
        # Multiple parallel convolutions with regularization
        conv_blocks = []
        for kernel_size in [1, 2, 3, 4, 5]:
            conv = Conv1D(self.num_filters // 2, kernel_size, 
                         activation='relu', padding='valid',
                         kernel_regularizer=l2(0.01))(embedding)
            conv = GlobalMaxPooling1D()(conv)
            conv_blocks.append(conv)
        
        # Concatenate all conv outputs
        concat = Concatenate()(conv_blocks)
        concat = BatchNormalization()(concat)
        
        # Dense layers with regularization
        x = Dropout(0.5)(concat)
        x = Dense(64, activation='relu', kernel_regularizer=l2(0.01))(x)
        x = Dropout(0.5)(x)
        outputs = Dense(1, activation='sigmoid')(x)
        
        self.model = Model(inputs=inputs, outputs=outputs)
        self.model.compile(
            optimizer=Adam(learning_rate=0.0005),  # Lower learning rate
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
        
        return self.model
    
    def train(self, X_train, y_train, epochs=15, batch_size=32,
              model_path="models/deep/textcnn.keras"):
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        
        n_pos = sum(y_train)
        n_neg = len(y_train) - n_pos
        class_weight = {0: len(y_train)/(2*n_neg), 1: len(y_train)/(2*n_pos)}
        
        # Monitor val_loss to prevent overfitting
        callbacks = [
            EarlyStopping(
                monitor='val_loss', patience=5,
                restore_best_weights=True, verbose=1, mode='min'
            ),
            ReduceLROnPlateau(
                monitor='val_loss', factor=0.5, patience=2,
                min_lr=1e-6, verbose=1, mode='min'
            ),
            ModelCheckpoint(
                model_path, monitor='val_loss',
                save_best_only=True, verbose=1, mode='min'
            )
        ]
        
        print(f"Training TextCNN...")
        print(f"Monitoring: val_loss (early stopping patience=5)")
        
        self.history = self.model.fit(
            X_train, y_train,
            validation_split=0.15,
            epochs=epochs, batch_size=batch_size,
            class_weight=class_weight,
            callbacks=callbacks, verbose=1
        )
        
        best_epoch = np.argmin(self.history.history['val_loss']) + 1
        print(f"\n✓ Best epoch: {best_epoch}, val_loss: {min(self.history.history['val_loss']):.4f}")
        
        return self.history.history
    
    def predict(self, X):
        return (self.model.predict(X, verbose=0) > 0.5).astype(int).flatten()
    
    def predict_proba(self, X):
        proba = self.model.predict(X, verbose=0).flatten()
        return np.column_stack([1-proba, proba])
    
    def evaluate(self, X_test, y_test):
        y_pred = self.predict(X_test)
        y_proba = self.predict_proba(X_test)[:, 1]
        
        return {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred),
            'recall': recall_score(y_test, y_pred),
            'f1_score': f1_score(y_test, y_pred),
            'roc_auc': roc_auc_score(y_test, y_proba)
        }
    
    def save(self, filepath):
        self.model.save(filepath)
