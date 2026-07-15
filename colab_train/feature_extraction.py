# colab_train/feature_extraction.py
"""
Feature extraction module for SMS phishing detection.
"""

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
import pickle
import os
from typing import Tuple, Dict, Any
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences


class FeatureExtractor:
    def __init__(self, max_features: int = 10000, ngram_range: tuple = (1, 2)):
        self.max_features = max_features
        self.ngram_range = ngram_range
        self.tfidf_vectorizer = None
        self.count_vectorizer = None
        self.tokenizer = None
        self.max_sequence_length = 100
        self.vocab_size = max_features
    
    def fit_tfidf(self, texts: pd.Series) -> None:
        self.tfidf_vectorizer = TfidfVectorizer(
            max_features=self.max_features,
            ngram_range=self.ngram_range,
            min_df=2,
            max_df=0.95,
            sublinear_tf=True
        )
        self.tfidf_vectorizer.fit(texts)
        print(f"TF-IDF vocabulary size: {len(self.tfidf_vectorizer.vocabulary_)}")
    
    def transform_tfidf(self, texts: pd.Series) -> np.ndarray:
        if self.tfidf_vectorizer is None:
            raise ValueError("TF-IDF vectorizer not fitted.")
        return self.tfidf_vectorizer.transform(texts)
    
    def fit_transform_tfidf(self, texts: pd.Series) -> np.ndarray:
        self.fit_tfidf(texts)
        return self.transform_tfidf(texts)
    
    def fit_bow(self, texts: pd.Series) -> None:
        self.count_vectorizer = CountVectorizer(
            max_features=self.max_features,
            ngram_range=self.ngram_range,
            min_df=2,
            max_df=0.95
        )
        self.count_vectorizer.fit(texts)
        print(f"BoW vocabulary size: {len(self.count_vectorizer.vocabulary_)}")
    
    def transform_bow(self, texts: pd.Series) -> np.ndarray:
        if self.count_vectorizer is None:
            raise ValueError("Count vectorizer not fitted.")
        return self.count_vectorizer.transform(texts)
    
    def fit_embedding_tokenizer(self, texts: pd.Series) -> None:
        self.tokenizer = Tokenizer(num_words=self.vocab_size, oov_token='<OOV>')
        self.tokenizer.fit_on_texts(texts)
        print(f"Embedding vocabulary size: {min(len(self.tokenizer.word_index), self.vocab_size)}")
    
    def transform_to_sequences(self, texts: pd.Series) -> np.ndarray:
        if self.tokenizer is None:
            raise ValueError("Tokenizer not fitted.")
        sequences = self.tokenizer.texts_to_sequences(texts)
        padded = pad_sequences(sequences, maxlen=self.max_sequence_length, 
                               padding='post', truncating='post')
        return padded
    
    def fit_transform_sequences(self, texts: pd.Series) -> np.ndarray:
        self.fit_embedding_tokenizer(texts)
        return self.transform_to_sequences(texts)
    
    def save(self, filepath: str) -> None:
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'wb') as f:
            pickle.dump({
                'tfidf_vectorizer': self.tfidf_vectorizer,
                'count_vectorizer': self.count_vectorizer,
                'tokenizer': self.tokenizer,
                'max_features': self.max_features,
                'ngram_range': self.ngram_range,
                'max_sequence_length': self.max_sequence_length,
                'vocab_size': self.vocab_size
            }, f)
        print(f"Feature extractors saved to {filepath}")
    
    def load(self, filepath: str) -> None:
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        self.tfidf_vectorizer = data['tfidf_vectorizer']
        self.count_vectorizer = data['count_vectorizer']
        self.tokenizer = data['tokenizer']
        self.max_features = data['max_features']
        self.ngram_range = data['ngram_range']
        self.max_sequence_length = data['max_sequence_length']
        self.vocab_size = data['vocab_size']


class DataSplitter:
    def __init__(self, test_size: float = 0.2, random_state: int = 42):
        self.test_size = test_size
        self.random_state = random_state
    
    def split(self, X: pd.Series, y: pd.Series) -> Tuple:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=self.test_size, stratify=y, random_state=self.random_state
        )
        print(f"Train size: {len(X_train)}, Test size: {len(X_test)}")
        print(f"Train class distribution:\n{y_train.value_counts()}")
        print(f"Test class distribution:\n{y_test.value_counts()}")
        return X_train, X_test, y_train, y_test
    
    def apply_smote(self, X_train: np.ndarray, y_train: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        print(f"\nBefore SMOTE - Class distribution: {np.bincount(y_train)}")
        smote = SMOTE(random_state=self.random_state)
        X_resampled, y_resampled = smote.fit_resample(X_train, y_train)
        print(f"After SMOTE - Class distribution: {np.bincount(y_resampled)}")
        print(f"New training size: {len(X_resampled)}")
        return X_resampled, y_resampled


def prepare_features(df: pd.DataFrame, feature_type: str = 'tfidf',
                     apply_smote: bool = True) -> Dict[str, Any]:
    extractor = FeatureExtractor(max_features=10000, ngram_range=(1, 2))
    splitter = DataSplitter(test_size=0.2, random_state=42)
    
    X_train_text, X_test_text, y_train, y_test = splitter.split(
        df['clean_text'], df['label_encoded']
    )
    
    result = {
        'X_train_text': X_train_text,
        'X_test_text': X_test_text,
        'y_train': y_train.values,
        'y_test': y_test.values,
        'extractor': extractor
    }
    
    if feature_type in ['tfidf', 'all']:
        print("\n--- Extracting TF-IDF Features ---")
        extractor.fit_tfidf(X_train_text)
        X_train_tfidf = extractor.transform_tfidf(X_train_text)
        X_test_tfidf = extractor.transform_tfidf(X_test_text)
        
        if apply_smote:
            X_train_tfidf_balanced, y_train_balanced = splitter.apply_smote(
                X_train_tfidf, y_train.values
            )
            result['X_train_tfidf'] = X_train_tfidf_balanced
            result['y_train_tfidf'] = y_train_balanced
        else:
            result['X_train_tfidf'] = X_train_tfidf
            result['y_train_tfidf'] = y_train.values
        
        result['X_test_tfidf'] = X_test_tfidf
    
    if feature_type in ['bow', 'all']:
        print("\n--- Extracting BoW Features ---")
        extractor.fit_bow(X_train_text)
        X_train_bow = extractor.transform_bow(X_train_text)
        X_test_bow = extractor.transform_bow(X_test_text)
        
        if apply_smote:
            X_train_bow_balanced, y_train_balanced = splitter.apply_smote(
                X_train_bow, y_train.values
            )
            result['X_train_bow'] = X_train_bow_balanced
            result['y_train_bow'] = y_train_balanced
        else:
            result['X_train_bow'] = X_train_bow
            result['y_train_bow'] = y_train.values
        
        result['X_test_bow'] = X_test_bow
    
    if feature_type in ['sequences', 'all']:
        print("\n--- Extracting Sequence Features ---")
        extractor.fit_embedding_tokenizer(X_train_text)
        X_train_seq = extractor.transform_to_sequences(X_train_text)
        X_test_seq = extractor.transform_to_sequences(X_test_text)
        
        result['X_train_seq'] = X_train_seq
        result['X_test_seq'] = X_test_seq
    
    return result
