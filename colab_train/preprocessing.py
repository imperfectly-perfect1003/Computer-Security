# colab_train/preprocessing.py
"""
Text preprocessing module for SMS phishing detection.
"""

import pandas as pd
import numpy as np
import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize


class TextPreprocessor:
    """Preprocessor for SMS text data"""
    
    def __init__(self):
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))
        self.important_words = {'free', 'win', 'winner', 'cash', 'prize', 'urgent', 
                                'click', 'call', 'now', 'limited', 'offer'}
        self.stop_words -= self.important_words
    
    def clean_text(self, text: str) -> str:
        if not isinstance(text, str):
            return ""
        
        text = text.lower()
        text = re.sub(r'http\S+|www\.\S+', ' url ', text)
        text = re.sub(r'\S+@\S+', ' email ', text)
        text = re.sub(r'\b\d{10,}\b', ' phone ', text)
        text = re.sub(r'\b\d{3}[-.\s]?\d{3}[-.\s]?\d{4}\b', ' phone ', text)
        text = re.sub(r'\b\d+\b', '', text)
        text = text.translate(str.maketrans('', '', string.punctuation))
        
        tokens = word_tokenize(text)
        tokens = [
            self.lemmatizer.lemmatize(token) 
            for token in tokens 
            if token not in self.stop_words and len(token) > 1
        ]
        
        text = ' '.join(tokens)
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    def preprocess_dataframe(self, df: pd.DataFrame, 
                             text_col: str = 'message', 
                             label_col: str = 'label') -> pd.DataFrame:
        df = df.copy()
        
        print(f"Original shape: {df.shape}")
        missing_text = df[text_col].isna().sum()
        missing_label = df[label_col].isna().sum()
        print(f"Missing values - {text_col}: {missing_text}, {label_col}: {missing_label}")
        
        df = df.dropna(subset=[text_col, label_col])
        print(f"After dropping NA: {df.shape}")
        
        duplicates = df.duplicated(subset=[text_col]).sum()
        print(f"Duplicate messages found: {duplicates}")
        df = df.drop_duplicates(subset=[text_col], keep='first')
        print(f"After removing duplicates: {df.shape}")
        
        label_mapping = {
            'ham': 0, 'spam': 1, 'phishing': 1,
            'legitimate': 0, 'safe': 0,
            0: 0, 1: 1
        }
        df['label_encoded'] = df[label_col].map(label_mapping)
        
        unmapped = df['label_encoded'].isna().sum()
        if unmapped > 0:
            print(f"Warning: {unmapped} labels could not be mapped")
            df = df.dropna(subset=['label_encoded'])
        
        df['label_encoded'] = df['label_encoded'].astype(int)
        
        print("Cleaning text (this may take a while)...")
        df['clean_text'] = df[text_col].apply(self.clean_text)
        
        df = df[df['clean_text'].str.len() > 0]
        print(f"Final shape: {df.shape}")
        
        print("\nClass Distribution:")
        print(df['label_encoded'].value_counts())
        print(f"\nClass Balance: {df['label_encoded'].value_counts(normalize=True)}")
        
        return df


def load_and_preprocess(filepath: str = "data/complete_dataset.csv") -> pd.DataFrame:
    df = pd.read_csv(filepath)
    df.columns = [col.lower().strip() for col in df.columns]
    
    text_col = None
    label_col = None
    
    for col in df.columns:
        if col in ['message', 'text', 'sms', 'content']:
            text_col = col
        elif col in ['label', 'type', 'class', 'category']:
            label_col = col
    
    if text_col is None or label_col is None:
        text_col = df.columns[0]
        label_col = df.columns[1]
    
    print(f"Using '{text_col}' as text column and '{label_col}' as label column")
    
    df = df.rename(columns={text_col: 'message', label_col: 'label'})
    
    preprocessor = TextPreprocessor()
    df = preprocessor.preprocess_dataframe(df, 'message', 'label')
    
    return df
