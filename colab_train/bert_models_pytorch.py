# colab_train/bert_models_pytorch.py
"""
BERT-based models for SMS Phishing Detection using PyTorch.
Includes BERT, DistilBERT, and RoBERTa fine-tuning.
"""

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score
)
import os
from typing import Dict, List, Tuple
from tqdm import tqdm


# Check device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")


class SMSDataset(Dataset):
    """Custom Dataset for SMS texts"""
    def __init__(self, texts, labels, tokenizer, max_length=128):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx]
        
        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'label': torch.tensor(label, dtype=torch.long)
        }


class DistilBERTPhishingDetector:
    """
    DistilBERT classifier using PyTorch - Faster and lighter than BERT.
    """
    
    def __init__(self, max_length: int = 128, batch_size: int = 16):
        self.model_name = 'distilbert-base-uncased'
        self.max_length = max_length
        self.batch_size = batch_size
        self.tokenizer = None
        self.model = None
        self.device = device
    
    def setup(self):
        from transformers import DistilBertTokenizer, DistilBertForSequenceClassification
        
        print(f"Loading DistilBERT (PyTorch)...")
        self.tokenizer = DistilBertTokenizer.from_pretrained(self.model_name)
        self.model = DistilBertForSequenceClassification.from_pretrained(
            self.model_name,
            num_labels=2
        )
        self.model.to(self.device)
        print(f"✓ DistilBERT loaded on {self.device}")
    
    def train(self, X_train: List[str], y_train: np.ndarray,
              X_val: List[str] = None, y_val: np.ndarray = None,
              epochs: int = 3, learning_rate: float = 2e-5):
        
        if self.model is None:
            self.setup()
        
        from transformers import get_linear_schedule_with_warmup
        
        # Create datasets
        train_dataset = SMSDataset(X_train, y_train, self.tokenizer, self.max_length)
        train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True)
        
        val_loader = None
        if X_val is not None and y_val is not None:
            val_dataset = SMSDataset(X_val, y_val, self.tokenizer, self.max_length)
            val_loader = DataLoader(val_dataset, batch_size=self.batch_size)
        
        # Optimizer and scheduler - use torch.optim.AdamW
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=learning_rate)
        total_steps = len(train_loader) * epochs
        scheduler = get_linear_schedule_with_warmup(
            optimizer, num_warmup_steps=0, num_training_steps=total_steps
        )
        
        # Class weights - ensure float type
        n_pos = sum(y_train)
        n_neg = len(y_train) - n_pos
        class_weights = torch.tensor([len(y_train)/(2*n_neg), len(y_train)/(2*n_pos)], dtype=torch.float).to(self.device)
        criterion = torch.nn.CrossEntropyLoss(weight=class_weights)
        
        print(f"\nTraining DistilBERT for {epochs} epochs...")
        best_val_loss = float('inf')
        
        for epoch in range(epochs):
            # Training
            self.model.train()
            total_loss = 0
            
            progress = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")
            for batch in progress:
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['label'].to(self.device)
                
                optimizer.zero_grad()
                outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
                loss = criterion(outputs.logits, labels)
                
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                
                total_loss += loss.item()
                progress.set_postfix({'loss': loss.item()})
            
            avg_train_loss = total_loss / len(train_loader)
            print(f"  Train Loss: {avg_train_loss:.4f}")
            
            # Validation
            if val_loader:
                val_loss, val_acc = self._validate(val_loader, criterion)
                print(f"  Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
                
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    print("  ✓ New best model!")
        
        print("\n✓ Training complete!")
    
    def _validate(self, val_loader, criterion):
        self.model.eval()
        total_loss = 0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['label'].to(self.device)
                
                outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
                loss = criterion(outputs.logits, labels)
                total_loss += loss.item()
                
                preds = torch.argmax(outputs.logits, dim=1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)
        
        return total_loss / len(val_loader), correct / total
    
    def predict(self, X: List[str]) -> np.ndarray:
        self.model.eval()
        all_preds = []
        
        dataset = SMSDataset(X, [0]*len(X), self.tokenizer, self.max_length)
        loader = DataLoader(dataset, batch_size=self.batch_size)
        
        with torch.no_grad():
            for batch in loader:
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                
                outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
                preds = torch.argmax(outputs.logits, dim=1)
                all_preds.extend(preds.cpu().numpy())
        
        return np.array(all_preds)
    
    def predict_proba(self, X: List[str]) -> np.ndarray:
        self.model.eval()
        all_probs = []
        
        dataset = SMSDataset(X, [0]*len(X), self.tokenizer, self.max_length)
        loader = DataLoader(dataset, batch_size=self.batch_size)
        
        with torch.no_grad():
            for batch in loader:
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                
                outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
                probs = torch.nn.functional.softmax(outputs.logits, dim=1)
                all_probs.extend(probs[:, 1].cpu().numpy())
        
        return np.array(all_probs)
    
    def evaluate(self, X_test: List[str], y_test: np.ndarray) -> Dict[str, float]:
        print("Evaluating DistilBERT...")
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
        print("DistilBERT Results:")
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
        from transformers import DistilBertTokenizer, DistilBertForSequenceClassification
        self.tokenizer = DistilBertTokenizer.from_pretrained(dirpath)
        self.model = DistilBertForSequenceClassification.from_pretrained(dirpath)
        self.model.to(self.device)
        print(f"✓ Model loaded from {dirpath}")


class BERTPhishingDetector:
    """
    BERT classifier using PyTorch.
    """
    
    def __init__(self, max_length: int = 128, batch_size: int = 16):
        self.model_name = 'bert-base-uncased'
        self.max_length = max_length
        self.batch_size = batch_size
        self.tokenizer = None
        self.model = None
        self.device = device
    
    def setup(self):
        from transformers import BertTokenizer, BertForSequenceClassification
        
        print(f"Loading BERT (PyTorch)...")
        self.tokenizer = BertTokenizer.from_pretrained(self.model_name)
        self.model = BertForSequenceClassification.from_pretrained(
            self.model_name,
            num_labels=2
        )
        self.model.to(self.device)
        print(f"✓ BERT loaded on {self.device}")
    
    def train(self, X_train: List[str], y_train: np.ndarray,
              X_val: List[str] = None, y_val: np.ndarray = None,
              epochs: int = 3, learning_rate: float = 2e-5):
        
        if self.model is None:
            self.setup()
        
        from transformers import get_linear_schedule_with_warmup
        
        train_dataset = SMSDataset(X_train, y_train, self.tokenizer, self.max_length)
        train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True)
        
        val_loader = None
        if X_val is not None and y_val is not None:
            val_dataset = SMSDataset(X_val, y_val, self.tokenizer, self.max_length)
            val_loader = DataLoader(val_dataset, batch_size=self.batch_size)
        
        # Use torch.optim.AdamW instead of transformers.AdamW
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=learning_rate)
        total_steps = len(train_loader) * epochs
        scheduler = get_linear_schedule_with_warmup(
            optimizer, num_warmup_steps=0, num_training_steps=total_steps
        )
        
        # Class weights - ensure float type
        n_pos = sum(y_train)
        n_neg = len(y_train) - n_pos
        class_weights = torch.tensor([len(y_train)/(2*n_neg), len(y_train)/(2*n_pos)], dtype=torch.float).to(self.device)
        criterion = torch.nn.CrossEntropyLoss(weight=class_weights)
        
        print(f"\nTraining BERT for {epochs} epochs...")
        
        for epoch in range(epochs):
            self.model.train()
            total_loss = 0
            
            progress = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")
            for batch in progress:
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['label'].to(self.device)
                
                optimizer.zero_grad()
                outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
                loss = criterion(outputs.logits, labels)
                
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                
                total_loss += loss.item()
                progress.set_postfix({'loss': loss.item()})
            
            avg_loss = total_loss / len(train_loader)
            print(f"  Train Loss: {avg_loss:.4f}")
            
            if val_loader:
                val_loss, val_acc = self._validate(val_loader, criterion)
                print(f"  Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
    
    def _validate(self, val_loader, criterion):
        self.model.eval()
        total_loss = 0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['label'].to(self.device)
                
                outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
                loss = criterion(outputs.logits, labels)
                total_loss += loss.item()
                
                preds = torch.argmax(outputs.logits, dim=1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)
        
        return total_loss / len(val_loader), correct / total
    
    def predict(self, X: List[str]) -> np.ndarray:
        self.model.eval()
        all_preds = []
        
        dataset = SMSDataset(X, [0]*len(X), self.tokenizer, self.max_length)
        loader = DataLoader(dataset, batch_size=self.batch_size)
        
        with torch.no_grad():
            for batch in loader:
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                
                outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
                preds = torch.argmax(outputs.logits, dim=1)
                all_preds.extend(preds.cpu().numpy())
        
        return np.array(all_preds)
    
    def predict_proba(self, X: List[str]) -> np.ndarray:
        self.model.eval()
        all_probs = []
        
        dataset = SMSDataset(X, [0]*len(X), self.tokenizer, self.max_length)
        loader = DataLoader(dataset, batch_size=self.batch_size)
        
        with torch.no_grad():
            for batch in loader:
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                
                outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
                probs = torch.nn.functional.softmax(outputs.logits, dim=1)
                all_probs.extend(probs[:, 1].cpu().numpy())
        
        return np.array(all_probs)
    
    def evaluate(self, X_test: List[str], y_test: np.ndarray) -> Dict[str, float]:
        print("Evaluating BERT...")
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
        print("BERT Results:")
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


class RoBERTaPhishingDetector:
    """
    RoBERTa classifier using PyTorch.
    """
    
    def __init__(self, max_length: int = 128, batch_size: int = 16):
        self.model_name = 'roberta-base'
        self.max_length = max_length
        self.batch_size = batch_size
        self.tokenizer = None
        self.model = None
        self.device = device
    
    def setup(self):
        from transformers import RobertaTokenizer, RobertaForSequenceClassification
        
        print(f"Loading RoBERTa (PyTorch)...")
        self.tokenizer = RobertaTokenizer.from_pretrained(self.model_name)
        self.model = RobertaForSequenceClassification.from_pretrained(
            self.model_name,
            num_labels=2
        )
        self.model.to(self.device)
        print(f"✓ RoBERTa loaded on {self.device}")
    
    def train(self, X_train: List[str], y_train: np.ndarray,
              X_val: List[str] = None, y_val: np.ndarray = None,
              epochs: int = 3, learning_rate: float = 2e-5):
        
        if self.model is None:
            self.setup()
        
        from transformers import get_linear_schedule_with_warmup
        
        train_dataset = SMSDataset(X_train, y_train, self.tokenizer, self.max_length)
        train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True)
        
        val_loader = None
        if X_val is not None and y_val is not None:
            val_dataset = SMSDataset(X_val, y_val, self.tokenizer, self.max_length)
            val_loader = DataLoader(val_dataset, batch_size=self.batch_size)
        
        # Use torch.optim.AdamW instead of transformers.AdamW
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=learning_rate)
        total_steps = len(train_loader) * epochs
        scheduler = get_linear_schedule_with_warmup(
            optimizer, num_warmup_steps=0, num_training_steps=total_steps
        )
        
        # Class weights - ensure float type
        n_pos = sum(y_train)
        n_neg = len(y_train) - n_pos
        class_weights = torch.tensor([len(y_train)/(2*n_neg), len(y_train)/(2*n_pos)], dtype=torch.float).to(self.device)
        criterion = torch.nn.CrossEntropyLoss(weight=class_weights)
        
        print(f"\nTraining RoBERTa for {epochs} epochs...")
        
        for epoch in range(epochs):
            self.model.train()
            total_loss = 0
            
            progress = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")
            for batch in progress:
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['label'].to(self.device)
                
                optimizer.zero_grad()
                outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
                loss = criterion(outputs.logits, labels)
                
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                
                total_loss += loss.item()
                progress.set_postfix({'loss': loss.item()})
            
            avg_loss = total_loss / len(train_loader)
            print(f"  Train Loss: {avg_loss:.4f}")
            
            if val_loader:
                val_loss, val_acc = self._validate(val_loader, criterion)
                print(f"  Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
    
    def _validate(self, val_loader, criterion):
        self.model.eval()
        total_loss = 0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['label'].to(self.device)
                
                outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
                loss = criterion(outputs.logits, labels)
                total_loss += loss.item()
                
                preds = torch.argmax(outputs.logits, dim=1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)
        
        return total_loss / len(val_loader), correct / total
    
    def predict(self, X: List[str]) -> np.ndarray:
        self.model.eval()
        all_preds = []
        
        dataset = SMSDataset(X, [0]*len(X), self.tokenizer, self.max_length)
        loader = DataLoader(dataset, batch_size=self.batch_size)
        
        with torch.no_grad():
            for batch in loader:
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                
                outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
                preds = torch.argmax(outputs.logits, dim=1)
                all_preds.extend(preds.cpu().numpy())
        
        return np.array(all_preds)
    
    def predict_proba(self, X: List[str]) -> np.ndarray:
        self.model.eval()
        all_probs = []
        
        dataset = SMSDataset(X, [0]*len(X), self.tokenizer, self.max_length)
        loader = DataLoader(dataset, batch_size=self.batch_size)
        
        with torch.no_grad():
            for batch in loader:
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                
                outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
                probs = torch.nn.functional.softmax(outputs.logits, dim=1)
                all_probs.extend(probs[:, 1].cpu().numpy())
        
        return np.array(all_probs)
    
    def evaluate(self, X_test: List[str], y_test: np.ndarray) -> Dict[str, float]:
        print("Evaluating RoBERTa...")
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
        print("RoBERTa Results:")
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
