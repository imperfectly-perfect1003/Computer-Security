# colab_train/train_colab.py
"""
SMS Phishing Detection - Google Colab Training Script
Upload this folder to Google Drive and run this script in Colab.

Usage in Colab:
1. Mount Google Drive
2. Navigate to this folder
3. Run: !python train_colab.py
"""

import os
import sys
import pickle
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Set style for plots
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")

print("="*70)
print("SMS PHISHING DETECTION - COLAB TRAINING PIPELINE")
print("="*70)
print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

# =============================================
# STEP 0: Setup and Install Dependencies
# =============================================
print("\n" + "="*70)
print("STEP 0: INSTALLING DEPENDENCIES")
print("="*70)

# Install required packages
os.system('pip install -q xgboost imbalanced-learn')

import nltk
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)

# Create directories
dirs = ['models', 'models/classical', 'models/deep', 'models/stacking', 
        'results', 'results/plots']
for d in dirs:
    os.makedirs(d, exist_ok=True)
print("✓ Directories created")

# =============================================
# STEP 1: Import Custom Modules
# =============================================
from preprocessing import TextPreprocessor, load_and_preprocess
from feature_extraction import FeatureExtractor, DataSplitter, prepare_features
from classical_models import ClassicalModels
from deep_models import LSTMModel
from stacking_ensemble import StackingEnsemble

# =============================================
# STEP 2: Load and Preprocess Data
# =============================================
print("\n" + "="*70)
print("STEP 1: DATA PREPROCESSING")
print("="*70)

df = load_and_preprocess("data/complete_dataset.csv")

# Save preprocessed data
df.to_csv("results/preprocessed_data.csv", index=False)
print("✓ Preprocessed data saved")

# =============================================
# STEP 3: EDA Visualizations
# =============================================
print("\n" + "="*70)
print("STEP 2: EXPLORATORY DATA ANALYSIS")
print("="*70)

# Class Distribution
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Count plot
class_counts = df['label_encoded'].value_counts()
colors = ['#2ecc71', '#e74c3c']
class_counts.plot(kind='bar', ax=axes[0], color=colors)
axes[0].set_title('Class Distribution (Count)', fontsize=14, fontweight='bold')
axes[0].set_ylabel('Number of Messages')
axes[0].set_xticklabels(['Legitimate (0)', 'Phishing (1)'], rotation=0)
for i, v in enumerate(class_counts.values):
    axes[0].text(i, v + 100, str(v), ha='center', fontweight='bold')

# Pie chart
class_counts.plot(kind='pie', ax=axes[1], autopct='%1.1f%%', 
                  colors=colors, labels=['Legitimate', 'Phishing'])
axes[1].set_title('Class Distribution (Percentage)', fontsize=14, fontweight='bold')
axes[1].set_ylabel('')

plt.tight_layout()
plt.savefig('results/plots/class_distribution.png', dpi=300, bbox_inches='tight')
plt.show()
print("✓ Class distribution plot saved")

# Message Length Analysis
df['length'] = df['message'].apply(len)
df['word_count'] = df['message'].apply(lambda x: len(str(x).split()))
df['clean_length'] = df['clean_text'].apply(len)

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Original length distribution
for label, color, name in [(0, '#2ecc71', 'Legitimate'), (1, '#e74c3c', 'Phishing')]:
    df[df['label_encoded'] == label]['length'].hist(
        bins=50, ax=axes[0, 0], alpha=0.7, label=name, color=color
    )
axes[0, 0].set_title('Original Message Length Distribution', fontsize=12, fontweight='bold')
axes[0, 0].set_xlabel('Character Count')
axes[0, 0].legend()

# Word count distribution
for label, color, name in [(0, '#2ecc71', 'Legitimate'), (1, '#e74c3c', 'Phishing')]:
    df[df['label_encoded'] == label]['word_count'].hist(
        bins=50, ax=axes[0, 1], alpha=0.7, label=name, color=color
    )
axes[0, 1].set_title('Word Count Distribution', fontsize=12, fontweight='bold')
axes[0, 1].set_xlabel('Word Count')
axes[0, 1].legend()

# Clean text length
for label, color, name in [(0, '#2ecc71', 'Legitimate'), (1, '#e74c3c', 'Phishing')]:
    df[df['label_encoded'] == label]['clean_length'].hist(
        bins=50, ax=axes[1, 0], alpha=0.7, label=name, color=color
    )
axes[1, 0].set_title('Clean Text Length Distribution', fontsize=12, fontweight='bold')
axes[1, 0].set_xlabel('Character Count')
axes[1, 0].legend()

# Box plot comparison
df.boxplot(column='word_count', by='label_encoded', ax=axes[1, 1])
axes[1, 1].set_title('Word Count by Class', fontsize=12, fontweight='bold')
axes[1, 1].set_xlabel('Class (0=Legitimate, 1=Phishing)')
axes[1, 1].set_ylabel('Word Count')
plt.suptitle('')

plt.tight_layout()
plt.savefig('results/plots/message_length_analysis.png', dpi=300, bbox_inches='tight')
plt.show()
print("✓ Message length analysis plot saved")

# Statistics Summary
print("\n--- Message Statistics ---")
stats = df.groupby('label_encoded').agg({
    'length': ['mean', 'median', 'std'],
    'word_count': ['mean', 'median', 'std']
}).round(2)
print(stats)
stats.to_csv('results/message_statistics.csv')

# =============================================
# STEP 4: Feature Extraction
# =============================================
print("\n" + "="*70)
print("STEP 3: FEATURE EXTRACTION")
print("="*70)

features = prepare_features(df, feature_type='all', apply_smote=True)

# Save feature extractor
extractor = features['extractor']
extractor.save("models/feature_extractor.pkl")

print(f"\n--- Feature Summary ---")
print(f"TF-IDF train shape: {features['X_train_tfidf'].shape}")
print(f"TF-IDF test shape: {features['X_test_tfidf'].shape}")
print(f"Sequence train shape: {features['X_train_seq'].shape}")
print(f"Sequence test shape: {features['X_test_seq'].shape}")
print(f"Train labels: {len(features['y_train'])}")
print(f"Test labels: {len(features['y_test'])}")

# =============================================
# STEP 5: Train Classical ML Models
# =============================================
print("\n" + "="*70)
print("STEP 4: TRAINING CLASSICAL ML MODELS")
print("="*70)

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score, roc_curve
)

classical_models = ClassicalModels()
classical_models.train_all(features['X_train_tfidf'], features['y_train_tfidf'])
classical_results = classical_models.evaluate_all(features['X_test_tfidf'], features['y_test'])

# Save classical models
classical_models.save_models("models/classical")

# Plot Classical Model Comparison
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Metrics comparison bar chart
metrics_df = pd.DataFrame(classical_models.results).T
metrics_df[['accuracy', 'precision', 'recall', 'f1_score']].plot(kind='bar', ax=axes[0])
axes[0].set_title('Classical Models - Performance Comparison', fontsize=12, fontweight='bold')
axes[0].set_ylabel('Score')
axes[0].set_ylim(0, 1.1)
axes[0].legend(loc='lower right')
axes[0].set_xticklabels(axes[0].get_xticklabels(), rotation=45, ha='right')

# ROC Curves
for name, model in classical_models.trained_models.items():
    y_proba = model.predict_proba(features['X_test_tfidf'])[:, 1]
    fpr, tpr, _ = roc_curve(features['y_test'], y_proba)
    auc = roc_auc_score(features['y_test'], y_proba)
    axes[1].plot(fpr, tpr, label=f'{name} (AUC={auc:.3f})')

axes[1].plot([0, 1], [0, 1], 'k--', label='Random')
axes[1].set_title('ROC Curves - Classical Models', fontsize=12, fontweight='bold')
axes[1].set_xlabel('False Positive Rate')
axes[1].set_ylabel('True Positive Rate')
axes[1].legend(loc='lower right')

plt.tight_layout()
plt.savefig('results/plots/classical_models_comparison.png', dpi=300, bbox_inches='tight')
plt.show()
print("✓ Classical models comparison plot saved")

# Confusion Matrices
fig, axes = plt.subplots(2, 2, figsize=(12, 10))
axes = axes.flatten()

for idx, (name, model) in enumerate(classical_models.trained_models.items()):
    y_pred = model.predict(features['X_test_tfidf'])
    cm = confusion_matrix(features['y_test'], y_pred)
    
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[idx],
                xticklabels=['Legitimate', 'Phishing'],
                yticklabels=['Legitimate', 'Phishing'])
    axes[idx].set_title(f'{name}', fontsize=12, fontweight='bold')
    axes[idx].set_ylabel('Actual')
    axes[idx].set_xlabel('Predicted')

plt.tight_layout()
plt.savefig('results/plots/classical_confusion_matrices.png', dpi=300, bbox_inches='tight')
plt.show()
print("✓ Confusion matrices plot saved")

# =============================================
# STEP 6: Train LSTM Model
# =============================================
print("\n" + "="*70)
print("STEP 5: TRAINING BiLSTM DEEP LEARNING MODEL")
print("="*70)

lstm = LSTMModel(
    vocab_size=10000,
    embedding_dim=128,
    max_length=features['X_train_seq'].shape[1],
    lstm_units=64
)

lstm.build_bilstm()
print("\nModel Architecture:")
lstm.model.summary()

history = lstm.train(
    features['X_train_seq'], features['y_train'],
    epochs=15,
    batch_size=32,
    model_path="models/deep/bilstm_best.keras"
)

# Evaluate LSTM
lstm_metrics = lstm.evaluate(features['X_test_seq'], features['y_test'])

# Save LSTM model
lstm.save("models/deep/bilstm_final.keras")

# Plot Training History
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Accuracy
axes[0].plot(history['accuracy'], label='Train Accuracy', marker='o')
axes[0].plot(history['val_accuracy'], label='Validation Accuracy', marker='s')
axes[0].set_title('BiLSTM Training - Accuracy', fontsize=12, fontweight='bold')
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Accuracy')
axes[0].legend()
axes[0].grid(True)

# Loss
axes[1].plot(history['loss'], label='Train Loss', marker='o')
axes[1].plot(history['val_loss'], label='Validation Loss', marker='s')
axes[1].set_title('BiLSTM Training - Loss', fontsize=12, fontweight='bold')
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('Loss')
axes[1].legend()
axes[1].grid(True)

plt.tight_layout()
plt.savefig('results/plots/lstm_training_history.png', dpi=300, bbox_inches='tight')
plt.show()
print("✓ LSTM training history plot saved")

# LSTM Confusion Matrix
y_pred_lstm = lstm.predict(features['X_test_seq'])
cm_lstm = confusion_matrix(features['y_test'], y_pred_lstm)

plt.figure(figsize=(8, 6))
sns.heatmap(cm_lstm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Legitimate', 'Phishing'],
            yticklabels=['Legitimate', 'Phishing'])
plt.title('BiLSTM Confusion Matrix', fontsize=14, fontweight='bold')
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.tight_layout()
plt.savefig('results/plots/lstm_confusion_matrix.png', dpi=300, bbox_inches='tight')
plt.show()
print("✓ LSTM confusion matrix saved")

# =============================================
# STEP 7: Train Stacking Ensemble
# =============================================
print("\n" + "="*70)
print("STEP 6: TRAINING STACKING ENSEMBLE")
print("="*70)

stacking = StackingEnsemble(cv_folds=5, random_state=42)
stacking.fit(features['X_train_tfidf'], features['y_train_tfidf'])

# Evaluate
stacking_results = stacking.evaluate(features['X_test_tfidf'], features['y_test'])

# Save stacking model
stacking.save("models/stacking")

# Stacking Confusion Matrix
y_pred_stacking = stacking.predict(features['X_test_tfidf'])
cm_stacking = confusion_matrix(features['y_test'], y_pred_stacking)

plt.figure(figsize=(8, 6))
sns.heatmap(cm_stacking, annot=True, fmt='d', cmap='Greens',
            xticklabels=['Legitimate', 'Phishing'],
            yticklabels=['Legitimate', 'Phishing'])
plt.title('Stacking Ensemble Confusion Matrix', fontsize=14, fontweight='bold')
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.tight_layout()
plt.savefig('results/plots/stacking_confusion_matrix.png', dpi=300, bbox_inches='tight')
plt.show()
print("✓ Stacking confusion matrix saved")

# =============================================
# STEP 8: Final Comparison
# =============================================
print("\n" + "="*70)
print("STEP 7: FINAL MODEL COMPARISON")
print("="*70)

# Collect all results
all_results = {}

# Classical models
for model_name, metrics in classical_models.results.items():
    all_results[model_name] = metrics

# LSTM
all_results['bilstm'] = lstm_metrics

# Stacking
all_results['stacking_ensemble'] = stacking_results['stacking_metrics']

# Create final comparison DataFrame
final_comparison = pd.DataFrame(all_results).T
final_comparison = final_comparison.round(4)
final_comparison = final_comparison.sort_values('f1_score', ascending=False)

print("\n" + "="*60)
print("FINAL RESULTS (sorted by F1 Score)")
print("="*60)
print(final_comparison.to_string())

# Save results
final_comparison.to_csv("results/final_model_comparison.csv")
print("\n✓ Final comparison saved to results/final_model_comparison.csv")

# Final Comparison Bar Chart
fig, ax = plt.subplots(figsize=(14, 8))

x = np.arange(len(final_comparison.index))
width = 0.15

metrics_to_plot = ['accuracy', 'precision', 'recall', 'f1_score', 'roc_auc']
colors = ['#3498db', '#2ecc71', '#e74c3c', '#9b59b6', '#f39c12']

for i, (metric, color) in enumerate(zip(metrics_to_plot, colors)):
    ax.bar(x + i * width, final_comparison[metric], width, label=metric.upper(), color=color)

ax.set_xlabel('Model', fontsize=12)
ax.set_ylabel('Score', fontsize=12)
ax.set_title('Final Model Comparison - All Metrics', fontsize=14, fontweight='bold')
ax.set_xticks(x + width * 2)
ax.set_xticklabels(final_comparison.index, rotation=45, ha='right')
ax.legend(loc='lower right')
ax.set_ylim(0, 1.1)
ax.grid(axis='y', alpha=0.3)

# Add value labels on best model bars
best_model_idx = 0
for i, metric in enumerate(metrics_to_plot):
    val = final_comparison.iloc[best_model_idx][metric]
    ax.text(best_model_idx + i * width, val + 0.02, f'{val:.3f}', 
            ha='center', va='bottom', fontsize=8, fontweight='bold')

plt.tight_layout()
plt.savefig('results/plots/final_comparison.png', dpi=300, bbox_inches='tight')
plt.show()
print("✓ Final comparison chart saved")

# Best Model Summary
best_model = final_comparison.index[0]
best_metrics = final_comparison.iloc[0]

print(f"\n{'='*60}")
print("🏆 BEST MODEL SUMMARY")
print(f"{'='*60}")
print(f"Model: {best_model}")
print(f"Accuracy: {best_metrics['accuracy']:.4f} ({best_metrics['accuracy']*100:.2f}%)")
print(f"Precision: {best_metrics['precision']:.4f}")
print(f"Recall: {best_metrics['recall']:.4f}")
print(f"F1 Score: {best_metrics['f1_score']:.4f}")
print(f"ROC AUC: {best_metrics['roc_auc']:.4f}")

# Create summary report
summary = f"""
SMS PHISHING DETECTION - TRAINING REPORT
========================================
Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

DATASET INFO
------------
Total Samples: {len(df)}
Legitimate: {len(df[df['label_encoded']==0])} ({len(df[df['label_encoded']==0])/len(df)*100:.1f}%)
Phishing: {len(df[df['label_encoded']==1])} ({len(df[df['label_encoded']==1])/len(df)*100:.1f}%)

FEATURE EXTRACTION
------------------
TF-IDF Features: {features['X_train_tfidf'].shape[1]} features
Sequence Length: {features['X_train_seq'].shape[1]}
Train Samples: {len(features['y_train'])} (after SMOTE)
Test Samples: {len(features['y_test'])}

MODELS TRAINED
--------------
1. Logistic Regression
2. Linear SVM
3. Random Forest
4. XGBoost
5. BiLSTM (Deep Learning)
6. Stacking Ensemble

BEST MODEL: {best_model.upper()}
-----------------------------
Accuracy: {best_metrics['accuracy']*100:.2f}%
Precision: {best_metrics['precision']*100:.2f}%
Recall: {best_metrics['recall']*100:.2f}%
F1 Score: {best_metrics['f1_score']*100:.2f}%
ROC AUC: {best_metrics['roc_auc']*100:.2f}%

FILES SAVED
-----------
Models: models/classical/, models/deep/, models/stacking/
Results: results/
Plots: results/plots/
"""

with open('results/training_report.txt', 'w') as f:
    f.write(summary)

print(summary)

print("\n" + "="*70)
print("TRAINING COMPLETE!")
print("="*70)
print(f"Finished at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print("\nAll outputs saved in:")
print("  - models/ (trained models)")
print("  - results/ (CSV files and report)")
print("  - results/plots/ (visualizations)")
