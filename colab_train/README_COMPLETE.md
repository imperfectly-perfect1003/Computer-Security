# 🔐 SMS Phishing Detection - Google Colab Training
## Complete Pipeline with Novel Deep Learning Methods

This folder contains all files needed to train comprehensive SMS phishing detection models on Google Colab, including **novel deep learning architectures** for research contribution.

---

## 📁 Folder Structure

```
colab_train/
├── data/
│   └── complete_dataset.csv          ← Training dataset (14,466 SMS)
│
├── Core Modules
│   ├── preprocessing.py              ← Text cleaning & normalization
│   ├── feature_extraction.py         ← TF-IDF, SMOTE, sequences
│   ├── classical_models.py           ← LR, SVM, RF, XGBoost
│   ├── deep_models.py                ← BiLSTM model
│   └── stacking_ensemble.py          ← Basic stacking classifier
│
├── Novel Methods ⭐
│   ├── advanced_models.py            ← Attention-BiLSTM, Hybrid CNN-BiLSTM,
│   │                                    Transformer, TextCNN
│   ├── bert_models.py                ← BERT, DistilBERT, RoBERTa
│   └── advanced_ensemble.py          ← Advanced & Hybrid ensembles
│
├── Training Files
│   ├── train_colab.py                ← Basic Python script
│   ├── SMS_Phishing_Detection_Training.ipynb    ← Basic notebook
│   └── SMS_Phishing_Detection_Complete.ipynb    ← FULL notebook ⭐
│
├── requirements.txt                  ← Dependencies
└── README.md                         ← This file
```

---

## 🚀 Quick Start

### Step 1: Upload to Google Drive
Upload the entire `colab_train` folder to your Google Drive.

### Step 2: Open Colab
Go to [Google Colab](https://colab.research.google.com/)

### Step 3: Enable GPU
**Runtime → Change runtime type → T4 GPU**

### Step 4: Open Notebook
- For **full research pipeline**: Open `SMS_Phishing_Detection_Complete.ipynb` ⭐
- For **quick training**: Open `SMS_Phishing_Detection_Training.ipynb`

### Step 5: Update Path & Run
Update the path in Step 0 to match your Drive location, then run all cells.

---

## 📊 Models Included

### Classical ML (Baseline)
| Model | Description |
|-------|-------------|
| Logistic Regression | Linear classifier with TF-IDF |
| Linear SVM | Support Vector Machine |
| Random Forest | 200 trees ensemble |
| XGBoost | Gradient boosting |

### Deep Learning (Baseline)
| Model | Description |
|-------|-------------|
| BiLSTM | Bidirectional LSTM |

### Novel Deep Learning ⭐
| Model | Description | Innovation |
|-------|-------------|------------|
| **Attention-BiLSTM** | BiLSTM + Attention Layer | Interpretable attention weights |
| **Hybrid CNN-BiLSTM-Attention** | CNN → BiLSTM → Attention | Multi-scale feature extraction |
| **Transformer** | From-scratch Transformer | Self-attention for SMS |
| **TextCNN** | Multi-channel CNN | Multiple n-gram filters (2,3,4,5) |

### Transformer-based ⭐
| Model | Description | Size |
|-------|-------------|------|
| **BERT** | bert-base-uncased | 110M params |
| **DistilBERT** | Distilled BERT | 66M params (faster) |
| **RoBERTa** | Robustly optimized BERT | 125M params |

### Ensemble Methods ⭐
| Model | Description |
|-------|-------------|
| **Advanced Stacking** | RF + XGBoost + LightGBM + GBM |
| **Hybrid Ensemble** | Classical + Deep Learning + BERT |

---

## ⏱️ Training Time (Colab T4 GPU)

| Stage | Time |
|-------|------|
| Classical Models | ~5 min |
| BiLSTM | ~5 min |
| Novel DL Models | ~15 min |
| DistilBERT | ~10 min |
| Full BERT (optional) | ~15 min |
| **Total** | **~45-60 min** |

---

## 📈 Expected Output

After training, you'll get:

```
models/
├── classical/           ← Saved sklearn models
├── deep/               ← BiLSTM model
├── advanced/           ← Novel DL models
├── bert/               ← BERT/DistilBERT
└── ensemble/           ← Ensemble models

results/
├── final_model_comparison.csv    ← All metrics
├── training_report.txt           ← Summary report
└── plots/                        ← Visualizations
    ├── class_distribution.png
    ├── classical_models_comparison.png
    ├── final_all_models_comparison.png
    └── ...
```

---

## 📝 Research Novelty

The novel contributions of this work include:

1. **Attention Mechanism in BiLSTM**
   - Bahdanau-style attention for interpretable phishing detection
   - Visualize which words contribute to classification

2. **Hybrid CNN-BiLSTM-Attention Architecture**
   - CNN extracts local n-gram features
   - BiLSTM captures sequential dependencies
   - Attention weights important features

3. **Transformer Classifier**
   - From-scratch transformer adapted for SMS classification
   - Positional encoding for short text sequences

4. **Multi-Channel CNN (TextCNN)**
   - Multiple filter sizes (2,3,4,5) for different n-gram patterns
   - Parallel convolution for comprehensive feature extraction

5. **BERT Fine-tuning for SMS Phishing**
   - Transfer learning from pre-trained language models
   - DistilBERT for efficient deployment

6. **Hybrid Deep-ML Ensemble**
   - Novel combination of Classical ML + Deep Learning + BERT
   - Weighted stacking with learned importance weights

---

## 🛠️ Troubleshooting

### GPU Not Available
- Make sure to enable GPU: Runtime → Change runtime type → T4 GPU

### Out of Memory
- Reduce batch size in BERT training (16 → 8)
- Train DistilBERT instead of full BERT

### Import Errors
- Run the installation cell first
- Restart runtime after installing packages

### Path Not Found
- Update the path to match your Google Drive folder location

---

## 📚 Dependencies

```
pandas, numpy, scikit-learn
xgboost, lightgbm, imbalanced-learn
tensorflow>=2.10
torch>=1.12
transformers>=4.25
nltk, matplotlib, seaborn
```

All dependencies are installed automatically in the notebook.

---

## 📧 Citation

If you use this code in your research, please cite appropriately.

---

**Happy Training! 🚀**
