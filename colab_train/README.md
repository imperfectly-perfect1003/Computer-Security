# SMS Phishing Detection - Colab Training

## 📁 Folder Structure

```
colab_train/
├── data/
│   └── complete_dataset.csv     ← Put your CSV here
├── preprocessing.py              ← Text cleaning module
├── feature_extraction.py         ← TF-IDF, SMOTE, sequences
├── classical_models.py           ← LR, SVM, RF, XGBoost
├── deep_models.py                ← BiLSTM model
├── stacking_ensemble.py          ← Stacking classifier
├── train_colab.py                ← Python training script
├── SMS_Phishing_Detection_Training.ipynb  ← Jupyter notebook
└── README.md                     ← This file
```

## 🚀 How to Use

### Option 1: Using the Jupyter Notebook (Recommended)

1. **Upload to Google Drive:**
   - Upload the entire `colab_train` folder to your Google Drive

2. **Open in Colab:**
   - Go to [Google Colab](https://colab.research.google.com/)
   - File → Open notebook → Google Drive
   - Navigate to `colab_train/SMS_Phishing_Detection_Training.ipynb`

3. **Update the path:**
   - In the second cell, update the path to match your Drive location:
   ```python
   os.chdir('/content/drive/MyDrive/colab_train')
   ```

4. **Run all cells:**
   - Runtime → Run all
   - Or run cells one by one (Shift+Enter)

### Option 2: Using the Python Script

1. **Upload to Google Drive:**
   - Upload the entire `colab_train` folder to your Google Drive

2. **In a Colab notebook, run:**
   ```python
   from google.colab import drive
   drive.mount('/content/drive')
   
   %cd /content/drive/MyDrive/colab_train
   !python train_colab.py
   ```

## 📊 Output Files

After training, you'll get:

### Models (in `models/` folder):
- `models/classical/` - Logistic Regression, SVM, Random Forest, XGBoost
- `models/deep/bilstm_final.keras` - BiLSTM model
- `models/stacking/` - Stacking ensemble
- `models/feature_extractor.pkl` - TF-IDF vectorizer

### Results (in `results/` folder):
- `preprocessed_data.csv` - Cleaned dataset
- `final_model_comparison.csv` - All model metrics
- `message_statistics.csv` - Dataset statistics
- `training_report.txt` - Summary report

### Plots (in `results/plots/` folder):
- `class_distribution.png` - Class balance visualization
- `message_length_analysis.png` - Text length distributions
- `classical_models_comparison.png` - Model performance comparison
- `classical_confusion_matrices.png` - Confusion matrices
- `lstm_training_history.png` - Training curves
- `lstm_confusion_matrix.png` - LSTM results
- `stacking_confusion_matrix.png` - Ensemble results
- `final_comparison.png` - Final comparison chart

## ⚠️ Important Notes

1. **CSV Format:** Make sure your `complete_dataset.csv` has:
   - Column 1: Text messages (named `Message` or `text`)
   - Column 2: Labels (named `Type` or `label`) - values: `ham`/`spam`

2. **GPU:** Enable GPU for faster training:
   - Runtime → Change runtime type → GPU

3. **Time:** Full training takes ~15-30 minutes depending on GPU

## 📋 Requirements

Automatically installed in Colab:
- tensorflow
- xgboost
- imbalanced-learn
- nltk
- scikit-learn
- pandas, numpy, matplotlib, seaborn
