# Credit Card Fraud Detection 信用卡盜刷偵測系統

Detect fraudulent credit card transactions on a highly imbalanced dataset (~0.58% fraud), comparing strategies for class imbalance (none, class weight, random undersampling, SMOTE, SMOTE + ensemble) across machine learning and deep learning models.

📄 Final report: [信用卡盜刷偵測系統_v3.pdf](信用卡盜刷偵測系統_v3.pdf)

## Dataset

The data is **not included** in this repo (files exceed GitHub's 100 MB limit). Download it from Kaggle:

**[Credit Card Transactions Fraud Detection Dataset (kartik2112/fraud-detection)](https://www.kaggle.com/datasets/kartik2112/fraud-detection)**

Place the CSVs like this:

```
data/
└── fraud_transaction/
    ├── fraudTrain.csv
    ├── fraudTest.csv
    └── fraudTrain_codebook.csv   # derived, see below
```

Or with the Kaggle CLI:

```bash
kaggle datasets download -d kartik2112/fraud-detection -p data/fraud_transaction --unzip
```

### `fraudTrain_codebook.csv`

`credit-card-fraud-analysis-and-modeling.ipynb` also reads `fraudTrain_codebook.csv`, a derived version of `fraudTrain.csv` with renamed columns and extra features. Generate it with:

```python
import pandas as pd

df = pd.read_csv('data/fraud_transaction/fraudTrain.csv')
df = df.rename(columns={'Unnamed: 0': 'index', 'trans_num': 'transaction_id'})
t = pd.to_datetime(df['trans_date_trans_time'])
df['age'] = 2024 - pd.to_datetime(df['dob']).dt.year   # age as of 2024
df['hour'] = t.dt.hour
df['day'] = t.dt.dayofweek                              # 0 = Monday
df['month'] = t.dt.month
df['quarter'] = t.dt.quarter
df.to_csv('data/fraud_transaction/fraudTrain_codebook.csv', index=False)
```

> Note: some notebooks compute `age` with `dt.date.today().year`, so the value shifts by a constant depending on the year you run them. This does not change relative ordering.

## Notebooks

| Notebook | Description |
|---|---|
| `credit-card-fraud-analysis-and-modeling.ipynb` | EDA and feature engineering |
| `ML_None.ipynb` | Baseline models, no imbalance handling |
| `ML_Weight.ipynb` | Class-weighted models |
| `ML_Resample_Random Undersampling.ipynb` | Random undersampling |
| `ML_Resample_SMOTE.ipynb` | SMOTE oversampling |
| `ML_Resample_SMOTE_ensemble.ipynb` | SMOTE + ensemble models |
| `fraud-detection-using-randomforest-smote-tuning.ipynb` | Random Forest + SMOTE + hyperparameter tuning |
| `Colab Notebooks/DL_None.ipynb` | Deep learning baseline |
| `Colab Notebooks/DL_Weight.ipynb` | Deep learning with class weights |
| `Colab Notebooks/DL_Resample.ipynb` | Deep learning with resampling |
| `Colab Notebooks/ML_hyperparameter_tuing.ipynb` | ML hyperparameter tuning |

## Setup

```bash
pip install -r requirements.txt
jupyter notebook
```

Run notebooks from their own folder (the default in Jupyter) so relative data paths resolve.
