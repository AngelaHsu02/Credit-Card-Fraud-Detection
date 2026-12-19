# Credit Card Fraud Detection 信用卡盜刷偵測系統

Find the 0.58% of card transactions that are fraud. Built with scikit-learn, XGBoost, imbalanced-learn and TensorFlow.

## What it does

Trains machine learning and deep learning models on about 1.3 million simulated transactions, tests them on another 555,719, and compares ways of handling the class imbalance:

- **None**: train on the data as it is.
- **Class weight**: penalize missed fraud more heavily.
- **Random undersampling**: drop normal transactions until the classes match.
- **SMOTE**: synthesize new fraud samples until the classes match.
- **Ensemble**: combine Random Forest and XGBoost on top of SMOTE.

```mermaid
graph LR
    A[fraudTrain.csv] --> B[EDA and features]
    B --> C{handle imbalance}
    C --> D[none]
    C --> E[class weight]
    C --> F[undersampling]
    C --> G[SMOTE]
    D --> H[models]
    E --> H
    F --> H
    G --> H
    H --> I[evaluate on fraudTest.csv]
```

## Results

Scores for the **fraud class only**, on the test set.

| Model | Imbalance handling | Precision | Recall | F1 |
|---|---|---|---|---|
| XGBoost + behaviour features | SMOTE | 0.96 | 0.91 | **0.93** |
| Random Forest + XGBoost (soft voting) | SMOTE | 0.83 | 0.79 | 0.81 |
| Random Forest | None | 0.95 | 0.69 | 0.80 |
| XGBoost | None | 0.92 | 0.70 | 0.80 |
| Random Forest | Class weight | 0.95 | 0.68 | 0.80 |
| Random Forest | SMOTE | 0.88 | 0.72 | 0.79 |
| XGBoost | SMOTE | 0.76 | 0.80 | 0.78 |
| XGBoost | Class weight | 0.41 | 0.89 | 0.56 |
| XGBoost | Undersampling | 0.15 | 0.97 | 0.26 |

- Behaviour features (below) give the biggest gain. Averaged over both classes (macro average), that model scores precision 0.98, recall 0.95 and F1 0.97.
- Resampling and weighting mostly trade precision for recall. For tree models they barely move F1.
- Undersampling catches the most fraud, but most of its alerts are false.

## What the data says

- Fraud amounts are much larger: a median of about $397, against $47 for normal transactions.
- Fraud clusters between 22:00 and 03:00.
- Online shopping and in-store grocery are the categories hit most.

## Behaviour features

[`experiments/behaviour_features.py`](experiments/behaviour_features.py) adds features built only from the same card's earlier transactions:

- Time since the previous transaction
- Number and total amount of transactions in the past 1 hour, 24 hours and 7 days
- This amount as a multiple of the card's past average, overall and in the same category
- Distance between the cardholder and the merchant

The decision threshold is chosen on the last 20% of the training data, and the test set is used only for the final score.

## Limitations and next steps

- The EDA looks at one transaction at a time. It should be extended to compare behaviour between fraud and normal transactions.
- Which behaviour features matter most has not been tested.
- The data is simulated, and each result comes from a single random seed.

## Data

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

## Usage

```bash
pip install -r requirements.txt
jupyter notebook
```

Open a notebook and run it from its own folder, so the relative data paths resolve.

To reproduce the behaviour-feature result, run this from the repo root:

```bash
python experiments/behaviour_features.py
```

## Structure

```text
.
├── credit-card-fraud-analysis-and-modeling.ipynb          # EDA and features
├── ML_None.ipynb                                          # baseline
├── ML_Weight.ipynb                                        # class weight
├── ML_Resample_Random Undersampling.ipynb
├── ML_Resample_SMOTE.ipynb
├── ML_Resample_SMOTE_ensemble.ipynb                       # voting and stacking
├── fraud-detection-using-randomforest-smote-tuning.ipynb  # tuning
├── experiments/behaviour_features.py                      # behaviour features
├── Colab Notebooks/                                       # deep learning, tuning
├── data/fraud_transaction/                                # put the CSVs here
└── 信用卡盜刷偵測系統_v3.pdf                              # slides
```
