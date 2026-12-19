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
| Random Forest + XGBoost (soft voting) | SMOTE | 0.83 | 0.79 | **0.81** |
| Random Forest | None | 0.95 | 0.69 | 0.80 |
| XGBoost | None | 0.92 | 0.70 | 0.80 |
| Random Forest | Class weight | 0.95 | 0.68 | 0.80 |
| Random Forest | SMOTE | 0.88 | 0.72 | 0.79 |
| XGBoost | SMOTE | 0.76 | 0.80 | 0.78 |
| XGBoost | Class weight | 0.41 | 0.89 | 0.56 |
| XGBoost | Undersampling | 0.15 | 0.97 | 0.26 |

- Resampling and weighting mostly trade precision for recall. For tree models they barely move F1.
- Undersampling catches the most fraud, but most of its alerts are false.

> **About the report:** [the slides](信用卡盜刷偵測系統_v3.pdf) give 98% recall for the final ensemble. That model was fitted on the test labels and scored on the same rows (`ML_Resample_SMOTE.ipynb`), so it is not a valid test result and is left out here. The F1 of 0.90 in the slides is the average over both classes.

## What the data says

- Fraud amounts are much larger: a median of about $397, against $47 for normal transactions.
- Fraud clusters between 22:00 and 03:00.
- Online shopping and in-store grocery are the categories hit most.

## Limitations and next steps

The EDA and the models look at one transaction at a time (amount, time, category, location, age, gender). They do not look at what the same card did before or after it.

Next step: analyze behaviour features built from the card's earlier transactions, and add them to the models.

- Time since the previous transaction
- Number and total amount of transactions in the past 24 hours
- This amount as a multiple of the card's past average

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
├── Colab Notebooks/                                       # deep learning, tuning
├── data/fraud_transaction/                                # put the CSVs here
└── 信用卡盜刷偵測系統_v3.pdf                              # slides
```
