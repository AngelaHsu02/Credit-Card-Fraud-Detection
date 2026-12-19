"""XGBoost + SMOTE with behaviour features built from each card's earlier transactions.

The decision threshold is chosen on the last 20% of the training data.
fraudTest.csv is only used for the final score.

Run from the repo root:  python experiments/behaviour_features.py
"""
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_curve
from xgboost import XGBClassifier

DATA = 'data/fraud_transaction'
train = pd.read_csv(f'{DATA}/fraudTrain.csv')
test = pd.read_csv(f'{DATA}/fraudTest.csv')
n = len(train)
df = pd.concat([train, test], ignore_index=True)
assert df.unix_time.is_monotonic_increasing

# single-transaction features
t = pd.to_datetime(df.trans_date_trans_time)
df['age'] = t.dt.year - pd.to_datetime(df.dob).dt.year
df['hour'], df['day'], df['month'] = t.dt.hour, t.dt.dayofweek, t.dt.month
base = df[['amt', 'zip', 'lat', 'long', 'city_pop', 'merch_lat', 'merch_long', 'age', 'hour', 'day', 'month']]
category = pd.get_dummies(df.category, prefix='category', drop_first=True)

# behaviour features: only the same card's EARLIER transactions, never the labels
df['u'] = pd.to_datetime(df.unix_time, unit='s')
s = df.sort_values(['cc_num', 'u'], kind='stable')
card = s.groupby('cc_num', sort=False)
h = pd.DataFrame(index=s.index)
h['secs_since_prev'] = card.u.diff().dt.total_seconds()
for w in ['1h', '24h', '7d']:
    r = s.set_index('u').groupby('cc_num', sort=False).amt.rolling(w, closed='left')
    h[f'cnt_{w}'] = np.nan_to_num(r.count().values)
    h[f'sum_{w}'] = np.nan_to_num(r.sum().values)
h['amt_vs_card_mean'] = s.amt / ((card.amt.cumsum() - s.amt) / card.cumcount().replace(0, np.nan))
cc = s.groupby(['cc_num', 'category'], sort=False)
h['amt_vs_category_mean'] = s.amt / ((cc.amt.cumsum() - s.amt) / cc.cumcount().replace(0, np.nan))
h['distance'] = np.hypot(s.lat - s.merch_lat, s.long - s.merch_long)
h = h.sort_index().fillna(-1)  # a card's first transaction has no history

X = pd.concat([base, category, h], axis=1).astype('float32').values
y = df.is_fraud.values
X_train, y_train, X_test, y_test = X[:n], y[:n], X[n:], y[n:]


def fit(X_fit, y_fit):
    X_res, y_res = SMOTE(random_state=5).fit_resample(X_fit, y_fit)
    model = XGBClassifier(n_estimators=400, max_depth=7, learning_rate=0.1, subsample=0.8,
                          colsample_bytree=0.8, tree_method='hist', n_jobs=4, random_state=5)
    return model.fit(X_res, y_res)


# choose the threshold on validation data (split by time)
cut = int(n * 0.8)
p_val = fit(X_train[:cut], y_train[:cut]).predict_proba(X_train[cut:])[:, 1]
precision, recall, thresholds = precision_recall_curve(y_train[cut:], p_val)
f1 = 2 * precision * recall / (precision + recall + 1e-12)
threshold = thresholds[np.argmax(f1[:-1])]

# retrain on all training data, then score the test set once
pred = fit(X_train, y_train).predict_proba(X_test)[:, 1] >= threshold
print('threshold', round(float(threshold), 3))
print(classification_report(y_test, pred, digits=3))
print(confusion_matrix(y_test, pred))
