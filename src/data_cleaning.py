"""Phase 1 cleaning steps""" 
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer

SENTINEL = 365243


def load_data(data_dir):
    """Load train and test CSV files and print their shapes."""
    train = pd.read_csv(f'{data_dir}/application_train.csv')
    test = pd.read_csv(f'{data_dir}/application_test.csv')
    print('train shape:', train.shape, '| test shape:', test.shape)
    return train, test


def drop_high_missing(train, test, threshold=60):
    """Drop columns with more than `threshold` % missing (decided on train)."""
    missing_pct = train.isna().mean() * 100
    drop_cols = missing_pct[missing_pct > threshold].index.tolist()
    return train.drop(columns=drop_cols), test.drop(columns=drop_cols), drop_cols


def fix_anomalies(df):
    """Row-wise fixes (nothing is learned, so no leakage):
    1) DAYS_EMPLOYED_ANOM flag + sentinel -> NaN, 2) XNA -> NaN, 3) Y/N -> 1/0."""
    df = df.copy()
    is_anom = df['DAYS_EMPLOYED'] == SENTINEL
    df['DAYS_EMPLOYED_ANOM'] = is_anom.astype(int)
    df['DAYS_EMPLOYED'] = np.where(is_anom, np.nan, df['DAYS_EMPLOYED'])
    df = df.replace('XNA', np.nan)
    for col in ['FLAG_OWN_CAR', 'FLAG_OWN_REALTY']:
        df[col] = df[col].map({'Y': 1, 'N': 0})
    if 'TARGET' in df.columns:
        df['TARGET'] = df['TARGET'].astype(int)
    return df


def add_missing_flags(X_train, X_test, min_missing=0.10):
    """Binary flag for columns with >= 10% missing in train; same missing pattern = one flag."""
    flag_cols = [c for c in X_train.columns if X_train[c].isna().mean() >= min_missing]
    seen, keep = {}, {}
    for c in flag_cols:
        key = X_train[c].isna().values.tobytes()
        if key not in seen:
            seen[key] = c
            keep[c + '_MISSING'] = c
    for flag_name, source in keep.items():
        for d in (X_train, X_test):
            d[flag_name] = d[source].isna().astype(int)
    return X_train, X_test, keep


def impute(X_train, X_test):
    """(fit) Median for numbers, most frequent for text. Fitted on train only, test only transformed."""
    num_cols = X_train.select_dtypes('number').columns.tolist()
    cat_cols = X_train.select_dtypes(exclude='number').columns.tolist()
    num_imp = SimpleImputer(strategy='median')
    cat_imp = SimpleImputer(strategy='most_frequent')
    X_train[num_cols] = num_imp.fit_transform(X_train[num_cols])
    X_test[num_cols] = num_imp.transform(X_test[num_cols])
    X_train[cat_cols] = cat_imp.fit_transform(X_train[cat_cols])
    X_test[cat_cols] = cat_imp.transform(X_test[cat_cols])
    return X_train, X_test