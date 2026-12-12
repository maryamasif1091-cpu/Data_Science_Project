""" feature engineering, log transform, frequency encoding and the ColumnTransformer."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NEW_FEATURES = ['CREDIT_INCOME_RATIO', 'ANNUITY_INCOME_RATIO', 'CREDIT_TERM', 'CREDIT_GOODS_RATIO',
                'INCOME_PER_PERSON', 'EXT_SOURCE_MEAN', 'EMPLOYED_TO_AGE_RATIO',
                'AGE_YEARS', 'EMPLOYED_YEARS', 'ID_PUBLISH_YEARS']
SKEW_COLS = ['AMT_INCOME_TOTAL', 'AMT_CREDIT', 'AMT_ANNUITY', 'AMT_GOODS_PRICE']
OLD_DAY_COLS = ['DAYS_BIRTH', 'DAYS_EMPLOYED', 'DAYS_ID_PUBLISH']


def add_features(df):
    """Row-wise features (no fitting). Call BEFORE log_transform, so ratios use the real amounts."""
    df = df.copy()
    df['CREDIT_INCOME_RATIO'] = df['AMT_CREDIT'] / df['AMT_INCOME_TOTAL']
    df['ANNUITY_INCOME_RATIO'] = df['AMT_ANNUITY'] / df['AMT_INCOME_TOTAL']
    df['CREDIT_TERM'] = df['AMT_ANNUITY'] / df['AMT_CREDIT']
    df['CREDIT_GOODS_RATIO'] = df['AMT_CREDIT'] / df['AMT_GOODS_PRICE']
    df['INCOME_PER_PERSON'] = df['AMT_INCOME_TOTAL'] / df['CNT_FAM_MEMBERS'].clip(lower=1)
    df['EXT_SOURCE_MEAN'] = df[['EXT_SOURCE_1', 'EXT_SOURCE_2', 'EXT_SOURCE_3']].mean(axis=1)
    df['AGE_YEARS'] = -df['DAYS_BIRTH'] / 365
    df['EMPLOYED_YEARS'] = -df['DAYS_EMPLOYED'] / 365
    df['ID_PUBLISH_YEARS'] = -df['DAYS_ID_PUBLISH'] / 365
    df['EMPLOYED_TO_AGE_RATIO'] = df['EMPLOYED_YEARS'] / df['AGE_YEARS']
    return df.drop(columns=OLD_DAY_COLS)


def log_transform(df):
    """log1p on the skewed money columns (works for zero values too)."""
    df = df.copy()
    df[SKEW_COLS] = np.log1p(df[SKEW_COLS])
    return df


def frequency_encode(X_train, X_test, col='ORGANIZATION_TYPE'):
    """(fit) Replace each group by its count in TRAIN; unseen groups get 0. Original column is dropped."""
    counts = X_train[col].value_counts()
    for d in (X_train, X_test):
        d['ORGANIZATION_FREQ'] = d[col].map(counts).fillna(0)
    return X_train.drop(columns=col), X_test.drop(columns=col)


def build_preprocessor(X_train):
    """ColumnTransformer: StandardScaler for numbers, One-Hot for text. Call .fit_transform on train only."""
    num_features = X_train.select_dtypes('number').columns.tolist()
    cat_features = X_train.select_dtypes(exclude='number').columns.tolist()
    pre = ColumnTransformer([
        ('num', StandardScaler(), num_features),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat_features)],
        verbose_feature_names_out=False)
    return pre, num_features, cat_features