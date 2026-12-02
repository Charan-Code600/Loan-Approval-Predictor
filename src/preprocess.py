

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.config import (
    CATEGORICAL_FEATURES,
    CREDIT_FEATURE,
    EXCLUDED_FROM_MODEL,
    ID_COLUMN,
    LOG_NUMERIC_FEATURES,
    PLAIN_NUMERIC_FEATURES,
    RANDOM_STATE,
    TARGET_COLUMN,
    TEST_SIZE,
)


def clean_data(df):
    df = df.copy()

    text_columns = df.select_dtypes(include="str").columns
    for column in text_columns:
        df[column] = df[column].str.strip()

    df[TARGET_COLUMN] = df[TARGET_COLUMN].map({"Y": 1, "N": 0})
    if df[TARGET_COLUMN].isna().any():
        raise ValueError("Loan_Status has values other than Y and N")

    df = df.drop(columns=[ID_COLUMN] + EXCLUDED_FROM_MODEL)
    return df


def split_data(df):
    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    return X_train, X_test, y_train, y_test


def describe_split(X_train, X_test, y_train, y_test):
    print("X_train:", X_train.shape, "X_test:", X_test.shape)
    print("Approved share in train:", round(y_train.mean(), 4))
    print("Approved share in test:", round(y_test.mean(), 4))
    print("Train rows:", len(y_train), "Approved:", int(y_train.sum()))
    print("Test rows:", len(y_test), "Approved:", int(y_test.sum()))


def build_preprocessor(drop_features=()):
    all_features = (
        LOG_NUMERIC_FEATURES + PLAIN_NUMERIC_FEATURES + CREDIT_FEATURE + CATEGORICAL_FEATURES
    )
    unknown = [c for c in drop_features if c not in all_features]
    if unknown:
        raise ValueError(f"Unknown features to drop: {unknown}")
    log_features = [c for c in LOG_NUMERIC_FEATURES if c not in drop_features]
    plain_features = [c for c in PLAIN_NUMERIC_FEATURES if c not in drop_features]
    credit_features = [c for c in CREDIT_FEATURE if c not in drop_features]
    categorical_features = [c for c in CATEGORICAL_FEATURES if c not in drop_features]

    log_numeric_pipeline = Pipeline(
        steps=[
            ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scaler", StandardScaler()),
        ]
    )
    plain_numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scaler", StandardScaler()),
        ]
    )
    credit_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent", add_indicator=True)),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("log_numeric", log_numeric_pipeline, log_features),
            ("plain_numeric", plain_numeric_pipeline, plain_features),
            ("credit", credit_pipeline, credit_features),
            ("categorical", categorical_pipeline, categorical_features),
        ]
    )


def show_preprocessed(preprocessor, X_train, X_test):
    X_train_ready = preprocessor.fit_transform(X_train)
    X_test_ready = preprocessor.transform(X_test)

    print("Train before:", X_train.shape, "after:", X_train_ready.shape)
    print("Test before:", X_test.shape, "after:", X_test_ready.shape)
    print("Missing values left in train:", int(np.isnan(X_train_ready).sum()))
    print("Missing values left in test:", int(np.isnan(X_test_ready).sum()))
    print("Feature names:")
    for name in preprocessor.get_feature_names_out():
        print("  ", name)
    return X_train_ready, X_test_ready

