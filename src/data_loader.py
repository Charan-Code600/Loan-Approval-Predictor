

import pandas as pd

from src.config import DATA_FILE, EXPECTED_COLUMNS


def load_data():
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Data file not found: {DATA_FILE}")
    return pd.read_csv(DATA_FILE)


def check_columns(df):
    missing = [col for col in EXPECTED_COLUMNS if col not in df.columns]
    unexpected = [col for col in df.columns if col not in EXPECTED_COLUMNS]
    if missing or unexpected:
        raise ValueError(
            f"Column mismatch. Missing: {missing}. Unexpected: {unexpected}"
        )

