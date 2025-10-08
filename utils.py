# utils.py
import pandas as pd
import numpy as np

def introduce_missingness(df, frac=0.1, exclude_cols=None, random_state=42):
    """Randomly introduce missing values in the dataset."""
    np.random.seed(random_state)
    df_incomplete = df.copy()
    cols = [c for c in df.columns if exclude_cols is None or c not in exclude_cols]
    for col in cols:
        missing_indices = df_incomplete.sample(frac=frac).index
        df_incomplete.loc[missing_indices, col] = np.nan
    return df_incomplete
