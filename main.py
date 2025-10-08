# main.py
import os
import pandas as pd
import numpy as np
from models.autoencoder import build_autoencoder  # Make sure this file exists

# --- Suppress TensorFlow info messages ---
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import tensorflow as tf

# --- File paths ---
complete_dataset_file = "data/hypothyroid.csv"  # Place your full dataset here
incomplete_dataset_file = "hypothyroid_incomplete.xlsx"  # will be generated automatically
imputed_file = "hypothyroid_imputed.xlsx"  # will be generated automatically

# --- Check if complete dataset exists ---
if not os.path.exists(complete_dataset_file):
    raise FileNotFoundError(f"Complete dataset not found: {complete_dataset_file}")

# --- Load complete dataset ---
df_complete = pd.read_csv(complete_dataset_file)

# --- Generate incomplete dataset (~10% missing values) automatically ---
np.random.seed(42)
mask_missing = np.random.rand(*df_complete.shape) < 0.1
df_incomplete = df_complete.copy()
df_incomplete[mask_missing] = np.nan

# Save incomplete dataset automatically
df_incomplete.to_excel(incomplete_dataset_file, index=False)
print(f"Incomplete dataset generated and saved to '{incomplete_dataset_file}'")

# --- Save mask for missing values ---
mask = df_incomplete.isna()

# --- Convert non-numeric/object columns to numeric codes ---
for col in df_incomplete.columns:
    if df_incomplete[col].dtype == 'object':
        df_incomplete[col] = pd.Categorical(df_incomplete[col]).codes

# --- Fill missing values temporarily with 0 for training ---
data_filled = df_incomplete.fillna(0).values.astype(np.float32)

# --- Build autoencoder ---
input_dim = data_filled.shape[1]
autoencoder = build_autoencoder(input_dim)

# --- Train autoencoder ---
autoencoder.fit(
    data_filled, data_filled,
    epochs=50,
    batch_size=32,
    validation_split=0.2,
    verbose=1
)

# --- Predict / Impute missing values ---
predicted = autoencoder.predict(data_filled)

# --- Convert predictions to DataFrame and replace missing values ---
predicted_df = pd.DataFrame(predicted, columns=df_incomplete.columns, index=df_incomplete.index)
df_imputed = df_incomplete.copy()
df_imputed[mask] = predicted_df[mask]

# --- Save imputed dataset automatically ---
df_imputed.to_excel(imputed_file, index=False)
print(f"Imputation complete! Imputed dataset saved to '{imputed_file}'")
