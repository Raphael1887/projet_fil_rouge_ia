"""Utilitaires modeles tabulaires. TODO: Completez."""
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from src.config import FEATURE_DIR, RANDOM_SEED, TEST_SIZE

def prepare_tabular_data(df):
    """TODO: Separer features/target, split train/val."""
    # On retire les colonnes qui ne sont pas des features
    X = df.drop(columns=['unit_id', 'cycle', 'rul'], errors='ignore')
    y = df['rul']
    
    return train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_SEED)

def compute_metrics(y_true, y_pred):
    """TODO: Calculer mae, rmse, r2, smape."""
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    
    # SMAPE (Symmetric Mean Absolute Percentage Error)
    denominator = (np.abs(y_true) + np.abs(y_pred)) / 2.0
    diff = np.abs(y_true - y_pred) / denominator
    diff[denominator == 0] = 0.0  # Gestion division par zero
    smape = np.mean(diff) * 100
    
    return {"mae": mae, "rmse": rmse, "r2": r2, "smape": smape}

def load_featured_data():
    path = FEATURE_DIR / "train_fd001_featured.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} non trouve. Lancez make data.")
    return pd.read_parquet(path)
