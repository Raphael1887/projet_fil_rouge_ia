"""Feature engineering. TODO: Completez toutes les fonctions."""
import joblib
import numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler
from src.config import FEATURE_DIR, ROLLING_WINDOWS, SEQUENCE_LENGTH

def add_rolling_features(df, windows=None):
    """TODO: Rolling mean et std par capteur, par unit_id, pour chaque fenetre."""
    if windows is None:
        windows = ROLLING_WINDOWS
    
    sensor_cols = [c for c in df.columns if c.startswith("sensor_")]
    df_out = df.copy()
    
    # On s'assure que les donnees sont triees pour le rolling
    df_out = df_out.sort_values(['unit_id', 'cycle'])
    
    for w in windows:
        # On groupe par unit_id pour ne pas melanger les donnees de differents moteurs
        grouped = df_out.groupby('unit_id')[sensor_cols]
        
        # Moyenne glissante
        # min_periods=1 permet d'avoir des valeurs des le debut
        rolling_mean = grouped.rolling(window=w, min_periods=1).mean().droplevel(0)
        rolling_mean.columns = [f"{c}_mean_{w}" for c in sensor_cols]
        
        # Ecart-type glissant
        rolling_std = grouped.rolling(window=w, min_periods=1).std().fillna(0).droplevel(0)
        rolling_std.columns = [f"{c}_std_{w}" for c in sensor_cols]
        
        df_out = df_out.join(rolling_mean).join(rolling_std)
        
    return df_out

def add_delta_features(df):
    """TODO: diff() par capteur, par unit_id. Remplir NaN avec 0."""
    sensor_cols = [c for c in df.columns if c.startswith("sensor_")]
    
    # Calcul des differences par rapport au cycle precedent
    delta = df.groupby('unit_id')[sensor_cols].diff().fillna(0)
    delta.columns = [f"{c}_delta" for c in sensor_cols]
    
    return pd.concat([df, delta], axis=1)

def normalize_features(df, scaler=None, fit=True):
    """TODO: StandardScaler sur les features (exclure unit_id, cycle, rul). fit=True pour train."""
    # On exclut les colonnes meta-donnees et la cible
    exclude_cols = ['unit_id', 'cycle', 'rul']
    feature_cols = [c for c in df.columns if c not in exclude_cols]
    
    if scaler is None:
        scaler = StandardScaler()
        
    if fit:
        df[feature_cols] = scaler.fit_transform(df[feature_cols])
    else:
        df[feature_cols] = scaler.transform(df[feature_cols])
        
    return df, scaler

def create_sequences(data, targets, seq_len=SEQUENCE_LENGTH):
    """TODO: Creer des sequences (n_seq, seq_len, n_features) et targets (n_seq,)."""
    X, y = [], []
    for i in range(len(data) - seq_len + 1):
        X.append(data[i : i + seq_len])
        y.append(targets[i + seq_len - 1])
    return np.array(X), np.array(y)

def create_sequences_by_unit(df, feature_cols, seq_len=SEQUENCE_LENGTH):
    """TODO: Creer des sequences par unite moteur pour eviter le melange."""
    X_list, y_list = [], []
    
    for _, group in df.groupby('unit_id'):
        if len(group) < seq_len:
            continue
        
        data = group[feature_cols].values
        targets = group['rul'].values
        
        X_unit, y_unit = create_sequences(data, targets, seq_len)
        X_list.append(X_unit)
        y_list.append(y_unit)
        
    if not X_list:
        return np.array([]), np.array([])
        
    return np.concatenate(X_list), np.concatenate(y_list)

def build_features(save=True):
    """TODO: Charger Parquet, rolling, delta, normaliser, sauver."""
    input_path = FEATURE_DIR / "train_fd001.parquet"
    if not input_path.exists():
        print(f"Erreur: {input_path} introuvable.")
        return

    print("Chargement des donnees...")
    df = pd.read_parquet(input_path)
    
    print("Ajout features Rolling...")
    df = add_rolling_features(df)
    
    print("Ajout features Delta...")
    df = add_delta_features(df)
    
    print("Normalisation...")
    df, scaler = normalize_features(df, fit=True)
    
    if save:
        out_path = FEATURE_DIR / "train_fd001_featured.parquet"
        scaler_path = FEATURE_DIR / "scaler.joblib"
        
        print(f"Sauvegarde dans {out_path}...")
        df.to_parquet(out_path)
        joblib.dump(scaler, scaler_path)
        
    print("Feature engineering termine.")

def main():
    build_features()

if __name__ == "__main__":
    main()
