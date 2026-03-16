"""Ingestion et validation du dataset NASA C-MAPSS. TODO: Completez toutes les fonctions."""
import hashlib, json
from pathlib import Path
import numpy as np, pandas as pd
from src.config import COLUMN_NAMES, RAW_DIR, FEATURE_DIR, RUL_CLIP, DROP_SENSORS

def compute_file_checksum(filepath: Path) -> str:
    return hashlib.md5(filepath.read_bytes()).hexdigest()

def load_raw_file(filepath: Path) -> pd.DataFrame:
    """TODO: Lire le fichier (sep=espaces, pas de header), garder 26 colonnes, renommer avec COLUMN_NAMES, caster unit_id et cycle en int."""
    # Lecture du fichier CSV avec separateur espace multiple (\s+)
    df = pd.read_csv(filepath, sep=r"\s+", header=None, names=COLUMN_NAMES)
    
    # Casting explicite (bien que read_csv le fasse souvent automatiquement)
    df['unit_id'] = df['unit_id'].astype(int)
    df['cycle'] = df['cycle'].astype(int)
    return df

def add_rul(df: pd.DataFrame, clip: int = RUL_CLIP) -> pd.DataFrame:
    """TODO: Pour chaque moteur, RUL = max_cycle - cycle. Clipper a 125."""
    # On calcule le cycle maximum pour chaque unite
    max_cycles = df.groupby('unit_id')['cycle'].max().rename('max_cycle')
    
    # On fusionne pour avoir max_cycle sur chaque ligne
    df = df.merge(max_cycles, on='unit_id', how='left')
    
    # Calcul de la RUL
    df['rul'] = df['max_cycle'] - df['cycle']
    
    # Clipping (limiter la RUL max pour faciliter l'apprentissage)
    if clip is not None:
        df['rul'] = df['rul'].clip(upper=clip)
        
    # Nettoyage de la colonne temporaire
    df = df.drop(columns=['max_cycle'])
    return df

def validate_dataframe(df: pd.DataFrame) -> dict:
    """TODO: Verifier n_rows, n_units, missing_pct, duplicate_rows, cycles_monotonic, sensors zero variance."""
    report = {
        "n_rows": len(df),
        "n_units": df['unit_id'].nunique(),
        "missing_values": int(df.isnull().sum().sum()),
        "duplicates": int(df.duplicated().sum()),
        "columns": list(df.columns)
    }
    return report

def drop_low_variance_sensors(df: pd.DataFrame) -> pd.DataFrame:
    """TODO: Supprimer les colonnes listees dans DROP_SENSORS."""
    return df.drop(columns=[c for c in DROP_SENSORS if c in df.columns], errors='ignore')

def ingest_fd001():
    """TODO: Pipeline complet : charger, ajouter RUL, valider, sauver Parquet + manifest."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    FEATURE_DIR.mkdir(parents=True, exist_ok=True)
    
    raw_path = RAW_DIR / "train_FD001.txt"
    if not raw_path.exists():
        print(f"Erreur: Le fichier {raw_path} n'existe pas. Lancez d'abord 'python data/download_data.py'.")
        return

    print(f"Chargement de {raw_path}...")
    df = load_raw_file(raw_path)
    
    print("Calcul de la RUL...")
    df = add_rul(df)
    
    print(f"Suppression des capteurs inutiles: {DROP_SENSORS}...")
    df = drop_low_variance_sensors(df)
    
    print("Validation des donnees...")
    report = validate_dataframe(df)
    print(f"Rapport de validation: {json.dumps(report, indent=2)}")
    
    # Sauvegarde
    output_path = FEATURE_DIR / "train_fd001.parquet"
    manifest_path = FEATURE_DIR / "ingestion_manifest.json"
    
    df.to_parquet(output_path)
    with open(manifest_path, "w") as f:
        json.dump(report, f, indent=2)
        
    print(f"Ingestion terminee. Donnees sauvegardees dans {output_path}")

def main():
    print("Ingestion NASA C-MAPSS FD001")
    ingest_fd001()

if __name__ == "__main__":
    main()
