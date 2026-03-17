import os
from fastapi import FastAPI
from prometheus_client import make_asgi_app, Counter, Histogram, Gauge
import numpy as np
import pandas as pd
from src.monitoring.drift_detector import detect_data_drift
from src.serving.schemas import SensorInput

app = FastAPI()

# 1. Ajouter l'endpoint /metrics pour Prometheus
metrics_app = make_asgi_app()
app.mount("/metrics", metrics_app)

# 2. Déclarer les métriques Prometheus
REQUEST_COUNT = Counter("api_requests_total", "Total number of requests", ["endpoint", "method", "status"])
LATENCY = Histogram("api_latency_seconds", "Latency of requests", ["endpoint"])

DRIFT_PSI = Gauge("model_feature_psi_value", "PSI value for a specific feature", ["feature"])
DRIFT_KS_PVALUE = Gauge("model_feature_ks_pvalue", "KS-test p-value for a specific feature", ["feature"])

# Charger les données de référence (train data)
# On suppose que ce script est lancé depuis la racine du projet
# ou que le chemin est relatif au script app.py
current_dir = os.path.dirname(__file__)
reference_data_path = os.path.join(current_dir, "..", "..", "data", "features", "train_FD001_featured.parquet")

REFERENCE_DATA = pd.read_parquet(reference_data_path)
# On ne garde que les features, pas la cible "rul"
FEATURE_NAMES = [col for col in REFERENCE_DATA.columns if col != 'rul']
REFERENCE_DATA = REFERENCE_DATA[FEATURE_NAMES]


# Stocker temporairement les requêtes entrantes pour calculer le drift sur un lot
current_batch = []
BATCH_SIZE = 100

@app.post("/predict")
async def predict(data: SensorInput):
    # Extraire les features de la requête
    features = [getattr(data, name) for name in FEATURE_NAMES]
    current_batch.append(features)

    # Calculer le drift tous les N appels
    if len(current_batch) >= BATCH_SIZE:
        current_data_df = pd.DataFrame(current_batch, columns=FEATURE_NAMES)
        
        # Lancer la détection de drift
        drift_results = detect_data_drift(REFERENCE_DATA, current_data_df)
        
        # Mettre à jour les métriques Prometheus
        for feature_name, metrics in drift_results["features"].items():
            if not np.isnan(metrics["psi"]):
                DRIFT_PSI.labels(feature=feature_name).set(metrics["psi"])
            
            if not np.isnan(metrics["p_value"]):
                DRIFT_KS_PVALUE.labels(feature=feature_name).set(metrics["p_value"])
        
        # Vider le batch
        current_batch.clear()

    # NOTE: Le code de prédiction du modèle n'est pas implémenté ici.
    # Il faudrait charger le modèle et l'appliquer sur `features`.
    return {"prediction": "dummy_RUL_value"}