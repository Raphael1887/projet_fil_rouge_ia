"""Pipeline entrainement MLflow complet et optimisé."""
import argparse
import time
import mlflow
import mlflow.sklearn
import mlflow.tensorflow
import numpy as np
import pandas as pd
from src.config import MLFLOW_TRACKING_URI, EXPERIMENT_NAME, SEQUENCE_LENGTH
from src.models.factory import get_model, list_models
from src.models.baseline import load_featured_data, prepare_tabular_data, compute_metrics
from src.models.deep_learning import get_dl_callbacks
from src.data.features import create_sequences_by_unit

DL_MODELS = {"lstm", "cnn1d"}

# Protection RAM : On limite le nombre de moteurs pour le Deep Learning
# Si ton PC plante encore ("Killed"), baisse ce chiffre à 15 ou 10.
MAX_UNITS_DL = 30 

def train_tabular(model_name, **kw):
    """Entrainement des modèles classiques (Random Forest, XGBoost, etc.)."""
    # Configuration MLflow
    if MLFLOW_TRACKING_URI:
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    
    mlflow.set_experiment(EXPERIMENT_NAME)
    
    with mlflow.start_run(run_name=f"train_{model_name}"):
        print(f"--- [Tabular] Entrainement de {model_name} ---")
        
        # 1. Chargement
        print("Chargement des donnees...")
        df = load_featured_data()
        
        # 2. Préparation
        X_train, X_val, y_train, y_val = prepare_tabular_data(df)
        
        # 3. Entrainement
        print(f"Fit du modele {model_name}...")
        model = get_model(model_name, **kw)
        
        start_time = time.time()
        model.fit(X_train, y_train)
        training_time = time.time() - start_time
        
        # 4. Evaluation
        print("Evaluation...")
        start_pred = time.time()
        y_pred = model.predict(X_val)
        prediction_time = time.time() - start_pred
        
        metrics = compute_metrics(y_val, y_pred)
        metrics["training_time"] = training_time
        metrics["prediction_latency"] = prediction_time / len(X_val)
        
        print(f"Metrics: {metrics}")
        
        # 5. Logging MLflow
        mlflow.log_params(model.get_params())
        mlflow.log_metrics(metrics)
        
        # On loggue le modèle avec une signature (optionnel mais recommandé)
        signature = mlflow.models.infer_signature(X_train.head(), model.predict(X_train.head()))
        mlflow.sklearn.log_model(
            model, 
            artifact_path="model",
            signature=signature,
            input_example=X_train.head()
        )
        
        print(f"✅ Modele {model_name} sauvegarde dans MLflow.")
        return metrics

def train_deep_learning(model_name, **kw):
    """Entrainement des modèles Deep Learning (LSTM, CNN) avec protection RAM."""
    if MLFLOW_TRACKING_URI:
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        
    mlflow.set_experiment(EXPERIMENT_NAME)
    
    # Activation de l'autologging Tensorflow/Keras
    mlflow.tensorflow.autolog()
    
    with mlflow.start_run(run_name=f"train_{model_name}"):
        print(f"--- [Deep Learning] Entrainement de {model_name} ---")
        
        # 1. Chargement
        print("Chargement des donnees...")
        df = load_featured_data()
        
        # 2. Sécurisation RAM : Réduction du dataset
        units = df['unit_id'].unique()
        if len(units) > MAX_UNITS_DL:
            print(f"⚠️  ATTENTION : Limitation à {MAX_UNITS_DL} unités (sur {len(units)}) pour éviter le crash RAM.")
            selected_units = units[:MAX_UNITS_DL]
            df = df[df['unit_id'].isin(selected_units)].copy()
        
        # Identification des features (tout sauf meta-donnees)
        feature_cols = [c for c in df.columns if c not in ['unit_id', 'cycle', 'rul']]
        n_features = len(feature_cols)
        
        # 3. Split Train/Val par 'unit_id' (sur le dataset réduit)
        current_units = df['unit_id'].unique()
        np.random.seed(42)
        # On prend 80% des unités restantes pour l'entrainement
        train_units = np.random.choice(current_units, size=int(0.8 * len(current_units)), replace=False)
        
        train_df = df[df['unit_id'].isin(train_units)]
        val_df = df[~df['unit_id'].isin(train_units)]
        
        print("Creation des sequences (cela peut prendre un moment)...")
        X_train, y_train = create_sequences_by_unit(train_df, feature_cols, SEQUENCE_LENGTH)
        X_val, y_val = create_sequences_by_unit(val_df, feature_cols, SEQUENCE_LENGTH)
        
        print(f"Train shape: {X_train.shape}, Val shape: {X_val.shape}")
        
        # 4. Construction et Entrainement
        print(f"Construction du modele {model_name}...")
        model = get_model(model_name, n_features=n_features, seq_len=SEQUENCE_LENGTH, **kw)
        
        print("Lancement du fit...")
        start_time = time.time()
        
        history = model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=20,  # Réduit à 20 pour le benchmark rapide (suffisant pour tester)
            batch_size=32,
            callbacks=get_dl_callbacks(),
            verbose=1
        )
        training_time = time.time() - start_time
        
        # 5. Evaluation Manuelle (pour avoir les mêmes métriques dans le CSV)
        print("Evaluation finale...")
        start_pred = time.time()
        y_pred = model.predict(X_val).flatten()
        prediction_time = time.time() - start_pred
        
        metrics = compute_metrics(y_val, y_pred)
        metrics["training_time"] = training_time
        metrics["prediction_latency"] = prediction_time / len(X_val)
        
        # On loggue manuellement ces métriques calculées pour être sûr de les avoir
        mlflow.log_metrics(metrics)
        
        print(f"Metrics: {metrics}")
        print(f"✅ Modele {model_name} sauvegarde dans MLflow (via autolog).")
        return metrics

def train(model_name, **kw):
    """Fonction principale dispatch."""
    if model_name in DL_MODELS:
        return train_deep_learning(model_name, **kw)
    else:
        return train_tabular(model_name, **kw)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="xgboost", choices=list_models())
    args = parser.parse_args()
    train(args.model)

if __name__ == "__main__":
    main()