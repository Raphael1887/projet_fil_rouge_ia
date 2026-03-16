"""Benchmark complet. TODO: Completez."""
import pandas as pd
from src.config import DATA_DIR
from src.training.train import train

BENCHMARK_MODELS = ["random_forest", "xgboost", "lightgbm", "lstm", "cnn1d"]

def run_benchmark():
    """TODO: Boucler sur les modeles, collecter metriques, sauver CSV."""
    results = []
    print(f"Lancement du benchmark sur : {BENCHMARK_MODELS}")
    
    for model_name in BENCHMARK_MODELS:
        print(f"\n--- Benchmarking {model_name} ---")
        try:
            metrics = train(model_name)
            metrics["model"] = model_name
            results.append(metrics)
        except Exception as e:
            print(f"Erreur lors de l'entrainement de {model_name}: {e}")
            
    if results:
        df = pd.DataFrame(results)
        output_path = DATA_DIR / "benchmark_results.csv"
        df.to_csv(output_path, index=False)
        print(f"\nBenchmark termine. Resultats sauvegardes dans {output_path}")
        print(df.to_string())

if __name__ == "__main__":
    run_benchmark()
