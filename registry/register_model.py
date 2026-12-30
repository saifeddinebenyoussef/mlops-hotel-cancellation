"""Partie 4 : enregistre le meilleur run dans le registry et pose l'alias."""
import sys
from pathlib import Path

import mlflow
from mlflow import MlflowClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
from mlflow_config import EXPERIMENT, setup_mlflow  # noqa: E402

MODEL_NAME = "hotel-cancellation"
ALIAS = "champion"


def main():
    setup_mlflow()
    # Uniquement les runs sur les données complètes, marqués comme meilleurs.
    runs = mlflow.search_runs(
        experiment_names=[EXPERIMENT],
        filter_string="tags.best_model = 'true' and params.data = 'complet'",
        order_by=["metrics.val_f1 DESC", "attributes.start_time DESC"])
    if runs.empty:
        sys.exit("Aucun run : lancez d'abord python training/train_mlflow.py")

    run_id = runs.iloc[0]["run_id"]
    version = mlflow.register_model(f"runs:/{run_id}/model", MODEL_NAME).version
    MlflowClient().set_registered_model_alias(MODEL_NAME, ALIAS, version)
    print(f"{MODEL_NAME} version {version} -> alias '{ALIAS}' (run {run_id})")


if __name__ == "__main__":
    main()
