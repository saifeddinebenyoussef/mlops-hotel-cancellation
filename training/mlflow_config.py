"""Configuration MLflow partagée par les scripts de suivi."""
import os
from pathlib import Path

import mlflow

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = "hotel-cancellation"


def setup_mlflow():
    # Base locale par défaut ; MLFLOW_TRACKING_URI permet de viser un serveur.
    uri = os.getenv("MLFLOW_TRACKING_URI",
                    f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")
    mlflow.set_tracking_uri(uri)
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        local = uri.startswith("sqlite")
        mlflow.create_experiment(
            EXPERIMENT,
            artifact_location=(ROOT / "mlruns").as_uri() if local else None)
    mlflow.set_experiment(EXPERIMENT)
