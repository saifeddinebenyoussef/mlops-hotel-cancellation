"""Partie 4 : charge le modèle champion depuis le registry."""
import sys
from pathlib import Path

import mlflow

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "training")]
from data.prepare_data import FEATURES, clean, load_raw  # noqa: E402
from mlflow_config import setup_mlflow  # noqa: E402

from register_model import ALIAS, MODEL_NAME  # noqa: E402


def load_champion():
    setup_mlflow()
    return mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@{ALIAS}")


if __name__ == "__main__":
    model = load_champion()
    sample = clean(load_raw()).head(5)
    print("Seuil :", model.threshold)
    print("Prédictions :", model.predict(sample[FEATURES]))
