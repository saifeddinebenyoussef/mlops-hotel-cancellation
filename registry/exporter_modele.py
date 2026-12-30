"""Partie 4 : exporte le modèle champion vers api/model/ (utilisé par l'API)."""
import json

import joblib
from mlflow import MlflowClient

from load_champion import ROOT, load_champion
from register_model import ALIAS, MODEL_NAME


def main():
    model = load_champion()
    version = MlflowClient().get_model_version_by_alias(MODEL_NAME, ALIAS)
    out = ROOT / "api" / "model"
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out / "model.joblib", compress=3)
    info = {"name": MODEL_NAME, "version": str(version.version),
            "threshold": float(model.threshold)}
    (out / "model_info.json").write_text(json.dumps(info, indent=2))
    print(f"Modèle exporté dans {out} : {info}")


if __name__ == "__main__":
    main()
