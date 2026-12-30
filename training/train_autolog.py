"""Partie 3 : même entraînement avec le suivi automatique (autolog)."""
import mlflow

from mlflow_config import setup_mlflow
from train_model import (FEATURES, TARGET, build_models, build_pipeline, clean,
                         load_raw, split_by_date)


def main():
    train, val, _ = split_by_date(clean(load_raw()))
    setup_mlflow()
    mlflow.sklearn.autolog(serialization_format="cloudpickle")
    pipe = build_pipeline(build_models()["gradient_boosting"])
    with mlflow.start_run(run_name="autolog_gradient_boosting"):
        pipe.fit(train[FEATURES], train[TARGET])
        # Seuil par défaut (0,5) : à ne pas comparer aux essais avec seuil réglé.
        print("ROC-AUC et score enregistrés automatiquement.")
        print("Accuracy validation :", pipe.score(val[FEATURES], val[TARGET]))


if __name__ == "__main__":
    main()
