"""Partie 3 : entraîne les modèles et enregistre chaque essai dans MLflow."""
import argparse

import mlflow
from mlflow.models import infer_signature
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import FixedThresholdClassifier

from mlflow_config import setup_mlflow
from train_model import (FEATURES, TARGET, best_threshold, build_models,
                         build_pipeline, clean, evaluate, load_raw,
                         split_by_date)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", help="CSV à utiliser (défaut : fichier complet)")
    args = parser.parse_args()

    train, val, test = split_by_date(clean(load_raw(args.data)))
    setup_mlflow()

    models = build_models()
    # Réglages de départ, gardés pour montrer l'effet de l'optimisation.
    models["gradient_boosting_depart"] = HistGradientBoostingClassifier(
        learning_rate=0.05, max_iter=200, class_weight="balanced",
        random_state=42)

    runs = {}
    for name, model in models.items():
        with mlflow.start_run(run_name=name) as run:
            pipe = build_pipeline(model).fit(train[FEATURES], train[TARGET])
            threshold = best_threshold(pipe, val)
            final = FixedThresholdClassifier(
                pipe, threshold=threshold, response_method="predict_proba")
            # Le seuil est figé ; fit() réentraîne le même pipeline sur le train.
            final.fit(train[FEATURES], train[TARGET])
            scores = evaluate(final, val, threshold)

            mlflow.log_params(model.get_params())
            mlflow.log_params({"model_type": name, "threshold": threshold,
                               "data": args.data or "complet",
                               "train_rows": len(train),
                               "val_rows": len(val)})
            mlflow.log_metrics({f"val_{k}": v for k, v in scores.items()
                                if k != "threshold"})
            example = train[FEATURES].head(3).astype(
                {c: "float64" for c in train[FEATURES].select_dtypes("number")})
            mlflow.sklearn.log_model(
                final, name="model", input_example=example,
                signature=infer_signature(example, final.predict(example)),
                serialization_format="cloudpickle")
            runs[name] = (run.info.run_id, final, threshold, scores["f1"])
            print(f"{name:26s} {scores}")

    # Meilleur essai sur la validation ; lui seul est évalué sur le test.
    best = max(runs, key=lambda n: runs[n][3])
    run_id, final, threshold, _ = runs[best]
    scores = evaluate(final, test, threshold)
    with mlflow.start_run(run_id=run_id):
        mlflow.set_tag("best_model", "true")
        mlflow.log_metrics({f"test_{k}": v for k, v in scores.items()
                            if k != "threshold"})
    print(f"Meilleur : {best}  run_id={run_id}\n[test] {scores}")


if __name__ == "__main__":
    main()
