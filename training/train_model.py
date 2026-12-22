"""Partie 1 : entraîne et compare trois modèles d'annulation."""
import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import FixedThresholdClassifier
from sklearn.metrics import (f1_score, precision_score, recall_score,
                             roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data.prepare_data import (CATEGORICAL, FEATURES, NUMERIC, TARGET,  # noqa: E402
                               clean, load_raw, split_by_date)


def build_models():
    return {
        "logistic_regression": LogisticRegression(max_iter=2000,
                                                  class_weight="balanced"),
        "random_forest": RandomForestClassifier(
            n_estimators=100, min_samples_leaf=5, class_weight="balanced",
            random_state=42, n_jobs=-1),
        # Réglé sur la validation : des arbres plus petits et moins
        # d'itérations généralisent mieux à la période suivante.
        "gradient_boosting": HistGradientBoostingClassifier(
            learning_rate=0.03, max_iter=100, max_leaf_nodes=15,
            min_samples_leaf=100, class_weight="balanced", random_state=42),
    }


def build_pipeline(model):
    """Préparation et modèle dans un seul objet, réutilisé par l'API."""
    prep = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
         CATEGORICAL),
        ("num", StandardScaler(), NUMERIC),
    ])
    return Pipeline([("prep", prep), ("model", model)])


def best_threshold(pipe, df):
    """Seuil qui maximise le F1 ; à appeler sur la validation uniquement."""
    proba = pipe.predict_proba(df[FEATURES])[:, 1]
    grid = np.round(np.arange(0.05, 0.96, 0.01), 2)
    f1s = [f1_score(df[TARGET], (proba >= t).astype(int)) for t in grid]
    return float(grid[int(np.argmax(f1s))])


def evaluate(pipe, df, threshold=0.5):
    proba = pipe.predict_proba(df[FEATURES])[:, 1]
    pred = (proba >= threshold).astype(int)
    y = df[TARGET]
    return {"threshold": threshold,
            "f1": round(f1_score(y, pred), 3),
            "roc_auc": round(roc_auc_score(y, proba), 3),
            "precision": round(precision_score(y, pred), 3),
            "recall": round(recall_score(y, pred), 3)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", help="CSV à utiliser (défaut : fichier complet)")
    args = parser.parse_args()

    df = clean(load_raw(args.data))
    train, val, test = split_by_date(df)
    print(f"train={len(train)}  validation={len(val)}  test={len(test)}")

    results, pipes = {}, {}
    for name, model in build_models().items():
        pipes[name] = build_pipeline(model).fit(train[FEATURES], train[TARGET])
        threshold = best_threshold(pipes[name], val)
        results[name] = evaluate(pipes[name], val, threshold)
        print(f"[validation] {name:20s} {results[name]}")

    # Modèle et seuil sont choisis sur la validation ; le test ne sert qu'une fois.
    best = max(results, key=lambda n: results[n]["f1"])
    threshold = results[best]["threshold"]
    # Le seuil est enregistré dans le modèle : predict() l'applique (API comprise).
    final = FixedThresholdClassifier(pipes[best], threshold=threshold,
                                     response_method="predict_proba")
    test_scores = evaluate(final, test, threshold)
    print(f"Meilleur : {best} (seuil {threshold})\n[test] {test_scores}")

    out = ROOT / "models"
    out.mkdir(exist_ok=True)
    joblib.dump(final, out / "model.joblib")
    (out / "metrics.json").write_text(json.dumps(
        {"validation": results, "best": best, "threshold": threshold,
         "test": test_scores}, indent=2))


if __name__ == "__main__":
    main()
