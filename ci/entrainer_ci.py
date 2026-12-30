"""Partie 6 : entraîne le modèle retenu sur l'échantillon et contrôle sa qualité."""
import json
import sys
from pathlib import Path

from sklearn.model_selection import FixedThresholdClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "training")]
from data.prepare_data import (FEATURES, SAMPLE_PATH, TARGET, clean,  # noqa: E402
                               load_raw, split_by_date)
from train_model import (best_threshold, build_models, build_pipeline,  # noqa: E402
                         evaluate)

# Seuils de qualité : en dessous, la chaîne s'arrête.
MIN_ROC_AUC = 0.75
MIN_F1 = 0.55


def train():
    train_df, val_df, _ = split_by_date(clean(load_raw(SAMPLE_PATH)))
    pipe = build_pipeline(build_models()["gradient_boosting"])
    pipe.fit(train_df[FEATURES], train_df[TARGET])
    threshold = best_threshold(pipe, val_df)
    model = FixedThresholdClassifier(pipe, threshold=threshold,
                                     response_method="predict_proba")
    model.fit(train_df[FEATURES], train_df[TARGET])
    return model, evaluate(model, val_df, threshold)


def main():
    _, scores = train()
    print(json.dumps(scores))
    if scores["roc_auc"] < MIN_ROC_AUC or scores["f1"] < MIN_F1:
        sys.exit("Qualité insuffisante : pipeline arrêté")


if __name__ == "__main__":
    main()
