"""Partie 6 : tests lancés par la CI sur l'entraînement."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ci.entrainer_ci import MIN_F1, MIN_ROC_AUC, train  # noqa: E402
from data.prepare_data import FEATURES, SAMPLE_PATH, clean, load_raw  # noqa: E402


@pytest.fixture(scope="module")
def trained():
    return train()


def test_no_leaking_feature():
    forbidden = {"is_canceled", "reservation_status", "reservation_status_date",
                 "required_car_parking_spaces", "assigned_room_type"}
    assert not forbidden & set(FEATURES)


def test_quality(trained):
    _, scores = trained
    assert scores["roc_auc"] >= MIN_ROC_AUC
    assert scores["f1"] >= MIN_F1


def test_predictions_are_binary(trained):
    model, _ = trained
    sample = clean(load_raw(SAMPLE_PATH)).head(50)
    assert set(model.predict(sample[FEATURES])) <= {0, 1}
