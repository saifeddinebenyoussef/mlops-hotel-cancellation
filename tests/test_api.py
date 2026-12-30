"""Partie 4 : tests de l'API."""
import sys
from pathlib import Path

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from api.app import Booking, app, info  # noqa: E402

client = TestClient(app)
VALID = Booking.model_config["json_schema_extra"]["example"]


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_predict_valid():
    response = client.post("/predict", json=VALID)
    assert response.status_code == 200
    body = response.json()
    assert 0 <= body["score"] <= 1
    assert body["canceled"] == (body["score"] >= info["threshold"])


def test_negative_lead_time_rejected():
    response = client.post("/predict", json={**VALID, "lead_time": -1})
    assert response.status_code == 422


def test_unknown_category_rejected():
    response = client.post("/predict", json={**VALID, "hotel": "Motel"})
    assert response.status_code == 422


def test_no_guest_rejected():
    empty = {**VALID, "adults": 0, "children": 0, "babies": 0}
    assert client.post("/predict", json=empty).status_code == 422


def test_leaking_column_rejected():
    response = client.post("/predict",
                           json={**VALID, "reservation_status": "Canceled"})
    assert response.status_code == 422


def test_missing_field_rejected():
    partial = {k: v for k, v in VALID.items() if k != "adr"}
    assert client.post("/predict", json=partial).status_code == 422
