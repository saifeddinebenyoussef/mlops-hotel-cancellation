"""Partie 4 : API de prédiction d'annulation."""
import json
import os
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field, model_validator

MODEL_DIR = Path(os.getenv("MODEL_DIR", Path(__file__).resolve().parent / "model"))
model = joblib.load(MODEL_DIR / "model.joblib")
info = json.loads((MODEL_DIR / "model_info.json").read_text())

app = FastAPI(title="Annulation de réservation d'hôtel")


class Booking(BaseModel):
    """Informations d'une réservation (les 19 variables du modèle)."""
    model_config = ConfigDict(extra="forbid", json_schema_extra={"example": {
        "hotel": "City Hotel", "meal": "BB", "market_segment": "Online TA",
        "distribution_channel": "TA/TO", "reserved_room_type": "A",
        "deposit_type": "No Deposit", "customer_type": "Transient",
        "arrival_date_month": "August", "lead_time": 120,
        "stays_in_weekend_nights": 2, "stays_in_week_nights": 3,
        "adults": 2, "children": 0, "babies": 0, "is_repeated_guest": 0,
        "previous_cancellations": 0, "previous_bookings_not_canceled": 0,
        "adr": 110.0, "total_of_special_requests": 0}})

    hotel: Literal["City Hotel", "Resort Hotel"]
    meal: Literal["BB", "FB", "HB", "SC", "Undefined"]
    market_segment: Literal["Aviation", "Complementary", "Corporate", "Direct",
                            "Groups", "Offline TA/TO", "Online TA", "Undefined"]
    distribution_channel: Literal["Corporate", "Direct", "GDS", "TA/TO",
                                  "Undefined"]
    reserved_room_type: Literal["A", "B", "C", "D", "E", "F", "G", "H", "L", "P"]
    deposit_type: Literal["No Deposit", "Non Refund", "Refundable"]
    customer_type: Literal["Contract", "Group", "Transient", "Transient-Party"]
    arrival_date_month: Literal[
        "January", "February", "March", "April", "May", "June", "July",
        "August", "September", "October", "November", "December"]
    lead_time: int = Field(ge=0, le=1000)
    stays_in_weekend_nights: int = Field(ge=0, le=50)
    stays_in_week_nights: int = Field(ge=0, le=100)
    adults: int = Field(ge=0, le=60)
    children: int = Field(ge=0, le=20)
    babies: int = Field(ge=0, le=20)
    is_repeated_guest: Literal[0, 1]
    previous_cancellations: int = Field(ge=0, le=100)
    previous_bookings_not_canceled: int = Field(ge=0, le=100)
    adr: float = Field(ge=0, le=1000, description="Prix moyen par nuit")
    total_of_special_requests: int = Field(ge=0, le=10)

    @model_validator(mode="after")
    def at_least_one_guest(self):
        if self.adults + self.children + self.babies == 0:
            raise ValueError("La réservation doit compter au moins une personne")
        return self


class Prediction(BaseModel):
    score: float
    canceled: bool
    risk_level: Literal["faible", "moyen", "élevé"]
    action: str


@app.get("/health")
def health():
    return {"status": "ok", "model": info}


@app.post("/predict", response_model=Prediction)
def predict(booking: Booking):
    X = pd.DataFrame([booking.model_dump()])
    score = float(model.predict_proba(X)[0, 1])
    canceled = bool(model.predict(X)[0])  # applique le seuil du modèle
    if not canceled:
        level, action = "faible", "Aucune action"
    elif score < 0.7:
        level, action = "moyen", "Envoyer un rappel au client"
    else:
        level, action = "élevé", "Demander une confirmation au client"
    return Prediction(score=round(score, 3), canceled=canceled,
                      risk_level=level, action=action)
