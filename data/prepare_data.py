"""Chargement et préparation des données de réservations d'hôtel."""
from pathlib import Path
from urllib.request import urlretrieve

import pandas as pd

URL = ("https://raw.githubusercontent.com/rfordatascience/tidytuesday/"
       "master/data/2020/2020-02-11/hotels.csv")
DATA_DIR = Path(__file__).resolve().parent
FULL_PATH = DATA_DIR / "hotels.csv"           # fichier complet, hors Git
SAMPLE_PATH = DATA_DIR / "hotel_sample.csv"   # échantillon versionné (CI)

TARGET = "is_canceled"
CATEGORICAL = ["hotel", "meal", "market_segment", "distribution_channel",
               "reserved_room_type", "deposit_type", "customer_type",
               "arrival_date_month"]
NUMERIC = ["lead_time", "stays_in_weekend_nights", "stays_in_week_nights",
           "adults", "children", "babies", "is_repeated_guest",
           "previous_cancellations", "previous_bookings_not_canceled",
           "adr", "total_of_special_requests"]
FEATURES = CATEGORICAL + NUMERIC


def load_raw(path=None):
    """Lit les données ; télécharge le fichier complet s'il manque."""
    path = Path(path) if path else FULL_PATH
    if path == FULL_PATH and not path.exists():
        print("Téléchargement des données...")
        urlretrieve(URL, path)
    return pd.read_csv(path)


def clean(df):
    """Retire les lignes incohérentes et ajoute la date d'arrivée."""
    df = df.copy()
    df["children"] = df["children"].fillna(0)
    df = df[(df["adults"] + df["children"] + df["babies"]) > 0]
    df = df[df["adr"].between(0, 1000)]
    df["arrival_date"] = pd.to_datetime(
        df["arrival_date_year"].astype(str) + "-"
        + df["arrival_date_month"] + "-"
        + df["arrival_date_day_of_month"].astype(str),
        format="%Y-%B-%d")
    return df.reset_index(drop=True)


def split_by_date(df, val_start="2016-07-01", test_start="2017-01-01"):
    """Découpage temporel : passé = train, puis validation, puis test."""
    train = df[df["arrival_date"] < val_start]
    val = df[(df["arrival_date"] >= val_start) & (df["arrival_date"] < test_start)]
    test = df[df["arrival_date"] >= test_start]
    return train, val, test


def make_sample(n=15000, seed=42):
    """Crée l'échantillon léger, avec la même répartition par année."""
    df = load_raw()
    sample = df.groupby("arrival_date_year").sample(frac=n / len(df),
                                                    random_state=seed)
    sample.to_csv(SAMPLE_PATH, index=False)
    print(f"{len(sample)} lignes écrites dans {SAMPLE_PATH.name}")


if __name__ == "__main__":
    make_sample()
