"""Essais d'amélioration du gradient boosting (détail dans docs/REFLEXION.md).

Utilise uniquement le train et la validation : le test n'est jamais lu ici.
Il est évalué une seule fois, par train_model.py, une fois les choix faits.

    python training/experiments.py baseline    # modèles actuels, seuil 0,5
    python training/experiments.py threshold   # 1. choix du seuil
    python training/experiments.py features    # 2. nouvelles variables
    python training/experiments.py seeds       # 2. bis : robustesse (5 graines)
    python training/experiments.py tuning      # 3. grille d'hyperparamètres
    python training/experiments.py tuning2     # 3. bis : grille élargie
    python training/experiments.py seeds2      # 3. ter : robustesse (5 graines)
"""
import argparse
import itertools
import sys
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (f1_score, precision_score, recall_score,
                             roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data.prepare_data import (CATEGORICAL, FEATURES, NUMERIC, TARGET,  # noqa: E402
                               clean, load_raw, split_by_date)
from training.train_model import build_models, build_pipeline  # noqa: E402

STEPS = ["baseline", "threshold", "features", "seeds", "tuning", "tuning2",
         "seeds2"]


# ---------- outils ----------

def scores(y, proba, t):
    pred = (proba >= t).astype(int)
    return {"seuil": round(t, 2), "f1": round(f1_score(y, pred), 3),
            "roc_auc": round(roc_auc_score(y, proba), 3),
            "precision": round(precision_score(y, pred), 3),
            "recall": round(recall_score(y, pred), 3)}


def best_threshold(y, proba):
    """Seuil qui maximise le F1 (pas de 0,01 entre 0,05 et 0,95)."""
    grid = np.round(np.arange(0.05, 0.96, 0.01), 2)
    f1s = [f1_score(y, (proba >= t).astype(int)) for t in grid]
    return float(grid[int(np.argmax(f1s))])


def gb(**kw):
    """Gradient boosting ; sans argument = configuration de départ."""
    params = dict(learning_rate=0.05, max_iter=200, class_weight="balanced",
                  random_state=42)
    params.update(kw)
    return HistGradientBoostingClassifier(**params)


def initial_models():
    """Modèles de train_model.py, avec le gradient boosting d'avant réglage."""
    return {**build_models(), "gradient_boosting": gb()}


class AddFeatures(BaseEstimator, TransformerMixin):
    """Essai 2 (abandonné) : variables dérivées, calculées dans le pipeline.

    La part de chaque type de chambre par hôtel est apprise dans fit(),
    donc sur le train seulement ; un couple inconnu vaut 0.
    """

    def fit(self, X, y=None):
        counts = X.groupby(["hotel", "reserved_room_type"]).size()
        self.share_ = (counts / counts.groupby(level=0).transform("sum")).to_dict()
        return self

    def transform(self, X):
        X = X.copy()
        X["total_nights"] = X["stays_in_weekend_nights"] + X["stays_in_week_nights"]
        X["total_guests"] = X["adults"] + X["children"] + X["babies"]
        X["room_type_share"] = [self.share_.get(k, 0.0) for k in
                                zip(X["hotel"], X["reserved_room_type"])]
        return X


def pipe_with(extra, model=None):
    prep = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
         CATEGORICAL),
        ("num", StandardScaler(), NUMERIC + extra)])
    return Pipeline([("features", AddFeatures()), ("prep", prep),
                     ("model", model or gb())])


# ---------- essais ----------

def run(step, train, val):
    y = val[TARGET]

    def fit_proba(pipe):
        pipe.fit(train[FEATURES], train[TARGET])
        return pipe.predict_proba(val[FEATURES])[:, 1]

    def tuned(pipe):
        p = fit_proba(pipe)
        return scores(y, p, best_threshold(y, p))

    def over_seeds(make_pipe):
        rs = [tuned(make_pipe(s)) for s in range(5)]
        f1 = [r["f1"] for r in rs]
        return (f"F1 moy={np.mean(f1):.3f} (σ {np.std(f1):.3f}) min={min(f1):.3f} "
                f"AUC moy={np.mean([r['roc_auc'] for r in rs]):.3f} "
                f"seuils={[r['seuil'] for r in rs]}")

    def grid_search(grid):
        def one(lr, leaves, msl, it):
            return (lr, leaves, msl, it), tuned(build_pipeline(gb(
                learning_rate=lr, max_leaf_nodes=leaves,
                min_samples_leaf=msl, max_iter=it)))
        res = Parallel(n_jobs=4)(delayed(one)(*g) for g in grid)
        print("(learning_rate, max_leaf_nodes, min_samples_leaf, max_iter)")
        for cfg, s in sorted(res, key=lambda r: -r[1]["f1"]):
            print(cfg, s)

    if step == "baseline":
        for name, model in initial_models().items():
            print(f"{name:20s}", scores(y, fit_proba(build_pipeline(model)), 0.5))

    elif step == "threshold":
        for name, model in initial_models().items():
            p = fit_proba(build_pipeline(model))
            print(f"{name:20s} avant", scores(y, p, 0.5),
                  "après", scores(y, p, best_threshold(y, p)))

    elif step == "features":
        variants = {"référence": [], "total_nights": ["total_nights"],
                    "total_guests": ["total_guests"],
                    "room_type_share": ["room_type_share"],
                    "les 3": ["total_nights", "total_guests", "room_type_share"]}
        for name, extra in variants.items():
            print(f"{name:16s}", tuned(pipe_with(extra)))

    elif step == "seeds":
        for name, extra in {"référence": [], "total_guests": ["total_guests"],
                            "les 3": ["total_nights", "total_guests",
                                      "room_type_share"]}.items():
            print(f"{name:14s}", over_seeds(
                lambda s, e=extra: pipe_with(e, gb(random_state=s))))

    elif step == "tuning":
        grid_search(itertools.product([0.03, 0.05, 0.1], [15, 31, 63],
                                      [20, 100], [200, 500]))

    elif step == "tuning2":
        # La meilleure config de "tuning" était au bord de la grille.
        grid_search(itertools.product([0.03, 0.05], [7, 15], [100, 300],
                                      [100, 200]))

    elif step == "seeds2":
        cfgs = {
            "départ (0.05,31,20,200)": {},
            "(0.05,15,100,200)": dict(max_leaf_nodes=15, min_samples_leaf=100),
            "(0.03,15,100,200)": dict(learning_rate=0.03, max_leaf_nodes=15,
                                      min_samples_leaf=100),
            "(0.03,15,100,100) retenue": dict(learning_rate=0.03, max_iter=100,
                                              max_leaf_nodes=15,
                                              min_samples_leaf=100),
            "(0.03,15,300,100)": dict(learning_rate=0.03, max_iter=100,
                                      max_leaf_nodes=15, min_samples_leaf=300),
            "(0.05,7,300,100)": dict(max_iter=100, max_leaf_nodes=7,
                                     min_samples_leaf=300),
        }
        for name, kw in cfgs.items():
            print(f"{name:26s}", over_seeds(
                lambda s, kw=kw: build_pipeline(gb(**{**kw, "random_state": s}))))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("step", choices=STEPS)
    parser.add_argument("--data", help="CSV à utiliser (défaut : fichier complet)")
    args = parser.parse_args()

    train, val, _ = split_by_date(clean(load_raw(args.data)))  # test ignoré
    print(f"train={len(train)}  validation={len(val)}")
    run(args.step, train, val)


if __name__ == "__main__":
    main()
