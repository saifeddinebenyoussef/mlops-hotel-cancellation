# Prédiction d'annulation de réservation d'hôtel

Projet MLOps en binôme (Saif, Chaima).

## Schéma de la chaîne

```mermaid
flowchart TD
    A[Données<br>préparation et découpage temporel] --> B[Modèle<br>scikit-learn]
    B --> C[MLflow<br>suivi des essais]
    C --> D[Registry<br>alias champion]
    D --> E[Export du modèle<br>api/model/]
    E --> F[API FastAPI<br>et tests]
    F --> G[git push]
    G --> H[GitHub Actions<br>test, image, vérification]
    G -->|webhook via ngrok| J[Jenkins<br>test, image]
    H -->|develop seulement| R[(GHCR<br>latest et SHA)]
    J -->|develop seulement| S[(GHCR<br>jenkins-numéro)]
    R --> K[docker run<br>API dans un conteneur]
```

## Résultats

Gradient boosting, seuil 0,40 : F1 **0,688** et ROC-AUC **0,823** en validation,
F1 **0,659** et ROC-AUC **0,815** sur le test 2017.

## Répartition du travail

| Membre | Parties |
|--------|---------|
| Saif eddine Ben Youssef | 1. Modèle, 4. Registry et API, 6. CI/CD |
| Chaima Ben Hania | 2. Git, 3. MLflow, 5. Docker |

## Installation et modèle (partie 1)

    python -m venv venv
    venv\Scripts\activate          (Linux/macOS : source venv/bin/activate)
    pip install -r requirements-dev.txt
    python data/prepare_data.py    (télécharge les données, crée l'échantillon)
    python training/train_model.py

## Données

Hotel Booking Demand (version publiée par TidyTuesday, 2020-02-11).
Le fichier complet `data/hotels.csv` n'est pas versionné.

## Choix de préparation

- Découpage par date d'arrivée : train avant juillet 2016,
  validation de juillet à décembre 2016, test en 2017.
- Colonnes exclues (connues trop tard ou révélant la réponse) :
  reservation_status, reservation_status_date, required_car_parking_spaces,
  assigned_room_type, booking_changes, days_in_waiting_list, country.
- agent et company exclues : identifiants, souvent manquants.

## Amélioration du modèle

Trois pistes testées une à une, choix faits sur la validation uniquement ;
le test n'a été évalué qu'une fois, à la fin. Détail des essais dans
`docs/REFLEXION.md`, script dans `training/experiments.py`.

- **Seuil de décision : gardé.** Le seuil qui maximise le F1 est cherché
  sur la validation (0,40 pour le modèle final). Il est enregistré dans le
  modèle (`FixedThresholdClassifier`) : `model.predict()` l'applique, l'API
  doit donc appeler `predict()` et non comparer `predict_proba()` à 0,5.
  Il figure aussi dans `models/metrics.json`.
- **Nouvelles variables : abandonnées.** Durée totale du séjour, nombre total
  de personnes, part du type de chambre dans l'hôtel : gains de 0,001 à
  0,004 de F1, dans le bruit d'une graine aléatoire à l'autre.
- **Hyperparamètres : gardés.** Des arbres plus petits généralisent mieux à la
  période suivante : `learning_rate=0.03`, `max_iter=100`,
  `max_leaf_nodes=15`, `min_samples_leaf=100`.

Gradient boosting, validation :

| Étape                  | Seuil | F1    | ROC-AUC | Précision | Rappel |
|------------------------|-------|-------|---------|-----------|--------|
| Départ                 | 0,50  | 0,632 | 0,801   | 0,746     | 0,548  |
| + seuil                | 0,36  | 0,656 | 0,801   | 0,641     | 0,670  |
| + hyperparamètres      | 0,40  | 0,688 | 0,823   | 0,760     | 0,628  |

Test (2017) :

| Modèle  | Seuil | F1    | ROC-AUC | Précision | Rappel |
|---------|-------|-------|---------|-----------|--------|
| Ancien  | 0,50  | 0,651 | 0,816   | 0,710     | 0,601  |
| Nouveau | 0,40  | 0,659 | 0,815   | 0,692     | 0,628  |

**Le gain sur le test est faible** : +0,008 de F1, ROC-AUC inchangé. Le
modèle détecte un peu plus d'annulations (rappel +0,027) au prix d'un peu de
précision. Le gain de validation (+0,056) est surestimé, puisque modèle,
seuil et hyperparamètres y ont été choisis.

## Suivi MLflow (partie 3)

    python training/train_mlflow.py     (un run par modèle)
    python training/train_autolog.py    (suivi automatique)
    python training/lire_runs.py        (comparaison des runs)
    mlflow ui --backend-store-uri sqlite:///mlflow.db    (http://127.0.0.1:5000)

Les runs sont choisis selon le F1 de validation. Seul le meilleur est évalué
sur le test.

## Registry et API (partie 4)

    python training/train_mlflow.py         (si mlflow.db n'existe pas encore)
    python registry/register_model.py       (registry + alias champion)
    python registry/load_champion.py        (vérification)
    python registry/exporter_modele.py      (copie dans api/model/)
    pytest tests -v
    uvicorn api.app:app --reload            (http://127.0.0.1:8000/docs)

`/predict` renvoie un score de risque (non calibré, car les classes sont
pondérées), la décision selon le seuil du modèle et une action conseillée.

## Docker (partie 5)

Docker Desktop doit être démarré.

    docker compose -f docker/docker-compose.yml up --build

- API : http://localhost:8000/docs
- MLflow : http://localhost:5000

Arrêt : `Ctrl+C`, puis `docker compose -f docker/docker-compose.yml down`.
Les runs restent dans le volume `mlflow-data`.

Pour remplir le serveur MLflow du conteneur (PowerShell) :

    $env:MLFLOW_TRACKING_URI="http://localhost:5000"
    python training/train_mlflow.py
    Remove-Item Env:MLFLOW_TRACKING_URI

## CI/CD (partie 6)

**GitHub Actions** (`.github/workflows/ci.yml`) : installation, entraînement sur
l'échantillon, tests, construction et vérification de l'image. L'image n'est
publiée sur GHCR que lors d'un push sur `develop`.

    docker run -p 8000:8000 ghcr.io/saifeddinebenyoussef/mlops-hotel-cancellation:latest

L'image contient le modèle champion versionné dans `api/model/`. Le modèle
entraîné par la CI sert seulement à vérifier que la chaîne fonctionne.

**Jenkins** (`Jenkinsfile`) : serveur dans Docker (`jenkins/`), job
multibranche, identifiant `github-pat` et webhook GitHub via ngrok.

    docker compose -f jenkins/docker-compose.yml up -d --build   (http://localhost:8080)
    ngrok http 8080
    webhook : https://<adresse-ngrok>/github-webhook/
