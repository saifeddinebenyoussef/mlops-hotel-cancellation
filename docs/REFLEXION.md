# Réflexion : amélioration du modèle

Point de départ : gradient boosting, F1 0,632, ROC-AUC 0,801, rappel 0,548 sur
la validation (seuil 0,5).

## Méthode

- Trois pistes, testées dans cet ordre et une à la fois : seuil de décision,
  nouvelles variables, hyperparamètres.
- Tous les choix sont faits sur la **validation** (juillet à décembre 2016).
  Le script d'essais (`training/experiments.py`) ne lit jamais le test.
- Le **test** (2017) n'est évalué qu'une fois, par `training/train_model.py`,
  après tous les choix. Rien n'a été modifié ensuite.
- Pour chaque configuration, le seuil est ré-optimisé (F1 maximal, pas de 0,01
  entre 0,05 et 0,95), puis les configurations sont comparées au F1 obtenu.
- Une piste est gardée si elle apporte au moins +0,005 de F1 sans dégrader le
  ROC-AUC. En cas de doute, on relance avec 5 graines aléatoires : le
  gradient boosting tire au hasard le sous-ensemble utilisé pour l'arrêt précoce.

Remarque : l'ancien score de test (F1 0,651) était déjà dans
`models/metrics.json` et a été vu au départ. Il n'a guidé aucun choix.

## Essai 1 : seuil de décision — gardé

`python training/experiments.py threshold`

| Modèle (validation)     | Seuil | F1    | ROC-AUC | Précision | Rappel |
|-------------------------|-------|-------|---------|-----------|--------|
| Gradient boosting avant | 0,50  | 0,632 | 0,801   | 0,746     | 0,548  |
| Gradient boosting après | 0,36  | 0,656 | 0,801   | 0,641     | 0,670  |
| Forêt aléatoire après   | 0,38  | 0,655 | 0,798   | 0,658     | 0,652  |
| Rég. logistique après   | 0,39  | 0,635 | 0,779   | 0,587     | 0,692  |

+0,024 de F1, surtout grâce au rappel (+0,12). Le ROC-AUC ne change pas : le seuil
ne modifie pas l'ordre des probabilités. Avec `class_weight="balanced"`, le seuil
de 0,5 n'est pas le bon compromis pour le F1.

Enregistrement : le pipeline est enveloppé dans un `FixedThresholdClassifier`
(scikit-learn ≥ 1.5). `predict()` applique le seuil, y compris dans l'API, et
le seuil est aussi écrit dans `models/metrics.json`.

## Essai 2 : nouvelles variables — abandonné

`python training/experiments.py features`, puis `seeds`

Variables testées, toutes calculées dans le pipeline (transformateur
`AddFeatures`) à partir de colonnes connues au moment de la réservation :

- `total_nights` : nuits en semaine + nuits le week-end ;
- `total_guests` : adultes + enfants + bébés ;
- `room_type_share` : part du type de chambre réservé parmi les réservations
  de l'hôtel. Elle est apprise dans `fit()`, donc sur le train seulement, et
  une valeur faible signale une chambre inhabituelle.

| Variante (validation, seuil optimisé) | Seuil | F1    | ROC-AUC | Précision | Rappel |
|---------------------------------------|-------|-------|---------|-----------|--------|
| Avant (essai 1)                       | 0,36  | 0,656 | 0,801   | 0,641     | 0,670  |
| + total_nights                        | 0,36  | 0,657 | 0,803   | 0,645     | 0,670  |
| + total_guests                        | 0,34  | 0,660 | 0,802   | 0,626     | 0,697  |
| + room_type_share                     | 0,37  | 0,657 | 0,800   | 0,656     | 0,657  |
| + les 3                               | 0,36  | 0,657 | 0,801   | 0,643     | 0,673  |

Avec 5 graines, le F1 moyen vaut 0,656 pour la référence (écart-type 0,003),
0,653 avec `total_guests` et 0,655 avec les 3.

Les gains restent dans le bruit, donc la piste est abandonnée et le pipeline
ne change pas. Explication probable : les arbres combinent déjà les nuits et
les personnes à partir des colonnes d'origine. Le one-hot de `hotel` et de
`reserved_room_type` leur permet aussi de repérer une chambre rare dans un hôtel.

## Essai 3 : hyperparamètres — gardé

`python training/experiments.py tuning`, puis `tuning2` et `seeds2`

1. Première grille de 36 configurations : `learning_rate` {0,03 ; 0,05 ; 0,1}
   × `max_leaf_nodes` {15 ; 31 ; 63} × `min_samples_leaf` {20 ; 100} ×
   `max_iter` {200 ; 500}. Tendance nette : les modèles simples gagnent.
   La meilleure configuration (0,05 ; 15 ; 100 ; 200) donne un F1 de 0,680,
   mais elle est au bord de la grille.
2. Grille élargie vers plus de simplicité, 16 configurations : {0,03 ; 0,05}
   × {7 ; 15} × {100 ; 300} × {100 ; 200}. On obtient un **plateau** : une
   dizaine de configurations entre 0,682 et 0,688. On s'arrête là, pour ne
   pas sur-ajuster la validation.
3. Robustesse sur 5 graines :

| Configuration (lr, feuilles, min feuille, itér.) | F1 moyen | σ     | ROC-AUC moyen |
|--------------------------------------------------|----------|-------|---------------|
| Départ (0,05 ; 31 ; 20 ; 200)                    | 0,656    | 0,003 | 0,803         |
| (0,05 ; 15 ; 100 ; 200)                          | 0,672    | 0,006 | 0,813         |
| (0,03 ; 15 ; 100 ; 200)                          | 0,675    | 0,006 | 0,814         |
| **(0,03 ; 15 ; 100 ; 100) retenue**              | **0,686**| 0,000 | **0,821**     |
| (0,03 ; 15 ; 300 ; 100)                          | 0,685    | 0,001 | 0,821         |
| (0,05 ; 7 ; 300 ; 100)                           | 0,685    | 0,001 | 0,815         |

| Validation (seuil optimisé)   | Seuil | F1    | ROC-AUC | Précision | Rappel |
|-------------------------------|-------|-------|---------|-----------|--------|
| Avant (essai 1)               | 0,36  | 0,656 | 0,801   | 0,641     | 0,670  |
| Après (0,03 ; 15 ; 100 ; 100) | 0,40  | 0,688 | 0,823   | 0,760     | 0,628  |

Interprétation : le modèle de départ sur-apprenait le passé. La validation
porte sur une période plus récente que le train, et des arbres plus petits,
avec moins d'itérations, s'y transposent mieux.

## Résultat final

`python training/train_model.py` : modèle et seuil sont choisis sur la
validation, puis le test est évalué une seule fois.

| Test (2017)          | Seuil | F1    | ROC-AUC | Précision | Rappel |
|----------------------|-------|-------|---------|-----------|--------|
| Ancien modèle        | 0,50  | 0,651 | 0,816   | 0,710     | 0,601  |
| Nouveau modèle       | 0,40  | 0,659 | 0,815   | 0,692     | 0,628  |

**Le gain sur le test est faible** : +0,008 de F1, ROC-AUC inchangé. Sur la
validation, le gain était de +0,056 : il est surestimé, puisque le modèle, le
seuil et les hyperparamètres ont été choisis sur ces mêmes données.

À retenir :

- le seuil reste utile, car il rééquilibre précision et rappel ;
- le gain des hyperparamètres ne se confirme presque pas en 2017.
  Une validation glissante sur plusieurs périodes donnerait une estimation
  plus fiable ;
- les variables dérivées simples n'apportent rien aux arbres. Il vaudrait
  mieux chercher des informations nouvelles plutôt que des combinaisons de
  colonnes existantes.
