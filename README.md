# 🌦️ Jena Climate — Prévision de la température par Deep Learning

Prévision à **court terme** de la température de l'air à partir du jeu de données climatique
**Jena Climate** (station de Iéna, Allemagne, 2009–2016, une mesure toutes les 10 minutes),
avec comparaison rigoureuse de modèles de *deep learning* à des références météorologiques.

> **Résultat principal** — à **6 h** d'échéance, un **GRU** entraîné sur 24 h d'historique atteint
> une **MAE de 1,26 °C** (R² = 0,956), soit **58 % d'erreur en moins que la persistance** et
> **49 % de moins que la meilleure référence triviale** (persistance saisonnière).

---

## 📌 Objectif

Prédire `T (degC)` à l'instant `t + H` à partir d'une fenêtre glissante de mesures passées,
puis répondre à trois questions :

1. **Quelle architecture** est réellement la meilleure (à budget d'entraînement égal) ?
2. **Quel est l'apport du feature engineering** par rapport aux variables brutes ?
3. **Comment la performance se dégrade-t-elle** quand l'horizon de prévision augmente ?

---

## 📂 Dataset

Fichier : `jena_climate_2009_2016.csv.gz` (compressé, lu directement par pandas).

| Caractéristique | Valeur |
| --- | --- |
| Lignes brutes | 420 551 |
| Variables | 14 mesures physiques (+ horodatage) |
| Période | 2009-01-01 → 2017-01-01 |
| Pas d'échantillonnage | 10 minutes |
| Valeurs manquantes | < 0,01 % (quelques lignes de vent en début de série) |
| Horodatages en double | 327 (passage à l'heure d'été) → supprimés |

Variables principales : `T (degC)`, `p (mbar)`, `rh (%)`, `wv (m/s)`, `wd (deg)`,
`Tdew (degC)`, `VPmax/VPact/VPdef`, `sh`, `H2OC`, `rho`, `Tpot (K)`, `max. wv (m/s)`.

> ⚠️ Beaucoup de ces variables sont des **transformations physiques** les unes des autres
> (`Tpot` ≈ `T`, `VPmax/VPact/VPdef` dérivent de `T` et `rh`, `sh`/`H2OC` en sont des
> réécritures). Un filtre de corrélation les élimine (§ Sélection).

**Rééchantillonnage horaire** : 70 053 points horaires (moyennes), puis 69 982 après
construction des variables. Ce choix divise le coût de calcul par 6 sans perte d'information
utile (l'autocorrélation de la température reste > 0,99 sur plusieurs dizaines de minutes).

---

## 🔬 Démarche

```
Audit → EDA → Feature engineering → Sélection → Splits chronologiques
      → Normalisation (train only) → Fenêtres glissantes → Baselines
      → Modèles DL (protocole unique) → Analyse d'erreurs → Ablation → Horizon
```

### 1. Analyse exploratoire (avec interprétations dans le notebook)

* Vue d'ensemble 2009–2016 + zoom de 3 semaines → **amplitude annuelle ≈ 19 °C**,
  **amplitude diurne ≈ 8 °C**.
* Distribution et boîtes mensuelles → saisonnalité forte, dispersion intra-mois ≈ ±5 °C.
* Heatmap **mois × heure** → l'effet diurne est bien plus marqué en été (interaction saison × heure).
* Matrice de corrélations → blocs quasi parfaits (|r| > 0,99) entre variables redondantes.
* **ACF** jusqu'à 240 h → ρ(1 h) = 0,994, ρ(24 h) = 0,918, ρ(72 h) = 0,825 → justifie une
  fenêtre de 24 h plutôt que 5 jours.
* Relations pression / humidité / vent → motivation physique du feature engineering.

### 2. Feature engineering (23 variables créées)

| Famille | Variables | Motivation |
| --- | --- | --- |
| Calendrier cyclique | `hour_sin/cos`, `doy_sin/cos` | encodage sans discontinuité de l'heure et du jour de l'année |
| Vent cartésien | `wvx = wv·cos(wd)`, `wvy = wv·sin(wd)` | la direction est circulaire ; la projection la rend continue |
| Inertie thermique | `T_lag1h/3h/6h/24h`, `T_diff1h/3h/24h` | mémoire et tendance (réchauffement / refroidissement) |
| Mémoire statistique | `T_mean6h/24h/72h`, `T_std24h`, `T_amp24h` | niveau moyen, variabilité, amplitude diurne récente |
| Humidité / pression | `T_deficit = T − Tdew`, `p_diff1h/6h`, `p_std24h`, `rh_diff6h` | déficit de saturation, tendance barométrique (fronts) |

Toutes les transformations sont **causales** (aucune n'utilise `t + H`) : pas de fuite temporelle.
Après filtre de redondance (|r| > 0,90 sur le train), **22 variables** sont retenues.

### 3. Préparation rigoureuse

| Élément | Choix |
| --- | --- |
| Découpage | chronologique **70 / 15 / 15 %** (jamais aléatoire) |
| Train | 2009-01 → 2014-08 — 48 987 h → 48 958 fenêtres |
| Validation | 2014-08 → 2015-10 — 10 497 h → 10 468 fenêtres |
| Test | 2015-10 → 2017-01 — 10 498 h → 10 469 fenêtres |
| Normalisation | `StandardScaler` **ajusté sur le train uniquement** (entrées **et** cible) |
| Fenêtre | 24 h d'historique, cible à **+6 h** |
| Fenêtrage | `sliding_window_view`, fenêtres construites **à l'intérieur** de chaque split |
| Vérification | assertion explicite : `cible(i) == T(t_i + 6 h)` ; `entrée(i, −1) == T(t_i)` |

### 4. Protocole d'expérimentation identique pour tous les réseaux

Perte **MAE**, optimiseur **Adam (1e-3)**, **early stopping** (`val_loss`, patience 5, meilleurs
poids restaurés), **30 époques max**, `batch_size = 256`. Le jeu de test n'est utilisé qu'une
seule fois, à la fin — jamais pour l'arrêt ou la sélection.

---

## 📊 Résultats (jeu de test, horizon +6 h)

| Modèle | MAE (°C) ↓ | RMSE (°C) | R² | Skill vs persistance |
| --- | --- | --- | --- | --- |
| **GRU** | **1,257** | **1,633** | **0,956** | **+58,1 %** |
| LSTM | 1,299 | 1,672 | 0,954 | +56,8 % |
| Ridge (linéaire) | 1,521 | 1,947 | 0,938 | +49,4 % |
| MLP (dense) | 1,644 | 2,079 | 0,929 | +45,3 % |
| CNN 1D | 1,735 | 2,217 | 0,919 | +42,2 % |
| Persistance saisonnière | 2,489 | 3,235 | 0,827 | +17,1 % |
| Persistance | 3,003 | 3,996 | 0,737 | 0 % |
| Climatologie | 3,639 | 4,616 | 0,649 | −21,2 % |

### Interprétations

* **Le GRU gagne**, suivi de près par le LSTM : les portes récurrentes filtrent l'information
  utile sur 24 h, là où un MLP doit apprendre 24 × 22 = 528 entrées indépendantes.
* **La meilleure référence triviale n'est pas la persistance** mais la **persistance
  saisonnière** (« même heure hier ») : à 6 h d'échéance, le retour du cycle diurne compte autant
  que l'état instantané. C'est le vrai seuil à battre — le GRU l'abaisse de **49,5 %**.
* **Ridge reste à 0,26 °C du GRU** : dans les features construites, le signal est **largement
  linéaire**. La non-linéarité apporte un gain réel mais modeste ; le gain décisif vient des
  variables, pas de la profondeur.
* Le **MLP** perd 23,5 % de MAE face au GRU : aplatir la fenêtre détruit la chronologie.
* **Apprentissage** : MLP et CNN **sur-apprennent** (train ≈ 1,3 °C, validation 4–5 °C),
  GRU et LSTM restent stables (validation ≈ 1,5 °C) — l'écart train/validation est le meilleur
  diagnostic, plus informatif qu'une MAE de test seule.

### Analyse des erreurs

* **49,4 %** des prédictions à moins de 1 °C, **80,1 %** à moins de 2 °C, **93,0 %** à moins de
  3 °C ; biais quasi nul (−0,06 °C), résidus presque gaussiens (σ = 1,63 °C) avec des queues épaisses.
* Erreur **maximale l'après-midi (13 h)** et **minimale la nuit (5 h)** — inverse de la stabilité
  atmosphérique ; plus forte **en été** (convection, orages).
* Erreur croissante **aux températures extrêmes** : les pointes sont atténuées (régression vers la
  moyenne, inhérente à une perte MAE sur une distribution déséquilibrée).
* Les pires cas correspondent à des **chutes de pression + renforcement du vent** : passages de
  front, information absente de l'historique local.

### Influence de l'horizon

| Horizon | GRU | Persistance | Persistance saisonnière | Climatologie |
| --- | --- | --- | --- | --- |
| 1 h | **0,368** | 0,645 | 2,489 | 3,638 |
| 3 h | **0,832** | 1,725 | 2,489 | 3,638 |
| 6 h | **1,258** | 3,003 | 2,489 | 3,639 |
| 12 h | **1,792** | 4,195 | 2,490 | 3,641 |
| 24 h | **2,178** | 4,195 | 2,490 | 3,643 |

* La MAE du GRU est **multipliée par 5,9** entre 1 h et 24 h : dégradation monotone, cohérente
  avec la décroissance de l'autocorrélation.
* **Le classement des références s'inverse** : à 1 h la persistance est excellente, à 24 h c'est
  la persistance saisonnière qui devient la meilleure référence triviale (2,49 °C).
* À 24 h, le GRU (2,18 °C) bat encore les deux références — la mémoire longue (moyennes 72 h,
  cycle annuel, tendance barométrique) prend le relais de l'information instantanée.

### Apport du feature engineering

| Configuration (même GRU, même protocole) | MAE (°C) |
| --- | --- |
| Variables brutes seules | 1,482 |
| **Brutes + variables construites** | **1,257** |

→ **−15,2 %** de MAE. L'**importance par permutation** confirme : `T (degC)` est la variable
décisive (la détruire coûte 1,96 °C de MAE), puis viennent `hour_sin`, `T_diff1h`, `wvx`,
`hour_cos`, `T_diff3h`, `p_diff1h`, `T_mean72h` — les variables construites représentent
**≈ 41 %** de l'importance positive cumulée.

---

## 🛠️ Technologies

Python 3.12 · NumPy · Pandas · Matplotlib · Seaborn · scikit-learn · TensorFlow 2.17 / Keras

---

## ▶️ Exécution

```bash
# 1. Dépendances
pip install -r requirements.txt

# 2. Lancer le notebook
jupyter notebook jena_climate.ipynb
# ou, sans interface :
jupyter nbconvert --to notebook --execute --inplace jena_climate.ipynb
```

Le notebook est **entièrement exécutable de bout en bout** (`Kernel → Restart & Run All`) :
**94 cellules**, **17 figures**, une dizaine de minutes sur **2 cœurs CPU** (dont 142 s
d'entraînement effectif pour les 10 réseaux, le reste étant les figures et les calculs de
features). Aucune donnée externe n'est nécessaire : le fichier `jena_climate_2009_2016.csv.gz`
doit simplement être à la racine du projet.

```
.
├── jena_climate.ipynb               # notebook complet, exécuté, interprété
├── jena_climate_2009_2016.csv.gz    # données brutes
├── requirements.txt
└── README.md
```

---

## 🧭 Corrections par rapport à la première version

| Problème initial | Correction |
| --- | --- |
| Normalisation min-max ajustée séparément sur train / val / test | `StandardScaler` ajusté **sur le train**, appliqué tel quel ailleurs |
| Cible non normalisée alors que les entrées l'étaient | entrées **et** cible standardisées, métriques reconverties en °C |
| « 1 jour futur » annoncé, mais cible = échantillon **suivant** (+10 min) | horizon **explicite** (`HORIZON`), alignement vérifié par assertion |
| Décalage de 5 pas entre `y_start = past` et l'index réel de la cible | fenêtrage exact par `sliding_window_view` |
| RNN/LSTM/GRU entraînés 1–3 époques, denses 10 → comparaison invalide | protocole unique + early stopping pour tous |
| `batch_size = len(...)` : un seul batch, `X_train` écrasé par la boucle | tenseurs NumPy explicites, mini-batches |
| Aucune interprétation, cellules éclatées, variables réutilisées | notebook structuré, 13 sections, interprétation sous chaque figure |
| Pas d'étude d'horizon, pas d'ablation, pas d'importance des variables | §10 (horizon), §11 (ablation + permutation) |

---

## 🔮 Perspectives

* Prévision **multi-horizon** (seq2seq, Transformer) avec propagation d'erreur maîtrisée.
* Prévision **probabiliste** (quantiles, Monte-Carlo dropout) pour des intervalles d'incertitude.
* Variables **exogènes** : rayonnement, nébulosité, réanalyse ERA5, sorties de modèle numérique.
* Optimisation d'hyperparamètres (KerasTuner) et validation croisée à fenêtre glissante.
* Déploiement : API FastAPI ou tableau de bord Streamlit.

---

## 👤 Auteur

**Alex Alkhatib** — Projet Deep Learning, prévision temporelle.

## 📄 Licence

MIT License — Copyright (c) 2025 Alex Alkhatib
