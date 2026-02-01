# EY AI & Data Challenge 2026 - Synthese Complete

## Objectif
Developper un modele ML pour **predire la qualite de l'eau** dans les rivieres d'Afrique du Sud et **identifier les facteurs cles** d'influence.

---

## Les 3 Parametres a Predire

| Parametre | Unite | Seuil "Bon" | % Bon (training) |
|-----------|-------|-------------|------------------|
| **Total Alkalinity** | mg/L | 20-200 | 78% |
| **Electrical Conductance** | uS/cm | < 800 | 84% |
| **Dissolved Reactive Phosphorus** | ug/L | < 100 | 84% |

### Facteurs d'Influence par Parametre
- **Alcalinite** : geologie (roches carbonatees), mines, urbanisation, agriculture
- **EC (salinite)** : climat, geologie, agriculture, mines, eaux usees
- **DRP (phosphore)** : ruissellement agricole, eaux usees, industrie

---

## Donnees

| | Training | Validation |
|---|----------|------------|
| Echantillons totaux | 27 957 | 600 |
| Mesures uniques | 9 319 | 200 |
| Stations | 162 | 24 |
| Rivieres | 86 | 19 |
| Periode | 2011-2015 | 2011-2015 |
| **Regions** | Nord/Centre SA | **Sud/Est SA (differentes!)** |

### Point Critique
La validation se fait sur des **regions geographiques differentes** du training. La generalisation spatiale est donc cruciale pour performer.

---

## Benchmark Actuel

### Performance Interne (70/30 split)
| Parametre | R² Train | R² Test |
|-----------|----------|---------|
| Total Alkalinity | 0.903 | 0.546 |
| Electrical Conductance | 0.918 | 0.585 |
| Dissolved Reactive Phosphorus | 0.882 | 0.529 |

### Performance Leaderboard
- **Score Benchmark** : R² = 0.20 (moyenne des 3 parametres)
- **Objectif minimum** : R² = 0.40 pour certificat de completion

### Features Actuelles du Benchmark
**Landsat (4 features):**
- SWIR22 (Shortwave Infrared 2)
- NDMI (Normalized Difference Moisture Index)
- MNDWI (Modified Normalized Difference Water Index)
- Bandes brutes: NIR, Green, SWIR16

**TerraClimate (1 feature sur 14 disponibles):**
- PET (Potential Evapotranspiration)

**Algorithme:**
- RandomForestRegressor (n_estimators=100)
- StandardScaler pour normalisation
- Imputation par mediane pour valeurs manquantes

---

## Datasets de Features Disponibles

### Landsat (NASA via Microsoft Planetary Computer)
- **Resolution** : 30m spatial
- **Revisite** : 8-16 jours
- **Bandes disponibles** : Blue, Green, Red, NIR, SWIR16, SWIR22, etc.
- **Indices calculables** : NDVI, NDWI, NDMI, MNDWI, EVI, SAVI, etc.
- **Utilite** : detection vegetation, eau, urbanisation, agriculture

### TerraClimate (14 variables disponibles)
- **Resolution** : 4km spatial, mensuel
- **Periode** : depuis 1958

**Variables mesurees:**
| Variable | Description |
|----------|-------------|
| tmax | Temperature maximale |
| tmin | Temperature minimale |
| vap | Pression de vapeur |
| ppt | Precipitation accumulee |
| srad | Radiation solaire |
| ws | Vitesse du vent |

**Variables derivees:**
| Variable | Description |
|----------|-------------|
| aet | Evapotranspiration reelle |
| pet | Evapotranspiration potentielle |
| q | Ruissellement |
| def | Deficit hydrique |
| soil | Humidite du sol |
| swe | Equivalent eau-neige |
| PDSI | Indice de secheresse Palmer |
| vpd | Deficit de pression de vapeur |

---

## Zones Geographiques - Qualite de l'Eau

### Mauvaise qualite (zones urbaines/industrielles)
- Cape Town
- Pretoria
- Johannesburg

### Bonne qualite (zones naturelles)
- Cote est (region de Durban)
- Kruger National Park

---

## Pistes d'Amelioration

### 1. Feature Engineering - Landsat
- [ ] Ajouter NDVI (vegetation)
- [ ] Ajouter autres indices spectraux (EVI, SAVI, etc.)
- [ ] Tester differentes tailles de buffer (50m, 150m, 200m)
- [ ] Utiliser statistiques temporelles (moyenne sur periode)

### 2. Feature Engineering - TerraClimate
- [ ] Ajouter les 13 autres variables (ppt, tmax, tmin, soil, q, etc.)
- [ ] Creer des features temporelles (moyennes saisonnieres)
- [ ] Features de lag (conditions des mois precedents)

### 3. Features Geospatiales Additionnelles
- [ ] Distance aux zones urbaines
- [ ] Distance aux zones agricoles
- [ ] Densite de population
- [ ] Land use / land cover
- [ ] Elevation / pente
- [ ] Distance aux mines

### 4. Datasets Externes Potentiels
- [ ] OpenStreetMap (urbanisation, routes)
- [ ] Global Land Cover (ESA)
- [ ] SRTM (elevation)
- [ ] WorldPop (population)
- [ ] Geology maps

### 5. Algorithmes Avances
- [ ] XGBoost
- [ ] LightGBM
- [ ] CatBoost
- [ ] Stacking/Ensemble
- [ ] Neural Networks

### 6. Techniques Avancees
- [ ] Hyperparameter tuning (GridSearch, Optuna)
- [ ] Feature selection (importance, correlation)
- [ ] Cross-validation spatiale
- [ ] Modeles separes par parametre
- [ ] Target transformation (log, Box-Cox)

---

## Contraintes Techniques

- **Langage** : Python uniquement
- **Packages** : open-source publics
- **Donnees** : sources publiques referenceees
- **Environnement recommande** : Snowflake (120 jours gratuits)
- **Soumission** : fichier CSV selon template fourni
- **Max soumissions** : 5 par jour

---

## Calendrier

| Date | Evenement |
|------|-----------|
| 20 janvier 2026 | Ouverture du challenge |
| 13 mars 2026 (14:00 UTC) | Cloture des soumissions |
| 31 mars 2026 | Demi-finale (Top 10) |
| 19 avril 2026 | Finale (Top 5) |
| 6 mai 2026 | Annonce du gagnant |

---

## Prix

- **1er** : 5 000 USD + invitation Snowflake Summit (San Francisco)
- **2eme** : 3 000 USD
- **3eme** : 2 000 USD

---

## Structure des Fichiers du Projet

```
8_ey_challenge/
├── challenge_documents/
│   ├── overview.txt
│   ├── data_description.txt
│   ├── tips.txt
│   ├── terms and conditions.txt
│   └── 2026_EY_AI_&_Data_Challenge_Participant_Guidance.pdf
├── challenge_input_files/
│   ├── water_quality_training_dataset.csv
│   └── submission_template.csv
├── Jupyter Notebook Package/
│   ├── Benchmark_Model_Notebook.ipynb
│   ├── Landsat_Data_Extraction_Notebook.ipynb
│   ├── Landsat_Demonstration_Notebook.ipynb
│   ├── TerraClimate_Data_Extraction_Notebook.ipynb
│   ├── TerraClimate_Demonstration_Notebook.ipynb
│   ├── requirements.txt
│   ├── landsat_features_training.csv
│   ├── landsat_features_validation.csv
│   ├── terraclimate_features_training.csv
│   ├── terraclimate_features_validation.csv
│   ├── water_quality_training_dataset.csv
│   └── submission_template.csv
├── NOTES_PROJET.md
└── SYNTHESE_PROJET.md
```

---

## Prochaines Etapes Immediates

1. [ ] Analyser les donnees d'entrainement (EDA complet)
2. [ ] Explorer correlations entre features et targets
3. [ ] Extraire toutes les variables TerraClimate
4. [ ] Ajouter indices Landsat supplementaires
5. [ ] Tester XGBoost/LightGBM
6. [ ] Implementer cross-validation spatiale
7. [ ] Soumettre premiere prediction amelioree

---

*Document genere le 31 janvier 2026*
