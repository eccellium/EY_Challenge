# EY AI & Data Challenge 2026 - Notes de Projet

## Idees de Noms d'Equipe
- **Amanzi Analytics** (recommande) - "Amanzi" = eau en Zoulou
- AquaMetrics, ClearFlow AI, HydroSense, WaterWise
- Ubuntu Data, Maji Minds, River Rand
- BlueHorizon, Watershed AI, FlowCast, AquaOracle
- Deep Blue Learning, H2O, The Outliers

---

## Resume du Challenge

### Objectif
Developper un modele ML pour **predire la qualite de l'eau** dans les rivieres d'Afrique du Sud ET **identifier les facteurs cles** qui l'influencent.

### Dates Cles
- **Ouverture** : 20 janvier 2026 (10:00 UTC)
- **Cloture soumissions** : 13 mars 2026 (14:00 UTC)
- **Demi-finale (Top 10)** : 31 mars 2026
- **Finale (Top 5)** : 19 avril 2026
- **Annonce gagnant** : 6 mai 2026

### Prix
- 1er : 5 000 USD + invitation Snowflake Summit
- 2eme : 3 000 USD
- 3eme : 2 000 USD

---

## Les 3 Parametres a Predire

| Parametre | Unite | Seuil "Bonne qualite" | % Bon dans training |
|-----------|-------|----------------------|---------------------|
| Alcalinite totale | mg/L | 20-200 | 78% |
| Conductance electrique (EC) | uS/cm | < 800 | 84% |
| Phosphore reactif dissous (DRP) | ug/L | < 100 | 84% |

### Facteurs d'Influence
- **Alcalinite** : geologie (roches carbonatees), mines, urbanisation, agriculture
- **EC (salinite)** : climat, geologie, agriculture, mines, eaux usees
- **DRP (phosphore)** : ruissellement agricole, eaux usees, industrie

---

## Donnees

### Training Data
- 27 957 echantillons totaux
- 9 319 mesures uniques (lieu + date)
- 162 stations de mesure
- 86 rivieres
- Periode : 2011-2015

### Validation Data
- 600 echantillons totaux
- 200 mesures uniques
- 24 stations de mesure
- 19 rivieres
- **Regions DIFFERENTES du training** (generalisation spatiale cruciale)

### Score
- **Moyenne R2** sur les 3 parametres
- Benchmark fourni : R2 = 0.20 (a ameliorer significativement)
- Score minimum 0.4 R2 pour certificat de completion

---

## Datasets de Features Disponibles

### Landsat (NASA)
- Resolution : 30m spatial
- Revisite : 8-16 jours
- Source : Microsoft Planetary Computer
- Variables : bandes spectrales, NDVI (vegetation)
- Utilite : proximite urbanisation/agriculture

### TerraClimate
- Resolution : 4km spatial, mensuel
- Depuis 1958
- 14 variables :
  - Mesurees : tmax, tmin, vap, ppt (precip), srad (radiation), ws (vent)
  - Derivees : aet, pet, q (ruissellement), def, soil (humidite), swe (neige), PDSI (secheresse), vpd

---

## Pistes d'Amelioration Suggerees

1. Explorer plus de bandes/indices Landsat
2. Explorer tous les parametres TerraClimate
3. Proximite spatiale (vegetation, eau, urbanisation)
4. Datasets satellites/climat additionnels (publics)
5. Optimisation features par parametre
6. Algorithmes avances (XGBoost, LightGBM, etc.)
7. Hyperparameter tuning
8. Preprocessing avance

---

## Zones Geographiques

### Mauvaise qualite d'eau
- Cape Town
- Pretoria
- Johannesburg

### Bonne qualite d'eau
- Cote est (Durban)
- Kruger National Park

---

## Exigences Techniques

- **Langage** : Python uniquement
- **Packages** : open-source publics
- **Donnees** : sources publiques referenceees
- **Environnement recommande** : Snowflake (120 jours gratuits)
- **Soumission** : fichier CSV selon template fourni
- **Max soumissions** : 5 par jour

---

## Documents de Reference

- `challenge_documents/terms and conditions.txt` - Conditions generales
- `challenge_documents/overview.txt` - Apercu du challenge
- `challenge_documents/2026_EY_AI_&_Data_Challenge_Participant_Guidance.pdf` - Guide complet

---

## Prochaines Etapes

1. [ ] Telecharger les notebooks et donnees depuis challenge.ey.com
2. [ ] Executer le notebook benchmark
3. [ ] Analyser les donnees d'entrainement
4. [ ] Explorer les features Landsat et TerraClimate
5. [ ] Rechercher des datasets complementaires
6. [ ] Developper et optimiser le modele
7. [ ] Soumettre les predictions

---

*Derniere mise a jour : 31 janvier 2026*
