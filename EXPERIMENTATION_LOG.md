# EY AI & Data Challenge 2026 - Journal d'Experimentation

## Objectif
Predire la qualite de l'eau dans les rivieres d'Afrique du Sud via 3 parametres:
- Total Alkalinity (mg/L)
- Electrical Conductance (uS/cm)
- Dissolved Reactive Phosphorus (ug/L)

---

## 1. Analyse du Benchmark Initial

### Configuration Benchmark (fourni par EY)
- **Algorithme**: RandomForestRegressor (n_estimators=100)
- **Features**: 4 features
  - Landsat: swir22, NDMI, MNDWI
  - TerraClimate: pet (evapotranspiration potentielle)
- **Performance**: R² Test = 0.553

| Parametre | R² Train | R² Test |
|-----------|----------|---------|
| Total Alkalinity | 0.903 | 0.546 |
| Electrical Conductance | 0.918 | 0.585 |
| Dissolved Reactive Phosphorus | 0.882 | 0.529 |

### Observation
Gap important Train/Test → signe d'overfitting potentiel.

---

## 2. Hypothese 1: Ajouter plus de features TerraClimate

### Raisonnement
Le benchmark n'utilise que `pet` parmi les 14 variables TerraClimate disponibles.
Hypothese: ajouter les autres variables climatiques (precipitation, temperature, humidite du sol) pourrait ameliorer les predictions.

### Action
Extraction des 8 variables TerraClimate:
- ppt (precipitation)
- tmax, tmin (temperatures)
- q (ruissellement)
- soil (humidite du sol)
- def (deficit hydrique)
- aet (evapotranspiration reelle)
- vpd (deficit pression vapeur)

### Resultat: Extended Model (14 features)
| Modele | Features | R² Test |
|--------|----------|---------|
| Benchmark | 4 | 0.553 |
| Extended RF | 14 | 0.500 |

**Conclusion**: Performance DEGRADEE (-0.053). Ajouter plus de features = plus de bruit.

---

## 3. Hypothese 2: Feature Importance Analysis

### Raisonnement
Identifier quelles features contribuent le plus aux predictions.

### Methode
Analyse de `feature_importances_` du RandomForest sur les 14 features.

### Resultats
```
soil    : 0.203  (20.3%) ← Top 1
vpd     : 0.108  (10.8%)
MNDWI   : 0.081  (8.1%)
tmin    : 0.081  (8.1%)
def     : 0.067  (6.7%)
swir22  : 0.066  (6.6%)
...
q       : 0.015  (1.5%) ← Moins important
```

**Conclusion**: `soil` (humidite du sol) est la feature la plus importante, non utilisee dans le benchmark.

---

## 4. Hypothese 3: Top Features Only

### Raisonnement
Garder uniquement les features les plus importantes pour reduire le bruit.

### Action
Modele avec 8 top features: soil, vpd, MNDWI, tmin, def, swir22, green, nir

### Resultat
| Modele | R² Test |
|--------|---------|
| Top Features (8) | 0.452 |

**Conclusion**: Performance encore plus degradee. Les 4 features du benchmark sont bien calibrees.

---

## 5. Hypothese 4: XGBoost vs RandomForest

### Raisonnement
XGBoost est souvent plus performant que RandomForest sur les donnees tabulaires.

### Resultats
| Algorithme | Features | R² Test |
|------------|----------|---------|
| RF | 4 benchmark | 0.553 |
| XGBoost | 14 | 0.508 |
| XGBoost | 4 benchmark | 0.498 |

**Conclusion**: XGBoost ne fait pas mieux que RF sur ce dataset.

---

## 6. Solution Finale: Approche Hybride

### Insight Cle
Combiner les features du benchmark avec `soil` (notre decouverte).

### 4 Options Testees

#### Option 1: Hybride Simple (benchmark + soil)
- Features: swir22, NDMI, MNDWI, pet, **soil**
- R² Test: **0.606** (+0.053 vs benchmark)

#### Option 2: Feature Engineering
- Features de base + ratios/interactions
- R² Test: 0.589 (+0.036 vs benchmark)

#### Option 3: Hyperparameter Tuning
- GridSearchCV sur Option 1
- Meilleurs params: n_estimators=300, max_depth=None
- R² Test: **0.609** (+0.056 vs benchmark) ← **MEILLEUR**

#### Option 4: Modeles Separes par Target
- Features differentes par parametre
- R² Test: 0.535 (-0.018 vs benchmark)

---

## 7. Configuration Finale Retenue

### Modele
- **Algorithme**: RandomForestRegressor
- **Features** (5): swir22, NDMI, MNDWI, pet, soil
- **Hyperparametres**:
  - Total Alkalinity: n_estimators=300, max_depth=None
  - Electrical Conductance: n_estimators=300, max_depth=None
  - Dissolved Reactive Phosphorus: n_estimators=200, max_depth=None

### Performance
| Parametre | R² Test |
|-----------|---------|
| Total Alkalinity | 0.610 |
| Electrical Conductance | 0.665 |
| Dissolved Reactive Phosphorus | 0.552 |
| **Moyenne** | **0.609** |

### Amelioration
- vs Benchmark: **+10.1%** (0.553 → 0.609)
- Feature cle ajoutee: `soil` (humidite du sol)

---

## 8. Fichiers Generes

| Fichier | Description |
|---------|-------------|
| `submission_optimized.csv` | Fichier de soumission final |
| `terraclimate_extended_training.csv` | Features TerraClimate training (8 vars) |
| `terraclimate_extended_validation.csv` | Features TerraClimate validation (8 vars) |
| `run_model_extended.py` | Script modele 14 features |
| `run_model_xgboost.py` | Script XGBoost |
| `run_model_top_features.py` | Script top features |

---

## 9. Lecons Apprises

1. **Plus de features ≠ meilleure performance** - Le benchmark avec 4 features etait bien calibre
2. **Feature Importance est crucial** - A permis d'identifier `soil` comme feature cle
3. **Hybride > Tout refaire** - Ajouter 1 feature pertinente au benchmark > refaire tout le modele
4. **Hyperparameter tuning apporte peu** - Seulement +0.003 sur ce dataset
5. **L'algorithme compte moins que les features** - XGBoost n'a pas fait mieux que RF

---

## 10. Pistes Futures

- [ ] Cross-validation spatiale (les regions de validation sont differentes)
- [ ] Features temporelles (lag, moyennes saisonnieres)
- [ ] Donnees externes (elevation, land use, distance aux mines)
- [ ] Ensemble de modeles
- [ ] Neural Networks

---

*Document genere le 1er fevrier 2026*
