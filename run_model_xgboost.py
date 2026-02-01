"""
EY AI & Data Challenge 2026 - XGBoost Model
Test avec XGBoost sur differentes configurations de features
"""

import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import r2_score, mean_squared_error
from xgboost import XGBRegressor
import os

# Configuration
BASE_DIR = r"e:\0_projects\8_ey_challenge\Jupyter Notebook Package"
EXTENDED_DIR = r"e:\0_projects\8_ey_challenge"

print("=" * 60)
print("EY Challenge - XGBoost Model")
print("=" * 60)

# =============================================================================
# 1. CHARGEMENT
# =============================================================================
print("\n[1/5] Chargement des donnees...")

water_quality_df = pd.read_csv(os.path.join(BASE_DIR, 'water_quality_training_dataset.csv'))
landsat_train = pd.read_csv(os.path.join(BASE_DIR, 'landsat_features_training.csv'))
terraclimate_train = pd.read_csv(os.path.join(EXTENDED_DIR, 'terraclimate_extended_training.csv'))

submission_template = pd.read_csv(os.path.join(BASE_DIR, 'submission_template.csv'))
landsat_val = pd.read_csv(os.path.join(BASE_DIR, 'landsat_features_validation.csv'))
terraclimate_val = pd.read_csv(os.path.join(EXTENDED_DIR, 'terraclimate_extended_validation.csv'))

print(f"  Training: {water_quality_df.shape[0]} samples")

# =============================================================================
# 2. PREPARATION
# =============================================================================
print("\n[2/5] Preparation des donnees...")

# Toutes les features disponibles
landsat_features = ['nir', 'green', 'swir16', 'swir22', 'NDMI', 'MNDWI']
terraclimate_features = ['ppt', 'tmax', 'tmin', 'q', 'soil', 'def', 'aet', 'vpd']
all_features = landsat_features + terraclimate_features

target_cols = ['Total Alkalinity', 'Electrical Conductance', 'Dissolved Reactive Phosphorus']

# Construire dataset
train_data = water_quality_df.copy()
for col in landsat_features:
    train_data[col] = landsat_train[col].values
for col in terraclimate_features:
    train_data[col] = terraclimate_train[col].values

# Imputer
train_data[all_features] = train_data[all_features].fillna(train_data[all_features].median())

print(f"  Features: {len(all_features)}")

# =============================================================================
# 3. ENTRAINEMENT XGBOOST
# =============================================================================
print("\n[3/5] Entrainement XGBoost...")

def train_xgboost(X, y):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = XGBRegressor(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1,
        verbosity=0
    )
    model.fit(X_train_scaled, y_train)

    y_train_pred = model.predict(X_train_scaled)
    r2_train = r2_score(y_train, y_train_pred)

    y_test_pred = model.predict(X_test_scaled)
    r2_test = r2_score(y_test, y_test_pred)
    rmse_test = np.sqrt(mean_squared_error(y_test, y_test_pred))

    # Feature importance
    importance = dict(zip(all_features, model.feature_importances_))

    return {'model': model, 'scaler': scaler, 'r2_train': r2_train, 'r2_test': r2_test,
            'rmse_test': rmse_test, 'importance': importance}

X = train_data[all_features]
models = {}

for target in target_cols:
    y = train_data[target]
    result = train_xgboost(X, y)
    models[target] = result
    print(f"  {target}:")
    print(f"    Train R2: {result['r2_train']:.3f} | Test R2: {result['r2_test']:.3f} | RMSE: {result['rmse_test']:.1f}")

# =============================================================================
# 4. COMPARAISON
# =============================================================================
print("\n[4/5] Comparaison des performances...")

mean_r2 = np.mean([models[t]['r2_test'] for t in target_cols])

print("\n  | Modele                    | Alkalinity | Conductance | Phosphorus | Moyenne |")
print("  |---------------------------|------------|-------------|------------|---------|")
print(f"  | Benchmark RF (4 feat)     |   0.546    |    0.585    |   0.529    |  0.553  |")
print(f"  | Extended RF (14 feat)     |   0.534    |    0.541    |   0.425    |  0.500  |")

r2_vals = [models[t]['r2_test'] for t in target_cols]
print(f"  | XGBoost (14 feat)         |   {r2_vals[0]:.3f}    |    {r2_vals[1]:.3f}    |   {r2_vals[2]:.3f}    |  {mean_r2:.3f}  |")

# Feature importance moyenne
print("\n  Top 5 Features (XGBoost):")
avg_imp = {}
for f in all_features:
    avg_imp[f] = np.mean([models[t]['importance'][f] for t in target_cols])
sorted_imp = sorted(avg_imp.items(), key=lambda x: x[1], reverse=True)[:5]
for f, imp in sorted_imp:
    print(f"    {f:8s}: {imp:.3f}")

# =============================================================================
# 5. PREDICTIONS
# =============================================================================
print("\n[5/5] Generation des predictions...")

val_data = pd.DataFrame()
val_data['Latitude'] = submission_template['Latitude']
val_data['Longitude'] = submission_template['Longitude']
val_data['Sample Date'] = submission_template['Sample Date']

for col in landsat_features:
    val_data[col] = landsat_val[col].values
for col in terraclimate_features:
    val_data[col] = terraclimate_val[col].values

val_data[all_features] = val_data[all_features].fillna(train_data[all_features].median())
X_val = val_data[all_features]

predictions = {}
for target in target_cols:
    X_val_scaled = models[target]['scaler'].transform(X_val)
    predictions[target] = models[target]['model'].predict(X_val_scaled)

submission_df = pd.DataFrame({
    'Latitude': submission_template['Latitude'],
    'Longitude': submission_template['Longitude'],
    'Sample Date': submission_template['Sample Date'],
    'Total Alkalinity': predictions['Total Alkalinity'],
    'Electrical Conductance': predictions['Electrical Conductance'],
    'Dissolved Reactive Phosphorus': predictions['Dissolved Reactive Phosphorus']
})

output_path = os.path.join(EXTENDED_DIR, 'submission_xgboost.csv')
submission_df.to_csv(output_path, index=False)

# =============================================================================
# RESUME
# =============================================================================
print("\n" + "=" * 60)
print("RESULTATS XGBOOST")
print("=" * 60)
print(f"\nMoyenne R2 Test: {mean_r2:.3f}")
print(f"  vs Benchmark RF: {'+' if mean_r2 > 0.553 else ''}{mean_r2 - 0.553:.3f}")
print(f"\nFichier: {output_path}")
print("=" * 60)
