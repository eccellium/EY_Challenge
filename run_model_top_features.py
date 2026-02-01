"""
EY AI & Data Challenge 2026 - Modele Top Features
Utilise seulement les features les plus importantes
"""

import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error
import os

# Configuration
BASE_DIR = r"e:\0_projects\8_ey_challenge\Jupyter Notebook Package"
EXTENDED_DIR = r"e:\0_projects\8_ey_challenge"

print("=" * 60)
print("EY Challenge - Modele Top Features")
print("=" * 60)

# =============================================================================
# 1. CHARGEMENT DES DONNEES
# =============================================================================
print("\n[1/5] Chargement des donnees...")

# Training
water_quality_df = pd.read_csv(os.path.join(BASE_DIR, 'water_quality_training_dataset.csv'))
landsat_train = pd.read_csv(os.path.join(BASE_DIR, 'landsat_features_training.csv'))
terraclimate_train = pd.read_csv(os.path.join(EXTENDED_DIR, 'terraclimate_extended_training.csv'))

# Validation
submission_template = pd.read_csv(os.path.join(BASE_DIR, 'submission_template.csv'))
landsat_val = pd.read_csv(os.path.join(BASE_DIR, 'landsat_features_validation.csv'))
terraclimate_val = pd.read_csv(os.path.join(EXTENDED_DIR, 'terraclimate_extended_validation.csv'))

print(f"  Training: {water_quality_df.shape[0]} samples")
print(f"  Validation: {submission_template.shape[0]} samples")

# =============================================================================
# 2. SELECTION DES TOP FEATURES
# =============================================================================
print("\n[2/5] Selection des top features...")

# Top features identifiees par importance (>5%)
top_features = ['soil', 'vpd', 'MNDWI', 'tmin', 'def', 'swir22', 'green', 'nir']

print(f"  Features selectionnees ({len(top_features)}): {top_features}")

# Targets
target_cols = ['Total Alkalinity', 'Electrical Conductance', 'Dissolved Reactive Phosphorus']

# Construire dataset training
train_data = water_quality_df.copy()

# Ajouter les features
for col in top_features:
    if col in landsat_train.columns:
        train_data[col] = landsat_train[col].values
    elif col in terraclimate_train.columns:
        train_data[col] = terraclimate_train[col].values

# Imputer valeurs manquantes
missing_before = train_data[top_features].isna().sum().sum()
train_data[top_features] = train_data[top_features].fillna(train_data[top_features].median())
print(f"  Valeurs manquantes: {missing_before} -> 0")

X = train_data[top_features]

# =============================================================================
# 3. ENTRAINEMENT
# =============================================================================
print("\n[3/5] Entrainement des modeles...")

def train_and_evaluate(X, y, param_name):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1, max_depth=12)
    model.fit(X_train_scaled, y_train)

    y_train_pred = model.predict(X_train_scaled)
    r2_train = r2_score(y_train, y_train_pred)

    y_test_pred = model.predict(X_test_scaled)
    r2_test = r2_score(y_test, y_test_pred)
    rmse_test = np.sqrt(mean_squared_error(y_test, y_test_pred))

    return {'model': model, 'scaler': scaler, 'r2_train': r2_train, 'r2_test': r2_test, 'rmse_test': rmse_test}

models = {}
results = []

for target in target_cols:
    y = train_data[target]
    result = train_and_evaluate(X, y, target)
    models[target] = result

    print(f"  {target}:")
    print(f"    Train R2: {result['r2_train']:.3f} | Test R2: {result['r2_test']:.3f} | RMSE: {result['rmse_test']:.1f}")

    results.append({'Parameter': target, 'R2_Train': result['r2_train'], 'R2_Test': result['r2_test']})

# =============================================================================
# 4. COMPARAISON
# =============================================================================
print("\n[4/5] Comparaison des performances...")

results_df = pd.DataFrame(results)
mean_r2_test = results_df['R2_Test'].mean()

print("\n  | Modele              | Alkalinity | Conductance | Phosphorus | Moyenne |")
print("  |---------------------|------------|-------------|------------|---------|")
print(f"  | Benchmark (4 feat)  |   0.546    |    0.585    |   0.529    |  0.553  |")
print(f"  | Extended (14 feat)  |   0.534    |    0.541    |   0.425    |  0.500  |")

r2_vals = [models[t]['r2_test'] for t in target_cols]
print(f"  | Top Features (8)    |   {r2_vals[0]:.3f}    |    {r2_vals[1]:.3f}    |   {r2_vals[2]:.3f}    |  {mean_r2_test:.3f}  |")

# =============================================================================
# 5. PREDICTIONS
# =============================================================================
print("\n[5/5] Generation des predictions...")

# Preparer validation
val_data = pd.DataFrame()
val_data['Latitude'] = submission_template['Latitude']
val_data['Longitude'] = submission_template['Longitude']
val_data['Sample Date'] = submission_template['Sample Date']

for col in top_features:
    if col in landsat_val.columns:
        val_data[col] = landsat_val[col].values
    elif col in terraclimate_val.columns:
        val_data[col] = terraclimate_val[col].values

val_data[top_features] = val_data[top_features].fillna(train_data[top_features].median())
X_val = val_data[top_features]

predictions = {}
for target in target_cols:
    model_info = models[target]
    X_val_scaled = model_info['scaler'].transform(X_val)
    pred = model_info['model'].predict(X_val_scaled)
    predictions[target] = pred

submission_df = pd.DataFrame({
    'Latitude': submission_template['Latitude'],
    'Longitude': submission_template['Longitude'],
    'Sample Date': submission_template['Sample Date'],
    'Total Alkalinity': predictions['Total Alkalinity'],
    'Electrical Conductance': predictions['Electrical Conductance'],
    'Dissolved Reactive Phosphorus': predictions['Dissolved Reactive Phosphorus']
})

output_path = os.path.join(EXTENDED_DIR, 'submission_top_features.csv')
submission_df.to_csv(output_path, index=False)

# =============================================================================
# RESUME
# =============================================================================
print("\n" + "=" * 60)
print("RESULTATS")
print("=" * 60)
print(f"\nFeatures: {top_features}")
print(f"\nMoyenne R2 Test: {mean_r2_test:.3f}")

diff_benchmark = mean_r2_test - 0.553
diff_extended = mean_r2_test - 0.500
print(f"  vs Benchmark: {'+' if diff_benchmark > 0 else ''}{diff_benchmark:.3f}")
print(f"  vs Extended:  {'+' if diff_extended > 0 else ''}{diff_extended:.3f}")

print(f"\nFichier: {output_path}")
print("=" * 60)
