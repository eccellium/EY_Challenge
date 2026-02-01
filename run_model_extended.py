"""
EY AI & Data Challenge 2026 - Modele avec Features Etendues
Utilise toutes les features TerraClimate (8) + Landsat (6) = 14 features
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
print("EY Challenge - Modele Extended Features")
print("=" * 60)

# =============================================================================
# 1. CHARGEMENT DES DONNEES
# =============================================================================
print("\n[1/6] Chargement des donnees...")

# Training
water_quality_df = pd.read_csv(os.path.join(BASE_DIR, 'water_quality_training_dataset.csv'))
landsat_train = pd.read_csv(os.path.join(BASE_DIR, 'landsat_features_training.csv'))
terraclimate_train = pd.read_csv(os.path.join(EXTENDED_DIR, 'terraclimate_extended_training.csv'))

print(f"  Training:")
print(f"    - Water Quality: {water_quality_df.shape}")
print(f"    - Landsat: {landsat_train.shape}")
print(f"    - TerraClimate Extended: {terraclimate_train.shape}")

# Validation
submission_template = pd.read_csv(os.path.join(BASE_DIR, 'submission_template.csv'))
landsat_val = pd.read_csv(os.path.join(BASE_DIR, 'landsat_features_validation.csv'))
terraclimate_val = pd.read_csv(os.path.join(EXTENDED_DIR, 'terraclimate_extended_validation.csv'))

print(f"  Validation:")
print(f"    - Submission Template: {submission_template.shape}")
print(f"    - Landsat: {landsat_val.shape}")
print(f"    - TerraClimate Extended: {terraclimate_val.shape}")

# =============================================================================
# 2. PREPARATION DES DONNEES
# =============================================================================
print("\n[2/6] Preparation des donnees...")

# Features Landsat
landsat_features = ['nir', 'green', 'swir16', 'swir22', 'NDMI', 'MNDWI']

# Features TerraClimate etendues
terraclimate_features = ['ppt', 'tmax', 'tmin', 'q', 'soil', 'def', 'aet', 'vpd']

# Toutes les features
all_features = landsat_features + terraclimate_features
print(f"  Features utilisees ({len(all_features)}): {all_features}")

# Targets
target_cols = ['Total Alkalinity', 'Electrical Conductance', 'Dissolved Reactive Phosphorus']

# Combiner les datasets training
train_data = water_quality_df.copy()

# Ajouter Landsat features
for col in landsat_features:
    if col in landsat_train.columns:
        train_data[col] = landsat_train[col].values

# Ajouter TerraClimate features
for col in terraclimate_features:
    if col in terraclimate_train.columns:
        train_data[col] = terraclimate_train[col].values

print(f"  Dataset training combine: {train_data.shape}")

# Verifier les valeurs manquantes
missing_before = train_data[all_features].isna().sum().sum()
train_data[all_features] = train_data[all_features].fillna(train_data[all_features].median())
missing_after = train_data[all_features].isna().sum().sum()
print(f"  Valeurs manquantes features: {missing_before} -> {missing_after}")

# Extraire X et y
X = train_data[all_features]

# =============================================================================
# 3. ENTRAINEMENT DES MODELES
# =============================================================================
print("\n[3/6] Entrainement des modeles...")

def train_and_evaluate(X, y, param_name):
    """Entraine et evalue un modele"""

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )

    # Scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Training avec plus d'arbres
    model = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1, max_depth=15)
    model.fit(X_train_scaled, y_train)

    # Evaluation
    y_train_pred = model.predict(X_train_scaled)
    r2_train = r2_score(y_train, y_train_pred)
    rmse_train = np.sqrt(mean_squared_error(y_train, y_train_pred))

    y_test_pred = model.predict(X_test_scaled)
    r2_test = r2_score(y_test, y_test_pred)
    rmse_test = np.sqrt(mean_squared_error(y_test, y_test_pred))

    # Feature importance
    importance = dict(zip(all_features, model.feature_importances_))

    return {
        'model': model,
        'scaler': scaler,
        'r2_train': r2_train,
        'rmse_train': rmse_train,
        'r2_test': r2_test,
        'rmse_test': rmse_test,
        'importance': importance
    }

models = {}
results = []

for target in target_cols:
    y = train_data[target]
    result = train_and_evaluate(X, y, target)
    models[target] = result

    print(f"\n  {target}:")
    print(f"    Train - R2: {result['r2_train']:.3f}, RMSE: {result['rmse_train']:.2f}")
    print(f"    Test  - R2: {result['r2_test']:.3f}, RMSE: {result['rmse_test']:.2f}")

    results.append({
        'Parameter': target,
        'R2_Train': result['r2_train'],
        'RMSE_Train': result['rmse_train'],
        'R2_Test': result['r2_test'],
        'RMSE_Test': result['rmse_test']
    })

# =============================================================================
# 4. RESUME DES PERFORMANCES
# =============================================================================
print("\n[4/6] Resume des performances...")

results_df = pd.DataFrame(results)
print("\n" + results_df.to_string(index=False))

mean_r2_test = results_df['R2_Test'].mean()
print(f"\n  Moyenne R2 Test: {mean_r2_test:.3f}")

# Comparaison avec benchmark
print("\n  Comparaison avec Benchmark (4 features):")
benchmark_r2 = {'Total Alkalinity': 0.546, 'Electrical Conductance': 0.585, 'Dissolved Reactive Phosphorus': 0.529}
for target in target_cols:
    new_r2 = models[target]['r2_test']
    old_r2 = benchmark_r2[target]
    diff = new_r2 - old_r2
    symbol = "+" if diff > 0 else ""
    print(f"    {target}: {old_r2:.3f} -> {new_r2:.3f} ({symbol}{diff:.3f})")

# =============================================================================
# 5. FEATURE IMPORTANCE
# =============================================================================
print("\n[5/6] Feature Importance (moyenne)...")

avg_importance = {}
for feat in all_features:
    avg_importance[feat] = np.mean([models[t]['importance'][feat] for t in target_cols])

sorted_importance = sorted(avg_importance.items(), key=lambda x: x[1], reverse=True)
for feat, imp in sorted_importance:
    bar = "#" * int(imp * 100)
    print(f"    {feat:8s}: {imp:.3f} {bar}")

# =============================================================================
# 6. PREDICTIONS VALIDATION
# =============================================================================
print("\n[6/6] Generation des predictions...")

# Preparer validation data
val_data = pd.DataFrame()
val_data['Latitude'] = submission_template['Latitude']
val_data['Longitude'] = submission_template['Longitude']
val_data['Sample Date'] = submission_template['Sample Date']

# Ajouter Landsat
for col in landsat_features:
    if col in landsat_val.columns:
        val_data[col] = landsat_val[col].values

# Ajouter TerraClimate
for col in terraclimate_features:
    if col in terraclimate_val.columns:
        val_data[col] = terraclimate_val[col].values

# Imputer valeurs manquantes
val_data[all_features] = val_data[all_features].fillna(train_data[all_features].median())

X_val = val_data[all_features]
print(f"  Validation features: {X_val.shape}")

# Predictions
predictions = {}
for target in target_cols:
    model_info = models[target]
    X_val_scaled = model_info['scaler'].transform(X_val)
    pred = model_info['model'].predict(X_val_scaled)
    predictions[target] = pred
    print(f"  {target}: min={pred.min():.1f}, max={pred.max():.1f}, mean={pred.mean():.1f}")

# Creer submission
submission_df = pd.DataFrame({
    'Latitude': submission_template['Latitude'],
    'Longitude': submission_template['Longitude'],
    'Sample Date': submission_template['Sample Date'],
    'Total Alkalinity': predictions['Total Alkalinity'],
    'Electrical Conductance': predictions['Electrical Conductance'],
    'Dissolved Reactive Phosphorus': predictions['Dissolved Reactive Phosphorus']
})

output_path = os.path.join(EXTENDED_DIR, 'submission_extended.csv')
submission_df.to_csv(output_path, index=False)
print(f"\n  Fichier sauvegarde: {output_path}")

# =============================================================================
# RESUME FINAL
# =============================================================================
print("\n" + "=" * 60)
print("MODELE EXTENDED TERMINE!")
print("=" * 60)
print(f"\nFeatures: {len(all_features)} (vs 4 benchmark)")
print(f"  Landsat: {landsat_features}")
print(f"  TerraClimate: {terraclimate_features}")
print(f"\nPerformances R2 Test:")
for target in target_cols:
    r2 = models[target]['r2_test']
    print(f"  - {target}: {r2:.3f}")
print(f"\n  MOYENNE R2: {mean_r2_test:.3f} (benchmark: 0.553)")
print(f"\nFichier: {output_path}")
print("=" * 60)
