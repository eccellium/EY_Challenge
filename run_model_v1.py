"""
EY AI & Data Challenge 2026 - Model V1
Amelioration : Ajout des 3 features Landsat (nir, green, swir16)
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
VERSION = "v1"

print("=" * 60)
print(f"EY AI & Data Challenge 2026 - Model {VERSION}")
print("Amelioration: +3 features Landsat (nir, green, swir16)")
print("=" * 60)

# =============================================================================
# 1. CHARGEMENT DES DONNEES
# =============================================================================
print("\n[1/5] Chargement des donnees...")

water_quality_df = pd.read_csv(os.path.join(BASE_DIR, 'water_quality_training_dataset.csv'))
landsat_train = pd.read_csv(os.path.join(BASE_DIR, 'landsat_features_training.csv'))
terraclimate_train = pd.read_csv(os.path.join(BASE_DIR, 'terraclimate_features_training.csv'))

submission_template = pd.read_csv(os.path.join(BASE_DIR, 'submission_template.csv'))
landsat_val = pd.read_csv(os.path.join(BASE_DIR, 'landsat_features_validation.csv'))
terraclimate_val = pd.read_csv(os.path.join(BASE_DIR, 'terraclimate_features_validation.csv'))

print(f"  Training: {water_quality_df.shape[0]} samples")
print(f"  Validation: {submission_template.shape[0]} samples")

# =============================================================================
# 2. PREPARATION DES DONNEES
# =============================================================================
print("\n[2/5] Preparation des donnees...")

# Combiner les datasets
def combine_datasets(*datasets):
    data = pd.concat(datasets, axis=1)
    data = data.loc[:, ~data.columns.duplicated()]
    return data

wq_data = combine_datasets(water_quality_df, landsat_train, terraclimate_train)
wq_data = wq_data.fillna(wq_data.median(numeric_only=True))

# =============================================================================
# FEATURES - AVANT vs APRES
# =============================================================================
# Benchmark (4 features)
features_benchmark = ['swir22', 'NDMI', 'MNDWI', 'pet']

# V1 (7 features) - Ajout de nir, green, swir16
features_v1 = ['nir', 'green', 'swir16', 'swir22', 'NDMI', 'MNDWI', 'pet']

feature_cols = features_v1  # <-- NOUVELLE CONFIG

print(f"\n  Benchmark features (4): {features_benchmark}")
print(f"  V1 features (7):        {feature_cols}")
print(f"  Nouvelles features:     ['nir', 'green', 'swir16']")

target_cols = ['Total Alkalinity', 'Electrical Conductance', 'Dissolved Reactive Phosphorus']

X = wq_data[feature_cols]

# =============================================================================
# 3. ENTRAINEMENT ET EVALUATION
# =============================================================================
print("\n[3/5] Entrainement des modeles...")

def train_and_evaluate(X, y, param_name):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(X_train_scaled, y_train)

    y_train_pred = model.predict(X_train_scaled)
    r2_train = r2_score(y_train, y_train_pred)
    rmse_train = np.sqrt(mean_squared_error(y_train, y_train_pred))

    y_test_pred = model.predict(X_test_scaled)
    r2_test = r2_score(y_test, y_test_pred)
    rmse_test = np.sqrt(mean_squared_error(y_test, y_test_pred))

    # Feature importance
    importance = dict(zip(feature_cols, model.feature_importances_))

    return {
        'model': model,
        'scaler': scaler,
        'r2_train': r2_train,
        'rmse_train': rmse_train,
        'r2_test': r2_test,
        'rmse_test': rmse_test,
        'feature_importance': importance
    }

models = {}
results = []

# Benchmark results pour comparaison
benchmark_r2 = {
    'Total Alkalinity': 0.546,
    'Electrical Conductance': 0.585,
    'Dissolved Reactive Phosphorus': 0.529
}

for target in target_cols:
    y = wq_data[target]
    result = train_and_evaluate(X, y, target)
    models[target] = result

    # Calcul de l'amelioration
    delta = result['r2_test'] - benchmark_r2[target]
    delta_str = f"+{delta:.3f}" if delta > 0 else f"{delta:.3f}"

    print(f"\n  {target}:")
    print(f"    R2 Test: {result['r2_test']:.3f} (benchmark: {benchmark_r2[target]:.3f}, delta: {delta_str})")
    print(f"    RMSE Test: {result['rmse_test']:.3f}")

    results.append({
        'Parameter': target,
        'R2_Train': result['r2_train'],
        'R2_Test': result['r2_test'],
        'R2_Benchmark': benchmark_r2[target],
        'Delta': delta,
        'RMSE_Test': result['rmse_test']
    })

# =============================================================================
# 4. RESUME COMPARATIF
# =============================================================================
print("\n[4/5] Comparaison avec Benchmark...")

results_df = pd.DataFrame(results)

print("\n" + "=" * 70)
print(f"{'Parametre':<35} {'Benchmark':>10} {'V1':>10} {'Delta':>10}")
print("=" * 70)
for _, row in results_df.iterrows():
    delta_str = f"+{row['Delta']:.3f}" if row['Delta'] > 0 else f"{row['Delta']:.3f}"
    print(f"{row['Parameter']:<35} {row['R2_Benchmark']:>10.3f} {row['R2_Test']:>10.3f} {delta_str:>10}")
print("=" * 70)

mean_benchmark = np.mean(list(benchmark_r2.values()))
mean_v1 = results_df['R2_Test'].mean()
mean_delta = mean_v1 - mean_benchmark

print(f"{'MOYENNE':<35} {mean_benchmark:>10.3f} {mean_v1:>10.3f} {'+' if mean_delta > 0 else ''}{mean_delta:>9.3f}")
print("=" * 70)

# Feature Importance
print("\n  Feature Importance (moyenne sur 3 modeles):")
all_importance = {}
for feat in feature_cols:
    all_importance[feat] = np.mean([models[t]['feature_importance'][feat] for t in target_cols])

for feat, imp in sorted(all_importance.items(), key=lambda x: -x[1]):
    bar = "█" * int(imp * 50)
    print(f"    {feat:<10}: {imp:.3f} {bar}")

# =============================================================================
# 5. GENERATION PREDICTIONS
# =============================================================================
print("\n[5/5] Generation des predictions...")

val_data = pd.DataFrame({
    'nir': landsat_val['nir'],
    'green': landsat_val['green'],
    'swir16': landsat_val['swir16'],
    'swir22': landsat_val['swir22'],
    'NDMI': landsat_val['NDMI'],
    'MNDWI': landsat_val['MNDWI'],
    'pet': terraclimate_val['pet']
})
val_data = val_data.fillna(val_data.median(numeric_only=True))

X_val = val_data[feature_cols]

predictions = {}
for target in target_cols:
    model_info = models[target]
    X_val_scaled = model_info['scaler'].transform(X_val)
    predictions[target] = model_info['model'].predict(X_val_scaled)

# Fichier de soumission
submission_df = pd.DataFrame({
    'Latitude': submission_template['Latitude'],
    'Longitude': submission_template['Longitude'],
    'Sample Date': submission_template['Sample Date'],
    'Total Alkalinity': predictions['Total Alkalinity'],
    'Electrical Conductance': predictions['Electrical Conductance'],
    'Dissolved Reactive Phosphorus': predictions['Dissolved Reactive Phosphorus']
})

output_path = rf"e:\0_projects\8_ey_challenge\submission_{VERSION}.csv"
submission_df.to_csv(output_path, index=False)

# =============================================================================
# RESUME FINAL
# =============================================================================
print("\n" + "=" * 60)
if mean_delta > 0:
    print(f"  AMELIORATION: +{mean_delta:.3f} R2 moyen")
else:
    print(f"  PAS D'AMELIORATION: {mean_delta:.3f} R2 moyen")
print("=" * 60)
print(f"  Benchmark R2: {mean_benchmark:.3f}")
print(f"  V1 R2:        {mean_v1:.3f}")
print(f"  Fichier:      {output_path}")
print("=" * 60)
