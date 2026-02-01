"""
EY AI & Data Challenge 2026 - Benchmark Pipeline
Script pour executer le modele de bout en bout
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

# Configuration des chemins
BASE_DIR = r"e:\0_projects\8_ey_challenge\Jupyter Notebook Package"

print("=" * 60)
print("EY AI & Data Challenge 2026 - Benchmark Pipeline")
print("=" * 60)

# =============================================================================
# 1. CHARGEMENT DES DONNEES
# =============================================================================
print("\n[1/6] Chargement des donnees...")

# Donnees d'entrainement
water_quality_df = pd.read_csv(os.path.join(BASE_DIR, 'water_quality_training_dataset.csv'))
landsat_train = pd.read_csv(os.path.join(BASE_DIR, 'landsat_features_training.csv'))
terraclimate_train = pd.read_csv(os.path.join(BASE_DIR, 'terraclimate_features_training.csv'))

print(f"  - Water Quality: {water_quality_df.shape}")
print(f"  - Landsat Train: {landsat_train.shape}")
print(f"  - TerraClimate Train: {terraclimate_train.shape}")

# Donnees de validation
submission_template = pd.read_csv(os.path.join(BASE_DIR, 'submission_template.csv'))
landsat_val = pd.read_csv(os.path.join(BASE_DIR, 'landsat_features_validation.csv'))
terraclimate_val = pd.read_csv(os.path.join(BASE_DIR, 'terraclimate_features_validation.csv'))

print(f"  - Submission Template: {submission_template.shape}")
print(f"  - Landsat Validation: {landsat_val.shape}")
print(f"  - TerraClimate Validation: {terraclimate_val.shape}")

# =============================================================================
# 2. PREPARATION DES DONNEES
# =============================================================================
print("\n[2/6] Preparation des donnees...")

# Combiner les features d'entrainement
def combine_datasets(*datasets):
    data = pd.concat(datasets, axis=1)
    data = data.loc[:, ~data.columns.duplicated()]
    return data

wq_data = combine_datasets(water_quality_df, landsat_train, terraclimate_train)
print(f"  - Dataset combine: {wq_data.shape}")

# Gestion des valeurs manquantes
missing_before = wq_data.isna().sum().sum()
wq_data = wq_data.fillna(wq_data.median(numeric_only=True))
missing_after = wq_data.isna().sum().sum()
print(f"  - Valeurs manquantes: {missing_before} -> {missing_after}")

# Selection des features (comme dans le benchmark)
feature_cols = ['swir22', 'NDMI', 'MNDWI', 'pet']
target_cols = ['Total Alkalinity', 'Electrical Conductance', 'Dissolved Reactive Phosphorus']

X = wq_data[feature_cols]
print(f"  - Features selectionnees: {feature_cols}")

# =============================================================================
# 3. FONCTIONS D'ENTRAINEMENT
# =============================================================================

def train_and_evaluate(X, y, param_name):
    """Entraine et evalue un modele pour un parametre donne"""

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )

    # Scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Training
    model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(X_train_scaled, y_train)

    # Evaluation Train
    y_train_pred = model.predict(X_train_scaled)
    r2_train = r2_score(y_train, y_train_pred)
    rmse_train = np.sqrt(mean_squared_error(y_train, y_train_pred))

    # Evaluation Test
    y_test_pred = model.predict(X_test_scaled)
    r2_test = r2_score(y_test, y_test_pred)
    rmse_test = np.sqrt(mean_squared_error(y_test, y_test_pred))

    return {
        'model': model,
        'scaler': scaler,
        'r2_train': r2_train,
        'rmse_train': rmse_train,
        'r2_test': r2_test,
        'rmse_test': rmse_test
    }

# =============================================================================
# 4. ENTRAINEMENT DES MODELES
# =============================================================================
print("\n[3/6] Entrainement des modeles...")

models = {}
results = []

for target in target_cols:
    y = wq_data[target]
    result = train_and_evaluate(X, y, target)
    models[target] = result

    print(f"\n  {target}:")
    print(f"    Train - R2: {result['r2_train']:.3f}, RMSE: {result['rmse_train']:.3f}")
    print(f"    Test  - R2: {result['r2_test']:.3f}, RMSE: {result['rmse_test']:.3f}")

    results.append({
        'Parameter': target,
        'R2_Train': result['r2_train'],
        'RMSE_Train': result['rmse_train'],
        'R2_Test': result['r2_test'],
        'RMSE_Test': result['rmse_test']
    })

# =============================================================================
# 5. RESUME DES PERFORMANCES
# =============================================================================
print("\n[4/6] Resume des performances...")

results_df = pd.DataFrame(results)
print("\n" + results_df.to_string(index=False))

mean_r2_test = results_df['R2_Test'].mean()
print(f"\n  Moyenne R2 Test: {mean_r2_test:.3f}")

# =============================================================================
# 6. PREDICTIONS SUR VALIDATION
# =============================================================================
print("\n[5/6] Generation des predictions sur validation...")

# Preparer les donnees de validation
val_data = pd.DataFrame({
    'Latitude': landsat_val['Latitude'],
    'Longitude': landsat_val['Longitude'],
    'Sample Date': landsat_val['Sample Date'],
    'nir': landsat_val['nir'],
    'green': landsat_val['green'],
    'swir16': landsat_val['swir16'],
    'swir22': landsat_val['swir22'],
    'NDMI': landsat_val['NDMI'],
    'MNDWI': landsat_val['MNDWI'],
    'pet': terraclimate_val['pet']
})

# Imputer les valeurs manquantes
val_data = val_data.fillna(val_data.median(numeric_only=True))

# Extraire les features
X_val = val_data[feature_cols]
print(f"  - Donnees validation: {X_val.shape}")

# Predictions
predictions = {}
for target in target_cols:
    model_info = models[target]
    X_val_scaled = model_info['scaler'].transform(X_val)
    pred = model_info['model'].predict(X_val_scaled)
    predictions[target] = pred
    print(f"  - {target}: min={pred.min():.2f}, max={pred.max():.2f}, mean={pred.mean():.2f}")

# =============================================================================
# 7. CREATION DU FICHIER DE SOUMISSION
# =============================================================================
print("\n[6/6] Creation du fichier de soumission...")

submission_df = pd.DataFrame({
    'Latitude': submission_template['Latitude'],
    'Longitude': submission_template['Longitude'],
    'Sample Date': submission_template['Sample Date'],
    'Total Alkalinity': predictions['Total Alkalinity'],
    'Electrical Conductance': predictions['Electrical Conductance'],
    'Dissolved Reactive Phosphorus': predictions['Dissolved Reactive Phosphorus']
})

# Sauvegarder
output_path = r"e:\0_projects\8_ey_challenge\submission_benchmark.csv"
submission_df.to_csv(output_path, index=False)
print(f"  - Fichier sauvegarde: {output_path}")

# Apercu
print("\n  Apercu des predictions:")
print(submission_df.head(10).to_string(index=False))

# =============================================================================
# RESUME FINAL
# =============================================================================
print("\n" + "=" * 60)
print("PIPELINE TERMINE AVEC SUCCES!")
print("=" * 60)
print(f"\nPerformances (R2 Test):")
for _, row in results_df.iterrows():
    print(f"  - {row['Parameter']}: {row['R2_Test']:.3f}")
print(f"\n  MOYENNE R2: {mean_r2_test:.3f}")
print(f"\nFichier de soumission: {output_path}")
print("=" * 60)
