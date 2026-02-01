"""
EY AI & Data Challenge 2026 - Extraction TerraClimate Multi-Variables
Version robuste avec batch processing et reprise automatique
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import xarray as xr
from scipy.spatial import cKDTree
import pystac_client
import planetary_computer as pc
from tqdm import tqdm
import os
import sys

# =============================================================================
# CONFIGURATION
# =============================================================================
BASE_DIR = r"e:\0_projects\8_ey_challenge\Jupyter Notebook Package"
OUTPUT_DIR = r"e:\0_projects\8_ey_challenge\extraction_batches"
FINAL_DIR = r"e:\0_projects\8_ey_challenge"

# Variables TerraClimate a extraire
VARIABLES = ['ppt', 'tmax', 'tmin', 'q', 'soil', 'def', 'aet', 'vpd']

# Taille des batchs
BATCH_SIZE = 200

# =============================================================================
# FONCTIONS
# =============================================================================

def load_terraclimate_dataset():
    """Charge le dataset TerraClimate depuis Microsoft Planetary Computer"""
    print("Connexion a Microsoft Planetary Computer...")

    catalog = pystac_client.Client.open(
        "https://planetarycomputer.microsoft.com/api/stac/v1",
        modifier=pc.sign_inplace,
    )
    collection = catalog.get_collection("terraclimate")
    asset = collection.assets["zarr-abfs"]

    if "xarray:storage_options" in asset.extra_fields:
        ds = xr.open_zarr(
            asset.href,
            storage_options=asset.extra_fields["xarray:storage_options"],
            consolidated=True,
        )
    else:
        ds = xr.open_dataset(
            asset.href,
            **asset.extra_fields["xarray:open_kwargs"],
        )

    print("  Connexion OK!")
    return ds


def get_climate_value(ds, lat, lon, date, variables, max_retries=3):
    """Extrait les valeurs climatiques pour un point et une date"""

    for attempt in range(max_retries):
        try:
            # Convertir la date
            if isinstance(date, str):
                date = pd.to_datetime(date, dayfirst=True, errors='coerce')

            if pd.isna(date):
                return {var: np.nan for var in variables}

            # Trouver le mois correspondant (TerraClimate est mensuel)
            year_month = f"{date.year}-{date.month:02d}-01"

            result = {}
            success_count = 0

            for var in variables:
                try:
                    # Extraire la valeur au point le plus proche
                    value = ds[var].sel(
                        time=year_month,
                        lat=lat,
                        lon=lon,
                        method='nearest'
                    ).values.item()

                    if not np.isnan(value):
                        result[var] = float(value)
                        success_count += 1
                    else:
                        result[var] = np.nan
                except Exception:
                    result[var] = np.nan

            # Si on a recupere au moins une variable, c'est OK
            if success_count > 0:
                return result

            # Sinon, retry
            if attempt < max_retries - 1:
                import time
                time.sleep(1)
                continue

            return result

        except Exception as e:
            if attempt < max_retries - 1:
                import time
                time.sleep(1)
                continue
            return {var: np.nan for var in variables}

    return {var: np.nan for var in variables}


def process_batch(ds, df_batch, variables, batch_id):
    """Traite un batch de donnees"""
    results = []
    success_count = 0

    for idx, row in df_batch.iterrows():
        values = get_climate_value(
            ds,
            row['Latitude'],
            row['Longitude'],
            row['Sample Date'],
            variables
        )
        values['Latitude'] = row['Latitude']
        values['Longitude'] = row['Longitude']
        values['Sample Date'] = row['Sample Date']
        results.append(values)

        # Compter les succes
        if not pd.isna(values.get('ppt')):
            success_count += 1

    result_df = pd.DataFrame(results)

    # Retourner aussi le taux de succes
    return result_df, success_count


def get_processed_batches(output_dir, dataset_name):
    """Retourne la liste des batchs deja traites"""
    if not os.path.exists(output_dir):
        return set()

    processed = set()
    for f in os.listdir(output_dir):
        if f.startswith(f"{dataset_name}_batch_") and f.endswith(".csv"):
            try:
                batch_id = int(f.replace(f"{dataset_name}_batch_", "").replace(".csv", ""))
                processed.add(batch_id)
            except:
                pass
    return processed


def merge_batches(output_dir, dataset_name, final_path):
    """Fusionne tous les batchs en un seul fichier"""
    batch_files = sorted([
        f for f in os.listdir(output_dir)
        if f.startswith(f"{dataset_name}_batch_") and f.endswith(".csv")
    ])

    if not batch_files:
        print(f"  Aucun batch trouve pour {dataset_name}")
        return None

    dfs = []
    for f in batch_files:
        df = pd.read_csv(os.path.join(output_dir, f))
        dfs.append(df)

    final_df = pd.concat(dfs, ignore_index=True)

    # Reordonner les colonnes
    cols = ['Latitude', 'Longitude', 'Sample Date'] + VARIABLES
    final_df = final_df[cols]

    final_df.to_csv(final_path, index=False)
    return final_df


def extract_dataset(df, dataset_name, output_dir, variables):
    """Extrait les donnees pour un dataset complet avec reprise et reconnexion"""

    os.makedirs(output_dir, exist_ok=True)

    # Calculer les batchs
    n_samples = len(df)
    n_batches = (n_samples + BATCH_SIZE - 1) // BATCH_SIZE

    # Verifier les batchs deja traites
    processed = get_processed_batches(output_dir, dataset_name)

    print(f"\n{'='*60}")
    print(f"Extraction {dataset_name}")
    print(f"{'='*60}")
    print(f"  Total samples: {n_samples}")
    print(f"  Batch size: {BATCH_SIZE}")
    print(f"  Total batches: {n_batches}")
    print(f"  Batches deja traites: {len(processed)}")
    print(f"  Batches restants: {n_batches - len(processed)}")

    # Charger le dataset (sera recharge periodiquement)
    ds = None
    RECONNECT_EVERY = 5  # Reconnecter tous les 5 batchs

    # Traiter chaque batch
    for batch_id in range(n_batches):
        if batch_id in processed:
            print(f"  Batch {batch_id+1}/{n_batches} - SKIP (deja traite)")
            continue

        # Reconnecter periodiquement ou si pas encore connecte
        if ds is None or (batch_id % RECONNECT_EVERY == 0):
            print(f"  [Connexion API...]", end=" ", flush=True)
            ds = load_terraclimate_dataset()

        # Extraire le batch
        start_idx = batch_id * BATCH_SIZE
        end_idx = min(start_idx + BATCH_SIZE, n_samples)
        df_batch = df.iloc[start_idx:end_idx].copy()

        print(f"  Batch {batch_id+1}/{n_batches} [{start_idx}:{end_idx}] - ", end="", flush=True)

        try:
            # Traiter le batch
            result_df, success_count = process_batch(ds, df_batch, variables, batch_id)

            # Verifier le taux de succes
            success_rate = success_count / len(df_batch) * 100

            if success_rate < 50:
                print(f"ECHEC ({success_rate:.0f}% succes) - Reconnexion...")
                ds = load_terraclimate_dataset()
                result_df, success_count = process_batch(ds, df_batch, variables, batch_id)
                success_rate = success_count / len(df_batch) * 100

            if success_rate < 50:
                print(f"ECHEC apres retry ({success_rate:.0f}% succes)")
                print(f"  -> Relancez le script pour reprendre")
                return False

            # Sauvegarder le batch
            batch_file = os.path.join(output_dir, f"{dataset_name}_batch_{batch_id:04d}.csv")
            result_df.to_csv(batch_file, index=False)

            print(f"OK ({success_count}/{len(result_df)} = {success_rate:.0f}%)")

        except Exception as e:
            print(f"ERREUR: {e}")
            print(f"  -> Relancez le script pour reprendre a ce batch")
            return False

    return True


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":

    print("=" * 60)
    print("TerraClimate Extraction - Batch Processing")
    print(f"Variables: {VARIABLES}")
    print(f"Batch size: {BATCH_SIZE}")
    print("=" * 60)

    # Charger les datasets source
    print("\nChargement des datasets...")
    training_df = pd.read_csv(os.path.join(BASE_DIR, 'water_quality_training_dataset.csv'))
    validation_df = pd.read_csv(os.path.join(BASE_DIR, 'submission_template.csv'))

    print(f"  Training: {len(training_df)} samples ({(len(training_df) + BATCH_SIZE - 1) // BATCH_SIZE} batches)")
    print(f"  Validation: {len(validation_df)} samples ({(len(validation_df) + BATCH_SIZE - 1) // BATCH_SIZE} batches)")

    # Extraire Training (la connexion est geree dans extract_dataset)
    success_train = extract_dataset(training_df, "training", OUTPUT_DIR, VARIABLES)

    if not success_train:
        print("\n[!] Extraction training incomplete - relancez le script pour continuer")
        sys.exit(1)

    # Extraire Validation
    success_val = extract_dataset(validation_df, "validation", OUTPUT_DIR, VARIABLES)

    if not success_val:
        print("\n[!] Extraction validation incomplete - relancez le script pour continuer")
        sys.exit(1)

    # Fusionner les batchs
    print(f"\n{'='*60}")
    print("Fusion des batchs...")
    print("=" * 60)

    train_final = os.path.join(FINAL_DIR, 'terraclimate_extended_training.csv')
    val_final = os.path.join(FINAL_DIR, 'terraclimate_extended_validation.csv')

    train_merged = merge_batches(OUTPUT_DIR, "training", train_final)
    print(f"  Training: {train_final} ({len(train_merged)} rows)")

    val_merged = merge_batches(OUTPUT_DIR, "validation", val_final)
    print(f"  Validation: {val_final} ({len(val_merged)} rows)")

    # Resume
    print(f"\n{'='*60}")
    print("EXTRACTION TERMINEE!")
    print("=" * 60)
    print(f"\nFichiers generes:")
    print(f"  - {train_final}")
    print(f"  - {val_final}")
    print(f"\nApercu Training:")
    print(train_merged.head(5).to_string())
    print("=" * 60)
