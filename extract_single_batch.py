"""
Extraction d'un seul batch TerraClimate
"""
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import xarray as xr
import pystac_client
import planetary_computer as pc
import os

BASE_DIR = r"e:\0_projects\8_ey_challenge\Jupyter Notebook Package"
OUTPUT_DIR = r"e:\0_projects\8_ey_challenge\extraction_batches"
VARIABLES = ['ppt', 'tmax', 'tmin', 'q', 'soil', 'def', 'aet', 'vpd']
BATCH_SIZE = 200

def load_terraclimate_dataset():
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
        ds = xr.open_dataset(asset.href, **asset.extra_fields["xarray:open_kwargs"])
    print("  Connexion OK!")
    return ds

def get_climate_value(ds, lat, lon, date, variables, max_retries=3):
    for attempt in range(max_retries):
        try:
            if isinstance(date, str):
                date = pd.to_datetime(date, dayfirst=True, errors='coerce')
            if pd.isna(date):
                return {var: np.nan for var in variables}
            year_month = f"{date.year}-{date.month:02d}-01"
            result = {}
            success_count = 0
            for var in variables:
                try:
                    value = ds[var].sel(time=year_month, lat=lat, lon=lon, method='nearest').values.item()
                    if not np.isnan(value):
                        result[var] = float(value)
                        success_count += 1
                    else:
                        result[var] = np.nan
                except:
                    result[var] = np.nan
            if success_count > 0:
                return result
            if attempt < max_retries - 1:
                import time
                time.sleep(1)
            return result
        except:
            if attempt < max_retries - 1:
                import time
                time.sleep(1)
            return {var: np.nan for var in variables}
    return {var: np.nan for var in variables}

if __name__ == "__main__":
    # Charger le dataset training
    training_df = pd.read_csv(os.path.join(BASE_DIR, 'water_quality_training_dataset.csv'))
    n_samples = len(training_df)
    n_batches = (n_samples + BATCH_SIZE - 1) // BATCH_SIZE

    # Trouver le prochain batch a traiter
    processed = set()
    for f in os.listdir(OUTPUT_DIR):
        if f.startswith("training_batch_") and f.endswith(".csv"):
            try:
                batch_id = int(f.replace("training_batch_", "").replace(".csv", ""))
                processed.add(batch_id)
            except:
                pass

    next_batch = None
    for i in range(n_batches):
        if i not in processed:
            next_batch = i
            break

    if next_batch is None:
        print("Tous les batches sont deja traites!")
        exit(0)

    print(f"="*60)
    print(f"Extraction batch {next_batch}/{n_batches-1}")
    print(f"Batches traites: {len(processed)}/{n_batches}")
    print(f"="*60)

    # Connexion
    ds = load_terraclimate_dataset()

    # Extraire le batch
    start_idx = next_batch * BATCH_SIZE
    end_idx = min(start_idx + BATCH_SIZE, n_samples)
    df_batch = training_df.iloc[start_idx:end_idx].copy()

    print(f"Traitement samples {start_idx} a {end_idx-1}...")

    results = []
    success_count = 0
    for idx, row in df_batch.iterrows():
        values = get_climate_value(ds, row['Latitude'], row['Longitude'], row['Sample Date'], VARIABLES)
        values['Latitude'] = row['Latitude']
        values['Longitude'] = row['Longitude']
        values['Sample Date'] = row['Sample Date']
        results.append(values)
        if not pd.isna(values.get('ppt')):
            success_count += 1
        if len(results) % 20 == 0:
            print(f"  {len(results)}/{len(df_batch)} samples traites...")

    result_df = pd.DataFrame(results)
    batch_file = os.path.join(OUTPUT_DIR, f"training_batch_{next_batch:04d}.csv")
    result_df.to_csv(batch_file, index=False)

    print(f"\nBatch {next_batch} termine!")
    print(f"  Succes: {success_count}/{len(result_df)} ({success_count/len(result_df)*100:.0f}%)")
    print(f"  Fichier: {batch_file}")
    print(f"\nProgression: {len(processed)+1}/{n_batches} batches ({(len(processed)+1)/n_batches*100:.1f}%)")
