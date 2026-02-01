"""
Extraction TerraClimate pour validation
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
OUTPUT_FILE = r"e:\0_projects\8_ey_challenge\terraclimate_extended_validation.csv"
VARIABLES = ['ppt', 'tmax', 'tmin', 'q', 'soil', 'def', 'aet', 'vpd']

def load_terraclimate_dataset():
    print("Connexion a Microsoft Planetary Computer...")
    catalog = pystac_client.Client.open(
        "https://planetarycomputer.microsoft.com/api/stac/v1",
        modifier=pc.sign_inplace,
    )
    collection = catalog.get_collection("terraclimate")
    asset = collection.assets["zarr-abfs"]
    if "xarray:storage_options" in asset.extra_fields:
        ds = xr.open_zarr(asset.href, storage_options=asset.extra_fields["xarray:storage_options"], consolidated=True)
    else:
        ds = xr.open_dataset(asset.href, **asset.extra_fields["xarray:open_kwargs"])
    print("  Connexion OK!")
    return ds

if __name__ == "__main__":
    # Connexion
    ds = load_terraclimate_dataset()

    # Charger validation
    val_df = pd.read_csv(os.path.join(BASE_DIR, 'submission_template.csv'))
    print(f"Extraction validation ({len(val_df)} samples)...")

    results = []
    for idx, row in val_df.iterrows():
        lat, lon = row['Latitude'], row['Longitude']
        date = pd.to_datetime(row['Sample Date'], dayfirst=True, errors='coerce')

        values = {'Latitude': lat, 'Longitude': lon, 'Sample Date': row['Sample Date']}

        if pd.isna(date):
            for var in VARIABLES:
                values[var] = np.nan
            results.append(values)
            continue

        year_month = f"{date.year}-{date.month:02d}-01"

        for var in VARIABLES:
            try:
                val = ds[var].sel(time=year_month, lat=lat, lon=lon, method='nearest').values.item()
                values[var] = float(val) if not np.isnan(val) else np.nan
            except:
                values[var] = np.nan

        results.append(values)

        if (idx+1) % 50 == 0:
            print(f"  {idx+1}/200 samples...")

    result_df = pd.DataFrame(results)
    cols = ['Latitude', 'Longitude', 'Sample Date'] + VARIABLES
    result_df = result_df[cols]
    result_df.to_csv(OUTPUT_FILE, index=False)

    print(f"\nFichier cree: {OUTPUT_FILE}")
    print("Valeurs manquantes:")
    for col in VARIABLES:
        miss = result_df[col].isna().sum()
        print(f"  {col}: {miss} ({miss/len(result_df)*100:.1f}%)")
    print()
    print("Apercu:")
    print(result_df.head(3).to_string())
