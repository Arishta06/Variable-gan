import glob
import os
import numpy as np
import xarray as xr
import torch
import torch.nn.functional as F

import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_FOLDER = os.path.join(BASE_DIR, "data")
OUTPUT_FILE = "rainfall_dataset.npz"

# Read only precipitation/accumulation files
import os

print("Current directory:", os.getcwd())
print("Data folder:", os.path.abspath(DATA_FOLDER))
files = sorted(glob.glob(os.path.join(DATA_FOLDER, "*accum.nc")))

if len(files) == 0:
    raise FileNotFoundError("No *accum.nc files found inside the data folder.")

print("Files found:")
for file in files:
    print(file)

# Combine all 4 seasonal files
ds = xr.open_mfdataset(files, combine="by_coords")

print("\nVariables found:", list(ds.data_vars))

if "tp" not in ds.data_vars:
    raise ValueError("Variable 'tp' was not found. Check that you selected accumulation files.")

# Total precipitation: metres -> millimetres
rainfall = ds["tp"].values * 1000.0

# Replace invalid values
rainfall = np.nan_to_num(rainfall, nan=0.0, posinf=0.0, neginf=0.0)

print("\nOriginal shape:", rainfall.shape)

# -------------------------------------------------
# Keep only rainy hours
# -------------------------------------------------
# Calculate the maximum rainfall in each hourly map
hourly_max = rainfall.max(axis=(1, 2))

# Keep hours where at least one grid cell has >= 0.1 mm rainfall
rainy_mask = hourly_max >= 0.1

rainfall = rainfall[rainy_mask]

print("Rainy samples kept:", len(rainfall))
print("Dry samples removed:", len(rainy_mask) - len(rainfall))

if len(rainfall) == 0:
    raise ValueError("No rainy samples found. Reduce threshold from 0.1 to 0.01.")

# Shape: (samples, 1, latitude, longitude)
rainfall_tensor = torch.tensor(rainfall, dtype=torch.float32).unsqueeze(1)

# HR target: 32 x 32
hr = F.interpolate(
    rainfall_tensor,
    size=(32, 32),
    mode="bilinear",
    align_corners=False
)

# LR input: 8 x 8
lr = F.interpolate(
    rainfall_tensor,
    size=(8, 8),
    mode="area"
)

# Log transform helps handle very large rainfall values
hr = torch.log1p(hr)
lr = torch.log1p(lr)

# Normalize both with the same maximum
max_value = hr.max()

hr = hr / max_value
lr = lr / max_value

np.savez_compressed(
    OUTPUT_FILE,
    lr=lr.numpy(),
    hr=hr.numpy(),
    max_value=max_value.item()
)

print("\nSaved:", OUTPUT_FILE)
print("LR shape:", lr.shape)
print("HR shape:", hr.shape)
print("Normalization max value:", max_value.item())