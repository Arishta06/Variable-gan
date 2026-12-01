import glob
import os
import numpy as np
import xarray as xr
import torch
import torch.nn.functional as F

DATA_FOLDER = "data"
OUTPUT_FILE = "multivariate_dataset.npz"

# Variables and their final channel order
VARIABLES = ["tp", "t2m", "d2m", "u10", "v10", "cape", "sp"]

accum_files = sorted(glob.glob(os.path.join(DATA_FOLDER, "*accum.nc")))
instant_files = sorted(glob.glob(os.path.join(DATA_FOLDER, "*instant.nc")))

if len(accum_files) != 4 or len(instant_files) != 4:
    raise ValueError("Expected 4 accum files and 4 instant files in the data folder.")

# Open all files and merge them by time/coordinates
accum_ds = xr.open_mfdataset(accum_files, combine="by_coords")
instant_ds = xr.open_mfdataset(instant_files, combine="by_coords")

print("Accum variables:", list(accum_ds.data_vars))
print("Instant variables:", list(instant_ds.data_vars))

# Merge precipitation and instant variables
ds = xr.merge([accum_ds, instant_ds])

# Keep only variables used by the GAN
ds = ds[VARIABLES]

# Convert to a NumPy array:
# Shape becomes (time, channels, latitude, longitude)
data = np.stack(
    [ds[var].values for var in VARIABLES],
    axis=1
).astype(np.float32)

# Convert precipitation from metres to millimetres
data[:, 0, :, :] = data[:, 0, :, :] * 1000.0

# Replace invalid values
data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)

print("Original data shape:", data.shape)

# Keep rainy hours based on precipitation channel
rainfall_max = data[:, 0, :, :].max(axis=(1, 2))
rainy_mask = rainfall_max >= 0.1
data = data[rainy_mask]

print("Rainy samples kept:", len(data))

if len(data) == 0:
    raise ValueError("No rainy samples found. Change threshold from 0.1 to 0.01.")

# Special preprocessing for precipitation:
# log1p makes extreme rainfall values easier to learn
data[:, 0, :, :] = np.log1p(data[:, 0, :, :])

# Convert to PyTorch tensor
data_tensor = torch.tensor(data, dtype=torch.float32)

# HR target: 32 x 32
hr = F.interpolate(
    data_tensor,
    size=(32, 32),
    mode="bilinear",
    align_corners=False
)

# LR input: 8 x 8
lr = F.interpolate(
    data_tensor,
    size=(8, 8),
    mode="area"
)

# Normalize each channel separately using HR values
channel_max = hr.amax(dim=(0, 2, 3), keepdim=True)

# Prevent division by zero
channel_max[channel_max == 0] = 1.0

hr = hr / channel_max
lr = lr / channel_max

np.savez_compressed(
    OUTPUT_FILE,
    lr=lr.numpy(),
    hr=hr.numpy(),
    channel_max=channel_max.squeeze().numpy(),
    variables=np.array(VARIABLES)
)

print("Saved:", OUTPUT_FILE)
print("LR shape:", lr.shape)  # (samples, 7, 8, 8)
print("HR shape:", hr.shape)  # (samples, 7, 32, 32)
print("Channel order:", VARIABLES)