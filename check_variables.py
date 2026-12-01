import glob
import xarray as xr

for file in sorted(glob.glob("data/*instant.nc")):
    ds = xr.open_dataset(file)
    print("\n", file)
    print(list(ds.data_vars))
    ds.close()