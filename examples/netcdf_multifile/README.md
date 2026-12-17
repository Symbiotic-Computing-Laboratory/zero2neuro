---
title: Multi-File NetCDF Plugin Loader
nav_order: 100
has_children: false
parent: Zero2Neuro Examples
---

# Example: Multi-File NetCDF Loading with the `netcdf_loader` Plugin

This example shows how to load a dataset split across multiple NetCDF (`.nc`) files using the **`netcdf_loader` plugin** (`--data_format=plugin`) and assign each file to a cross-validation fold (`group-by-file`).

- **Loader used:** **Plugin (`src/plugins/netcdf_loader.py`, role `dataloader`).**
- **Problem type:** Regression (predict daily `mosquito_count` from 3 weather variables).
- **Model type:** Fully connected neural network (`3 -> 16 -> 8 -> 1`).

> **Core vs. Plugin:** If you do not need plugin-only features like `group_by=time.year`, HDF5 subgroups (`group=`), or automatic variable flattening, you can load multi-file NetCDF datasets without any plugin using core [`--data_format=xarray`](../xarray_format/README.md).

---

## How the Data Is Organized

[`generate_data.py`](generate_data.py) creates four yearly NetCDF files under [`data/`](data):

| File | Samples (`time`) | Fold group | Variables inside |
|---|---|---|---|
| `data/weather_2020.nc` | 60 days (`2020-05-01` …) | `0` | `temperature`, `humidity`, `wind_speed`, `mosquito_count` |
| `data/weather_2021.nc` | 60 days (`2021-05-01` …) | `1` | `temperature`, `humidity`, `wind_speed`, `mosquito_count` |
| `data/weather_2022.nc` | 60 days (`2022-05-01` …) | `2` | `temperature`, `humidity`, `wind_speed`, `mosquito_count` |
| `data/weather_2023.nc` | 60 days (`2023-05-01` …) | `3` | `temperature`, `humidity`, `wind_speed`, `mosquito_count` |

All **240 samples** are loaded and rotated across **4 folds** (`2` training, `1` validation, `1` testing) for holistic cross-validation.

---

## Configuration Files

- **Data ([`data_explicit.txt`](data_explicit.txt)):**
  - Sets `--data_format=plugin` and `--data_representation=numpy`.
  - Lists each file with its fold number (`data/weather_2020.nc 0` … `2023.nc 3`) and sets `--data_fold_split=group-by-file`, `--data_set_type=holistic-cross-validation`, `--data_n_folds=4`.
  - Loads `netcdf_loader-dataloader, engine=netcdf4,sample_dim=time`.
  - Extracts `--data_inputs temperature humidity wind_speed` and `--data_outputs mosquito_count`.
- **Network ([`network.txt`](network.txt)):** Fully connected network (`3 -> 16 -> 8 -> 1`, ELU hidden activation, linear output).
- **Experiment ([`experiment.txt`](experiment.txt)):** MSE loss, MAE metric, learning rate `0.005`, 10 epochs, `--force`, saving results to `./results/`.

---

## How to Run

From `zero2neuro/examples/netcdf_multifile/`:

1. *(Optional)* Regenerate the synthetic NetCDF files:
   ```bat
   ..\..\..\.venv\Scripts\python.exe generate_data.py
   ```

2. Run training and cross-validation (**Command Prompt / `cmd.exe`**):
   ```bat
   ..\..\..\.venv\Scripts\python.exe ..\..\src\zero2neuro.py @data_explicit.txt @network.txt @experiment.txt -vvv --force
   ```

   *(In **PowerShell**, quote the `@` arguments: `"@data_explicit.txt" "@network.txt" "@experiment.txt"`.)*

---

## `netcdf_loader` Plugin Options (`--plugin_list`)

- **`engine=netcdf4`** — xarray backend (`netcdf4`, `h5netcdf`, `scipy`, `store`, or `auto`).
- **`sample_dim=time`** — dimension representing individual examples; remaining dimensions are flattened unless `preserve_dims` is set.
- **Other optional plugin flags:**
  - `combine=by_coords` (or `concat`) — merge multiple files matched by a wildcard pattern (e.g. `data/weather_*.nc`) in `--data_files`.
  - `group_by=time.year` — derive per-example fold IDs `0..K-1` from a coordinate/variable for `--data_fold_split=group-by-example`.
  - `group=<hdf5_group>`, `decode_times`, `preserve_dims` (keep spatial grids intact for CNN/Conv3D models; see [`examples/climate/`](../climate/README.md)).

---

## Related Examples

- **Core multi-file / range loading (no plugin):** [`examples/xarray_format/`](../xarray_format/README.md).
- **Core CSV table of 1-sample NetCDF files (`core50` style):** [`examples/netcdf_sample_table/`](../netcdf_sample_table/README.md).
- **4D spatial NetCDF + custom network plugin:** [`examples/climate/`](../climate/README.md).
