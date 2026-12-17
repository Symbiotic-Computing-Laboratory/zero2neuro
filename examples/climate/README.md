---
title: 4D Climate Spatiotemporal NetCDF
nav_order: 110
has_children: false
parent: Zero2Neuro Examples
---

# Example: Spatiotemporal Regression on 4D Climate NetCDF Data

This example shows how to train models on **multi-dimensional NetCDF grids** (`(samples, time, lat, lon)`) using Zero2Neuro plugins—comparing a flattened fully connected baseline against a custom 3D convolutional network that preserves time and space.

- **Loader used:** **Plugin (`src/plugins/netcdf_loader.py`, role `dataloader`).**
- **Network used:**
  1. **Standard mode:** Core `--network_type=fully_connected` (flattened vectors).
  2. **4D plugin mode:** **Plugin (`src/plugins/custom_network_builder.py`)** loading [`my_network.py`](my_network.py) (`Conv3D`).
- **Problem type:** Regression (predict `mosquito_count` across every `(time, lat, lon)` grid cell from `temperature` and `humidity`).

---

## How the Data Is Organized

[`generate_4d_data.py`](generate_4d_data.py) builds [`climate_4d.nc`](climate_4d.nc), a synthetic 4D NetCDF dataset with **10 samples**, where each sample is a `24 x 5 x 5` spatiotemporal cube (`24` hours × `5` latitudes × `5` longitudes):

| Variable | Role | Raw NetCDF shape |
|---|---|---|
| `temperature` | Input feature | `(10, 24, 5, 5)` |
| `humidity` | Input feature | `(10, 24, 5, 5)` |
| `mosquito_count` | Target output | `(10, 24, 5, 5)` |

All 10 samples live in one file and are used as a fixed training set (`--data_fold_split=identity`, `--data_set_type=fixed`).

---

## Two Ways to Run This Example

### 1. Flattened Fully Connected Network
- **Data ([`data_config.txt`](data_config.txt)):** uses `netcdf_loader-dataloader, engine=netcdf4,sample_dim=sample`. Without `preserve_dims`, `netcdf_loader` flattens `(24, 5, 5)` × `2` inputs into **`1200`** features and `(24, 5, 5)` × `1` target into **`600`** outputs.
- **Network ([`network_config.txt`](network_config.txt)):** `--network_type=fully_connected` with `--input_shape 1200`, hidden layers `256 128 64 32`, and `--output_shape 600`.

```bat
..\..\..\.venv\Scripts\python.exe ..\..\src\zero2neuro.py @data_config.txt @network_config.txt @experiment_config.txt --force
```

### 2. 4D Spatial-Temporal `Conv3D` (Custom Network Plugin)
- **Data ([`data_config_4d_plugin.txt`](data_config_4d_plugin.txt)):** adds `preserve_dims` to `netcdf_loader`, keeping the full shape `(10, 24, 5, 5, 2)` for inputs and `(10, 24, 5, 5, 1)` for outputs.
- **Network ([`network_config_plugin.txt`](network_config_plugin.txt)):** sets `--network_type plugin` and points `custom_network_builder` to [`my_network.py`](my_network.py), which builds a 4-layer `Conv3D` model for `--input_shape 24 5 5 2` → `--output_shape 24 5 5 1`.

```bat
..\..\..\.venv\Scripts\python.exe ..\..\src\zero2neuro.py @data_config_4d_plugin.txt @network_config_plugin.txt @experiment_config.txt --force
```

*(Run from `zero2neuro/examples/climate/`. In **PowerShell**, wrap `@...` arguments in quotes, e.g., `"@data_config.txt"`.)*

---

## Supporting Files

- [`experiment_config.txt`](experiment_config.txt) — MSE loss, MAE metric, learning rate `0.001`, 100 epochs, saving results to `./results/climate_4d_results.pkl`.
- [`preserve_dims_explanation.md`](preserve_dims_explanation.md) — step-by-step math behind `1200` / `600` (flattened) vs. `(24, 5, 5, 2)` (`preserve_dims`).
- [`generate_4d_data.py`](generate_4d_data.py) — run `..\..\..\.venv\Scripts\python.exe generate_4d_data.py` if you want to regenerate `climate_4d.nc`.
