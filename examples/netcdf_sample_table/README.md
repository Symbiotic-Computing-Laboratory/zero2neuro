---
title: NetCDF Sample Table (core50 Style)
nav_order: 90
has_children: false
parent: Zero2Neuro Examples
---

# Example: Predicting from a Table of NetCDF Samples (`core50` Style)

This example mirrors [Core 50 Image Recognition](../core50/README.md), except each row in the index CSV points to a **2D NetCDF spatial grid** instead of a PNG image.

- **Loader used:** **Core only (`src/dataset.py`) — no plugin required.**
- **Problem type:** Spatial regression (predict `mosquito_count` from an `8 x 8` weather grid).
- **Model type:** 2D Convolutional Neural Network (`(8, 8, 2) -> 1`).

---

## How the Data Is Organized

[`generate_data.py`](generate_data.py) creates two things:

1. **Per-sample NetCDF files ([`samples/`](samples)):**
   100 files (`sample_000.nc` … `sample_099.nc`). Each file holds **one single example** on an `8 x 8` (`lat x lon`) grid with three variables: `temperature`, `humidity`, and `wind_speed`.
2. **Index table ([`samples.csv`](samples.csv)):**
   One row per example linking the filename to its target value:
   ```csv
   File,mosquito_count
   sample_000.nc,61.073
   sample_001.nc,57.4281
   ...
   ```

Zero2Neuro reads `samples.csv`, opens each `samples/<File>` through `SuperDataSet.load_xarray_np()`, stacks the requested variables as channels `(8, 8, 2)`, and builds the full `(100, 8, 8, 2)` input tensor.

---

## Configuration Files

- **Data ([`data.txt`](data.txt)):**
  - Uses `--data_format=tabular` with `--data_file=samples.csv`.
  - Sets `--data_inputs_file_name=File` and `--data_inputs_file_type=xarray` (instead of the default `image`).
  - Sets `--dataset_indirect_directory=samples` so filenames in `File` resolve inside `samples/`.
  - Selects two of the three NetCDF variables with `--data_inputs_file_variables temperature humidity`. *(Leave this flag out to load every data variable in the file, giving `(100, 8, 8, 3)`.)*
  - Reads `--data_outputs mosquito_count` directly from `samples.csv` and splits randomly into 5 folds.
- **Network ([`network.txt`](network.txt)):** 2D CNN (`input_shape` `8 8 2`) with two `3x3` conv layers (`8`, `16` filters), pooling, a `16`-unit dense layer, and 1 linear output.
- **Experiment ([`experiment.txt`](experiment.txt)):** MSE loss, MAE metric, learning rate `0.005`, 10 epochs, saving results to `./results/`.

---

## How to Run

From `zero2neuro/examples/netcdf_sample_table/`:

1. *(Optional)* Regenerate `samples.csv` and `samples/*.nc`:
   ```bat
   ..\..\..\.venv\Scripts\python.exe generate_data.py
   ```

2. Run training and cross-validation (**Command Prompt / `cmd.exe`**):
   ```bat
   ..\..\..\.venv\Scripts\python.exe ..\..\src\zero2neuro.py @data.txt @network.txt @experiment.txt -vvv --force
   ```

   *(In **PowerShell**, quote the `@` arguments: `"@data.txt" "@network.txt" "@experiment.txt"`.)*

Results are written to `results/netcdf_sample_table_R00_results.pkl`.

---

## Related Examples

- **Many samples per NetCDF file (no CSV index):** see [`examples/xarray_format/`](../xarray_format/README.md) (core `--data_format=xarray`) or [`examples/netcdf_multifile/`](../netcdf_multifile/README.md) (`netcdf_loader` plugin).
- **Same table layout with PNG images:** see [`examples/core50/`](../core50/README.md).
