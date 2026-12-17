---
title: 4-Bit Parity (NetCDF Plugin)
nav_order: 120
has_children: false
parent: Zero2Neuro Examples
---

# Example: 4-Bit Parity Classification on NetCDF Data

This example learns the classic **4-bit parity** function—outputting `1` when an odd number of the 4 input bits are `1`, and `0` when an even number are `1`—from a tiny NetCDF dataset loaded via `netcdf_loader`.

- **Loader used:** **Plugin (`src/plugins/netcdf_loader.py`, role `dataloader`).**
- **Network used:** Core `--network_type=fully_connected` (`4 -> 16 -> 8 -> 1`, no network plugin).
- **Problem type:** Binary / non-linear logic function (16 examples total).

---

## How the Data Is Organized

[`generate_data.py`](generate_data.py) creates [`parity.nc`](parity.nc) containing all **$2^4 = 16$** 4-bit binary combinations along a `sample` dimension:

| Variable | Role | Shape | Description |
|---|---|---|---|
| `b0`, `b1`, `b2`, `b3` | Input features | `(16,)` each | The four input bits (`0` or `1`) |
| `parity` | Target output | `(16,)` | `(b0 + b1 + b2 + b3) % 2` (`0` or `1`) |

Because there are only 16 total combinations in the truth table, all 16 rows are used as a fixed training set (`--data_fold_split=identity`, `--data_set_type=fixed`).

---

## Configuration Files

- **Data ([`data_config.txt`](data_config.txt)):**
  - Sets `--data_format=plugin` and `--data_representation=numpy`.
  - Loads `netcdf_loader-dataloader, engine=netcdf4` to read `parity.nc`.
  - Extracts `--data_inputs b0 b1 b2 b3` (stacked to shape `(16, 4)`) and `--data_outputs parity` (shape `(16, 1)`).
- **Network ([`network_config.txt`](network_config.txt)):** Fully connected network with `--input_shape 4`, hidden ELU layers `16` and `8`, and 1 sigmoid output unit.
- **Experiment ([`experiment_config.txt`](experiment_config.txt)):** MSE loss, MAE metric, learning rate `0.001`, up to `200` epochs with early stopping (`patience=50`), saving results to `./results/parity_netcdf_results.pkl`.

---

## How to Run

From `zero2neuro/examples/parity/`:

1. *(Optional)* Regenerate `parity.nc`:
   ```bat
   ..\..\..\.venv\Scripts\python.exe generate_data.py
   ```

2. Run training (**Command Prompt / `cmd.exe`**):
   ```bat
   ..\..\..\.venv\Scripts\python.exe ..\..\src\zero2neuro.py @data_config.txt @network_config.txt @experiment_config.txt -vvv --force
   ```

   *(In **PowerShell**, quote the `@` arguments: `"@data_config.txt" "@network_config.txt" "@experiment_config.txt"`.)*

---

## Note on Core vs. Plugin

This example uses `--data_format=plugin` (`netcdf_loader`) as a test of the plugin data loader. You can also load the same `parity.nc` file with Zero2Neuro's built-in reader by switching to `--data_format=xarray` and `--xarray_sample_dim=sample` (see [`examples/xarray_format/`](../xarray_format/README.md)).
