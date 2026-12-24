'''
NetCDF Data Loader Plugin for Zero2Neuro
========================================

This plugin seamlessly reads NetCDF (.nc, .nc4, .h5) files and returns structured numpy arrays 
(inputs, outputs, weights, groups, and tags) ready for the Zero2Neuro training pipeline.

### Core Features:
- **Auto-Detection**: Intelligently selects the best xarray engine based on the file extension.
- **Multidimensional Flattening**: Automatically flattens multi-dimensional variables (e.g., time x lat x lon) 
  so they always return as standard (Examples, Features) matrices.
- **Categorical Support**: Works with built-in tabular categorical conversions out of the box.
- **Multiple Files**: Each `--data_files` entry may be a single file or a wildcard pattern
  (e.g. `data/*.nc`). All files matched by one entry are merged into one data table
  (`combine=by_coords` lines them up by their coordinates; `combine=concat` stacks them
  along `sample_dim` in file-name order). One entry always produces exactly one data table,
  so file-level group numbers (`data/site_A_*.nc 0`) keep working.
- **Automatic Groups**: `group_by=time.year` (or any coordinate / variable name) turns the
  values of that coordinate into fold numbers 0..K-1, for use with
  `--data_fold_split group-by-example`.

### Configuration Example:
```text
--data_format plugin
--data_representation numpy
--plugin_list
netcdf_loader-dataloader
engine=netcdf4

--data_files /path/to/data.nc
--data_inputs feature1 feature2
--data_outputs label
```

See `examples/netcdf_multifile/README.md` for a full walk-through of multi-file loading.
'''

import os
import numpy as np
import xarray as xr

from dataset import SuperDataSet
from plugin_base import GenericPlugin, require
from zero2neuro_debug import handle_error, print_debug

# Maps file extensions to their optimal xarray backend engine
_ENGINE_BY_EXT = {
    '.nc': 'netcdf4', '.nc4': 'netcdf4',
    '.h5': 'h5netcdf', '.hdf5': 'h5netcdf',
    '.gz': 'scipy'
}

def _infer_engine(path: str) -> str:
    '''Guesses the best xarray backend from the file extension (defaults to netcdf4).'''
    _, ext = os.path.splitext(path.lower())
    return _ENGINE_BY_EXT.get(ext, 'netcdf4')


class netcdf_loader(GenericPlugin):
    '''
    Loads one or more NetCDF files (including wildcard patterns) and extracts features,
    targets, and metadata as numpy arrays aligned with Zero2Neuro's tabular contract.
    '''

    def __init__(self)->None:
        super().__init__()
        self.role = 'dataloader'
        self.parser.description = 'Load NetCDF files into structured numpy arrays.'

        self.parser.add_argument(
            '--engine', type=str, default=None,
            choices=['netcdf4', 'scipy', 'h5netcdf', 'store', 'auto'],
            help='xarray backend engine. Leave unset to auto-detect from extension.'
        )
        self.parser.add_argument(
            '--group', type=str, default=None,
            help='NetCDF group path inside the file (default: root group).'
        )
        self.parser.add_argument(
            '--decode_times', action='store_true',
            help='Decode CF-convention time coordinates using xarray.'
        )
        self.parser.add_argument(
            '--sample_dim', type=str, default=None,
            help='Dimension name representing individual examples (e.g., "time").'
        )
        self.parser.add_argument(
            '--preserve_dims', action='store_true',
            help='Do not flatten spatial dimensions (useful for CNN/Conv3D models).'
        )
        self.parser.add_argument(
            '--combine', type=str, default='by_coords', choices=['by_coords', 'concat'],
            help='How to merge several files matched by one --data_files entry. '
                 'by_coords (default): line files up by their coordinates (handles files split by time, '
                 'space or variable). concat: stack files along sample_dim in file-name order.'
        )
        self.parser.add_argument(
            '--group_by', type=str, default=None,
            help='Create per-example fold numbers from a coordinate or variable, e.g. time.year, '
                 'time.month or site. Unique values are mapped to 0..K-1 in sorted order. '
                 'Use with --data_fold_split group-by-example.'
        )

    @staticmethod
    def _full_path(dataset_directory: str | None, file_path: str) -> str:
        '''Resolves file path against the dataset directory if it is relative.'''
        if os.path.isabs(file_path):
            return file_path
        if dataset_directory:
            return os.path.join(dataset_directory, file_path)
        return file_path

    @staticmethod
    def _extract_var(ds: 'xr.Dataset', name: str, path: str, sample_dim: str | None = None, preserve_dims: bool = False) -> np.ndarray:
        '''
        Pulls a variable from the dataset and reshapes it to (N_examples, N_features).
        If `preserve_dims` is True, keeps spatial dimensions intact and appends a channel axis.
        If `sample_dim` is provided, that dimension becomes the examples axis and the rest are flattened.
        '''
        if name not in ds:
            raise ValueError(f"Variable '{name}' not found in '{path}'. Available: {list(ds.data_vars)}")

        var = ds[name]

        if var.ndim == 0:
            return var.values.reshape(1, 1)
        if var.ndim == 1:
            return var.values[:, np.newaxis]

        if sample_dim is not None:
            if sample_dim not in var.dims:
                raise ValueError(f"sample_dim '{sample_dim}' not found in variable '{name}' in '{path}'.")
                
            other_dims = [d for d in var.dims if d != sample_dim]
            arr = var.transpose(sample_dim, *other_dims).values
            
            if preserve_dims:
                return np.expand_dims(arr, axis=-1)
            else:
                return arr.reshape(arr.shape[0], -1)

        # Default fallback: First dim is examples, last dim is features
        arr = var.values
        if preserve_dims:
            return arr
        return arr if arr.ndim == 2 else arr.reshape(-1, arr.shape[-1])

    @staticmethod
    def _stack_vars(ds: 'xr.Dataset', names: list[str], path: str, label: str, sample_dim: str | None = None, preserve_dims: bool = False) -> np.ndarray | None:
        '''Extracts and horizontally stacks multiple variables.'''
        if not names:
            return None

        arrays = [netcdf_loader._extract_var(ds, n, path, sample_dim, preserve_dims) for n in names]
        n_examples = arrays[0].shape[0]

        for arr, name in zip(arrays[1:], names[1:]):
            if arr.shape[0] != n_examples:
                raise ValueError(
                    f"Shape mismatch in {label}: '{name}' has {arr.shape[0]} examples, "
                    f"but '{names[0]}' has {n_examples}."
                )

        return np.concatenate(arrays, axis=-1)

    @staticmethod
    def _apply_categorical(ds: 'xr.Dataset', categorical_translation: list | None, path: str, verbose: int) -> 'xr.Dataset':
        '''Applies dictionary-based string-to-integer mappings via SuperDataSet's shared helper.'''
        if not categorical_translation:
            return ds

        for var, tr_dict in categorical_translation:
            if var not in ds:
                continue

            mapped = SuperDataSet._map_categorical_array(
                ds[var].values, var, tr_dict, label=path, verbose=verbose
            )
            ds[var] = xr.DataArray(mapped, dims=ds[var].dims, coords=ds[var].coords, attrs=ds[var].attrs)

        return ds

    @staticmethod
    def _resolve_files(dataset_directory: str | None, file_path: str, verbose: int) -> list[str]:
        '''Resolve one --data_files entry (literal path or glob pattern) via SuperDataSet's shared helper.'''
        return SuperDataSet._xarray_resolve_paths(
            file_path, verbose=verbose, dataset_path=dataset_directory
        )

    def _open_datasets(self, paths: list[str], debug_level: int, verbose: int) -> 'xr.Dataset':
        '''
        Open all resolved files and merge them via SuperDataSet._xarray_open_dataset(),
        adding netcdf_loader's extension-based engine detection and auto decode_times.
        '''
        # Dotted group_by specs (e.g. "time.year") rely on xarray's .dt accessor,
        # which requires CF time decoding to be enabled even if --decode_times wasn't passed.
        decode_times = self.args.decode_times or (
            self.args.group_by is not None and '.' in self.args.group_by
        )

        def _pick_engine(p: str) -> str:
            if self.args.engine in (None, 'auto'):
                return _infer_engine(p)
            return self.args.engine

        return SuperDataSet._xarray_open_dataset(
            paths,
            sample_dim=self.args.sample_dim,
            engine=_pick_engine,
            group=self.args.group,
            decode_times=decode_times,
            combine=self.args.combine,
            verbose=verbose,
            debug_level=debug_level,
        )

    @staticmethod
    def _compute_group_by(ds: 'xr.Dataset', group_by: str, label: str, verbose: int) -> np.ndarray:
        '''
        Derive per-example fold IDs (0..K-1) from a coordinate/variable or .dt accessor.
        Unique values are sorted deterministically via np.unique so fold IDs stay reproducible.
        '''
        if '.' in group_by:
            # Handle datetime-style accessors such as "time.year" or "time.month"
            coord_name, attr = group_by.split('.', 1)
            if coord_name not in ds.variables:
                handle_error(
                    f"netcdf_loader: group_by coordinate '{coord_name}' not found in '{label}'.",
                    verbose,
                )
            try:
                vals = getattr(ds[coord_name].dt, attr).values
            except Exception as exc:
                handle_error(
                    f"netcdf_loader: could not evaluate group_by='{group_by}' on '{label}': {exc}",
                    verbose,
                )
        else:
            # Plain variable or coordinate name (e.g. "site" or "station_id")
            if group_by not in ds.variables:
                handle_error(
                    f"netcdf_loader: group_by variable '{group_by}' not found in '{label}'.",
                    verbose,
                )
            vals = ds[group_by].values

        # Map sorted unique labels to contiguous 0..K-1 integers for group-by-example splitting
        _, group_ids = np.unique(vals, return_inverse=True)
        return group_ids.astype(int)

    def call(self, **kwargs) -> dict:
        '''
        Main execution step. Opens each NetCDF entry (single file or wildcard group),
        merges if needed, and returns one 6-tuple per --data_files entry like the tabular loader.
        '''
        args = require(kwargs, 'args')

        dataset_directory = kwargs.get('dataset_directory')
        debug_level = kwargs.get('debug_level', 0)
        categorical_translation = kwargs.get('categorical_translation')

        data = []

        # One --data_files entry always yields one data tuple so file-level --data_groups stay aligned
        for file_entry in getattr(args, 'data_files', []):
            paths = self._resolve_files(dataset_directory, file_entry, args.verbose)
            label = file_entry if len(paths) == 1 else f"{file_entry} ({len(paths)} files)"
            print_debug(f"netcdf_loader: resolved '{file_entry}' -> {len(paths)} file(s)", 1, debug_level)

            ds = self._open_datasets(paths, debug_level, args.verbose)

            # Process data
            ds = self._apply_categorical(ds, categorical_translation, label, args.verbose)
            dim = self.args.sample_dim
            p_dims = self.args.preserve_dims

            ins = self._stack_vars(ds, getattr(args, 'data_inputs', []) or [], label, 'inputs', dim, p_dims)
            outs = self._stack_vars(ds, getattr(args, 'data_outputs', []) or [], label, 'outputs', dim, p_dims)

            weights_var = getattr(args, 'data_weights', None)
            weights = self._extract_var(ds, weights_var, label, dim, p_dims).squeeze() if weights_var else None

            # Explicit --data_groups variable takes precedence; otherwise compute folds from group_by
            groups_var = getattr(args, 'data_groups', None)
            if groups_var:
                groups = self._extract_var(ds, groups_var, label, dim, p_dims).squeeze().astype(int)
            elif self.args.group_by:
                groups = self._compute_group_by(ds, self.args.group_by, label, args.verbose)
            else:
                groups = None

            tag_names = getattr(args, 'data_tag_examples', None) or []
            tags = {name: self._extract_var(ds, name, label, dim, p_dims).squeeze() for name in tag_names} if tag_names else None

            stratify_var = getattr(args, 'data_stratify', None)
            stratify = self._extract_var(ds, stratify_var, label, dim, p_dims).squeeze() if stratify_var else None

            ds.close()

            print_debug(
                f"netcdf_loader: ins={getattr(ins,'shape',None)} outs={getattr(outs,'shape',None)} "
                f"weights={getattr(weights,'shape',None)} tags={list(tags.keys()) if tags else None} "
                f"groups={getattr(groups,'shape',None)} stratify={getattr(stratify,'shape',None)}",
                1, debug_level
            )

            if ins is None:
                handle_error(f"netcdf_loader returned no 'ins' array for '{file_entry}'.", args.verbose)

            data.append((ins, outs, weights, tags, groups, stratify))

        return {
            'data': data
        }
