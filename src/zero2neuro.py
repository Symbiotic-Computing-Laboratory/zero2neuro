'''

Top-level Deep Neural Network Engine


'''

import os
import sys
import socket
import argparse
from typing import Any, NoReturn

from parser import *
from dataset import *
from network_builder import *
from sklearn_builder import *

import wandb
from keras.utils import plot_model



VERSION = "0.12.4"
GITHUB = "https://github.com/Symbiotic-Computing-Laboratory/zero2neuro"
AI2ES = "NSF AI Institute for Research on Trustworthy AI in Weather, Climate, and Coastal Oceanography"

def compatibility_checks(args:argparse.Namespace)->None:
    """
    Validate arguments for backward compatibility and consistency

    Check parsed arguments to insure: 
    - Deprecated arguments aren't used
    - Argument combinations are valid
    - Data format and representation are consistent
    - Required dependencies are included
    - Output directories are valid
    - Rules specific to networks are applied

    If an invalid configuration is detected, errors are handed to ``handle_error``.

    :param args: Parsed arguments
    :type args: argparse.Namespace

    :raises: Errors are handled with handle_error (no exceptions raised directly).

    :return: None
    :rtype: None
    """
    if args.data_output_sparse_categorical:
        handle_error('data_output_sparse_categorical is no longer supported.  Use data_columns_categorical_to_int instead', args.verbose)

    if args.data_split is not None:
        handle_error('data_split is no longer supported.  Use data_fold_split and data_set_type', args.verbose)

    if args.n_folds is not None:
        handle_error('n_folds is no longer supported.  Use data_n_folds', args.verbose)
        
    if args.n_training_folds is not None:
        handle_error('n_training_folds is no longer supported.  Use data_n_training_folds', args.verbose)
        
    if args.training_mode is not None:
        handle_error('training_mode is no longer supported', args.verbose)

    if not args.data_representation in ['numpy', 'tf-dataset', 'dict']:
        handle_error("data_representation must be one of numpy, tf-dataset, or dict", args.verbose)

    if not args.data_format in SuperDataSet.FORMATS:
        handle_error("--data_format must be one of %s"%(str(SuperDataSet.FORMATS)), args.verbose)

    if args.data_representation == 'numpy' and args.data_format == 'tf-dataset':
        handle_error("When --data_format='tf-dataset', --data_representation must be 'tf-dataset'", args.verbose)

    if args.data_format == 'tf-dataset' and (not args.data_representation == 'tf-dataset'):
        handle_error("When --data_format='tf-dataset', --data_representation must be 'tf-dataset'", args.verbose)

    if args.data_tf_repeat and args.data_steps_per_epoch is None:
        handle_error("--repeat requires --steps_per_epoch to be set", args.verbose)

    if args.data_inputs is not None and args.data_inputs_file_name is not None:
        handle_error("Cannot specify both --data_inputs and --data_inputs_file_name", args.verbose)

    if args.data_outputs is not None and args.data_outputs_file_name is not None:
        handle_error("Cannot specify both --data_outputs and --data_outputs_file_name", args.verbose)

    if args.data_format == 'plugin' and args.data_representation != 'numpy':
        handle_error(
            "--data_format='plugin' requires --data_representation=numpy.\n"
            "Data-loader plugins (e.g. netcdf_loader) return numpy arrays.",
            args.verbose
        )

    # The xarray loader converts every variable into numpy arrays (same as pickle)
    if args.data_format == 'xarray' and args.data_representation != 'numpy':
        handle_error("--data_format='xarray' requires --data_representation=numpy.", args.verbose)

    if args.rotation is not None:
        handle_error("rotation is expired.  Use data_rotation instead", args.verbose)

    # reporting_ins relies on reporting
    if args.report_training_ins and not args.report_training:
        handle_error("If report_training_ins=True, then report_training must also be True", args.verbose)

    if args.report_validation_ins and not args.report_validation:
        handle_error("If report_validation_in=True, then report_validation must also be True", args.verbose)

    if args.report_testing_ins and not args.report_testing:
        handle_error("If report_testing_in=True, then report_testing must also be True", args.verbose)

    # Check tabular arguments
    if args.tabular_column_range is not None and args.tabular_column_list is not None:
        handle_error("Can only provide at most one of tabular_column_range or tabular_column_list", args.verbose)

    # Check that results path exists, if it doesn't make the directory
    if not os.path.exists(args.results_path):
        os.makedirs(args.results_path)
        
    if not os.path.isdir(args.results_path):
        handle_error("results_path must be a directory", args.verbose)

    # Early stopping checks
    # NOTE: not supported by current default values for these arguments
    #if (not args.early_stopping) and (args.early_stopping_monitor or args.early_stopping_patience):
    #handle_error("You must use the early_stopping argument if you specify either early_stopping_monitor or early_stopping_patience", args.verbose)

    # Dict representation checks
    if args.data_representation == 'dict':
        compatibility_checks_dict(args)

    # Network-specific checks
    NetworkBuilder.compatibility_checks(args)

def compatibility_checks_dict(args:argparse.Namespace)->None:
    """
    Argument checks specific to --data_representation=dict

    The dict representation keeps each pickle file's dict of numpy arrays intact until
    the model is called, so it is only available for pickle files, and it cannot be
    combined with features that assume a single numpy input/output array.

    Exits with an error (handle_error()) if a check fails.

    :param args: Parsed arguments
    :type args: argparse.Namespace

    :return: None
    :rtype: None
    """
    # Only pickle files hold a dict of numpy arrays
    if args.data_format != 'pickle':
        handle_error("--data_representation=dict requires --data_format=pickle", args.verbose)

    # The input/output keys select what is given to the model
    if args.data_inputs is None or args.data_outputs is None:
        handle_error("--data_representation=dict requires both --data_inputs and --data_outputs (lists of dict keys)",
                     args.verbose)

    # Features that require single numpy input/output arrays
    if args.network_type == 'sklearn':
        handle_error("--data_representation=dict is not supported with --network_type=sklearn", args.verbose)

    if args.tokenizer:
        handle_error("--data_representation=dict is not supported with --tokenizer", args.verbose)

    if args.data_columns_categorical_to_float_direct is not None:
        handle_error("--data_representation=dict is not supported with --data_columns_categorical_to_float_direct",
                     args.verbose)

    # Keras does not support class weights with multiple outputs
    if args.loss_class_weight is not None:
        handle_error("--data_representation=dict is not supported with --loss_class_weight", args.verbose)

    if args.data_save_folds:
        handle_error("--data_representation=dict is not supported with --data_save_folds", args.verbose)

    if args.report_training or args.report_validation or args.report_testing:
        handle_error("--data_representation=dict does not support report_training/report_validation/report_testing",
                     args.verbose)

    # Preprocess plugins operate on numpy ins/outs only
    for item in args.plugin_list:
        # Plugin list items have the form "name-role, args": extract the role
        role = item.split(',', 1)[0].strip().rsplit('-', 1)[-1]
        if role == 'preprocess':
            handle_error("--data_representation=dict is not supported with preprocess plugins (%s)"%item,
                         args.verbose)

def get_model_io_specs(model:keras.Model, outputs:bool=False)->dict[str, tuple]:
    """
    Get the names and shapes of a Keras model's inputs (or outputs)

    If the model was constructed with a dict of inputs (outputs), then the dict keys
    are the names.  Otherwise, the names are the input tensor names (output layer names),
    in the model's input (output) order.

    :param model: Keras model
    :type model: keras.Model

    :param outputs: False: describe the inputs; True: describe the outputs
    :type outputs: bool

    :return: Dict mapping each name to its shape tuple (first element is the batch dimension)
    :rtype: dict
    """
    if outputs:
        struct = getattr(model, '_outputs_struct', None)
        tensors = model.outputs
        names = list(model.output_names)
    else:
        struct = getattr(model, '_inputs_struct', None)
        tensors = model.inputs
        names = [t.name for t in tensors]

    if isinstance(struct, dict):
        # Dict-structured model: keys are the names
        return {k: tuple(v.shape) for k, v in struct.items()}

    # List-structured (or single) model: names in order
    return {n: tuple(t.shape) for n, t in zip(names, tensors)}

def check_io_names(data_keys:list[str], model_names:list[str], label:str, verbose:int)->None:
    """
    Check that the data keys exactly match the model's input (or output) names.
    Used when the data are dicts (--data_representation=dict, or a tf-dataset with dict elements).

    Exits with an error (handle_error()) that lists the differences if they do not match.

    :param data_keys: Data dict keys (e.g., from --data_inputs or --data_outputs)
    :type data_keys: list

    :param model_names: Model input (or output) names
    :type model_names: list

    :param label: 'inputs' or 'outputs' (for error messages)
    :type label: str

    :param verbose: Verbosity level
    :type verbose: int

    :return: None
    :rtype: None
    """
    # Differences in both directions
    missing_in_model = set(data_keys) - set(model_names)
    missing_in_data = set(model_names) - set(data_keys)

    if missing_in_model or missing_in_data:
        handle_error("Data %s do not match the model %s.\n"
                     "  data %s: %s\n  model %s: %s\n"
                     "  in data but not model: %s\n  in model but not data: %s"%(
                         label, label, label, sorted(data_keys), label, sorted(model_names),
                         sorted(missing_in_model), sorted(missing_in_data)),
                     verbose)

def data_io_shapes(data:Any, model_specs:dict[str, tuple], label:str, set_name:str, verbose:int)->dict[str, tuple]:
    """
    Get the per-example shapes of a data set's inputs (or outputs), keyed by the
    matching model input (or output) name.

    Also checks that the data can be matched to the model: dict keys must equal the
    model names, a tuple/list must have one element per model input (output), and a
    single array requires a model with exactly one input (output).  Exits with an
    error (handle_error()) if not.

    :param data: One of:
        - dict of arrays/TensorSpecs (matched to the model by name)
        - tuple/list of arrays/TensorSpecs (matched to the model by position)
        - a single array/tensor/TensorSpec (the model must have exactly one input/output)

       The first dimension is the example (or batch) dimension.
    :type data: dict | tuple | list | np.ndarray | tf.Tensor | tf.TensorSpec

    :param model_specs: Model names and shapes from get_model_io_specs()
    :type model_specs: dict

    :param label: 'inputs' or 'outputs' (for error messages)
    :type label: str

    :param set_name: 'training', 'validation', or 'testing' (for error messages)
    :type set_name: str

    :param verbose: Verbosity level
    :type verbose: int

    :return: Dict mapping each model name to the per-example data shape (no example dimension)
    :rtype: dict
    """
    def shape(v:Any)->tuple:
        '''
        Per-example shape of an array, tensor, or TensorSpec.

        :param v: Array, tensor, or TensorSpec (first dimension is examples/batch)
        :type v: np.ndarray | tf.Tensor | tf.TensorSpec

        :return: Shape without the example (batch) dimension
        :rtype: tuple
        '''
        return tuple(v.shape[1:])

    if isinstance(data, dict):
        # Match by name
        check_io_names(list(data.keys()), list(model_specs.keys()), label, verbose)
        return {k: shape(v) for k, v in data.items()}

    if isinstance(data, (tuple, list)):
        # Match by position
        if len(data) != len(model_specs):
            handle_error("%s %s: data has %d elements, but the model has %d %s (%s)"%(
                set_name, label, len(data), len(model_specs), label, list(model_specs.keys())), verbose)
        return {k: shape(v) for k, v in zip(model_specs.keys(), data)}

    # Single array: the model must have exactly one input (output)
    if len(model_specs) != 1:
        handle_error("%s %s: data is a single array, but the model has %d %s (%s)"%(
            set_name, label, len(model_specs), label, list(model_specs.keys())), verbose)
    return {next(iter(model_specs)): shape(data)}

def io_shapes_compatible(data_shape:tuple, model_shape:tuple, outputs:bool)->bool:
    """
    Decide whether a per-example data shape is compatible with a per-example model shape.

    Accepted:
    - Same rank, and every dimension matches (None matches any size)
    - A trailing dimension of size 1 on only one side (Keras adjusts the rank: (N,) vs (None, 1))
    - Outputs only: class-index labels for a model with C class outputs
      (data (...,) or (..., 1) vs model (..., C))

    :param data_shape: Per-example data shape (no example dimension)
    :type data_shape: tuple

    :param model_shape: Per-example model shape (no batch dimension)
    :type model_shape: tuple

    :param outputs: True if comparing outputs (allows class-index labels)
    :type outputs: bool

    :return: True if the shapes are compatible
    :rtype: bool
    """
    def match(d:tuple, m:tuple)->bool:
        '''
        Exact shape comparison: same rank, and each dimension equal
        (None is a wildcard on either side).

        :param d: Data shape
        :type d: tuple

        :param m: Model shape
        :type m: tuple

        :return: True if the shapes match
        :rtype: bool
        '''
        return len(d) == len(m) and all((a is None) or (b is None) or (a == b) for a, b in zip(d, m))

    # Exact match
    if match(data_shape, model_shape):
        return True

    # Trailing singleton dimension on one side
    if len(model_shape) > 0 and model_shape[-1] == 1 and match(data_shape, model_shape[:-1]):
        return True
    if len(data_shape) > 0 and data_shape[-1] == 1 and match(data_shape[:-1], model_shape):
        return True

    # Sparse (class index) labels: the model's last dimension is the number of classes
    if outputs and len(model_shape) > 0:
        if match(data_shape, model_shape[:-1]):
            return True
        if len(data_shape) > 0 and data_shape[-1] == 1 and match(data_shape[:-1], model_shape[:-1]):
            return True

    return False

def check_io_shapes(data_shapes:dict[str, tuple], model_specs:dict[str, tuple], label:str, set_name:str, verbose:int)->None:
    """
    Check that the per-example data shapes are compatible with the model's input (or output) shapes
    (see io_shapes_compatible()).

    Exits with an error (handle_error()) at the first incompatible shape.

    :param data_shapes: Per-example data shapes, keyed by model name, from data_io_shapes()
    :type data_shapes: dict

    :param model_specs: Model names and shapes from get_model_io_specs() (first dimension is batch)
    :type model_specs: dict

    :param label: 'inputs' or 'outputs' (for error messages)
    :type label: str

    :param set_name: 'training', 'validation', or 'testing' (for error messages)
    :type set_name: str

    :param verbose: Verbosity level
    :type verbose: int

    :return: None
    :rtype: None
    """
    for k, data_shape in data_shapes.items():
        # Drop the model's batch dimension
        model_shape = tuple(model_specs[k][1:])

        if not io_shapes_compatible(data_shape, model_shape, outputs=(label == 'outputs')):
            handle_error("Data/model mismatch: %s %s '%s' has example shape %s, but the model expects %s"%(
                set_name, label, k, str(data_shape), str(model_shape)), verbose)

def get_data_set_xy(sds:SuperDataSet, which:str, args:argparse.Namespace)->tuple[Any, Any]:
    """
    Get the inputs and outputs of one data set, in a form that data_io_shapes() accepts.

    :param sds: Dataset object
    :type sds: dataset.SuperDataSet

    :param which: Data set: 'training', 'validation', or 'testing'
    :type which: str

    :param args: Parsed arguments
    :type args: argparse.Namespace

    :return: Tuple (x, y) of inputs and outputs; either may be None (e.g., no such data set).
        - numpy: numpy arrays
        - dict: dicts of numpy arrays (selected keys only)
        - tf-dataset: TensorSpecs (or dicts/tuples of TensorSpecs) from the dataset's element_spec
    :rtype: tuple
    """
    if args.data_representation == 'dict':
        # Only the keys selected by --data_inputs/--data_outputs
        x, y, _ = sds.get_xyw(which)
        return x, y

    if args.data_representation == 'tf-dataset':
        ds = getattr(sds, which)
        if ds is None:
            return None, None
        spec = ds.element_spec
        if isinstance(spec, tuple):
            # (ins, outs) or (ins, outs, weights)
            return spec[0], (spec[1] if len(spec) > 1 else None)
        # Inputs only
        return spec, None

    # numpy
    return getattr(sds, 'ins_' + which), getattr(sds, 'outs_' + which)

def check_model_data_compatibility(sds:SuperDataSet, model:keras.Model, args:argparse.Namespace)->None:
    """
    Check that the data match the model's inputs and outputs, for each of the
    training, validation, and testing data sets:
    - Dict data: the keys must exactly match the model input/output names
    - Tuple data: the number of elements must match the number of model inputs/outputs
    - Single array: the model must have exactly one input/output
    - Per-example shapes must be compatible (see io_shapes_compatible())

    Works for --data_representation numpy, tf-dataset, and dict.  Exits with an error
    (handle_error()) if a check fails.  The check is skipped if the model's inputs and
    outputs cannot be determined (e.g., a subclassed model that has not been built).

    :param sds: Dataset object
    :type sds: dataset.SuperDataSet

    :param model: Keras model
    :type model: keras.Model

    :param args: Parsed arguments
    :type args: argparse.Namespace

    :return: None
    :rtype: None
    """
    try:
        input_specs = get_model_io_specs(model, outputs=False)
        output_specs = get_model_io_specs(model, outputs=True)
    except (AttributeError, ValueError) as e:
        # E.g., a subclassed model that has not been built yet
        print_debug("Skipping data/model compatibility check (%s)"%str(e), 1, args.debug)
        return

    print_debug("Model inputs: %s"%str(input_specs), 2, args.debug)
    print_debug("Model outputs: %s"%str(output_specs), 2, args.debug)

    for set_name in ['training', 'validation', 'testing']:
        x, y = get_data_set_xy(sds, set_name, args)

        # Inputs.  String inputs feed the text vectorization layer: their shapes are not comparable
        if (x is not None) and (not args.tokenizer):
            shapes = data_io_shapes(x, input_specs, 'inputs', set_name, args.verbose)
            check_io_shapes(shapes, input_specs, 'inputs', set_name, args.verbose)

        # Outputs
        if y is not None:
            shapes = data_io_shapes(y, output_specs, 'outputs', set_name, args.verbose)
            check_io_shapes(shapes, output_specs, 'outputs', set_name, args.verbose)

def split_tf_element(element:Any)->tuple[Any, Any]:
    """
    Split one tf-dataset element (or batch) into (features, labels).

    Elements are (ins,), (ins, outs), (ins, outs, weights), or just ins.
    ins and outs may each be a tensor, a tuple/list of tensors, or a dict of tensors.

    :param element: A dataset element (or batch of elements)
    :type element: tuple | dict | tf.Tensor

    :return: Tuple (features, labels); labels is None if the element has no outputs
    :rtype: tuple
    """
    if isinstance(element, tuple):
        # First item is the inputs; second (if present) is the outputs; any weights are ignored
        return element[0], (element[1] if len(element) > 1 else None)

    # Not a tuple: inputs only
    return element, None

def concatenate_batches(batches:list)->Any:
    """
    Concatenate a list of same-structured batches along axis 0, leaf by leaf.

    :param batches: List of numpy arrays, or of tuples/lists/dicts of numpy arrays
       (all with the same structure)
    :type batches: list

    :return: One structure of the same form as each batch, in which each leaf is the
       concatenation of the corresponding leaves; None if batches is empty
    :rtype: np.ndarray | tuple | list | dict | None
    """
    if len(batches) == 0:
        return None

    # Pair up the corresponding leaves of all batches and concatenate each set
    return tf.nest.map_structure(lambda *xs: np.concatenate(xs, axis=0), *batches)

def collect_tf_dataset(ds:tf.data.Dataset, model:keras.Model, log_ins:bool, log_outs:bool, log_preds:bool)->dict[str, Any]:
    """
    Make a single pass over a batched tf-dataset, collecting the inputs, outputs,
    and model predictions as numpy arrays.

    A single pass keeps the inputs, outputs, and predictions aligned, even when the
    dataset is reshuffled on every iteration.

    Inputs, outputs, and predictions keep their structure: a single array, a tuple/list
    of arrays, or a dict of arrays (matching the dataset elements and the model outputs).

    :param ds: Batched (and finite) dataset
    :type ds: tf.data.Dataset

    :param model: Keras model
    :type model: keras.Model

    :param log_ins: Collect the inputs
    :type log_ins: bool

    :param log_outs: Collect the outputs
    :type log_outs: bool

    :param log_preds: Collect the model predictions
    :type log_preds: bool

    :return: Dict with keys 'ins', 'outs', and/or 'preds' (only those requested).
       'outs' is None if the dataset has no outputs.
    :rtype: dict
    """
    # Convert every leaf of a (possibly nested) structure of tensors to numpy
    to_numpy = lambda struct: tf.nest.map_structure(lambda t: np.asarray(t), struct)

    # Accumulated batches
    ins = []
    outs = []
    preds = []

    for element in ds:
        features, labels = split_tf_element(element)

        # Only accumulate what will be used
        if log_ins:
            ins.append(to_numpy(features))
        if log_outs and (labels is not None):
            outs.append(to_numpy(labels))
        if log_preds:
            preds.append(to_numpy(model.predict_on_batch(features)))

    # Join the batches together
    ret = {}
    if log_ins:
        ret['ins'] = concatenate_batches(ins)
    if log_outs:
        ret['outs'] = concatenate_batches(outs)
    if log_preds:
        ret['preds'] = concatenate_batches(preds)
    return ret

def log_tf_dataset(results:dict[str, Any], set_name:str, ds:tf.data.Dataset, model:keras.Model, log_ins:bool, log_outs:bool, log_preds:bool)->None:
    """
    Add a tf-dataset's inputs/outputs/predictions to the results dict
    (keys ins_<set_name>, outs_<set_name>, predict_<set_name>, tags_<set_name>).

    tf-datasets do not carry example tags, so tags_<set_name> is always None.

    :param results: Results dict (modified in place)
    :type results: dict

    :param set_name: 'training', 'validation', or 'testing'
    :type set_name: str

    :param ds: Batched (and finite) dataset
    :type ds: tf.data.Dataset

    :param model: Keras model
    :type model: keras.Model

    :param log_ins: Log the inputs
    :type log_ins: bool

    :param log_outs: Log the outputs
    :type log_outs: bool

    :param log_preds: Log the predictions
    :type log_preds: bool

    :return: None
    :rtype: None
    """
    r = collect_tf_dataset(ds, model, log_ins, log_outs, log_preds)

    # Only add what was requested
    if log_ins:
        results['ins_' + set_name] = r['ins']
    if log_outs:
        results['outs_' + set_name] = r['outs']
    if log_preds:
        results['predict_' + set_name] = r['preds']
    results['tags_' + set_name] = None

def check_xlsx_report_compatibility(sds:SuperDataSet, model:keras.Model, args:argparse.Namespace)->None:
    """
    The xlsx training/validation/testing reports put one row per example and one column
    per input/output/prediction value.  This requires a model with a single input and a
    single output, data that are single arrays (not dicts or tuples), and at most one
    feature dimension per example.  Exit with an error (handle_error()) if this does not hold.

    Does nothing unless --report and at least one of --report_training/--report_validation/
    --report_testing are set.  Called before training, so that a long run does not fail at the end.

    :param sds: Dataset object
    :type sds: dataset.SuperDataSet

    :param model: Keras model
    :type model: keras.Model

    :param args: Parsed arguments
    :type args: argparse.Namespace

    :return: None
    :rtype: None
    """
    # (set name, report this set?, include its inputs?)
    reports = [(set_name, getattr(args, 'report_' + set_name), getattr(args, 'report_%s_ins'%set_name))
               for set_name in ['training', 'validation', 'testing']]

    # Nothing to check if no data set reports are requested
    if not (args.report and any(r for _, r, _ in reports)):
        return

    def report_error(msg:str)->NoReturn:
        '''
        Exit with an error message, with a common prefix for all of the xlsx report errors.

        :param msg: The reason that the report cannot be produced
        :type msg: str

        :return: Does not return (handle_error() exits)
        :rtype: None
        '''
        handle_error("xlsx reports (--report_training/--report_validation/--report_testing) require "
                     "a single input and a single output: " + msg, args.verbose)

    # Model structure
    if len(model.inputs) != 1 or len(model.outputs) != 1:
        report_error("the model has %d inputs and %d outputs"%(len(model.inputs), len(model.outputs)))

    # Data structure for each reported data set
    for set_name, report, report_ins in reports:
        if not report:
            continue
        x, y = get_data_set_xy(sds, set_name, args)

        # Inputs only matter if they are included in the report; outputs always are
        for label, data, needed in [('inputs', x, report_ins), ('outputs', y, True)]:
            if (data is None) or (not needed):
                continue

            # Must be a single array...
            if isinstance(data, (dict, tuple, list)):
                report_error("the %s %s are a %s"%(set_name, label, type(data).__name__))

            # ... with at most one feature dimension (one row per example)
            if len(data.shape) > 2:
                report_error("the %s %s have more than one feature dimension per example (shape %s)"%(
                    set_name, label, str(tuple(data.shape))))

def evaluate_to_dict(ev:dict|list|tuple|float, prefix:str, eval_list:list[str])->dict[str, Any]:
    """
    Convert the return value of model.evaluate() into a dict of named results

    :param ev: Value returned by model.evaluate(): a dict (return_dict=True), a list of
       values (loss followed by the metrics), or a scalar (loss only)
    :type ev: dict | list | tuple | float

    :param prefix: Prefix for each name (e.g., 'training_')
    :type prefix: str

    :param eval_list: Names for the values of a list-valued ev (e.g., ['loss', 'mae'])
    :type eval_list: list

    :return: Dict mapping prefixed names to values (e.g., {'training_loss': 0.1})
    :rtype: dict
    """
    if isinstance(ev, dict):
        # Already named (e.g., per-output losses/metrics for multi-output models)
        return {prefix + k: v for k, v in ev.items()}
    elif isinstance(ev, (tuple, list)):
        # List of loss/metrics: names come from eval_list
        return dict(zip([prefix + s for s in eval_list], ev))
    else:
        # Assume scalar
        return {prefix + 'loss': ev}

    
class AtomicModelCheckpoint(keras.callbacks.ModelCheckpoint):
    '''
    Model Checkpointing with atomic file save; keeps only the most recent checkpoint.
    '''
    def __init__(self, *args:Any, nepochs:int=1, **kwargs:Any)->None:
        '''
        :param nepochs: Number of epochs between saving steps
        '''
        super().__init__(*args, **kwargs)
        self._last_checkpoint_path = None
        self.nepochs = nepochs

    def on_epoch_end(self, epoch:int, logs:dict|None=None)->None:
        '''
        Called at end of epoch.  Only do the job of the callback (saving)
        every nepochs epochs
        '''
        if (epoch + 1) % self.nepochs == 0:
            super().on_epoch_end(epoch, logs)


    def _save_model(self, epoch:int, batch:int|None, logs:dict|None)->None:
        # Resolve format specifiers (e.g. {epoch:03d}) to get the actual path
        new_path = self._get_file_path(epoch, batch, logs)
        tmp_path = new_path.replace(".keras", "_tmp.keras")

        # Temporarily swap the correct path for the tmp path
        orig_filepath = self.filepath
        self.filepath = tmp_path

        # Save the model
        super()._save_model(epoch, batch, logs)

        # Swap back
        self.filepath = orig_filepath

        if os.path.exists(tmp_path):
            # Move the tmp file over to the right name
            os.replace(tmp_path, new_path)  # atomic on most OSes

            # If there was an older version, then delete it
            if self._last_checkpoint_path and self._last_checkpoint_path != new_path:
                if os.path.exists(self._last_checkpoint_path):
                    os.remove(self._last_checkpoint_path)

            # Remember the current path
            self._last_checkpoint_path = new_path

def args2wandb_name(args:argparse.Namespace)->str:
    """
    Generate a W&B run name from arguments. 

    :param args: Parsed arguments
    :type args: argparse.Namespace

    :return: Formatted W&B run name.
    :rtype: str

    :raises: Errors handled via ``handle_error`` if formatting fails.
    """

    try:
        output_name = args.wandb_name.format(args=args)
    except (ValueError, AttributeError, KeyError) as e:
        print(e)
        handle_error('Error: args.wandb_name (%s)'%
                         args.wandb_name, args.debug)
            
    return output_name


def args2fbase(args:argparse.Namespace)->str:
    """
    Generate a output file path for the experiment results.

    If ``args.output_file_base`` is not provided create a default path
    using results directory, experiment name, and model config.

    If ``args.output_file_base`` is provided it is formatted using 
    ``str.format(args=args)``.

    :param args: Parsed arguments
    :type args: argparse.Namespace

    :return: Base output file path.
    :rtype: str

    :raises: Errors handled via ``handle_error`` if formatting fails. 
    """
    if args.output_file_base is None:
        # Generate default output file name
        outstr = '%s/%s'%(args.results_path, args.experiment_name)

        if args.conv_number_filters is not None:
            outstr = outstr + '_filt_' + '_'.join(str(x) for x in args.conv_nfilters)

        if args.number_hidden_units is not None:
            outstr = outstr + '_fc_' + '_'.join(str(x) for x in args.number_hidden_units)

        if args.rotation is not None:
            outstr = outstr + '_R%d'%args.rotation

    else:
        # Use output file name in the specified format
        # TODO: need to check that the format string is valid
        try:
            output_file_base = args.output_file_base.format(args=args)
        except (ValueError, AttributeError, TypeError, KeyError) as e:
            print(e)
            handle_error('Error: args.output_file_base cannot be parsed (%s)'%
                         args.output_file_base, args.debug)
            
        outstr = '%s/%s'%(args.results_path, output_file_base)
        
    return outstr

    
def execute_exp(sds:SuperDataSet, model:keras.Model, args:argparse.Namespace, fbase:str, epochs_start:int)->None:
    """
    Execute the full training, evaluation, and reporting experiment cycle.

    Handles the complete cycle of an experiment including:
    - Optional model visualization
    - Optional W&B logging.
    - Optional checkpointing and early stopping
    - Training (NumPy or tf-dataset based)
    - Evaluation on training/validation/testing sets
    - Saving predictions and metrics
    - Generating xlsx and pickle reports
    - Saving the trained model

    The behavior of the execution cycle is customized entirely through ``args``.

    :param sds: Dataset object holding the training/validation/testing sets.
    :type sds: dataset.SuperDataSet

    :param model: Keras model to train and evaluate
    :type model: keras.Model

    :param args: Parsed arguments
    :type args: argparse.Namespace

    :param fbase: Base file path used for saving results
    :type fbase: str

    :param epochs_start: Initial epoch index (for resuming training when using checkpoints)
    :type epochs_start: int

    :return: None
    :rtype: None
    """
    # 
    if args.verbose >= 2:
        print(model.summary())

    # Results file
    fname_out = "%s_results.pkl"%fbase

    # Plot the model
    if args.render_model:
        render_fname = '%s_model_plot.png'%fbase
        plot_model(model, to_file=render_fname, show_shapes=True, show_layer_names=True)

    # Perform the experiment?
    if args.nogo:
        # No!
        print("NO GO")
        #print(fbase)
        return

    # Check if output file already exists
    if not args.force and os.path.exists(fname_out):
        # Results file does exist: exit
        print("File %s already exists"%fname_out)
        return

    #####
    if args.wandb:
        # Start wandb
        run = wandb.init(project=args.wandb_project,
                         name=args2wandb_name(args),
                         notes=fbase,
                         config=vars(args))

        # Log hostname
        wandb.log({'hostname': socket.gethostname()})

        # Log model design image
        if args.render_model:
            wandb.log({'model architecture': wandb.Image(render_fname)})

            
    #####
    # Callbacks
    cbs = []

    if args.early_stopping:
        early_stopping_cb = keras.callbacks.EarlyStopping(patience=args.early_stopping_patience,
                                                          restore_best_weights=True,
                                                          min_delta=args.early_stopping_min_delta,
                                                          monitor=args.early_stopping_monitor)
        cbs.append(early_stopping_cb)

    if args.wandb:
        # Weights and Biases
        wandb_metrics_cb = wandb.keras.WandbMetricsLogger()
        cbs.append(wandb_metrics_cb)

    if args.checkpoint_model:
        checkpoint_cb = AtomicModelCheckpoint(filepath='%s_checkpoint_{epoch:05d}.keras'%fbase,
                                             monitor=args.early_stopping_monitor,
                                             nepochs=args.checkpoint_nepochs,
                                             save_best_only=True,
                                             

        )
        cbs.append(checkpoint_cb)
        
    if args.verbose >= 1:
        print('Fitting model')

    # Learn
    #  steps_per_epoch: how many batches from the training set do we use for training in one epoch?
    #          Note that if you use this, then you must repeat the training set
    #  validation_steps=None means that ALL validation samples will be used
    # NOTES: 
    #  - we are consuming all of the validation data set per step
    #  - during the evaluation, we are consuming all of the training set, too

    print_debug('Starting epoch: %d'%epochs_start, 1, args.debug)

    if args.epochs > 0:
        # Train model
        if args.data_representation == 'tf-dataset':
            # TF-Dataset format
            history = model.fit(sds.training,
                                steps_per_epoch=args.data_steps_per_epoch,
                                epochs=args.epochs,
                                validation_data=sds.validation,
                                verbose=args.verbose>=3,
                                callbacks=cbs,
                                initial_epoch=epochs_start,
                                class_weight=args.loss_class_weight)
        elif args.data_representation == 'dict':
            # Dict format: select the input/output keys right before fitting
            x, y, w = sds.get_xyw('training')
            x_val, y_val, w_val = sds.get_xyw('validation')
            if x_val is None:
                validation = None
            elif w_val is None:
                validation = (x_val, y_val)
            else:
                validation = (x_val, y_val, w_val)

            history = model.fit(x,
                                y,
                                sample_weight=w,
                                steps_per_epoch=args.data_steps_per_epoch,
                                epochs=args.epochs,
                                batch_size=args.data_batch,
                                validation_data=validation,
                                verbose=args.verbose>=3,
                                callbacks=cbs,
                                initial_epoch=epochs_start)
        else:
            # Numpy array format
            # Assemble the validation tuple
            if sds.ins_validation is not None:
                if sds.outs_validation is not None:
                    if sds.weights_validation is not None:
                        validation = (sds.ins_validation, sds.outs_validation, sds.weights_validation)
                    else:
                        validation = (sds.ins_validation, sds.outs_validation)
                else:
                    validation = (sds.ins_validation, )
            else:
                validation = None

            history = model.fit(sds.ins_training,
                                sds.outs_training,
                                sample_weight=sds.weights_training,
                                steps_per_epoch=args.data_steps_per_epoch,
                                epochs=args.epochs,
                                batch_size=args.data_batch,
                                validation_data=validation,
                                verbose=args.verbose>=3,
                                callbacks=cbs,
                                initial_epoch=epochs_start,
                                class_weight=args.loss_class_weight)

    #######
    # LOG RESULTS

    # List of evaluation measures
    eval_list = ['loss']
    metrics_list = {}
    
    if args.metrics is not None:
        eval_list = eval_list + args.metrics

    results = {}
    ######
    # TODO: should evaluation be weighted?  Probably
    # Training
    print_debug('Training eval', 4, args.debug)
    if args.data_representation == 'tf-dataset':
        ev = model.evaluate(sds.training_pre_repeat,
                            #steps=args.data_steps_per_epoch,
                            )
    elif args.data_representation == 'dict':
        # Multiple outputs produce per-output losses/metrics: keep their names
        x, y, _ = sds.get_xyw('training')
        ev = model.evaluate(x, y, batch_size=args.data_batch, return_dict=True)
    else:
        ev = model.evaluate(sds.ins_training,
                            sds.outs_training,
                            #steps=args.data_steps_per_epoch,
                            batch_size=args.data_batch,
                            )

    # Create dictionaries that match name with value from ev
    d = evaluate_to_dict(ev, 'training_', eval_list)
    
    results.update(d)

    # Add to report
    if args.report:
        metrics_list.update(d)

    # Send to wandb
    if args.wandb:
        wandb.log(d)

    ######
    # Training set

#     if args.log_training_set:
#         print_debug('Training predict', 4, args.debug)
#         if args.data_representation == 'numpy':
#             results['ins_training'] = sds.ins_training
#             results['outs_training'] = sds.outs_training
#             results['predict_training'] = model.predict(sds.ins_training)
#             results['tags_training'] = sds.tags_training
#         elif args.data_representation == 'tf-dataset':
#             # Single pass over the dataset, capturing ins and outs together
#             ins = []
#             outs = []
#             preds = []
#             for features, label in sds.training_pre_repeat:
#                 ins.append(features.numpy())
#                 outs.append(label.numpy())
#                 preds.append(model.predict(features))

#             results['ins_training'] = np.concatenate(ins, axis=0)
#             results['outs_training'] = np.concatenate(outs, axis=0)
#             results['predict_training'] = np.concatenate(preds, axis=0)
#             results['tags_training'] = None

    if args.log_training_set or args.log_training_set_ins or args.log_training_set_outs or args.log_training_set_preds:
        print_debug('Training predict', 4, args.debug)
        if args.data_representation == 'numpy':
            # Conditionally log ins, outs, preds
            if args.log_training_set or args.log_training_set_ins:
                results['ins_training'] = sds.ins_training
            if args.log_training_set or args.log_training_set_outs:
                results['outs_training'] = sds.outs_training
            if args.log_training_set or args.log_training_set_preds:
                results['predict_training'] = model.predict(sds.ins_training)
            results['tags_training'] = sds.tags_training
        elif args.data_representation == 'dict':
            # Inputs, outputs, and predictions are dicts of numpy arrays
            x, y, _ = sds.get_xyw('training')
            if args.log_training_set or args.log_training_set_ins:
                results['ins_training'] = x
            if args.log_training_set or args.log_training_set_outs:
                results['outs_training'] = y
            if args.log_training_set or args.log_training_set_preds:
                results['predict_training'] = model.predict(x, batch_size=args.data_batch)
            results['tags_training'] = sds.tags_training
        elif args.data_representation == 'tf-dataset':
            # Single pass over the dataset: ins/outs/preds may be single arrays, tuples, or dicts
            log_tf_dataset(results, 'training', sds.training_pre_repeat, model,
                           log_ins=args.log_training_set or args.log_training_set_ins,
                           log_outs=args.log_training_set or args.log_training_set_outs,
                           log_preds=args.log_training_set or args.log_training_set_preds)

    
    ######
    # Validation set
    print_debug('Validation eval', 4, args.debug)
    if (sds.ins_validation is not None) or (sds.validation is not None):
        if args.data_representation == 'tf-dataset':
            ev = model.evaluate(sds.validation)
        elif args.data_representation == 'dict':
            x, y, _ = sds.get_xyw('validation')
            ev = model.evaluate(x, y, batch_size=args.data_batch, return_dict=True)
        else:
            ev = model.evaluate(sds.ins_validation,
                                sds.outs_validation)
        d = evaluate_to_dict(ev, 'validation_', eval_list)

        results.update(d)

        # Add to report
        if args.report:
            metrics_list.update(d)

        # Send to wandb
        if args.wandb:
            wandb.log(d)
            

        if args.log_validation_set or args.log_validation_set_ins or args.log_validation_set_outs or args.log_validation_set_preds:
            if args.data_representation == 'numpy':
                # Conditionally log data set
                if args.log_validation_set or args.log_validation_set_ins:
                    results['ins_validation'] = sds.ins_validation
                if args.log_validation_set or args.log_validation_set_outs:
                    results['outs_validation'] = sds.outs_validation
                if args.log_validation_set or args.log_validation_set_preds:
                    results['predict_validation'] = model.predict(sds.ins_validation)
                results['tags_validation'] = sds.tags_validation

            elif args.data_representation == 'dict':
                x, y, _ = sds.get_xyw('validation')
                if args.log_validation_set or args.log_validation_set_ins:
                    results['ins_validation'] = x
                if args.log_validation_set or args.log_validation_set_outs:
                    results['outs_validation'] = y
                if args.log_validation_set or args.log_validation_set_preds:
                    results['predict_validation'] = model.predict(x, batch_size=args.data_batch)
                results['tags_validation'] = sds.tags_validation

            elif args.data_representation == 'tf-dataset':
                # Single pass over the dataset: ins/outs/preds may be single arrays, tuples, or dicts
                log_tf_dataset(results, 'validation', sds.validation, model,
                               log_ins=args.log_validation_set or args.log_validation_set_ins,
                               log_outs=args.log_validation_set or args.log_validation_set_outs,
                               log_preds=args.log_validation_set or args.log_validation_set_preds)
                
                # TODO: it seems inefficient to use map multiple times
                # TODO: take the same approach as with the training set
#                ins = sds.validation.map(lambda x, y: x)
#                ins = [features.numpy() for features in ins]
#                if args.log_validation_set or args.log_validation_set_ins:
#                    results['ins_validation'] = np.concatenate(ins, axis=0)
                
#                # Makes a tf dataset with only the labels
#                outs = sds.validation.map(lambda x, y: y)
#                # Grabs each label and converts it to numpy
#                outs = [label.numpy() for label in outs]
#                results['outs_validation'] = np.concatenate(outs, axis=0)
        
#                # Make a prediction dataset by removing the labels and grab predictions
#                validation_prediction_set = sds.validation.map(lambda x, y: x)
#                results['predict_validation'] = model.predict(validation_prediction_set)

#                results['tags_validation'] = None
                
    ######
    # Testing set
    print_debug('Testing eval', 4, args.debug)
    
    if (sds.ins_testing is not None) or (sds.testing is not None):
        if args.data_representation == 'tf-dataset':
            ev = model.evaluate(sds.testing)
        elif args.data_representation == 'dict':
            x, y, _ = sds.get_xyw('testing')
            ev = model.evaluate(x, y, batch_size=args.data_batch, return_dict=True)
        else:
            ev = model.evaluate(sds.ins_testing,
                                sds.outs_testing)

        d = evaluate_to_dict(ev, 'testing_', eval_list)
    
        results.update(d)

        # Add to report
        if args.report:
            metrics_list.update(d)
    
        # Send to wandb
        if args.wandb:
            wandb.log(d)

        if args.log_testing_set:
            if args.data_representation == 'numpy':
                results['ins_testing'] = sds.ins_testing
                results['outs_testing'] = sds.outs_testing
                results['predict_testing'] = model.predict(sds.ins_testing)
                results['tags_testing'] = sds.tags_testing

            elif args.data_representation == 'dict':
                x, y, _ = sds.get_xyw('testing')
                results['ins_testing'] = x
                results['outs_testing'] = y
                results['predict_testing'] = model.predict(x, batch_size=args.data_batch)
                results['tags_testing'] = sds.tags_testing
                
            elif args.data_representation == 'tf-dataset':
                # Single pass over the dataset: ins/outs/preds may be single arrays, tuples, or dicts
                log_tf_dataset(results, 'testing', sds.testing, model,
                               log_ins=args.log_testing_set or args.log_testing_set_ins,
                               log_outs=args.log_testing_set or args.log_testing_set_outs,
                               log_preds=args.log_testing_set or args.log_testing_set_preds)

#                ins = sds.testing.map(lambda x, y: x)
#                ins = [features.numpy() for features in ins]
#                results['ins_testing'] = np.concatenate(ins, axis=0)
                
#                # Makes a tf dataset with only the labels
#                outs = sds.testing.map(lambda x, y: y)
#                # Grabs each label and converts it to numpy
#                outs = [label.numpy() for label in outs]
#                results['outs_testing'] = np.concatenate(outs, axis=0)
        
#                # Make a prediction dataset by removing the labels and grab predictions
#                testing_prediction_set = sds.testing.map(lambda x, y: x)
#                results['predict_testing'] = model.predict(testing_prediction_set)
#                results['tags_testing'] = None
    
    ######
    # Close WANDB
    if args.wandb:
        wandb.finish()

    # Save description of dataset
    results['dataset'] = sds.describe()

    # Save results
    results['fname_base'] = fbase
    results['args'] = args

    # Save history
    results['history'] = history.history
     
    with open("%s_results.pkl"%(fbase), "wb") as fp:
        pickle.dump(results, fp)

    # TODO: this belongs in a different method.  
    # TODO: we don't need to re-compute predictions, as they are already done aboveXS
    if args.report:
        MAX_ROWS = 1048576
        # Creates a writer for excel files.
        writer = pd.ExcelWriter("%s_report.xlsx"%(fbase), engine='xlsxwriter')

        # Create a sheet for key arguments and all arguments. 
        df_key_args_list, df_args_list = xlsx_args_list(args)

        # Sheet 1: Key Arguments
        if (len(df_key_args_list) > MAX_ROWS):
            handle_error(f"Key Arguments DataFrame has {len(df)} rows which is more than the allowed 1,048,576.", args.verbose)
        else:
            df_key_args_list.to_excel(writer, sheet_name='Key Arguments List', index=False)
        

        # Create sheet for the loss and metrics.
        df_performance_report = xlsx_performance_report(metrics_list)

        # Sheet 2: Performance Report
        if (len(df_performance_report) > MAX_ROWS):
            handle_error(f"Performance Report DataFrame has {len(df)} rows which is more than the allowed 1,048,576.", args.verbose)
        else:
            df_performance_report.to_excel(writer, sheet_name='Performance Report', index=False)

        # Sheet 3: All Arguments
        if (len(df_args_list) > MAX_ROWS):
            handle_error(f"Arguments List DataFrame has {len(df)} rows which is more than the allowed 1,048,576.", args.verbose)
        else:
            df_args_list.to_excel(writer, sheet_name='Arguments List', index=False)
        
        # Create a sheet for each training/validation/testing set and their true values vs predictions.
        if args.report_training:
            
            df_training_report = xlsx_training_report(sds,model, args)
            if (len(df_training_report) > MAX_ROWS):
                handle_error(f"Training Report DataFrame has {len(df)} rows which is more than the allowed 1,048,576.", args.verbose)
            else:
                df_training_report.to_excel(writer, sheet_name='Training Data', index=False)
    
        if args.report_validation:

            df_validation_report = xlsx_validation_report(sds,model, args)
            if (len(df_validation_report) > MAX_ROWS):
                handle_error(f"Validation Report DataFrame has {len(df)} rows which is more than the allowed 1,048,576.", args.verbose)
            else:
                df_validation_report.to_excel(writer, sheet_name='Validation Data', index=False)
    
        if args.report_testing:
            
            df_testing_report = xlsx_testing_report(sds,model, args)
            if (len(df_testing_report) > MAX_ROWS):
                handle_error(f"Testing Report DataFrame has {len(df)} rows which is more than the allowed 1,048,576.", args.verbose)
            else:
                df_testing_report.to_excel(writer, sheet_name='Testing Data', index=False)

        # Go through and auto adjust the column widths to fit data for each sheet in the xlsx file.
        for sheet in writer.sheets:
            writer.sheets[sheet].autofit()
    
        # Create the excel file and save it.
        writer.close()

    # Save model
    if args.save_model:
        model.save("%s_model.keras"%(fbase))

def xlsx_args_list(args:argparse.Namespace)->tuple[pd.DataFrame, pd.DataFrame]:
    '''
    Convert parsed arguments into two pandas DataFrames:

    1. A key arguments DataFrame that contains the most important settings
    2. A full arguments DataFrame containing all parsed arguments

    All values are normalized to lists to ensure consistent structures and shorter
    columns are padded in order to match the longest column lenght

    :param args: Parsed arguments
    :type args: argparse.Namespace

    :return: Tuple: 
             - DataFrame of key arguments
             - DataFrame of all arguments
    :rtype: tuple[pandas.DataFrame, pandas.DataFrame]
    '''
    # Turn the args list into a dictionary
    args_dict = args.__dict__
    
    # We're going to change all the values be lists to ensure consistency 
    normalized_args_dict = {}
    for key, value in args_dict.items():
        if not isinstance(value, list):
            normalized_args_dict[key] = [value]
        else:
            normalized_args_dict[key] = value
    
    # Grab the values for dictionary and assign to a variable for simplicity
    values = normalized_args_dict.values()
    
    # DataFrames don't like it when values aren't the same length, so we'll pad the values so all keys have the same amount.
    padded_values = list(zip_longest(*values, fillvalue = None))
    
    # Make the dataframe where the column header is the key and the rows contain the values for that key.
    df_args = pd.DataFrame(padded_values, columns=normalized_args_dict.keys())

    # Make a key arguments dataframe off full arguments dataframe
    df_key_args = df_args[['experiment_name', 'output_file_base', 'dataset_directory',
                           'data_n_folds','data_rotation', 'data_files', 
                           'data_groups', 'wandb', 'network_type']]
    
    # If a column is missing values, just remove the column.
    df_args = df_args.dropna(axis=1, how='all')
    
    # Replace the null values with an empty space for readability
    df_args = df_args.fillna('')
    
    
    return(df_key_args, df_args)

def xlsx_performance_report(merged_metrics:dict[str, Any])->pd.DataFrame:
    '''
    Convert performance metrics into pandas DataFrame

    Takes in a dictionary of evaluation metrics (training, validation,
    testing losses/metrics) and converts to DataFrame where each metrix
    is a column and the value is a single row.

    :param merged_metrics: Dictionary containing performance metrics
    :type merged_metrics: dict

    :return: DataFrame with one row containing training/val/test metrics.
    :rtype: pandas.DataFrame
    '''

    keys = merged_metrics.keys()
    values = merged_metrics.values()

    df_performance_rep = pd.DataFrame([values], columns=keys)

    return(df_performance_rep)

def xlsx_set_report(sds:SuperDataSet, model:keras.Model, args:argparse.Namespace, set_name:str, include_ins:bool)->pd.DataFrame:
    '''
    Create a pandas DataFrame containing one data set's predictions and labels
    (and optionally its inputs).  One row per example.

    Supports the numpy and tf-dataset representations.  Requires a single model input
    and output (see check_xlsx_report_compatibility()).

    :param sds: Dataset container for training/validation/testing sets
    :type sds: dataset.SuperDataset

    :param model: Trained keras model
    :type model: keras.Model

    :param args: Parsed arguments
    :type args: argparse.Namespace

    :param set_name: Data set: 'training', 'validation', or 'testing'
    :type set_name: str

    :param include_ins: Include the inputs in the report
    :type include_ins: bool

    :return: DataFrame with the inputs (optional), outputs, and predictions as columns
    :rtype: pandas.DataFrame
    '''
    if args.data_representation == 'numpy':
        # Arrays are already in memory
        ins = getattr(sds, 'ins_' + set_name)
        outs = getattr(sds, 'outs_' + set_name)
        predictions = model.predict(ins)

    elif args.data_representation == 'tf-dataset':
        # Single pass, so that the rows stay aligned even if the dataset is shuffled.
        #  For training, use the un-repeated dataset so that the pass ends
        ds = sds.training_pre_repeat if set_name == 'training' else getattr(sds, set_name)
        r = collect_tf_dataset(ds, model, log_ins=include_ins, log_outs=True, log_preds=True)
        ins = r.get('ins')
        outs = r['outs']
        predictions = r['preds']

    else:
        handle_error("xlsx reports are not supported for --data_representation=%s"%args.data_representation,
                     args.verbose)

    # One column per prediction value
    if predictions.ndim == 1:
        predictions = predictions[:, np.newaxis]
    predict_columns = ['Prediction_%i' % i for i in range(predictions.shape[1])]

    # Outputs and predictions
    df_outs = pd.DataFrame(outs, columns=xlsx_column_names(outs, args.data_outputs, 'Output'))
    df_predict = pd.DataFrame(predictions, columns=predict_columns)

    # Combine the dataframes into one.
    df_combined = pd.concat([df_outs, df_predict], axis=1)

    if include_ins:
        # Make an input dataframe and combine it with the outs and predictions dataframe.
        df_ins = pd.DataFrame(ins, columns=xlsx_column_names(ins, args.data_inputs, 'Input'))
        df_combined = pd.concat([df_ins, df_combined], axis=1)

    return(df_combined)

def xlsx_column_names(data:np.ndarray, names:list, prefix:str)->list:
    '''
    Column names for an xlsx report table.

    The preferred names (e.g., --data_inputs) are used only if there is exactly one per
    column.  Otherwise (e.g., a pickle key that holds several columns), generic names
    are used: <prefix>_0, <prefix>_1, ...

    :param data: (N,) or (N, K) array
    :type data: np.ndarray

    :param names: Preferred names (None if there are none)
    :type names: list

    :param prefix: Prefix for generic names (e.g., 'Input' -> Input_0, Input_1, ...)
    :type prefix: str

    :return: One column name per column of data
    :rtype: list
    '''
    # A 1D array is a single column
    n_columns = 1 if data.ndim == 1 else data.shape[1]

    if names is not None and len(names) == n_columns:
        return names

    return ['%s_%d'%(prefix, i) for i in range(n_columns)]

def xlsx_training_report(sds:SuperDataSet, model:keras.Model, args:argparse.Namespace)->pd.DataFrame:
    '''
    Training set report: see xlsx_set_report()

    :param sds: Dataset container for training/validation/testing sets
    :type sds: dataset.SuperDataset

    :param model: Trained keras model
    :type model: keras.Model

    :param args: Parsed arguments (args.report_training_ins: include the inputs)
    :type args: argparse.Namespace

    :return: DataFrame with the training inputs (optional), outputs, and predictions
    :rtype: pandas.DataFrame
    '''
    return xlsx_set_report(sds, model, args, 'training', args.report_training_ins)

def xlsx_validation_report(sds:SuperDataSet, model:keras.Model, args:argparse.Namespace)->pd.DataFrame:
    '''
    Validation set report: see xlsx_set_report()

    :param sds: Dataset container for training/validation/testing sets
    :type sds: dataset.SuperDataset

    :param model: Trained keras model
    :type model: keras.Model

    :param args: Parsed arguments (args.report_validation_ins: include the inputs)
    :type args: argparse.Namespace

    :return: DataFrame with the validation inputs (optional), outputs, and predictions
    :rtype: pandas.DataFrame
    '''
    return xlsx_set_report(sds, model, args, 'validation', args.report_validation_ins)

def xlsx_testing_report(sds:SuperDataSet, model:keras.Model, args:argparse.Namespace)->pd.DataFrame:
    '''
    Testing set report: see xlsx_set_report()

    :param sds: Dataset container for training/validation/testing sets
    :type sds: dataset.SuperDataset

    :param model: Trained keras model
    :type model: keras.Model

    :param args: Parsed arguments (args.report_testing_ins: include the inputs)
    :type args: argparse.Namespace

    :return: DataFrame with the testing inputs (optional), outputs, and predictions
    :rtype: pandas.DataFrame
    '''
    return xlsx_set_report(sds, model, args, 'testing', args.report_testing_ins)


def prepare_and_execute_experiment(args:argparse.Namespace)->None:
    """
    Prepare the environment and execute the experiment.

    This function handles the experiment pipeline including:
    - Argument compatibility checks
    - GPU/CPU configuration
    - Dataset construction
    - Model creation
    - Execution of the training/evaluation pipeline

    Acts as the main entry point for the toolkit.

    :param args: Parsed arguments
    :type args: argparse.Namespace

    :return: None
    :rtype: None
    """
    # Compatibility checks
    compatibility_checks(args)
    
    ######
    # GPU configuration
    # Turn off GPU?
    # TODO: more general handling of CUDA_VISIBLE_DEVICES
    if not args.gpu or "CUDA_VISIBLE_DEVICES" not in os.environ.keys():
        tf.config.set_visible_devices([], 'GPU')
        print('NO VISIBLE DEVICES!!!!')

    # GPU check
    visible_devices = tf.config.get_visible_devices('GPU') 
    n_visible_devices = len(visible_devices)
    print('GPUS:', visible_devices)
    if n_visible_devices > 0:
        for device in visible_devices:
            tf.config.experimental.set_memory_growth(device, True)
        print('We have %d GPUs\n'%n_visible_devices)
    else:
        print('NO GPU')

    # Limit thread use
    if args.cpus_per_task is not None:
        tf.config.threading.set_intra_op_parallelism_threads(int(args.cpus_per_task//args.inter_ops))
        tf.config.threading.set_inter_op_parallelism_threads(int(args.inter_ops))

    # Output file base and pkl file
    fbase = args2fbase(args)
    print(fbase)
    
    ######
    # Initialize Plugin Manager
    from plugin_manager import PluginManager
    plugin_manager = PluginManager(args.plugin_path)
    plugin_manager.load_plugins(args.plugin_list, args.debug)

    ######
    # Fetch the dataset
    sds = SuperDataSet(args, plugin_manager=plugin_manager)

    ######
    # Create the model
    if args.network_type == 'sklearn':
        # Scikit-learn models
        if args.data_representation == 'numpy':
            # Sklearn style mode
            # Construct model
            model = SklearnModeler(args, fbase)

            # Perform the full experiment
            model.execute_exp(sds)
        else:
            handle_error('--network_type=sklearn requires --data_representation=numpy (e.g., tabular or pickle formatted files)', self.args.verbose)
    else:
        # Deep Neural Network
        models, epochs_start = NetworkBuilder.args2model(args, fbase, plugin_manager)

        if isinstance(models, tuple):
            # TODO: probably need to do modularization here
            # We created a text vectorization model, too - split these out
            model, model_text_vectorization = models

            # If not already initialized, then use the training inputs to initialize
            #  the text vectorization model
            if args.tokenizer_vocabulary is None:
                if args.data_representation == 'numpy':
                    # Numpy array
                    model_text_vectorization.adapt(sds.ins_training)
                else:
                    # TF dataset
                    # First strip out ins from the DS (first element of the tuple)
                    ds = sds.training_pre_repeat.map(lambda x, *rest: x)
                    # Then adapt
                    model_text_vectorization.adapt(ds)
                    
            else:
                # Fixed vocabulary already used
                pass
                
            vocab = model_text_vectorization.get_vocabulary()
            print_debug('Vocabulary (%d):%s'%(len(vocab), str(vocab)), 2, args.debug)
            
        else:
            model = models  

        ######
        # Apply Extensible Plugins (e.g. Model Wrappers)
        wrapper_results = plugin_manager.apply_plugins(
            'model-wrapper', 
            debug_level=args.debug, 
            base_model=model
        )
        
        # Retrieve the transformed Keras graph from the kwargs dict
        model = wrapper_results.get('base_model', model)

        ######
        # Check data names/shapes against the model inputs/outputs
        check_model_data_compatibility(sds, model, args)

        # The xlsx reports require a single input and output
        check_xlsx_report_compatibility(sds, model, args)

        ######
        # Execute the experiment
        execute_exp(sds, model, args, fbase, epochs_start)

    #return models

def cartesian_override_args(parser:CommentedArgumentParser, args:argparse.Namespace)->None:
    '''
    When a Cartesian product of experiments is specified, parse the
    specification of the experiments and select the one experiment
    that has been requested.
    
    args.cartesian_arguments: list of lines; each line is in one of the following forms:
    ARG:VAL0,VAL1,VAL2,...VALK-1
    where VALi is None, a float or an int

    ARG:range(END)                  0, 1, 2, ... END-1
    ARG:range(START,END)            START, START+1, START+2 .... END-1
    ARG:range(START,END,SKIP)       START, START+SKIP, START+2*SKIP... END-1

    ARG is one of the parser arguments

    
    The lists for the set for the ARGs define a Cartesian Product of possible experiments.
    args.cartesian_selection_index defines the one that we select for this run
    
    (see class CartesianExperimentParser for details)

    :param args: Arguments Namespace from the argument parser

    Changes: the specified ARGs are altered to match the selected element in the
    Cartesian product
    
    '''
    
    # Cartesian product experiments
    if args.cartesian_arguments:
        # Translate the Cartesian product parameters into a set of possible experiments
        cec = CartesianExperimentControl(parser=parser,
                                         params=args.cartesian_arguments,
                                         verbose=args.verbose)
        print("@@@@@@@@@@@@@@")
        print(f'Cartesian product experiments: {cec.get_njobs()}')

        # Print the argument/value list
        for k,v in cec.args_dict.items():
            print(f'\t{k}:{v}')

        if args.debug > 2:
            for i in cec.get_index_iterator():
                print(f'{i}:\t{cec.get_index(i)}')
            
        if args.cartesian_selection_index is not None:
            # One of the experiments has been specified
            if args.cartesian_selection_index < 0 or args.cartesian_selection_index >= cec.get_njobs():
                # Index is out of range
                handle_error(f'--cartesian_selection_index must be greater than or equal to 0 and less than {cec.get_njobs()}.',
                             args.verbose)

            # Override the arguments: destructively changes args
            print(f'\nOverriding arguments: {cec.get_index(args.cartesian_selection_index)}')
            cec.set_attributes_by_index(args.cartesian_selection_index, args)
        print("@@@@@@@@@@@@@@")

if __name__ == "__main__":
    # Command line arguments
    parser = create_parser()
    args = parser.parse_args()
    cartesian_override_args(parser, args)


    # Print header
    n = len(AI2ES)
    ver = "This is Zero2Neuro Version " + VERSION
    print("\n"
          + "*" * n
          + "\n"
          + " " * ((n-len(ver))//2)
          + ver
          + "\n\n"
          + GITHUB
          + "\n"
          + "\n"
          + "Symbiotic Computing Laboratory"
          + "\n"
          + AI2ES
          + "\n"
          + "*" * n
          + "\n")

    print()

    print(args)

    prepare_and_execute_experiment(args)
    
