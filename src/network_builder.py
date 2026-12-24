import os
import sys
import argparse
from glob import glob
from typing import Any

# Import keras3_tools from proper path
neuro_path = os.getenv("NEURO_REPOSITORY_PATH")
assert neuro_path is not None, "Environment variable NEURO_REPOSITORY_PATH must be set to directory above zero2neuro and keras3_tools"

sys.path.append(neuro_path + '/keras3_tools/src/')
from fully_connected_tools import *
from cnn_tools import *
from unet_tools import *
import keras
from keras.models import load_model
from zero2neuro_debug import *
from plugin_manager import PluginManager

class NetworkBuilder:
    """
    Utility class used for validating network construction arguments and constructing Keras models.

    This class has methods to validate architecture arguments, create or load neural network models, perform compatibility
    checks on arguments, and display summaries of model architectures.

    Supported network types: Fully Connected, CNN, RNN, UNet, and custom models using plugins.
    """
    
    @staticmethod
    def check_args_rnn(args:argparse.Namespace)->None:
        """
        Validate RNN arguments.
        
        Makes sure that the requested RNN type is supported and that the input
        shape is compatible with RNN architectures.
        
        :param args: Parsed arguments.
        :type args: argparse.Namespace
        
        :raises ValueError: handle_error is called if the RNN type is invalid or the input shape is incompatible. 
        """
        rnn_types = ['simple', 'gru', 'lstm']
        
        if (args.rnn_type is None) or not (args.rnn_type in rnn_types):
            handle_error('RNN: --rnn_type must be one of %s'%(str(rnn_types)), args.verbose)

        sh = args.input_shape0
        if len(sh) > 2:
            handle_error('RNN: input_shape must be one or two dimensional', args.verbose)

    @staticmethod
    def check_args_unet(args:argparse.Namespace)->None:
        """
        Validate arguments used to construct a U-Net.

        Checks that the input shape has a supported dimensionality and that
        the U-Net filter, pooling, and kernel-size configurations are
        the same length.

        :param args: Parsed arguments containing U-Net configuration parameters.
        :type args: argparse.Namespace

        :raises ValueError: handle_error is called if the input shape is not 2D, 3D, or 4D; if the
            number of U-Net filter and pooling configurations differs; or if
            a list-valued kernel-size configuration has an incompatible
            length.
        """
        if len(args.input_shape0) not in (2, 3, 4):
            handle_error("UNet input must be 2D, 3D, or 4D (including channels).", args.verbose)

        if len(args.unet_number_filters) != len(args.unet_pool_size):
            handle_error("unet_number_filters and unet_pool_size must have the same length.", args.verbose)

        if isinstance(args.unet_kernel_size, list):
            if len(args.unet_kernel_size) != len(args.unet_number_filters):
                handle_error("unet_kernel_size and unet_number_filters must have the same length.", args.verbose)
            

    @staticmethod
    def args2model(args:argparse.Namespace, fbase:str, plugin_manager:PluginManager|None=None)->tuple[keras.Model|tuple[keras.Model, keras.layers.TextVectorization], int]:
        """
        Load an existing model or construct a new model from arguments.

        If ``args.load_trained_model`` is called the trained model is
        loaded directly. Otherwise, if checkpoint loading is enabled and a
        checkpoint exists, the most recent checkpoint is loaded. If neither
        a new model is constructed according with ``args.network_type``.

        Supported network types are ``fully_connected``, ``cnn``, ``rnn``,
        ``unet``, and ``plugin``.

        For plugin-based networks, ``plugin_manager`` must provide a
        ``custom_network_builder`` plugin with a model key.

        When checkpoints are used, the starting epoch is taken from
        the checkpoint filename. Otherwise, the starting epoch is zero.

        :param args: Parsed arguments containing model
            construction, training, and loading configuration.
        :type args: argparse.Namespace
        
        :param fbase: Base filename used when searching for model checkpoint
            files. Checkpoints are expected to match the pattern
            ``<fbase>_checkpoint_*.keras``.         
        :type fbase: str
        
        :param plugin_manager: Plugin manager used to construct custom models
            when ``args.network_type`` is ``"plugin"``.
        :type plugin_manager: PluginManager

        :return: A tuple containing the constructed or loaded model and the
            starting training epoch. The model may be a Keras model or a
            tuple containing a model and text-vectorization.
        :rtype: tuple

        :raises ValueError: If the selected network type or its configuration
            is invalid.
        :raises ValueError: If ``network_type`` is ``"plugin"`` but no plugin
            is supplied or the custom network builder does not return a model.
        """
        
        model_text_vectorization = None

        # Starting epoch is typically 0
        epoch_start = 0
        
        # Find the most recent checkpoint file (filename includes epoch number)
        checkpoint_files = sorted(glob('%s_checkpoint_*.keras'%fbase))
        # Get the highest numbered file
        fname_checkpoint = checkpoint_files[-1] if checkpoint_files else None

        # Extract the epoch number from the file name
        if fname_checkpoint is not None:
            epoch = int(fname_checkpoint.removesuffix('.keras').rsplit('_', 1)[-1])

        if args.load_trained_model is not None:
            # Load an already trained model
            models = load_model(args.load_trained_model)
            print_debug('Model %s loaded'%args.load_trained_model, 1, args.debug)

        elif args.checkpoint_model and fname_checkpoint is not None:
            # Load model from the most recent checkpoint
            models = load_model(fname_checkpoint)
            epoch_start = epoch
            print_debug('Model %s loaded'%fname_checkpoint, 1, args.debug)

        else:
            # Build a new model
            if args.network_type == 'fully_connected':
                models = FullyConnectedNetwork.create_fully_connected_network(input_shape=args.input_shape0,
                                                                             batch_normalization_input=args.batch_normalization_input,
                                                                             n_hidden=args.number_hidden_units,
                                                                             output_shape=args.output_shape0,
                                                                             dropout_input=args.dropout_input,
                                                                             name_base='fc',
                                                                             activation=args.hidden_activation,
                                                                             lambda1=args.L1_regularization,
                                                                             lambda2=args.L2_regularization,
                                                                             dropout=args.dropout,
                                                                             # name_last='output',
                                                                             activation_last=args.output_activation,
                                                                             batch_normalization=args.batch_normalization,
                                                                             learning_rate=args.learning_rate,
                                                                             loss=args.loss,
                                                                             metrics=args.metrics,
                                                                             metrics_weighted=args.metrics_weighted,
                                                                             opt=args.optimizer,
                                                                             tokenizer=args.tokenizer,
                                                                             embedding=args.embedding,
                                                                             tokenizer_max_tokens=args.tokenizer_max_tokens,
                                                                             tokenizer_standardize=args.tokenizer_standardize,
                                                                             tokenizer_split=args.tokenizer_split,
                                                                             tokenizer_output_sequence_length=args.tokenizer_output_sequence_length,
                                                                             tokenizer_vocabulary=args.tokenizer_vocabulary,
                                                                             tokenizer_encoding=args.tokenizer_encoding,
                                                                             embedding_dimensions=args.embedding_dimensions,
                                                                              )
                
            elif args.network_type == 'cnn':
                models = ConvolutionalNeuralNetwork.create_cnn_network(input_shape=args.input_shape0,
                                                                      batch_normalization_input=args.batch_normalization_input,
                                                                      conv_kernel_size=args.conv_kernel_size,
                                                                      conv_padding=args.conv_padding,
                                                                      conv_number_filters=args.conv_number_filters,
                                                                      conv_activation=args.conv_activation,
                                                                      conv_pool_average_size=args.conv_pool_average_size,
                                                                      conv_pool_size=args.conv_pool_size,
                                                                      conv_strides=args.conv_strides,
                                                                      conv_pool_type=args.conv_pool_type,
                                                                      spatial_dropout=args.spatial_dropout,
                                                                      conv_batch_normalization=args.conv_batch_normalization,
                                                                      n_hidden=args.number_hidden_units,
                                                                      output_shape=args.output_shape0,
                                                                      dropout_input=args.dropout_input,
                                                                      name_base='cnn',
                                                                      activation=args.hidden_activation,
                                                                      lambda1=args.L1_regularization,
                                                                      lambda2=args.L2_regularization,
                                                                      dropout=args.dropout,
                                                                      name_last='output',
                                                                      activation_last=args.output_activation,
                                                                      batch_normalization=args.batch_normalization,
                                                                      learning_rate=args.learning_rate,
                                                                      loss=args.loss,
                                                                      metrics=args.metrics,
                                                                      metrics_weighted=args.metrics_weighted,
                                                                      opt=args.optimizer,
                                                                      tokenizer=args.tokenizer,
                                                                      embedding=args.embedding,
                                                                      tokenizer_max_tokens=args.tokenizer_max_tokens,
                                                                      tokenizer_standardize=args.tokenizer_standardize,
                                                                      tokenizer_split=args.tokenizer_split,
                                                                      tokenizer_output_sequence_length=args.tokenizer_output_sequence_length,
                                                                      tokenizer_vocabulary=args.tokenizer_vocabulary,
                                                                      tokenizer_encoding=args.tokenizer_encoding,
                                                                      embedding_dimensions=args.embedding_dimensions,
                                                                      )
                
            elif args.network_type == 'rnn':
                NetworkBuilder.check_args_rnn(args)
                models = ConvolutionalNeuralNetwork.create_rnn_network(input_shape=args.input_shape0,
                                                                       rnn_type=args.rnn_type,
                                                                       rnn_filters=args.rnn_filters,
                                                                       rnn_filters_last=args.rnn_filters_last,
                                                                       rnn_activation=args.rnn_activation,
                                                                       rnn_dropout=args.rnn_dropout,
                                                                       rnn_L1_regularization=args.rnn_L1_regularization,
                                                                       rnn_L2_regularization=args.rnn_L2_regularization,
                                                                       rnn_unroll=args.rnn_unroll,
                                                                       rnn_pool_average_last=args.rnn_pool_average_last,
                                                                       rnn_reverse_time=args.rnn_reverse_time,
                                                                       batch_normalization_input=args.batch_normalization_input,
                                                                       conv_kernel_size=args.conv_kernel_size,
                                                                       conv_padding=args.conv_padding,
                                                                       conv_number_filters=args.conv_number_filters,
                                                                       conv_activation=args.conv_activation,
                                                                       conv_pool_average_size=args.conv_pool_average_size,
                                                                       conv_pool_size=args.conv_pool_size,
                                                                       conv_strides=args.conv_strides,
                                                                       spatial_dropout=args.spatial_dropout,
                                                                       conv_batch_normalization=args.conv_batch_normalization,
                                                                       n_hidden=args.number_hidden_units,
                                                                       output_shape=args.output_shape0,
                                                                       dropout_input=args.dropout_input,
                                                                       name_base='rnn',
                                                                       activation=args.hidden_activation,
                                                                       lambda1=args.L1_regularization,
                                                                       lambda2=args.L2_regularization,
                                                                       dropout=args.dropout,
                                                                       name_last='output',
                                                                       activation_last=args.output_activation,
                                                                       batch_normalization=args.batch_normalization,
                                                                       learning_rate=args.learning_rate,
                                                                       loss=args.loss,
                                                                       metrics=args.metrics,
                                                                       metrics_weighted=args.metrics_weighted,
                                                                       opt=args.optimizer,
                                                                       tokenizer=args.tokenizer,
                                                                       embedding=args.embedding,
                                                                       tokenizer_max_tokens=args.tokenizer_max_tokens,
                                                                       tokenizer_standardize=args.tokenizer_standardize,
                                                                       tokenizer_split=args.tokenizer_split,
                                                                       tokenizer_output_sequence_length=args.tokenizer_output_sequence_length,
                                                                       tokenizer_vocabulary=args.tokenizer_vocabulary,
                                                                       tokenizer_encoding=args.tokenizer_encoding,
                                                                       embedding_dimensions=args.embedding_dimensions,
                                                                       )
            elif args.network_type == 'unet':
                NetworkBuilder.check_args_unet(args)
                models = UNet.create_unet(input_shape=args.input_shape0,

                                         # Encoder/Decoder
                                         unet_kernel_size=args.unet_kernel_size,
                                         unet_padding=args.unet_padding,
                                         unet_number_filters=args.unet_number_filters,
                                         unet_pool_size=args.unet_pool_size,
                                         unet_activation=args.unet_activation,
                    
                                         # Optional CNN
                                         conv_kernel_size=args.conv_kernel_size,
                                         conv_padding=args.conv_padding,
                                         conv_number_filters=args.conv_number_filters,
                                         conv_pool_size=args.conv_pool_size,
                                         conv_activation=args.conv_activation,
                    
                                         spatial_dropout=args.spatial_dropout,
                                         conv_batch_normalization=args.conv_batch_normalization,
                                        
                                         skip_type=args.skip_type,
                                        
                                         output_shape=args.output_shape0,
                                        
                                         name_base='unet',
                                         name_last='output',
                    
                                         lambda1=args.L1_regularization,
                                         lambda2=args.L2_regularization,
                                        
                                         activation_last=args.output_activation,
                                        
                                         learning_rate=args.learning_rate,
                                         loss=args.loss,
                                         metrics=args.metrics,
                                         metrics_weighted=args.metrics_weighted,
                                         opt=args.optimizer)


            elif args.network_type == 'plugin':
                if plugin_manager is None:
                    handle_error("network_type='plugin' requires a PluginManager instance.", args.verbose)
                result = plugin_manager.apply_plugins(
                    'custom_network_builder',
                    debug_level= args.debug,
                    
                    args=args,
                )
                models = result.get('model', None)
                if models is None:
                    handle_error(
                        "network_type='plugin': the custom_network_builder plugin did not return a 'model' key.",
                        args.verbose
                    )

            else:
                handle_error('Unsupported network type (%s)'%args.network_type, args.verbose)

        # Deal with variable number of returns
        if isinstance(models, tuple):
            model, model_text_vectorization = models
                    
        else:
            model = models
                    

        if args.debug >= 4:
            NetworkBuilder.recursive_summary(model)

        # Return both models
        return models, epoch_start

#         if model_text_vectorization is not None:
#             return model, model_text_vectorization
#         else:
#             return model

    @staticmethod
    def recursive_summary(layer:keras.layers.Layer, indent:int=0)->None:
        '''
        Recursively give a detailed summary of a model

        :param layer: A model or a layer
        :type layer: keras.layers.Layer or keras.Model
        
        :param indent: Indent level
        :type indent: int
        '''
        
        pad = " " * indent
        cls_name = layer.__class__.__name__

        #######################
        # --- helpers ---------
        def shape_from_tensor(t:Any)->str:
            """Get a nice shape string from a Tensor or KerasTensor (or list of them)."""
            if t is None:
                return "?"
            if isinstance(t, (list, tuple)):
                return "[" + ", ".join(shape_from_tensor(x) for x in t) + "]"
            try:
                # KerasTensor / Tensor have .shape that is a tf.TensorShape
                s = t.shape
                return str(tuple(int(d) if d is not None else None for d in s))
            except Exception:
                return "?"

        def safe_attr(obj:Any, name:str)->Any:
            return getattr(obj, name, None)

        def fmt_weights(weights:list)->str:
            """Format a list of variables: show name + shape."""
            if not weights:
                return "[]"
            return "[" + ", ".join(
                f"{w.name}: {tuple(w.shape)}"
                for w in weights
                ) + "]"

        def dtype_from_tensor(t:Any)->str:
            """Get dtype string from a Tensor/KerasTensor (or list of them)."""
            if t is None:
                return "?"
            if isinstance(t, (list, tuple)):
                return "[" + ", ".join(dtype_from_tensor(x) for x in t) + "]"

            # KerasTensor / Tensor typically has .dtype
            dt = getattr(t, "dtype", None)
            if dt is None:
                return "?"

            # Assume dt is a string
            return dt
        
            # dt can be tf.DType or a string, normalize to a friendly string
            #try:
            #    return dt.name  # tf.DType -> "float32"
            #except Exception:
            #    return str(dat)

        def layer_dtype_fallback(l:keras.layers.Layer)->str|None:
            """Best-effort dtype when no input/output tensors exist yet."""
            # Keras 3 commonly exposes compute_dtype; other attrs may exist too.
            for attr in ("compute_dtype", "dtype", "variable_dtype"):
                v = getattr(l, attr, None)
                if v is None:
                    continue
                try:
                    return v.name
                except Exception:
                    return str(v)
                return "?"

        def fmt_weights(weights:list)->str:
            """Format a list of variables: show name + shape + dtype."""
            if not weights:
                return "[]"
            parts = []
             
            for w in weights:
                # w.dtype can be tf.DType; use .name if available
                wdt = getattr(w, "dtype", None)
                try:
                    wdt = wdt.name
                except Exception:
                    wdt = str(wdt) if wdt is not None else "?"
                parts.append(f"{w.name}: {tuple(w.shape)}:{wdt}")
                 
            return "[" + ", ".join(parts) + "]"
    
        
        #######################
        
        # Prefer .input / .output (KerasTensors), fall back to *_shape
        in_t = safe_attr(layer, "input")
        if in_t is None:
            in_t = safe_attr(layer, "inputs")

        out_t = safe_attr(layer, "output")
        if out_t is None:
            out_t = safe_attr(layer, "outputs")

        in_shape  = shape_from_tensor(in_t)  if (in_t  is not None) else shape_from_tensor(safe_attr(layer, "input_shape"))
        out_shape = shape_from_tensor(out_t) if (out_t is not None) else shape_from_tensor(safe_attr(layer, "output_shape"))

        # dtype reporting (prefer IO tensors; fall back to layer-level dtype)
        in_dtype = dtype_from_tensor(in_t) if (in_t is not None) else layer_dtype_fallback(layer)
        out_dtype = dtype_from_tensor(out_t) if (out_t is not None) else layer_dtype_fallback(layer)


        w_str = fmt_weights(layer.weights)
        # --- print this layer --------------------------------------------------------
        print(f"{pad}{layer.name} ({cls_name})  in={in_shape}:{in_dtype}   out={out_shape}:{out_dtype}   weights={w_str}")
        
        # --- recurse into sublayers --------------------------------------------------
        sublayers = getattr(layer, "layers", None)
        if sublayers:
            for sub in sublayers:
                # Avoid infinite recursion on Models that include themselves
                if sub is layer:
                    continue
                NetworkBuilder.recursive_summary(sub, indent + 2)

    @staticmethod
    def compatibility_checks(args:argparse.Namespace)->None:
        """
        Validate compatibility between tokenizer and embedding arguments.

        Checks that the required tokenizer configuration is supplied when
        tokenization is enabled and that embedding dimensions are specified
        whenever tokenization or embedding is enabled.

        :param args: Parsed carguments containing tokenizer and
            embedding configuration.
        :type args: argparse.Namespace

        :raises ValueError: If tokenizer configuration is incomplete or
            embedding dimensions are not used when required.
        """
        # Tokenizer
        if args.tokenizer:
            if args.tokenizer_max_tokens is None:
                handle_error("Tokenizer requires --tokenizer_max_tokens", args.verbose)
            if args.tokenizer_output_sequence_length is None:
                handle_error("Tokenizer requires --tokenizer_output_sequence_length", args.verbose)

        if args.embedding or args.tokenizer:
            if args.embedding_dimensions is None:
                handle_error("Tokenizer/Embeddding require --embedding_dimensions", args.verbose)
