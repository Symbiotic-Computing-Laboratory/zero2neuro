'''

Top-level Deep Neural Network Engine


'''

import os
import sys
import socket

from parser import *
from dataset import *
from network_builder import *
from sklearn_builder import *

import wandb
from keras.utils import plot_model



VERSION = "0.12.4"
GITHUB = "https://github.com/Symbiotic-Computing-Laboratory/zero2neuro"
AI2ES = "NSF AI Institute for Research on Trustworthy AI in Weather, Climate, and Coastal Oceanography"

def compatibility_checks(args):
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

    if not args.data_representation in ['numpy', 'tf-dataset']:
        handle_error("data_representation must be either numpy or tf-dataset", args.verbose)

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

    # Network-specific checks
    NetworkBuilder.compatibility_checks(args)

    
class AtomicModelCheckpoint(keras.callbacks.ModelCheckpoint):
    '''
    Model Checkpointing with atomic file save; keeps only the most recent checkpoint.
    '''
    def __init__(self, *args, nepochs:int=1, **kwargs):
        '''
        :param nepochs: Number of epochs between saving steps
        '''
        super().__init__(*args, **kwargs)
        self._last_checkpoint_path = None
        self.nepochs = nepochs

    def on_epoch_end(self, epoch, logs=None):
        '''
        Called at end of epoch.  Only do the job of the callback (saving)
        every nepochs epochs
        '''
        if (epoch + 1) % self.nepochs == 0:
            super().on_epoch_end(epoch, logs)


    def _save_model(self, epoch, batch, logs):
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

def args2wandb_name(args)->str:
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


def args2fbase(args):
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

    
def execute_exp(sds, model, args, fbase, epochs_start):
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
    else:
        ev = model.evaluate(sds.ins_training,
                            sds.outs_training,
                            #steps=args.data_steps_per_epoch,
                            batch_size=args.data_batch,
                            )

    # Create dictionaries that match name with value from ev
    if isinstance(ev, (tuple, list)):
        # List of loss/metrics
        d = dict(zip(['training_'+s for s in eval_list], ev))
    else:
        # Assume scalar
        d = {'training_loss': ev}
    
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
        elif args.data_representation == 'tf-dataset':
            # Single pass over the dataset, capturing ins and outs together
            ins = []
            outs = []
            preds = []

            # Loop over batches and accumulate the ins, outs, preds, (optional weights)
            for features, label, *rest in sds.training_pre_repeat:
                # Inputs
                # Only accumulate inputs if they are going to be used
                if args.log_training_set or args.log_training_set_ins:
                    ins.append(features.numpy())
                # Outputs
                if args.log_training_set or args.log_training_set_outs:
                    outs.append(label.numpy())
                # Predictions
                if args.log_training_set or args.log_training_set_preds:
                    preds.append(model.predict(features))

            # Now actually add the ins/outs/preds to the results structure
            if args.log_training_set or args.log_training_set_ins:
                results['ins_training'] = np.concatenate(ins, axis=0)
            if args.log_training_set or args.log_training_set_outs:
                results['outs_training'] = np.concatenate(outs, axis=0)
            if args.log_training_set or args.log_training_set_preds:
                results['predict_training'] = np.concatenate(preds, axis=0)
            results['tags_training'] = None

    
    ######
    # Validation set
    print_debug('Validation eval', 4, args.debug)
    if (sds.ins_validation is not None) or (sds.validation is not None):
        if args.data_representation == 'tf-dataset':
            ev = model.evaluate(sds.validation)
        else:
            ev = model.evaluate(sds.ins_validation,
                                sds.outs_validation)
        if isinstance(ev, (tuple, list)):
            # List of loss/metrics
            d = dict(zip(['validation_'+s for s in eval_list], ev))
        else:
            # Assume scalar
            d = {'validation_loss': ev}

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

            elif args.data_representation == 'tf-dataset':
                # Single pass over the dataset, capturing ins and outs together
                ins = []
                outs = []
                preds = []

                # Loop over batches and accumulate the ins, outs, preds, (optional weights)
                for features, label, *rest in sds.validation:
                    # Inputs
                    # Only accumulate inputs if they are going to be used
                    if args.log_validation_set or args.log_validation_set_ins:
                        ins.append(features.numpy())
                    # Outputs
                    if args.log_validation_set or args.log_validation_set_outs:
                        outs.append(label.numpy())
                    # Predictions
                    if args.log_validation_set or args.log_validation_set_preds:
                        preds.append(model.predict(features))

                # Now actually add the ins/outs/preds to the results structure
                if args.log_validation_set or args.log_validation_set_ins:
                    results['ins_validation'] = np.concatenate(ins, axis=0)
                if args.log_validation_set or args.log_validation_set_outs:
                    results['outs_validation'] = np.concatenate(outs, axis=0)
                if args.log_validation_set or args.log_validation_set_preds:
                    results['predict_validation'] = np.concatenate(preds, axis=0)
                    
                results['tags_validation'] = None
                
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
        else:
            ev = model.evaluate(sds.ins_testing,
                                sds.outs_testing)

        if isinstance(ev, (tuple, list)):
            # List of loss/metrics
            d = dict(zip(['testing_'+s for s in eval_list], ev))
        else:
            # Assume scalar
            d = {'testing_loss': ev}
    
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
                
            elif args.data_representation == 'tf-dataset':
                # Single pass over the dataset, capturing ins and outs together
                ins = []
                outs = []
                preds = []

                # Loop over batches and accumulate the ins, outs, preds, (optional weights)
                for features, label, *rest in sds.testing:
                    # Inputs
                    # Only accumulate inputs if they are going to be used
                    if args.log_testing_set or args.log_testing_set_ins:
                        ins.append(features.numpy())
                    # Outputs
                    if args.log_testing_set or args.log_testing_set_outs:
                        outs.append(label.numpy())
                    # Predictions
                    if args.log_testing_set or args.log_testing_set_preds:
                        preds.append(model.predict(features))

                # Now actually add the ins/outs/preds to the results structure
                if args.log_testing_set or args.log_testing_set_ins:
                    results['ins_testing'] = np.concatenate(ins, axis=0)
                if args.log_testing_set or args.log_testing_set_outs:
                    results['outs_testing'] = np.concatenate(outs, axis=0)
                if args.log_testing_set or args.log_testing_set_preds:
                    results['predict_testing'] = np.concatenate(preds, axis=0)
                    
                results['tags_testing'] = None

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

def xlsx_args_list(args):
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

def xlsx_performance_report(merged_metrics):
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

def xlsx_training_report(sds, model, args):
    '''
    Create a pandas DataFrame containing training set predictions and labels.

    Generates a report of model performance on the training set. Includes
    model predictions, true outputs, and optionally the input features depending on
    configuration.

    Function supports both NumPy and TF datasets.

    :param sd: Dataset container for training/validation/testing sets
    :type sds: dataset.SuperDataset

    :param model: Trained keras model
    :type model: keras.Model

    :param args: Parsed arguments
    :type args: argparse.Namespace

    :return: DataFrame containing training predictions, labels, and optionally inputs
    :rtype: pandas.DataFrame
    '''
    
    predict_columns = []
    
    # Get the outs/labels for either the numpy data or tf-dataset data.
    if args.data_representation == 'numpy':
        outs = sds.outs_training
        predictions = model.predict(sds.ins_training)
    elif args.data_format == 'tf-dataset':
        # Makes a tf dataset with only the labels
        outs = sds.training.map(lambda x, y: y)
        # Grabs each label and converts it to numpy
        outs = [label.numpy() for label in outs]
        outs = np.concatenate(outs, axis=0)

        # Make a prediction dataset by removing the labels and grab predictions
        training_prediction_set = sds.training.map(lambda x, y: x)
        predictions = model.predict(training_prediction_set)

    for i in range(predictions.shape[1]):
        predict_columns.append('Prediction_%i' % i)
         
    df_outs = pd.DataFrame(outs, columns=args.data_outputs)
    df_predict = pd.DataFrame(predictions, columns=predict_columns)
    
    # Combine the dataframes into one.
    df_combined = pd.concat([df_outs, df_predict], axis=1)

    # Get the input data for either numpy or tf-dataset.
    if args.report_training_ins:
        if args.data_representation == 'numpy':
            ins = sds.ins_training

        elif args.data_format == 'tf-dataset':
            ins = sds.training.map(lambda x, y: x)
            ins = [features.numpy() for features in ins]
            ins = np.concatenate(ins, axis=0)

        # Make an input dataframe and combine it with the outs and predictions dataframe.
        df_ins = pd.DataFrame(ins, columns=args.data_inputs)
        df_combined = pd.concat([df_ins, df_combined], axis=1)
        

    return(df_combined)
    
def xlsx_validation_report(sds, model, args):
    '''
    Create a pandas DataFrame containing validation set predictions and labels.

    Generates a report of model performance on the training set. Includes
    model predictions, true outputs, and optionally the input features depending on
    configuration.

    Function supports both NumPy and TF datasets.

    :param sd: Dataset container for training/validation/testing sets
    :type sds: dataset.SuperDataset

    :param model: Trained keras model
    :type model: keras.Model

    :param args: Parsed arguments
    :type args: argparse.Namespace

    :return: DataFrame containing validation predictions, labels, and optionally inputs
    :rtype: pandas.DataFrame
    '''
    
    predict_columns = []
    
    # Get the outs/labels for either the numpy data or tf-dataset data.
    if args.data_representation == 'numpy':
        outs = sds.outs_validation
        predictions = model.predict(sds.ins_validation)
    elif args.data_format == 'tf-dataset':
        # Makes a tf dataset with only the labels
        outs = sds.validation.map(lambda x, y: y)
        # Grabs each label and converts it to numpy
        outs = [label.numpy() for label in outs]
        outs = np.concatenate(outs, axis=0)

        # Make a prediction dataset by removing the labels and grab predictions
        validation_prediction_set = sds.validation.map(lambda x, y: x)
        predictions = model.predict(validation_prediction_set)

    for i in range(predictions.shape[1]):
        predict_columns.append('Prediction_%i' % i)
         
    df_outs = pd.DataFrame(outs, columns=args.data_outputs)
    df_predict = pd.DataFrame(predictions, columns=predict_columns)
    
    # Combine the dataframes into one.
    df_combined = pd.concat([df_outs, df_predict], axis=1)

    # Get the input data for either numpy or tf-dataset.
    if args.report_validation_ins:
        if args.data_representation == 'numpy':
            ins = sds.ins_validation

        elif args.data_format == 'tf-dataset':
            ins = sds.validation.map(lambda x, y: x)
            ins = [features.numpy() for features in ins]
            ins = np.concatenate(ins, axis=0)

        # Make an input dataframe and combine it with the outs and predictions dataframe.
        df_ins = pd.DataFrame(ins, columns=args.data_inputs)
        df_combined = pd.concat([df_ins, df_combined], axis=1)
        

    return(df_combined)
    
def xlsx_testing_report(sds, model, args):
    '''
    TODO: we don't need 3 separate implementations.  And - we already computed predictions & 
    don't need to repeat the process here. (just reference the results structure)

    Create a pandas DataFrame containing testing set predictions and labels.

    Generates a report of model performance on the training set. Includes
    model predictions, true outputs, and optionally the input features depending on
    configuration.

    Function supports both NumPy and TF datasets.

    :param sd: Dataset container for training/validation/testing sets
    :type sds: dataset.SuperDataset

    :param model: Trained keras model
    :type model: keras.Model

    :param args: Parsed arguments
    :type args: argparse.Namespace

    :return: DataFrame containing testing predictions, labels, and optionally inputs
    :rtype: pandas.DataFrame
    '''
    
    predict_columns = []
    
    # Get the outs/labels for either the numpy data or tf-dataset data.
    if args.data_representation == 'numpy':
        outs = sds.outs_testing
        predictions = model.predict(sds.ins_testing)
    elif args.data_format == 'tf-dataset':
        # Makes a tf dataset with only the labels
        outs = sds.testing.map(lambda x, y: y)
        # Grabs each label and converts it to numpy
        outs = [label.numpy() for label in outs]
        outs = np.concatenate(outs, axis=0)

        # Make a prediction dataset by removing the labels and grab predictions
        testing_prediction_set = sds.testing.map(lambda x, y: x)
        predictions = model.predict(testing_prediction_set)

    for i in range(predictions.shape[1]):
        predict_columns.append('Prediction_%i' % i)
         
    df_outs = pd.DataFrame(outs, columns=args.data_outputs)
    df_predict = pd.DataFrame(predictions, columns=predict_columns)
    
    # Combine the dataframes into one.
    df_combined = pd.concat([df_outs, df_predict], axis=1)

    # Get the input data for either numpy or tf-dataset.
    if args.report_testing_ins:
        if args.data_representation == 'numpy':
            ins = sds.ins_testing

        elif args.data_format == 'tf-dataset':
            ins = sds.testing.map(lambda x, y: x)
            ins = [features.numpy() for features in ins]
            ins = np.concatenate(ins, axis=0)

        # Make an input dataframe and combine it with the outs and predictions dataframe.
        df_ins = pd.DataFrame(ins, columns=args.data_inputs)
        df_combined = pd.concat([df_ins, df_combined], axis=1)

    return(df_combined)


def prepare_and_execute_experiment(args):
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

    :return: Created model from the experiment
    :rtype: keras.Model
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
        # Execute the experiment
        execute_exp(sds, model, args, fbase, epochs_start)

    #return models

def cartesian_override_args(parser, args):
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
    
