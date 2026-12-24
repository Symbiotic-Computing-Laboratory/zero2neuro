# Zero2Neuro Change Log

Use inverse order

## v0.12.4 2026-12-22
* Added loss_class_weight for categorical loss functions
* Added a third internal data representation: dictionaries.  This will allow models with multiple input and output tensors.
* ...

## v0.12.3 2026-12-17
* Added built-in xarray data format (--data_format=xarray) with support for single files and file ranges (--xarray_sample_dim, --xarray_engine)
* Added support for loading individual xarray/NetCDF files per example in tabular datasets (--data_inputs_file_type=xarray, --data_outputs_file_type=xarray)
* Extended the NetCDF loader plugin to handle multiple files, coordinate merging, and automatic fold grouping
* Fixed bugs in tabular per-example file loading (npy and plugin) and plugin debug/categorical forwarding
* Added NetCDF examples and documentation (netcdf_sample_table, netcdf_multifile, climate, and parity)

## v0.12.2 2026-11-23 Andrew H. Fagg
* Added --log_DS_set_TYPE to allow for selection of different TYPES (ins, outs, preds) for DS (training, validation, testing)
* Added --conv_pool_type (either max or average); determines the type of pooling in a CNN stack

## v0.12.1 2026-09-01 Andrew H. Fagg
* Added support for loading individual npy files for individual examples (both input and output)
* Added hooks for loading individual files for individual examples using a plugin
* Added hook for loading ins, outs, weights for individual examples using a plugin

## v0.12.0 2026-09-01 Andrew H. Fagg
* Adding new arguments in preparation for new file input options (in particular, supporting a plugin for single-example input, output, and input/output loading)

## v0.11.5 2026-08-25
* Updated documentation

## v0.11.4 2026-08-25
* Fixed file format for citations

## v0.11.3 2026-08-21
* Added breast cancer tutorial example 
* Added iris tutorial example
* Added mesonet tutorial example
* Added README for chesapeake bay example

## v0.11.2 2026-08-19
* Added XOR tutorial example

## v0.11.1 2026-08-11
* Added additional in-line documentation
* Added a U-Net example into the examples directory

## v0.11.0 2026-07-31
* Adding Plugin manager all plugins 
* Adding custom network builder plugin
* Adding preprocessing plugin (as normalization)
* Adding netcdf loader plugin  
  
## v0.10.0 2026-07-15
* Added support for U-Net models

## v0.9.2 2026-07-07
* Added desired output preprocessing + added documentation
* Fixed the linear_models documentation
* Added corresponding tests

## v0.9.3 2026-07-02
* Full implementation + documentation for Scikit-Learn modules

## v0.9.1 2026-07-02
* Introduced --data_inputs_file_name and --data_outputs_file_name into tabular format.  This allows us to get away from the tabular-indirect data format
* Additional testing

## v0.9.0 2026-07-01
* Introduced the Scikit-Learn family of models

## v0.8.2 2026-06-30
* Cleaned up tf-dataset handling
* Added supporting tests

## v0.8.1 2026-06-28
* Tabular-indirect now supports multiple files, and weights, tags, groups and stratify
* Added one more automated test

## v0.8.0 2026-06-28
* Added example-wise tagging
* Added automated_tests
* Refactored representation for numpy data sets (including support for future random stratification)

## v0.7.2 2026-05-29 (RELEASE)
* Documentation fixes

## v0.7.1 2026-05-29 (RELEASE)
* Cleaned up categorical translation

## v0.7.0 2026-05-27
* Adding input/output column translation for pickle files (categorical translation)

## v0.6.3 2026-05-21  (RELEASE)
* Fixed override config for mesonet example

## v0.6.2 2026-05-17  (RELEASE)
* Updated several example configurations

## v0.6.0 2026-05-14  (RELEASE)
* Added substantial documentation, including on-line documentation
* Added --checkpoing_model: checkpointing and gracefully handling restarts
* Added --metrics_weighted option (metrics that will take into account sample weights)
  
## 2026-03-12 Luke Sewell 
* Added new example, Sentiment140
* Demonstrates natural language processing and splitting by word
* Has GRU and Simple RNN configuration files 

## v0.5.2 2026-02-24 Andrew H. Fagg
* Fixed management docs

## v0.5.1 2026-02-24 Andrew H. Fagg
* Added new management docs

## V0.5.0 2026-02-24 Andrew H. Fagg
* Added support for saving data from various input formats to TF Dataset format
* Updated support for cross-validation with one TF Dataset per fold
* Updated Amino Acid example with TF Dataset saving + created README

## V0.4.1 2026-02-20 Luke Sewell  

* Updated network builder documentation
* Increased xlsx results max rows

## V0.4.0 2026-02-17 Andrew H. Fagg
* Added support for Cartesian Product experiments

## V0.3.0 2026-02-05 Andrew H. Fagg
* Added support for LSTM and GRU networks 
* Added examples in examles/amino

## V0.2.0 2026-02-05 Andrew H. Fagg
* Support for Tokenization and Embedding in all network schemas
* Support for Recurrent Neural Networks
* Argument parser (for files) now:
   * Allows comments (everything right of '#' is ignored)
   * Allows empty lines in argument files
   * Strips trailing whitespace from arguments
* Added example/amino.  Demonstrates:
   * tokenizer, embedding 
   * Solving the same problem with RNNs, CNNs, and fully connected networks
   * Regression or classification

## V0.1.7 2026-02-04 Luke Sewell
* Added ability to make results path if specified one doesn't exist.

## V0.1.6 2026-01-22 Andrew H. Fagg
* Added --tabular_header_names to provide a list of column header names for cases where there is no header row in a CSV file
* Added dataset preprocessing stage after creation of training/validation/testing set
   * If the inputs are actually strings, numpy says that they are objects.  This is corrected
* Added support for tokenization and embedding for fully connected and CNN schemas
* Added 'amino' example

## V0.1.5 2026-01-09 Andrew H. Fagg
* Added variable number of validation folds
'''
--data_n_validation_folds	
'''	
	
## 2025-12-23 Andrew H. Fagg 
* Added support for example-wise splitting of data into groups
'''
--data_fold_split=group-by-example
'''

## 2025-12-19 Luke Sewell Version 0.1.4
* Added autofitting to the xlsx reports

## 2025-12-12 Luke Sewell Version 0.1.3  
* Added error handling for xlsx reports (Maximum rows)

## 2025-12-03 Andrew H. Fagg Version 0.1.2
* Added support for categorical-to-continuous feature mapping (--data_columns_categorical_to_float_direct)
* Added elup1 non-linearity

## 2025-11-07 Luke Sewell  
* Added support for tf-datasets to use pickle file reporting functionality.  

## 2025-10-24 Luke Sewell  
* Xlsx reports now have all sheets added (Key args, full args, performance report, train/val/test reports). (Only non-tf-datasets right now)

## 2025-10-13 Luke Sewell  
* Added an arguments list sheet to xlsx export.  

## 2025-10-08 Andrew H. Fagg
* Added support for xlsx files

## 2025-09-18 Andrew H. Fagg
* Added row and column offsets for tabular data (csv only right now)

## 2025-08-20 Andrew H. Fagg
* Changed use of print_debug() to match argument order of handle_error()
* New standard: use args.debug for print_debug() and args.verbose for handle_error()
* Added --load_trained_model, allowing the user to specify a model file instead of starting from scratch

## 2025-07-22 Andrew H. Fagg
SuperDataSet:
* All numpy folds and data sets are now represented as 4-tuples.  Nones are used if a tuple entry has no data.

## 2025-07-17 Andrew H. Fagg

SuperDataSet:
* Added args.data_columns_categorical_to_int_direct

## 2025-07-06 Andrew H. Fagg

SuperDataSet:
* Data files are loaded into self.data (refer to these as *data tables*)
* generate_folds() translates self.data into self.folds.  The specific translation is defined by args.data_fold_split
* generate_datasets() translates self.folds into the training/validation/testing data sets.  The specific translation is defined by args.data_set_type
* args.data_columns_categorical_to_int is now used to declare the translation from a categorical variable to a natural number.  This mapping is defined by the user and not automatically.
* Now set up to support sample weights (but we are not using them yet).

Command Line Arguments:
* Many arguments names have been changed to reflect the module that they refer to
* Use of expired arguments now generates errors

