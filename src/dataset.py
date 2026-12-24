'''
Uniform handling of data sets for full Deep Learning experiments.

Multiple file formats:
- Flat representation in tabular files (csv, xlsx)
- Pickle files containing a dict of numpy arrays
- xarray-readable files (NetCDF/HDF5), single files or glob patterns (--data_format=xarray)
- Indirect representations (tabular files that refer to a list of image / npy / xarray files)
- TF Datasets

Partitioning data sets for training and evaluation:
- Training set only
- Training + validation set
- Training + validation + test set
- N-fold cross-validation


TODO:
- 

'''


import pandas as pd
import numpy as np
import re
import pickle
import os
import glob
import tensorflow as tf
from itertools import zip_longest
from zero2neuro_debug import *

from PIL import Image

import keras
from charset_normalizer import from_path
from functools import reduce
import argparse
from collections.abc import Callable
from typing import TYPE_CHECKING, Any
from plugin_manager import PluginManager

if TYPE_CHECKING:
    # xarray is imported only when it is used
    import xarray as xr

#####################
# Type aliases

# Inputs: a numpy array, or (for --data_representation=dict) a dict of numpy arrays
ArrayOrDict = np.ndarray | dict[str, np.ndarray]

# Example tags: one numpy array per tag name
Tags = dict[str, np.ndarray]

# One data table: (ins, outs, weights, tags, groups, stratify)
DataTable = tuple[ArrayOrDict, np.ndarray | None, np.ndarray | None, Tags | None, np.ndarray | None, np.ndarray | None]

# One fold, or one training/validation/testing data set: (ins, outs, weights, tags)
Fold = tuple[ArrayOrDict, np.ndarray | None, np.ndarray | None, Tags | None]

# Categorical translation rule: (column name, {value: translated value})
CategoricalRule = tuple[str, dict]


class SuperDataSet:
    # Valid file formats, as specified by --data_format
    FORMATS = ['tabular', 'tabular-indirect', 'pickle', 'xarray', 'tf-dataset', 'plugin']

    def __init__(self, args:argparse.Namespace, plugin_manager:PluginManager|None=None)->None:
        '''
        Constructor
        
        '''
        
        self.args = args
        self.plugin_manager = plugin_manager

        # Data table list
        # For numpy format, individual data elements are organized as tuples: (ins, outs, weights, tags, groups, stratify)
        # For tf-dataset format, individual data elements are effectively also tuples: (ins, outs, weights)
        self.data = []   

        # What group (fold) does each file belong to (if provided)
        self.data_groups = None

        # Fold list
        # For numpy format, individual folds are organized as tuples: (ins, outs, weights, tags)
        # For tf-dataset format, individual data elements are effectively also tuples: (ins, outs, weights)
        self.folds = []
        self.nfolds = 0
        self.n_train_folds = None
        self.categorical_translation = None
        # Categorical input value to float mapping
        self.categorical_feature_translation = None  

        # training/validation/testing data sets
        # For numpy format, individual data sets include: ins, outs, weights, tags
        # For tf-dataset format, individual data sets are effectively also tuples: (ins, outs, weights)
        self.dataset_type = None

        # Training
        self.ins_training = None
        self.outs_training = None
        self.weights_training = None
        self.tags_training = None
        # TF-Dataset only
        self.training = None
        self.training_pre_repeat = None

        # Validation
        self.ins_validation = None
        self.outs_validation = None
        self.weights_validation = None
        self.tags_validation = None

        # TF-Dataset only: this is a tuple that includes (ins,outs,weights)
        # TODO (DONE?): remove this dependence For numpy format, 
        self.validation = None
        
        # Testing
        self.ins_testing = None
        self.outs_testing = None
        self.weights_testing = None
        self.tags_testing = None
        # TF-Dataset only
        self.testing = None


        # XLSX files
        # Which sheet to access from each XLSX file
        self.data_xlsx_sheet_names = None

        #####################
        # Staged processing of the data
        # Load data into self.data
        self.load_data()
        
        # Organize the data into folds (into self.folds)
        self.generate_folds()

        # Optional cross-over from numpy to tf-dataset format
        if (self.args.data_representation == "tf-dataset") and (not (self.args.data_format == "tf-dataset")):
            # Target data representation is tf-dataset, but loaded representation is numpy
            self.folds_numpy_to_tf_dataset()


        # Optionally save datasets to TF Dataset files
        if self.args.data_save_folds:
            self.save_folds()

        # Translate folds to training/validation/testing
        self.generate_datasets()

        # Preprocess datasets
        self.preprocess_datasets()
        #####################

    @staticmethod
    def _describe_object(name:str, v:Any)->None:
        '''
        Method for debugging tensor types
        '''
        
        print(f"\n{name}: type={type(v)}")
        if tf.is_tensor(v):
            print(f"  tf.Tensor dtype={v.dtype} shape={v.shape}")
        elif isinstance(v, np.ndarray):
            print(f"  np.ndarray dtype={v.dtype} shape={v.shape} kind={v.dtype.kind}")
            print(f"  first element type={type(v.flat[0])}")
        else:
            # list/tuple/scalar/etc
            try:
                print(f"  len={len(v)} first element type={type(v[0])}")
            except Exception:
                print(f"  value={v!r}")

    def folds_numpy_to_tf_dataset(self)->None:
        '''
        self.folds: 
            Each fold is a tuple of numpy arrays.  Replace each with a corresponding tf-dataset
            Each fold is as much as the tuple (ins, outs, weights)
        
        '''
        # Replacement list of fold representations
        newfolds = []

        for i, f in enumerate(self.folds):
            # Strip out Nones
            f2 = [d for d in f if d is not None]

            # Deal with case where we have strings (and dtype is 'object'):
            for j in range(len(f2)):
                if f2[j].dtype == 'object':
                    # Convert to a tensor with a dtype 'str'
                    f2[j] = keras.ops.convert_to_tensor(f2[j].astype('U').tolist(), dtype='string')

                
            # Convert from numpy to TF Dataset
            ds = tf.data.Dataset.from_tensor_slices(tuple(f2))

            # Add this to the accumulating list of folds
            newfolds.append(ds)

        # Replace numpy folds with tf-dataset folds
        self.folds = newfolds


    def save_folds_deprecated(self)->None:
        '''
        For numpy arrays, format the folds as TF Datasets and save to files
        
        '''
        if self.args.data_representation == 'numpy':
            
            for i, f in enumerate(self.folds):
                print_debug('Writing fold %d'%i, 1, self.args.debug)

                # Construct file name
                fname = '%s_fold_%02d.ds'%(self.args.data_save_folds, i)
                
                # Strip out Nones
                f2 = [d for d in f if d is not None]

                # Deal with case where we have strings (and dtype is 'object'):
                for j in range(len(f2)):
                    print('OBJ %d'%j)
                    if f2[j].dtype == 'object':
                        # Convert to a tensor with a dtype 'str'
                        print('converting...')
                        f2[j] = keras.ops.convert_to_tensor(f2[j].astype('U').tolist(), dtype='string')

                    
                    print(f2[j][:10])
                    print(f2[j].dtype)

                    SuperDataSet._describe_object('Object %d'%j, f2[j])

                    
                
                
                # Convert from numpy to TF Dataset
                ds = tf.data.Dataset.from_tensor_slices(tuple(f2))
                #handle_error('DONE', self.args.verbose)

                # Write to disk
                ds.save(fname)
                

        else:
            handle_error('--data_save_folds only valid for numpy-based data', self.args.verbose)
            
            
    def save_folds(self)->None:
        '''
        Save the folds into tf-dataset files
        
        '''
        if self.args.data_representation == 'tf-dataset':
            for i, ds in enumerate(self.folds):
                print_debug('Writing fold %d'%i, 1, self.args.debug)

                # Construct file name
                fname = '%s_fold_%02d.ds'%(self.args.data_save_folds, i)
                
                # Write to disk
                ds.save(fname)

        else:
            handle_error('--data_save_folds only valid for data_representation = tf-dataset', self.args.verbose)
            

        
    def preprocess_datasets(self)->None:
        '''
        After the training/validation/testing data sets have been created, we may have
        additional preprocessing that must take place before model training and evaluation
        ''' 
        if self.args.data_representation == 'numpy':
            self.preprocess_datasets_strings_numpy()

            ######
            # Apply Plugin Preprocessors (Raw Numpy Math Only)
            if getattr(self, 'plugin_manager', None) is not None:
                preprocess_results = self.plugin_manager.apply_plugins(
                    'preprocess', 
                    debug_level=self.args.debug,
                    ins_train=self.ins_training,    
                    outs_train=self.outs_training,
                    ins_val= self.ins_validation,   
                    outs_val= self.outs_validation,
                    ins_test= self.ins_testing,  
                    outs_test= self.outs_testing
                )
                
                # Merge mathematically scaled numpy arrays back into the dataset properties natively
                self.ins_training    = preprocess_results.get('ins_train',  self.ins_training)
                self.outs_training   = preprocess_results.get('outs_train', self.outs_training)
                self.ins_validation  = preprocess_results.get('ins_val',    getattr(self, 'ins_validation', None))
                self.outs_validation = preprocess_results.get('outs_val',   getattr(self, 'outs_validation', None))
                self.ins_testing     = preprocess_results.get('ins_test',   getattr(self, 'ins_testing', None))
                self.outs_testing    = preprocess_results.get('outs_test',  getattr(self, 'outs_testing', None))

    def preprocess_datasets_strings_numpy(self)->None:
        '''
        When a string object in a pandas DF is converted to numpy, its dtype is 'object'.
        Here, we correct for this:
        - Numpy arrays are converted to keras tensors of type string.  This will work with model.fit
        - Correction is done for each of the training, validation, and testing data sets

        This conversion is only done for inputs
        '''
        
        # Training set
        if self.ins_training.dtype == 'object':
            # Training inputs are generic objects (presume string)
            self.ins_training = keras.ops.convert_to_tensor(self.ins_training.astype(str).tolist(), dtype='string')

        # Validation set
        if self.ins_validation is not None and (self.ins_validation.dtype == 'object'):
            # Validation inputs are generic objects (presume string)
            self.ins_validation = keras.ops.convert_to_tensor(self.ins_validation.astype(str).tolist(), dtype='string')
            # Re-assemble the tuple
            #if self.outs_validation is not None:
            #    if self.weights_validation is not None:
            #        self.validation = (self.ins_validation, self.outs_validation, self.weights_validation)
            #    else:
            #        self.validation = (self.ins_validation, self.outs_validation)
            #else:
            #    self.validation = (self.ins_validation, )

        # Testing set
        if self.ins_testing is not None and (self.ins_testing.dtype == 'object'):
            # Testing inputs are generic objects (presume string)
            self.ins_testing = keras.ops.convert_to_tensor(self.ins_testing.astype(str).tolist(), dtype='string')
            
            # Re-assemble the tuple
            if self.outs_testing is not None:
                if self.weights_testing is not None:
                    self.testing = (self.ins_testing, self.outs_testing, self.weights_testing)
                else:
                    self.testing = (self.ins_testing, self.outs_testing)
            else:
                self.testing = (self.ins_testing, )
                

    @staticmethod
    def is_missing_values(lst:list[int])->list[int]|None:
        '''
        Check to see if any values are missing between 0 and the max of a list

        From: ChatGPT
        '''
        expected = set(range(0, max(lst) + 1))
        actual = set(lst)
        missing = expected - actual
        
        return sorted(missing) if missing else None

    @staticmethod
    def is_list_of_tuples(obj:Any)->bool:
        return isinstance(obj, list) and all(isinstance(item, tuple) for item in obj)

    @staticmethod
    def is_list_of_tf_datasets(obj:Any)->bool:
        return isinstance(obj, list) and all(isinstance(item, tf.data.Dataset) for item in obj)
    
    def load_data(self)->None:
        '''
        Load the full set of data files
        '''
        #####

        # Build translation table for categorical variables
        if self.args.data_columns_categorical_to_int is not None:
            # Automatically assign strings to integers
            
            # Each string is a new mapping: translate all of them
            self.categorical_translation = [SuperDataSet.parse_value_mapping(s) for s in self.args.data_columns_categorical_to_int]
                
        if self.args.data_columns_categorical_to_int_direct is not None:
            # User assigns strings to integers (and multiple strings can map to the same int)
            
            # Each string is a new mapping: translate all of them
            tmp = [SuperDataSet.parse_value_mapping_direct(s) for s in self.args.data_columns_categorical_to_int_direct]

            # Add to the categorial translation
            if self.categorical_translation is None:
                self.categorical_translation = tmp
            else:
                self.categorical_translation = self.categorical_translation + tmp
                
        if self.args.data_columns_categorical_to_float_direct is not None:
            # User assigns strings to float
            # Allows multiple assignments for the same categorical variable
            
            # Each string is a new mapping: translate all of them
            tmp = [SuperDataSet.parse_value_mapping_float(s) for s in self.args.data_columns_categorical_to_float_direct]

            # Add to the categorical translation
            if self.categorical_feature_translation is None:
                self.categorical_feature_translation = tmp
            else:
                self.categorical_feature_translation = self.categorical_feature_translation + tmp
                
        ####
        
        # Check list of files
        if self.args.data_files is None:
            if self.args.data_file is None:
                assert False, "No data files specified"
            else:
                # Create a list of 1
                self.args.data_files = [self.args.data_file]
        elif self.args.data_file is not None:
            assert False, "Cannot have both data_file and data_files specified"


        #####
        # Error checks

        if not self.args.data_format == 'tf-dataset':
            # TODO: do we need these error checks here?
            # TF-Datasets already have well defined ins/outs/weights
            
            # Must at least be a set of features for inputs
            if ((self.args.data_inputs is None) and (self.args.data_inputs_file_name is None)) :
                handle_error('Must specify --data_inputs or --data_inputs_file_name', self.args.verbose)

            # If there are weights, then there must also be outputs
            #if (self.args.data_outputs is None) and (self.args.data_weights is not None):
            #    handle_error("Must specify data_outputs if there are also data_weights", self.args.verbose)

        ####
        # Individual file strings could have: just file_name or file_name, data_group
        #   or file_name, data_group, sheet_name
        # Parse these out
        split_rows = [re.split(r'[,\s]+', s.strip()) for s in self.args.data_files]

        # Get the set of lengths
        lengths = {len(row) for row in split_rows}
        
        if len(lengths) != 1:
            # TODO
            raise ValueError(f"Inconsistent number of arguments in data_files: {sorted(lengths)}")

        # Gather by index in each list
        columns = list(map(list, zip(*split_rows)))
        if len(columns) > 3:
            handle_error("Each string in data_files must either be just 'file name' or a 'file name, data group or a 'file name, data group, sheet name''", self.args.verbose)


        # Replace args.files with just the file names
        self.args.data_files = columns[0]
        
        # Second argument must be ints
        if len(columns) >= 2:
            # This argument exists
            # TODO: Check to make sure data groups start at 0 and increment by 1
            # Convert to ints
            try:
                self.data_groups = [int(s) for s in columns[1]]
            except ValueError as e:
                handle_error('data_files error parsing group', self.args.verbose)
            except TypeError as e:
                handle_error('data_files error parsing group', self.args.verbose)

            # Check to see if any group numbers are missing
            missing = SuperDataSet.is_missing_values(self.data_groups)
            if missing is not None:
                raise ValueError(f'data_files missing groups: {missing}')

        # Third argument must is strings (used for xlsx files)
        if len(columns) >= 3:
            # This argument exists
            self.data_xlsx_sheet_names = [s for s in columns[2]]

        #######
        # We are assuming that all files are the same format.  

        # Different handler for each file format type
        if self.args.data_format == 'tabular':
            self.data = self.load_table_set()
            
        elif self.args.data_format == 'tabular-indirect':
            # Deprecated
            self.data = self.load_table_indirect_set()
            
        elif self.args.data_format == 'pickle':
            self.data = self.load_pickle_set()
            
        elif self.args.data_format == 'xarray':
            # NetCDF/HDF5 via xarray; mirrors the pickle loader (one 6-tuple per --data_files entry)
            self.data = self.load_xarray_set()
            
        elif self.args.data_format == 'tf-dataset':
            self.data = self.load_tf_set()
            
        elif self.args.data_format == 'plugin':
            self.data = self.load_via_plugin()

        else:
            assert False, "Data format %s not recognized"%self.args.data_format

        ######
        # Clean up data if composed of numpy arrays: we want each item
        #  in the list to be a 4-tuple (anything less, we will add Nones
        #  to make them 4-tuples)
        if SuperDataSet.is_list_of_tuples(self.data):
            # We will assume that each tuple is the same size
            tuple_size = len(self.data[0])
            if tuple_size < 4:
                # Add some Nones
                #print(f"ADDING tuple elements: {4-tuple_size}")
                self.data = [d + (None,) * (4-tuple_size) for d in self.data]
                
        elif SuperDataSet.is_list_of_tf_datasets(self.data):
            pass
        else:
            handle_error('Data must all be numpy arrays or all tf.data.Datasets', self.args.verbose)
            
        
        #######
        # Check data tables for consistency
        self.check_data_tables()
        
        #######
        print_debug("TOTAL DATA FILES: %d"%len(self.data), 1, self.args.debug)

    def check_data_tables(self)->None:
        '''
        Check in self.data that:
        - For each numpy array, we must have equal numbers of examples in
        ins, outs, weights, tags, groups, stratify
        
        
        '''

        if self.args.data_format != 'tf-dataset':
            # Loop over each data table
            for i, dt in enumerate(self.data):
                n_examples = SuperDataSet.n_rows(dt[0])
                print_debug("TABLE %d: ins_shape=%s, out_shape=%s, weights_shape=%s, groups_shape=%s"%(i,
                                                                                                       SuperDataSet.shape2str(dt[0]),
                                                                                                       SuperDataSet.shape2str(dt[1]),
                                                                                                       SuperDataSet.shape2str(dt[2]),
                                                                                                       SuperDataSet.shape2str(dt[3])),
                            4, self.args.debug)

                # Check outs
                if (dt[1] is not None) and (not (dt[1].shape[0] == n_examples)):
                    handle_error('Data table %d: outputs has a different number of examples from inputs (%d vs %d)'%(i,dt[1].shape[0], n_examples),
                                 self.args.verbose)
                    

                # Check weights
                if (dt[2] is not None) and (not (dt[2].shape[0] == n_examples)):
                    handle_error('Data table %d: weights has a different number of examples from inputs (%d vs %d)'%(i,dt[2].shape[0], n_examples),
                                 self.args.verbose)
                    
                # Check tags
                if dt[3] is not None:
                    # Loop over all keys
                    for k,v in dt[3].items():
                        if v.shape[0] != n_examples:
                            handle_error('Data table %d: tags has a different number of examples from inputs (%d vs %d)'%(i,vshape[0], n_examples),
                                 self.args.verbose)

                # Check groups
                if (dt[4] is not None) and (not (dt[4].shape[0] == n_examples)):
                    handle_error('Data table %d: groups has a different number of examples from inputs (%d vs %d)'%(i,dt[4].shape[0], n_examples),
                                 self.args.verbose)
                    
                # Check stratify
                if (dt[5] is not None) and (not (dt[5].shape[0] == n_examples)):
                    handle_error('Data table %d: stratify has a different number of examples from inputs (%d vs %d)'%(i,dt[5].shape[0], n_examples),
                                 self.args.verbose)
                    
                
                    


            
        
    def generate_folds(self)->None:
        '''
        Generate folds from the input data tables

        self.data -> self.folds
        
        '''
        
        if self.args.data_fold_split == 'identity':
            if self.args.data_format == 'tf-dataset':
                # TF-dataset elements are _LoadDataset objects (not subscriptable)
                # Pass through as-is
                self.folds = self.data
            else:
                # Numpy/pickle folds are 6-tuples (ins, outs, weights, tags, groups, stratify)
                # Downstream split_cross_validation only unpacks 4 values, so trim here
                self.folds = [dt[:4] for dt in self.data]
            
        elif self.args.data_fold_split == 'group-by-file':
            if self.data_groups is not None:
                # File-level groups are defined
                print_debug('Data groups: ' + str(self.data_groups), 3, self.args.debug)

                if not self.args.data_format == 'tf-dataset':
                    self.folds = self.generate_folds_by_group_numpy()
                
                else:
                    self.folds = self.generate_folds_by_group_tf()

            else:
                    handle_error("No file-level groups defined", self.args.verbose)
                
                
        elif self.args.data_fold_split == 'group-by-example':
            if not self.args.data_format == 'tf-dataset':
                self.folds = self.generate_folds_by_example_numpy()
                
            else:
                handle_error("data_fold_split group-by-example not supported for tf-dataset",
                             self.args.verbose)
                    

        elif self.args.data_fold_split == 'random':
            if not self.args.data_format == 'tf-dataset':
                self.generate_folds_random_numpy(False)
                
            else:
                handle_error("data_fold_split random not supported for tf-dataset",
                             self.args.verbose)

        
        elif self.args.data_fold_split == 'random-stratify':
            if not self.args.data_format == 'tf-dataset':
                self.generate_folds_random_numpy(True)
                
            else:
                handle_error("data_fold_split random-stratify not supported for tf-dataset",
                             self.args.verbose)

        else:
            handle_error("data_fold_split %s not recognized."%self.args.data_fold_split,
                         self.args.verbose)
            
        self.nfolds = len(self.folds)
        print_debug("TOTAL DATA FOLDS: %d"%len(self.folds), 1, self.args.debug)

    @staticmethod
    def concatenate_data(dat:list[np.ndarray]|list[dict[str, np.ndarray]])->ArrayOrDict:
        '''
        Concatenate lists of data together along axis=0.
        :param dat: is either a list of numpy arrays or a list of dicts of numpy arrays
        :return: a single numpy array or a dict of numpy arrays

        If a list of numpy arrays, then return the concatenation of them along axis 0.
        If a list of dictionaries, then return a single dictionary in which each key is the 
           concatenation of the corresponding numpy arrays in the dictionaries

        '''
        if isinstance(dat[0], dict):
            return {k: np.concatenate([d[k] for d in dat], axis=0) for k in dat[0]}
        else:
            return np.concatenate(dat, axis=0)

    @staticmethod
    def n_rows(dat:np.ndarray|dict[str, np.ndarray])->int:
        '''
        Number of examples in a numpy array or a dict of numpy arrays.

        For a dict, all arrays are assumed to have the same number of examples
        (see check_dict_arrays()), so the first array is used.

        :param dat: Numpy array, or dict of numpy arrays (examples along axis 0)
        :type dat: np.ndarray | dict[str, np.ndarray]

        :return: Number of examples (size of the first dimension)
        :rtype: int
        '''
        if isinstance(dat, dict):
            # All values have the same number of rows: use the first one
            return next(iter(dat.values())).shape[0]
        else:
            # Single array
            return dat.shape[0]

    @staticmethod
    def take_rows(dat:np.ndarray|dict[str, np.ndarray], inds:np.ndarray)->np.ndarray|dict[str, np.ndarray]:
        '''
        Select a subset of examples (along axis 0) from a numpy array or a dict of numpy arrays.

        :param dat: Numpy array, or dict of numpy arrays (examples along axis 0)
        :type dat: np.ndarray | dict[str, np.ndarray]

        :param inds: Indices of the examples to select
        :type inds: np.ndarray

        :return: The selected examples, in the same form as dat
        :rtype: np.ndarray | dict[str, np.ndarray]
        '''
        if isinstance(dat, dict):
            # Select the same rows from every array in the dict
            return {k: v[inds, ...] for k, v in dat.items()}
        else:
            # Single array: indexing along axis 0 works for any number of dimensions
            return dat[inds, ...]

    def generate_folds_by_group_numpy(self)->list[Fold]:
        '''
        Folds by file group for numpy case

        Each data table is organized as a tuple: (ins, outs, weights, tags, groups, stratify)
        Each data fold is organized as a tuple: (ins, outs, weights, tags)
        '''
        # Numpy array case
        data_out = []
                
        # Number of pieces of information in (ins,outs,weights,tags, groups, stratify)
        # Some of the elements of the tuple can be None - so deal with this case
        data_size = len(self.data[0])
        if data_size != 6:
            handle_error("generate_folds_by_group_numpy(): all data tables must have 6 entries (got %d)"%data_size, 1)

        # Compute the number of folds        
        ngroups = max(self.data_groups)+1
        print_debug("Number of folds: %d"%ngroups, 2, self.args.debug)
        print_debug("data_size: %d"%data_size, 2, self.args.debug)

        # Loop over every fold: 0 ... K-1
        for grp in range(ngroups):
            # Accumulate all of the elements into a new list (which will become a tuple)
            data_in_group = []
            print_debug("\tFold %d"%grp, 3, self.args.debug)
            
            # Loop over every element in each data tuple (ins, outs, weights, tags)
            for i in range(4):
                print_debug("\t\tData %d"%i, 3, self.args.debug)
                
                # Bind the data and the group together
                data_and_group = zip(self.data, self.data_groups)

                # Grab the numpy arrays for this element and every matching group
                datas = [d[i] for d, g in data_and_group if g == grp]

                # Assemble debugging info                
                strg = ''
                for d in datas:
                    if d is None:
                        # None
                        strg = strg + 'None, '
                    elif isinstance(d, dict):
                        # A dict: don't worry about internal structure
                        strg = strg + 'Dict, '
                    else:
                        # Numpy array shape
                        strg = strg + str(d.shape)
                print_debug('Data shape: ' + strg, 3, self.args.debug)
                
                # Concatenate these together along the rows
                # If the first element is None, then assume that all are
                if datas[0] is None:
                    data_in_group.append(None)
                else:
                    data_in_group.append(SuperDataSet.concatenate_data(datas))

            # Add this data group to the growing list
            fold_tuple = tuple(data_in_group)
            data_out.append(fold_tuple) 

            
        return data_out

    def generate_folds_by_example_numpy(self)->list[Fold]:
        '''

        Each example has a column that indicates which fold it belongs to

        1. Concatenate all data tables together, leaving one tuple (ins, outs, weights, tags, groups, stratify)
        2. For each fold: 
           a. For each of (ins, outs, weights, tags), extract just 
           the examples where their group matches the fold number

        '''
        # Combine all of the data tables together into one
        #ins, outs, weights, groups = self.combine_all_data_tables()
        data_all = self.combine_all_data_tables()

        # The group must be specified
        if data_all[4] is None:
            # No fold data
            handle_error("No group assignment specified by --data_groups", self.args.verbose)
            
        # Number of folds
        #nfolds = self.args.data_n_folds
        
        # Growing list of (ins, outs, weights, tags, groups, stratify)
        data_out = []
                
        # Number of pieces of information for each file (ins,) vs (ins,outs) vs (int,outs,weights) vs (ins,outs,weights,groups)
        # Some of the elements of the tuple can be None - so deal with this case
        data_size = len(data_all) #sum(d is not None for d in data_all)
        if data_size != 6:
            handle_error("Each data table must be of the form (ins, outs, weights, tags, groups, stratify)",
                         self.args.verbose)

        # Deprecated   
        #data_size_extra = 4-data_size
        
        # Loop over every fold: 0 ... K-1
        nfolds = max(data_all[4])+1
        print_debug("Number of folds: %d"%nfolds, 2, self.args.debug)
        print_debug("data_size: %d"%data_size, 2, self.args.debug)

        for fold in range(nfolds):
            # Accumulate all of the elements into a new list (which will become a tuple)
            data_in_group = []
            print_debug("\tFold %d"%fold, 3, self.args.debug)

            # Identify the matching rows for this fold.  Element 4 is the group ID from the table
            rows = np.where(data_all[4] == fold)[0]
            if rows.shape[0] == 0:
                # No rows in this fold
                handle_error("No examples assigned to fold %d"%fold, self.args.verbose)
                
            # Loop over every element in each data tuple (ins, outs, weights, tags)
            for i in range(4):
                print_debug("\t\tData %d"%i, 3, self.args.debug)

                if data_all[i] is None:
                    # No data of this type
                    data_in_group.append(None)
                else:
                    # extract the rows of this data
                    if isinstance(data_all[i], np.ndarray):
                        # Numpy array: indexing along axis 0 works for any number of dimensions
                        data_in_group.append(data_all[i][rows])
                    elif isinstance(data_all[i], dict):
                        # Dictionary
                        data_in_group.append({k: data_all[i][k][rows] for k in data_all[i]})

            # Add this data group to the growing list
            fold_tuple = tuple(data_in_group)
            data_out.append(fold_tuple) 

        return data_out


    @staticmethod
    def shape2str(mat:np.ndarray|dict[str, np.ndarray]|None)->str:
        '''
        Describe the shape of an array (or of each array in a dict), for debugging output.

        :param mat: Numpy array, dict of numpy arrays, or None
        :type mat: np.ndarray | dict[str, np.ndarray] | None

        :return: 'None', the array shape, or a dict mapping each key to its array shape
        :rtype: str
        '''
        if mat is None:
            return 'None'
        elif isinstance(mat, dict):
            # One shape per key
            return str({k: v.shape for k, v in mat.items()})
        else:
            return str(mat.shape)

    def generate_folds_by_group_tf(self)->list[tf.data.Dataset]:
        '''
        Folds by file group for tf datasets
        '''
        # Array for the tf datasets
        group_ds = []

        # Grab the number of folds. 
        nfolds = max(self.data_groups)+1
        print_debug("Number of fold groups: %d"%nfolds, 2, self.args.debug)

        # Loop over the data and datagroups, store the datasets for a specific group in datas
        for grp in range(nfolds):
            data_and_group = zip(self.data, self.data_groups)
            datas = [d for d, g in data_and_group if g == grp]

            
            # Make multiple tf datasets one big dataset and append that fold to group_ds
            # If only one dataset append that one dataset
            if len(datas) > 1:
                data_folded = tf.data.Dataset.sample_from_datasets(datas)
                group_ds.append(data_folded)
            else:
                group_ds.append(datas[0])
            
        return group_ds

    def generate_datasets(self)->None:
        '''
        Translate a list of folds into a training, validation, and testing data set

        self.folds -> self.training, validation, testing
        '''
        
        if((self.folds is None) or (len(self.folds) == 0)):
            handle_error("No folds specified", self.args.verbose)
            
        if self.args.data_representation in ["numpy", "dict"]:
            # Numpy representation (for dict, ins_* hold the full dict of numpy arrays;
            #  outs_* and weights_* are None until get_xyw() is called)
            if self.args.data_set_type == "fixed":
                self.dataset_split_fixed()
            elif self.args.data_set_type == "holistic-cross-validation":
                self.split_cross_validation()
            elif self.args.data_set_type == "hold-out-cross-validation":
                self.split_cross_validation()
            elif self.args.data_set_type == "orthogonalized-cross-validation":
                # TODO
                handle_error("Dataset type not yet supported (%s)."%self.args.data_set_type,
                             self.args.verbose)
            else:
                handle_error("Dataset type not recognized (%s)."%self.args.data_set_type,
                             self.args.verbose)

            print_debug("Training Ins:" + SuperDataSet.shape2str(self.ins_training), 4, self.args.debug)
            print_debug("Training Ins:" + str(self.ins_training), 5, self.args.debug)
            
            print_debug("Training Outs:" + SuperDataSet.shape2str(self.outs_training), 4, self.args.debug)
            print_debug("Training Outs:" + str(self.outs_training), 5, self.args.debug)
            
            print_debug("Training Weights:" + SuperDataSet.shape2str(self.weights_training), 4, self.args.debug)
            print_debug("Training Weights:" + str(self.weights_training), 5, self.args.debug)

            
            print_debug("Validation Ins:" + SuperDataSet.shape2str(self.ins_validation), 4, self.args.debug)
            print_debug("Validation Ins:" + str(self.ins_validation), 5, self.args.debug)
            
            print_debug("Validation Outs:" + SuperDataSet.shape2str(self.outs_validation), 4, self.args.debug)
            print_debug("Validation Outs:" + str(self.outs_validation), 5, self.args.debug)

            print_debug("Validation Weights:" + SuperDataSet.shape2str(self.weights_validation), 4, self.args.debug)
            print_debug("Validation Weights:" + str(self.weights_validation), 5, self.args.debug)

            
            print_debug("Testing Ins:" + SuperDataSet.shape2str(self.ins_testing), 4, self.args.debug)
            print_debug("Testing Ins:" + str(self.ins_testing), 5, self.args.debug)
            
            print_debug("Testing Outs:" + SuperDataSet.shape2str(self.outs_testing), 4, self.args.debug)
            print_debug("Testing Outs:" + str(self.outs_testing), 5, self.args.debug)

            print_debug("Testing Weights:" + SuperDataSet.shape2str(self.weights_testing), 4, self.args.debug)
            print_debug("Testing Weights:" + str(self.weights_testing), 5, self.args.debug)

            # TODO: what happens if there are no outs?
            # Create self.validation for model.fit
            #if self.ins_validation is None:
            #    # There is no validation data
            #    self.validation = None
            #elif self.weights_validation is None:
            #    # Ins/Outs only
            #    self.validation = (self.ins_validation, self.outs_validation)
            #else:
            #    # Ins/Outs/Weights
            #    self.validation = (self.ins_validation, self.outs_validation, self.weights_validation)

        # TF-Datasets
        # TODO: need to rethink this.  repeat seems wrong here.  It should only be used for training set.
        elif self.args.data_representation == "tf-dataset":
            # TF Cache
            if self.args.data_tf_cache is not None:
                if self.args.data_tf_cache == '':
                    self.folds = [ds.cache() for ds in self.folds]
                elif self.args.data_tf_cache != '':
                    # TODO: Add error checking to make sure cache directory exists
                    self.folds = [ds.cache(os.path.join(self.args.data_tf_cache, 'fold_{i}')) for i, ds in enumerate(self.folds)]

            if self.args.data_set_type == "fixed":
                self.tf_split_fixed()
            elif self.args.data_set_type == "holistic-cross-validation":
                self.tf_split_cross_validation()
            elif self.args.data_set_type == "hold-out-cross-validation":
                self.tf_split_cross_validation()
            elif self.args.data_set_type == "orthogonalized-cross-validation":
                # TODO
                handle_error('TF Datasets does not yet support orthogonalized-cross-validation.',
                             self.args.verbose)
                
            else:
                handle_error('data_set_type not recognized (%s)'%self.data_set_type,
                             self.args.verbose)
            
            #####
            # Handle final pipeline elements of training/validation/testing data sets

            # Remember the handle to the training set without repeating
            self.training_pre_repeat = self.training
            self.training_pre_repeat = self.training_pre_repeat.batch(self.args.data_batch, num_parallel_calls=tf.data.AUTOTUNE)

            if self.args.data_tf_repeat:
                self.training = self.training.repeat()

            self.training = self.training.batch(self.args.data_batch, num_parallel_calls=tf.data.AUTOTUNE)

            if self.args.data_tf_prefetch is None:
                self.training = self.training.prefetch(tf.data.AUTOTUNE)
            elif self.args.data_tf_prefetch > 0:
                self.training = self.training.prefetch(self.args.data_tf_prefetch)

            #####
            if self.validation is not None:
                self.validation = self.validation.batch(self.args.data_batch, num_parallel_calls=tf.data.AUTOTUNE)

                if self.args.data_tf_prefetch is None:
                    self.validation = self.validation.prefetch(tf.data.AUTOTUNE)
                elif self.args.data_tf_prefetch > 0:
                    self.validation = self.validation.prefetch(self.args.data_tf_prefetch)
            #####
            if self.testing is not None:
                self.testing = self.testing.batch(self.args.data_batch, num_parallel_calls=tf.data.AUTOTUNE)

                if self.args.data_tf_prefetch is None:
                    self.testing = self.testing.prefetch(tf.data.AUTOTUNE)
                elif self.args.data_tf_prefetch > 0:
                    self.testing = self.testing.prefetch(self.args.data_tf_prefetch)
            
        else:
            handle_error("Unrecognized data_representation (%s)"%self.args.data_representation,
                         self.args.verbose)

    def dataset_split_fixed(self)->None:
        '''
        Assign one fold to each of training, validation, testing

        Each fold has the form: (ins, outs, weights, tags) (always 4 values)

        '''
        # Number of data sets we have
        data_len = len(self.folds)
        
        if data_len > 3:
            handle_error("Cannot exceed 3 data folds for data_set_type=fixed (we have %d)"%(len(self.folds)),
                         self.args.verbose)

        # Training set
        # Ins
        self.ins_training = self.folds[0][0]

        # Outs
        #if len(self.data[0]) >= 2:
        self.outs_training = self.folds[0][1]

        # Weights
        #if len(self.data[0]) >= 3:
        self.weights_training = self.folds[0][2]

        # Tags
        self.tags_training = self.folds[0][3]

        # Validation set
        if data_len >= 2:
            # Validation set is fold #1
            #self.validation=self.folds[1]

            # Ins
            self.ins_validation = self.folds[1][0]

            # Outs
            #if len(self.validation) >= 2:
            self.outs_validation = self.folds[1][1]

            # Weights
            #if len(self.validation) >= 3:
            self.weights_validation = self.folds[1][2]

            # Tags
            self.tags_validation = self.folds[1][3]

        # Test set
        if data_len == 3:
            # Testing set
            # Ins
            self.ins_testing = self.folds[2][0]

            # Outs
            #if len(self.folds[2]) >= 2:
            self.outs_testing = self.folds[2][1]

            # Weights
            #if len(self.folds[2]) >= 3:
            self.weights_testing = self.folds[2][2]

            # Tags
            self.tags_testing = self.folds[2][3]
    
    def tf_split_fixed(self)->None:
        data_len = len(self.folds)

        print("SPLIT %d"%data_len)

        if data_len > 3:
            handle_error("Cannot exceed 3 data groups for split=fixed (we have %d)"%(len(self.data)),
                         self.args.verbose)

        # Training set
        self.training = self.folds[0]
        if self.args.data_tf_shuffle is not None:
            self.training = self.training.shuffle(self.args.data_tf_shuffle, reshuffle_each_iteration=True)

        if data_len >= 2:
            # Validation set
            self.validation=self.folds[1]
            
        if data_len == 3:
            # Testing set
            self.testing = self.folds[2]

    def tf_split_cross_validation(self)->None:
        '''
        self.folds -> training/validation/testing datasets
        
        For TF Datasets

        We assume that we will consume all of the validation and testing datasets on a single evaluation.  
        But, for the training set, we have the option of shuffling
        
        '''
        # Assign fold indices to data sets
        # TODO: add seed?
        nfolds, n_train_folds, rotation, tr_folds, val_folds, test_fold = self._compute_fold_indices()

        # Translate from fold indices to lists of TF Dataset folds
        tr_ds = [self.folds[i] for i in tr_folds]
        val_ds = [self.folds[i] for i in val_folds]
        
        # Training and validation potentially have more than one fold
        if len(tr_ds) > 1:
            if self.args.data_tf_shuffle is not None:
                # Shuffle individually
                tr_ds = [ds.shuffle(self.args.data_tf_shuffle, reshuffle_each_iteration=True) for ds in tr_ds]

            # Now combine the folds together
            self.training = tf.data.Dataset.sample_from_datasets(tr_ds)
        else:
            self.training = tr_ds[0]

        if len(val_ds) > 1:
            self.validation = tf.data.Dataset.sample_from_datasets(val_ds)
            #self.validation = reduce(lambda a, b: a.concatenate(b), val_ds)
        else:
            self.validation = val_ds[0]
        
        # Test set only has one fold
        self.testing = self.folds[test_fold]

    def combine_all_data_tables(self)->DataTable:
        '''
        Combine all data tables into a single ins, outs, weights, tags, groups, stratify

        With help from ChatGPT

        :return: Single tuple (ins, outs, weights, tags, groups, stratify).  
            All elements are numpy arrays; except tags is a dict
        
        '''
        
        # Transpose the self.data array of lists
        grouped = list(zip(*self.data))  
        # grouped = [(ins0, ins1, ...), (outs0, outs1, ...), ...]
        
        result = []
        
        # Iterate over the ins, outs, weights, tags, groups, stratify
        for group in grouped:
            # Filter out None values
            arrays = [x for x in group if x is not None]

            if arrays:
                # There are some values to combine
                combined = SuperDataSet.concatenate_data(arrays) # np.concatenate(arrays, axis=0)
            else:
                # No values to combine, so leave as None
                combined = None

            result.append(combined)

        return tuple(result)

    @staticmethod
    def _compute_random_shuffle(n:int, n_folds:int, arr:np.ndarray)->list[np.ndarray]:
        '''
        Split arr randomly across n_folds as evenly as possible

        :param n: Total number of samples
        :param n_folds: Total number of folds
        :param arr: Full list of sample indices

        :return: List of n_folds.  Each is a numpy array of indices in the fold
        '''
        np.random.shuffle(arr)

        # Compute the indices for each fold
        # q = number within each fold, r = extras that are added to the first r folds
        q, r = divmod(n, n_folds)

        # First (n - r) chunks of size q+1, then r chunks of size q
        sizes = [q + 1] * r + [q] * (n - r)
    
        # Create the list of indices
        fold_inds = []
        start = 0
        for size in sizes:
            fold_inds.append(arr[start:start + size])
            start += size

        return fold_inds

    @staticmethod
    def _compute_random_stratify_shuffle(n:int, n_folds:int, arr:np.ndarray, stratify:np.ndarray)->list[np.ndarray]:
        '''
        Split arr randomly across n_folds as evenly as possible, while keeping
        each stratification class balanced across the folds

        :param n: Total number of samples
        :param n_folds: Total number of folds
        :param arr: Full list of sample indices
        :param stratify: Numpy array with one value per example.
           The values form a set of classes.  Each class should
           be split evenly across the folds.  May be ints, bools, or
           strings; floating point values are discretized by truncating
           the fraction

        :return: List of n_folds.  Each is a numpy array of the indices the fold
        '''
        # Floating point stratification values are discretized by truncating the fraction
        if np.issubdtype(stratify.dtype, np.floating):
            classes = np.trunc(stratify).astype(np.int64)
        else:
            classes = stratify

        # Accumulate the indices assigned to each fold, one class at a time
        fold_inds = [[] for _ in range(n_folds)]

        for c in np.unique(classes):
            # Sample indices (within arr) that belong to this class
            class_arr = arr[classes[arr] == c]

            # Randomize the order within the class
            np.random.shuffle(class_arr)

            # Evenly divide this class across the folds
            # q = number per fold, r = extras that are added to the first r folds
            n_class = class_arr.shape[0]
            q, r = divmod(n_class, n_folds)
            sizes = [q + 1] * r + [q] * (n_folds - r)

            start = 0
            for f, size in enumerate(sizes):
                fold_inds[f].append(class_arr[start:start + size])
                start += size

        # Concatenate the per-class chunks and shuffle so classes are intermixed within each fold
        folds = []
        for f in range(n_folds):
            fold = np.concatenate(fold_inds[f])
            np.random.shuffle(fold)
            folds.append(fold)

        return folds
    
    def generate_folds_random_numpy(self, stratify_samples:bool=False)->None:
        '''
        Translate the set of data tables into a set of folds with
        random sampling.  Specifically: self.data -> self.folds

        
        '''
        # Checks
        if stratify_samples and (self.args.data_stratify is None):
            handle_error('--data_fold_split=random-stratify requires --data_stratify', self.args.verbose)

        # Combine all of the data tables together into one
        ins, outs, weights, tags, _, stratify = self.combine_all_data_tables()

        # Number of folds
        nfolds = self.args.data_n_folds

        # Size of the dataset
        n = SuperDataSet.n_rows(ins)

        # List of indices for the examples
        arr = np.arange(n)

        # Shuffle these indices
        np.random.seed(self.args.data_seed)

        if stratify_samples:
            fold_inds = SuperDataSet._compute_random_stratify_shuffle(n, nfolds, arr, stratify)
        else:
            fold_inds = SuperDataSet._compute_random_shuffle(n, nfolds, arr)
        
        # Now slice the data
        # (ins may be a dict of numpy arrays when data_representation=dict)
        ins_folds = [SuperDataSet.take_rows(ins, inds) for inds in fold_inds]

        if outs is None:
            outs_folds = [None] * nfolds
        else:
            outs_folds = [outs[inds,...] for inds in fold_inds]

        if weights is None:
            weights_folds = [None] * nfolds
        else:
            weights_folds = [weights[inds,...] for inds in fold_inds]

        if tags is None:
            tags_folds = [None] * nfolds
        else:
            # Must split each dictionary value
            tags_folds = [{k: v[inds,...] for k,v in tags.items()} for inds in fold_inds]


        # Create a list of tuples, one for each fold
        self.folds = list(zip(ins_folds, outs_folds, weights_folds, tags_folds))

    def _compute_fold_indices(self)->tuple[int, int, int, np.ndarray, np.ndarray, int]:
        '''
        Compute the fold details for the training/validation/teest data sets
        '''
        if self.args.data_n_folds is not None:
            if not (self.args.data_n_folds == len(self.folds)):
                handle_error("--n_folds must match the number of loaded data folds",
                             self.args.verbose)
            nfolds = self.args.data_n_folds
        else:
            # Infer number of folds
            nfolds = len(self.folds)
            
        n_train_folds = self.args.data_n_training_folds # How many folds training should have

        # Default: use all available folds
        if n_train_folds is None:
            n_train_folds = nfolds - 1 - self.args.data_n_validation_folds

        # TODO: for simplicity, we should just use self.args.xxx
        self.n_train_folds = n_train_folds
            
        if(n_train_folds + self.args.data_n_validation_folds > nfolds-1):
            handle_error("n_training_folds + n_validation_folds must be <= n_folds-1",
                         self.args.verbose)

        rotation = self.args.data_rotation # get the rotation

        # Call the function to get the fold indexes for each
        tr_folds, val_folds, test_fold = SuperDataSet._calculate_fold_indices_for_rotation(n_train_folds,
                                                                       nfolds,
                                                                       rotation,
                                                                       self.args.data_set_type,
                                                                       self.args.verbose,
                                                                       self.args.debug,
                                                                       n_validation_folds=self.args.data_n_validation_folds)

        return nfolds, n_train_folds, rotation, tr_folds, val_folds, test_fold
        
    def split_cross_validation(self)->None:
        '''
        self.folds -> training/validation/testing datasets
        
        For numpy arrays.

        Each fold and dataset has the form (ins, outs, weights, tags) (at this stage, groups is irrelevant)
        
        '''
        nfolds, n_train_folds, rotation, tr_folds, val_folds, test_fold = self._compute_fold_indices()

        ## Training set
        # Inputs
        self.ins_training = SuperDataSet.concatenate_data([self.folds[f][0] for f in tr_folds])

        # Outputs
        if self.folds[tr_folds[0]][1] is not None:
            self.outs_training = np.concatenate([self.folds[f][1] for f in tr_folds], axis=0)
            
        # Weights
        if self.folds[tr_folds[0]][2] is not None:
            self.weights_training = np.concatenate([self.folds[f][2] for f in tr_folds], axis=0)

        # Tags
        if self.folds[tr_folds[0]][3] is not None:
            self.tags_training = SuperDataSet.concatenate_data([self.folds[f][3] for f in tr_folds])

        ## Validation
        #self.ins_validation, self.outs_validation, self.weights_validation, _ = self.folds[val_fold]

        # Inputs
        self.ins_validation = SuperDataSet.concatenate_data([self.folds[f][0] for f in val_folds])

        # Outputs
        if self.folds[val_folds[0]][1] is not None:
            self.outs_validation = np.concatenate([self.folds[f][1] for f in val_folds], axis=0)
            
        # Weights
        if self.folds[val_folds[0]][2] is not None:
            self.weights_validation = np.concatenate([self.folds[f][2] for f in val_folds], axis=0)

        # Tags
        if self.folds[val_folds[0]][3] is not None:
            self.tags_validation = SuperDataSet.concatenate_data([self.folds[f][3] for f in val_folds])

        ## Testing: take only the first 4 elements (ins, outs, weights, tags)
        self.ins_testing, self.outs_testing, self.weights_testing, self.tags_testing = self.folds[test_fold]

    def describe(self)->dict[str, Any]:
        return {'dataset_type': self.dataset_type,
                'rotation': self.args.rotation,
                'nfolds': self.nfolds,
                'categorical_translation': self.categorical_translation,
                }

    @staticmethod
    def load_tabular_file(file_name:str,
                          col_range:list[int]|None=None,
                          col_list:list[int]|None=None,
                          skiprows:int|None=None,
                          sheet_name:str|None=None,
                          header_names:list[str]|None=None,
                          encoding:str|None=None)->pd.DataFrame:
        '''
        Load a CSV or XLSX file

        :return: Dataframe of the table

        '''
        if file_name[-3:] == 'csv':
            print("CSV file")

            # Figure out which columns to use
            # Default
            cols = None
            if col_range is not None:
                # Range is specified
                cols=range(col_range[0], col_range[1]+1)
            elif col_list is not None:
                # Explicit list is specified
                cols = col_list

            if encoding is None:
                # Infer any string type (if it exists)
                best = from_path(file_name).best()
                if best is None:
                    encoding = 'utf-8'
                else:
                    encoding = best.encoding
                print("Inferred CSV type: %s"%encoding)

                
            # Read the CSV file
            df = pd.read_csv(file_name,
                             usecols=cols,
                             skiprows=skiprows,
                             header=('infer' if header_names is None else 0),
                             names=header_names,
                             encoding=encoding
                             )
        
        elif file_name[-4:] == 'xlsx':
            print("XLSX file")
            # TODO: add mechanism for dealing flexibly with different string encodings

            # Figure out which columns to use
            cols = None
            if col_range is not None:
                cols=range(col_range[0], col_range[1]+1)
            elif col_list is not None:
                cols = col_list

            # TODO: add header_names
            
            # Open the xlsx file
            xlsx = pd.ExcelFile(file_name)
            if (sheet_name is not None) and (not sheet_name in xlsx.sheet_names):
                # Can't find the specified sheet name
                handle_error("Sheet name %s is not contained in data file %s"%(sheet_name, file_name))

            # Load the specified sheet
            df = pd.read_excel(xlsx,
                               usecols=cols,
                               skiprows=skiprows,
                               sheet_name=sheet_name if sheet_name is not None else 0)
            

        else:
            assert False, "File type not recognized (%s)"%file_name

        return df

    @staticmethod
    def load_pickle_file(dataset_path:str, file_name:str)->dict:

        # Figure out where the file is
        if dataset_path is None:
            file_path = file_name
        else:
            # TODO: OS neutral 
            file_path = '%s/%s'%(dataset_path, file_name)

        # TODO: check that file exists and that object is a dict
        with open(file_path, "rb") as fp:
            return pickle.load(fp)
        
        return None
        
    def check_dict_arrays(self, d:dict, file_name:str)->None:
        '''
        For data_representation=dict: check that every value in a loaded dict is a numpy
        array and that all arrays have the same number of examples (first dimension).

        Exits with an error (handle_error()) if a check fails.

        :param d: Dict loaded from a pickle file
        :type d: dict

        :param file_name: Name of the file (for error messages)
        :type file_name: str

        :return: None
        :rtype: None
        '''
        # The file must hold a dict with at least one key
        if not isinstance(d, dict) or len(d) == 0:
            handle_error("data_representation=dict: pickle file %s must contain a non-empty dict"%file_name,
                         self.args.verbose)

        # Number of examples, taken from the first array
        n_examples = None

        for k, v in d.items():
            # Every value must be a numpy array...
            if not isinstance(v, np.ndarray):
                handle_error("data_representation=dict: key '%s' in pickle file %s is not a numpy array (%s)"%(k, file_name, type(v).__name__),
                             self.args.verbose)

            # ... with an example dimension
            if v.ndim == 0:
                handle_error("data_representation=dict: key '%s' in pickle file %s is a scalar array"%(k, file_name),
                             self.args.verbose)

            # All arrays must have the same number of examples
            if n_examples is None:
                n_examples = v.shape[0]
            elif v.shape[0] != n_examples:
                handle_error("data_representation=dict: key '%s' in pickle file %s has %d examples (expected %d)"%(k, file_name, v.shape[0], n_examples),
                             self.args.verbose)

    def get_xyw(self, which:str)->tuple[dict[str, np.ndarray]|None, dict[str, np.ndarray]|None, np.ndarray|None]:
        '''
        For data_representation=dict: extract the model inputs, outputs, and sample weights
        for one of the data sets.  This is done right before calling model.fit(),
        model.evaluate(), or model.predict().

        The full dict for the data set is held in ins_<which>.  Only the keys named by
        --data_inputs, --data_outputs, and --data_weights are passed on to the model.

        :param which: Data set: 'training', 'validation', or 'testing'
        :type which: str

        :return: Tuple (x, y, w):
            - x: dict of numpy arrays, one key for each of args.data_inputs
            - y: dict of numpy arrays, one key for each of args.data_outputs (None if no outputs)
            - w: numpy array of sample weights from key args.data_weights (None if not specified)

          If the data set does not exist (e.g., no testing set), then (None, None, None)
        :rtype: tuple
        '''
        if which not in ['training', 'validation', 'testing']:
            handle_error("get_xyw(): unknown data set (%s)"%which, self.args.verbose)

        # Full dict for this data set (None if the data set does not exist)
        d = getattr(self, 'ins_' + which)
        if d is None:
            return None, None, None

        # Select the keys that the model uses
        x = {k: d[k] for k in self.args.data_inputs}
        y = None if self.args.data_outputs is None else {k: d[k] for k in self.args.data_outputs}
        w = None if self.args.data_weights is None else d[self.args.data_weights]

        return x, y, w

    def load_pickle_set(self)->list[DataTable]:
        '''
        Load a set of pickle data files and create a set of (ins, outs, weights, tags, groups, stratify) for each one.

        Notes:
        - Pickle file includes one dict object
        - The referenced items in the dict for inputs, outputs, and weights are numpy arrays
        - The numpy arrays have the right shapes.
        -- Among all the inputs, the shapes are identical except in the last dimension
        -- Among all the outputs, the shapes are identical except in the last dimension
        -- The number of rows in the inputs, outputs, and weights must be the same

        '''

        data = []

        # data_representation=dict: keep the full dict as the "ins" element of the tuple.
        #  Inputs, outputs, and weights are only extracted from the dict right before
        #  calling model.fit/evaluate/predict (see get_xyw())
        dict_rep = (self.args.data_representation == 'dict')
        
        # Load all of the pickle files
        d_all = [SuperDataSet.load_pickle_file(self.args.dataset_directory, f) for f in self.args.data_files]
        print_debug("Data file list: %d"%len(d_all), 2, self.args.debug)
        print_debug("Data files: " + str(self.args.data_files), 2, self.args.debug)

        # Iterate over all of these data sets: each is a dict
        for i,d in enumerate(d_all):
            ####
            # Error checking

            # Check that data_outputs columns exist
            if self.args.data_outputs is not None:
                diff = set(self.args.data_outputs) - set(d.keys())
                if len(diff) > 0:
                    # Something is missing
                    handle_error("data_outputs %s are missing from pickle file %s"%(diff, self.args.data_files[i]), 
                                 self.args.verbose)

            # Check that data_outputs columns exist
            if self.args.data_inputs is not None:
                diff = set(self.args.data_inputs) - set(d.keys())
                if len(diff) > 0:
                    # Something is missing
                    handle_error("data_inputs %s are missing from pickle file %s"%(diff, self.args.data_files[i]), 
                                 self.args.verbose)
                    
            # Weight column
            if self.args.data_weights is not None:
                if not self.args.data_weights in d.keys():
                    handle_error("data_weights %s is missing from pickle file %s"%(self.args.data_weights, 
                                                                                    self.args.data_files[i]), 
                                 self.args.verbose)
            
            # Check that data_tags columns exist
            if self.args.data_tag_examples is not None:
                diff = set(self.args.data_tag_examples) - set(d.keys())
                if len(diff) > 0:
                    # Something is missing
                    handle_error("data_tag_examples %s are missing from pickle file %s"%(diff, self.args.data_files[i]), 
                                 self.args.verbose)
            
            # Group column
            if self.args.data_groups is not None:
                if not self.args.data_groups in d.keys():
                    handle_error("data_groups %s is missing from pickle file %s"%(self.args.data_groups, 
                                                                                    self.args.data_files[i]), 
                                 self.args.verbose)

            # Stratify column
            if self.args.data_stratify is not None:
                if not self.args.data_stratify in d.keys():
                    handle_error("data_stratify %s is missing from pickle file %s"%(self.args.data_weights, 
                                                                                    self.args.data_files[i]), 
                                 self.args.verbose)

            ####
            # Translate numpy fields for categorical variables
            SuperDataSet._translate_dict_categorical(
                d, self.categorical_translation,
                label=f"pickle file {self.args.data_files[i]}",
                verbose=self.args.verbose,
            )

            if dict_rep:
                # Keep the full dict: all values must be numpy arrays with the same number of examples
                self.check_dict_arrays(d, self.args.data_files[i])
                ins = d
            else:
                # Concatenate all of the features along the last axis
                # TODO: check the shapes of these numpy arrays
                ins = np.concatenate([d[key] for key in self.args.data_inputs], axis=-1)


            # Input feature translation from categorical to float
            #  NOTE: we assume that the columns being translated are not in input_columns
            #  (not supported for data_representation=dict: see compatibility_checks())
            if (not dict_rep) and (self.categorical_feature_translation is not None):
                vecs = []
                # Loop over each translation rule
                for col, d_tr in self.categorical_feature_translation:
                    print_debug("Categorical feature translation: %s: %s"%(col,str(d_tr)), 4, self.args.debug)

                    # Flatten to 1D for lookup, preserving original shape for reshape after
                    col_flat = d[col].ravel()

                    # Check if there are any keys that are missing and raise an error
                    #  (i.e., are their any values in the column that are not keys in the translation table)
                    missing = {str(x) for x in col_flat} - set(d_tr.keys())

                    if missing:
                        handle_error(f"data_columns_categorical_to_float_direct: missing key/s ({missing}) from column {col}",
                                        self.args.verbose)

                    # Translate the values, then restore the original shape
                    vec = np.array([d_tr.get(str(x)) for x in col_flat]).reshape(d[col].shape)

                    # Ensure last dimension is a feature dim of size 1 for stacking
                    if vec.shape[-1] != 1:
                        vec = vec[..., np.newaxis]

                    # Save the vector
                    vecs.append(vec)

                # Concatenate N vecs along the last axis to get (...,N)
                mat = np.concatenate(vecs, axis=-1)

                # Add these new features to the standard features
                ins = np.concatenate([ins, mat], axis=-1)
            
            #####
            # Assemble the ins, outs, weights, tags, groups
            #  For dict representation, outs and weights stay in the dict (ins)
            ds = (ins,)

            if (not dict_rep) and (self.args.data_outputs is not None):
             
                # TODO: check the shapes of these numpy arrays
                # Concatenate all of the features along the last axis
                outs = np.concatenate([d[key] for key in self.args.data_outputs], axis=-1)
                ds = ds + (outs,)
            else:
                ds = ds + (None,)
            
            if (not dict_rep) and (self.args.data_weights is not None):
                # There is only one weight feature
                weights = d[self.args.data_weights]
                ds = ds + (weights,)
            else:
                ds = ds + (None,)

            # Tags
            if self.args.data_tag_examples is not None:
                # Check that the tag columns are all in the table
                diff = set(self.args.data_tag_examples) - d.keys()
                if len(diff) > 0:
                    handle_error("Data tag columns %s not in pickle file"%(str(diff)), self.args.verbose)

                # Create a dict: one key per data tag; associate each key with the corresponding table column values
                tags = {c:d[c] for c in self.args.data_tag_examples}
                
                ds = ds + (tags,)
            else:
                ds = ds + (None,)

            # Groups
            if self.args.data_groups is not None:
                # There is only one group feature
                groups = d[self.args.data_groups]
                ds = ds + (groups,)
            else:
                ds = ds + (None,)
            
            # Stratify
            if self.args.data_stratify is not None:
                # There is only one stratify feature
                stratify = d[self.args.data_stratify]
                ds = ds + (stratify,)
            else:
                ds = ds + (None,)
            



            # TODO: check that each key actually exists

            
            # Append this tuple to the datasets list
            data.append(ds)
        
        return data
        
    ##########################################################################
    # xarray (NetCDF / HDF5) format
    #
    # Design: the xarray loader deliberately mirrors the pickle loader above.
    #   load_pickle_file() -> dict of numpy arrays     | load_xarray_file() -> dict of numpy arrays
    #   load_pickle_set()  -> list of 6-tuples         | load_xarray_set()  -> list of 6-tuples
    # The only xarray-specific steps are (1) opening/merging the file(s) and
    # (2) converting labelled variables into plain numpy arrays.  Everything after
    # that (error checks, categorical translation, tuple assembly) follows the pickle template.
    ##########################################################################

    @staticmethod
    def _map_categorical_array(arr:np.ndarray, var:str, tr_dict:dict,
                               label:str='', verbose:int=0)->np.ndarray:
        '''
        Map string/categorical values in one numpy array to integer IDs using `tr_dict`.
        Shared across pickle, xarray, and NetCDF plugin loaders.
        '''
        # Map missing values to -999 (valid mapped values are non-negative integers)
        map_func = np.vectorize(lambda x: tr_dict.get(str(x), -999))
        mapped = map_func(arr)

        bad = mapped == -999
        if np.any(bad):
            failed_values = np.unique(arr[bad])
            where = f" in {label}" if label else ""
            handle_error(
                f"data_columns_categorical_to_int error: unmapped values in '{var}'{where}: {failed_values.tolist()}",
                verbose,
            )

        return mapped

    @staticmethod
    def _translate_dict_categorical(d:dict, categorical_translation:list[CategoricalRule]|None,
                                    label:str='', verbose:int=0)->None:
        '''Apply all categorical integer mappings in-place to a dict of numpy arrays.'''
        if categorical_translation is None:
            return

        for var, tr_dict in categorical_translation:
            if var in d:
                d[var] = SuperDataSet._map_categorical_array(
                    d[var], var, tr_dict, label=label, verbose=verbose
                )

    @staticmethod
    def _xarray_resolve_paths(file_path:str, verbose:int=0, dataset_path:str|None=None)->list:
        '''
        Resolve one --data_files entry into a sorted list of existing files.

        Supported glob notations (Python glob):
          - '*'     : 0 or more characters      e.g. weather_*.nc
          - '?'     : exactly 1 character       e.g. weather_202?.nc
          - '[...]' : 1 character from a range  e.g. weather_202[0-2].nc
        A literal path (no wildcard) must exist.
        '''
        if dataset_path and not os.path.isabs(file_path):
            full_path = os.path.join(dataset_path, file_path)
        else:
            full_path = file_path

        if any(ch in full_path for ch in '*?['):
            # Sorted so that file order (and therefore sample order) is deterministic
            paths = sorted(glob.glob(full_path))
            if len(paths) == 0:
                handle_error("xarray: pattern matched no files: %s"%full_path, verbose)
            return paths

        if not os.path.exists(full_path):
            handle_error("xarray: file not found: %s"%full_path, verbose)
        return [full_path]

    @staticmethod
    def _xarray_open_dataset(paths:list[str], sample_dim:str|None=None,
                             engine:str|Callable[[str], str]|None=None,
                             group:str|None=None, decode_times:bool|None=None, combine:str='auto',
                             verbose:int=0, debug_level:int=0, label:str='')->'xr.Dataset':
        '''
        Open one or more xarray-readable files and merge them into an in-memory xr.Dataset.
        Shared by SuperDataSet.load_xarray_file() and the netcdf_loader plugin.

        :param paths: Resolved list of existing file paths
        :param sample_dim: Dimension indexing examples (used by concat)
        :param engine: Backend name, None, or a callable ``engine(path) -> str``
        :param group: Optional NetCDF4/HDF5 group path
        :param decode_times: Passed to xr.open_dataset when not None
        :param combine: 'by_coords', 'concat', or 'auto' (try by_coords, fall back to concat)
        '''
        # Lazy import: xarray is only a requirement when an xarray/NetCDF loader is used
        import xarray as xr

        opened = []
        try:
            for p in paths:
                eng = engine(p) if callable(engine) else engine
                print_debug(f"xarray: opening '{p}' (engine={eng})", 1, debug_level)
                open_kw = {}
                if eng is not None:
                    open_kw['engine'] = eng
                if group is not None:
                    open_kw['group'] = group
                if decode_times is not None:
                    open_kw['decode_times'] = decode_times
                opened.append(xr.open_dataset(p, **open_kw))

            # Eagerly .load() before closing handles in finally so arrays stay valid in memory
            if len(opened) == 1:
                ds = opened[0].load()
            elif combine == 'concat':
                if not sample_dim:
                    handle_error(
                        "xarray: combine='concat' requires sample_dim to be set.",
                        verbose,
                    )
                ds = xr.concat(opened, dim=sample_dim).load()
            elif combine == 'by_coords':
                ds = xr.combine_by_coords(opened, combine_attrs='override').load()
            else:
                # 'auto': align by coordinate labels first; fall back to concat along sample_dim
                try:
                    ds = xr.combine_by_coords(opened, combine_attrs='override').load()
                except ValueError as e:
                    if sample_dim is None:
                        handle_error(
                            "xarray: could not align files matched by '%s' by their coordinates (%s). "
                            "Set --xarray_sample_dim so the files can be stacked along that dimension."
                            %(label or paths[0], str(e)),
                            verbose,
                        )
                    ds = xr.concat(opened, dim=sample_dim).load()
        finally:
            for d in opened:
                d.close()

        return ds

    @staticmethod
    def load_xarray_file(dataset_path:str, file_name:str, sample_dim:str|None=None,
                         engine:str|None=None, verbose:int=0)->dict:
        '''
        Load one --data_files entry with xarray and return a dict of numpy arrays,
        i.e. the same structure that load_pickle_file() returns.

        :param dataset_path: Directory that file_name is relative to (None = current directory)
        :param file_name: A single file or a glob pattern (all matches are merged into one table)
        :param sample_dim: Dimension that indexes the examples.  If given, it is moved to axis 0
                           of every variable that contains it; it is also the concatenation
                           dimension when files cannot be aligned by their coordinates.
                           If None, axis 0 of each variable is assumed to be the example axis.
        :param engine: xarray backend engine (None = let xarray choose)
        :param verbose: Verbosity level for error reporting
        :return: dict mapping every variable/coordinate name to a numpy array
        '''
        paths = SuperDataSet._xarray_resolve_paths(file_name, verbose=verbose, dataset_path=dataset_path)
        ds = SuperDataSet._xarray_open_dataset(
            paths, sample_dim=sample_dim, engine=engine, combine='auto',
            verbose=verbose, label=file_name,
        )

        # Convert labelled variables into plain numpy arrays (the pickle-style dict).
        # Coordinates (e.g. time) are included so they can be used as tags / groups.
        d = {}
        for name, var in ds.variables.items():
            if sample_dim is not None and sample_dim in var.dims:
                # Put the example axis first; all other dimensions keep their order
                var = var.transpose(sample_dim, ...)
            d[name] = var.values

        return d

    @staticmethod
    def _xarray_as_channel(arr:np.ndarray)->np.ndarray:
        '''
        Treat one xarray variable as one feature/channel by appending a trailing axis:
          (N,)          -> (N, 1)           e.g. a time series of one quantity
          (N, lat, lon) -> (N, lat, lon, 1) e.g. a gridded field

        Why: the pickle template concatenates inputs along the last axis.  Pickle arrays
        already carry a feature axis, but NetCDF variables usually do not; concatenating
        raw 1-D variables along axis -1 would silently join examples end to end.
        '''
        return arr[..., np.newaxis]

    def load_xarray_set(self)->list[DataTable]:
        '''
        Load a set of xarray-readable files (NetCDF/HDF5) and create a set of
        (ins, outs, weights, tags, groups, stratify) for each --data_files entry.

        Follows load_pickle_set() step by step.  Differences:
        - Each entry may be a glob pattern; matching files are merged into one table
        - Each input/output variable contributes one channel (trailing axis is appended)
        - --xarray_sample_dim selects which dimension indexes the examples

        Notes:
        - All referenced variables must share the same number of examples (axis 0)
        - Among all the inputs, the shapes must be identical (each becomes one channel)
        - weights, groups, and stratify are 1-D per-example vectors
        '''
        data = []

        sample_dim = getattr(self.args, 'xarray_sample_dim', None)
        engine = getattr(self.args, 'xarray_engine', None)

        # Load all of the xarray files (one dict per --data_files entry, like pickle)
        d_all = [SuperDataSet.load_xarray_file(self.args.dataset_directory, f,
                                               sample_dim=sample_dim, engine=engine,
                                               verbose=self.args.verbose)
                 for f in self.args.data_files]
        print_debug("Data file list: %d"%len(d_all), 2, self.args.debug)
        print_debug("Data files: " + str(self.args.data_files), 2, self.args.debug)

        # Iterate over all of these data sets: each is a dict
        for i,d in enumerate(d_all):
            ####
            # Error checking (same checks as the pickle loader)
            fname = self.args.data_files[i]

            # Check that data_outputs variables exist
            if self.args.data_outputs is not None:
                diff = set(self.args.data_outputs) - set(d.keys())
                if len(diff) > 0:
                    handle_error("data_outputs %s are missing from xarray file %s"%(diff, fname),
                                 self.args.verbose)

            # Check that data_inputs variables exist
            if self.args.data_inputs is not None:
                diff = set(self.args.data_inputs) - set(d.keys())
                if len(diff) > 0:
                    handle_error("data_inputs %s are missing from xarray file %s"%(diff, fname),
                                 self.args.verbose)

            # Weight variable
            if self.args.data_weights is not None:
                if not self.args.data_weights in d.keys():
                    handle_error("data_weights %s is missing from xarray file %s"%(self.args.data_weights, fname),
                                 self.args.verbose)

            # Check that data_tags variables exist
            if self.args.data_tag_examples is not None:
                diff = set(self.args.data_tag_examples) - set(d.keys())
                if len(diff) > 0:
                    handle_error("data_tag_examples %s are missing from xarray file %s"%(diff, fname),
                                 self.args.verbose)

            # Group variable
            if self.args.data_groups is not None:
                if not self.args.data_groups in d.keys():
                    handle_error("data_groups %s is missing from xarray file %s"%(self.args.data_groups, fname),
                                 self.args.verbose)

            # Stratify variable
            if self.args.data_stratify is not None:
                if not self.args.data_stratify in d.keys():
                    handle_error("data_stratify %s is missing from xarray file %s"%(self.args.data_stratify, fname),
                                 self.args.verbose)

            # All referenced variables must agree on the number of examples (axis 0).
            # Catches a wrong/missing --xarray_sample_dim early, with a readable message.
            referenced = (list(self.args.data_inputs or []) + list(self.args.data_outputs or []) +
                          [k for k in [self.args.data_weights, self.args.data_groups, self.args.data_stratify]
                           if k is not None] + list(self.args.data_tag_examples or []))
            n_examples = {k: (d[k].shape[0] if d[k].ndim > 0 else 1) for k in referenced}
            if len(set(n_examples.values())) > 1:
                handle_error("xarray file %s: variables disagree on the number of examples %s. "
                             "Check --xarray_sample_dim."%(fname, str(n_examples)), self.args.verbose)

            ####
            # Translate numpy fields for categorical variables (shared with the pickle loader)
            SuperDataSet._translate_dict_categorical(
                d, self.categorical_translation,
                label=f"xarray file {fname}",
                verbose=self.args.verbose,
            )

            # Each input variable becomes one channel; concatenate along the last axis
            ins = np.concatenate([SuperDataSet._xarray_as_channel(d[key]) for key in self.args.data_inputs], axis=-1)

            # Input feature translation from categorical to float (identical to the pickle loader)
            #  NOTE: we assume that the variables being translated are not in data_inputs
            if self.categorical_feature_translation is not None:
                vecs = []
                # Loop over each translation rule
                for col, d_tr in self.categorical_feature_translation:
                    print_debug("Categorical feature translation: %s: %s"%(col,str(d_tr)), 4, self.args.debug)

                    # Flatten to 1D for lookup, preserving original shape for reshape after
                    col_flat = d[col].ravel()

                    # Every value must have an entry in the translation table
                    missing = {str(x) for x in col_flat} - set(d_tr.keys())
                    if missing:
                        handle_error(f"data_columns_categorical_to_float_direct: missing key/s ({missing}) from variable {col}",
                                     self.args.verbose)

                    # Translate the values, then restore the original shape plus a channel axis
                    vec = np.array([d_tr.get(str(x)) for x in col_flat]).reshape(d[col].shape)
                    vecs.append(SuperDataSet._xarray_as_channel(vec))

                # Concatenate N vecs along the last axis to get (...,N) and append to the features
                mat = np.concatenate(vecs, axis=-1)
                ins = np.concatenate([ins, mat], axis=-1)

            #####
            # Assemble the ins, outs, weights, tags, groups, stratify (same order as pickle)
            ds = (ins,)

            if self.args.data_outputs is not None:
                # Each output variable becomes one channel; concatenate along the last axis
                outs = np.concatenate([SuperDataSet._xarray_as_channel(d[key]) for key in self.args.data_outputs], axis=-1)
                ds = ds + (outs,)
            else:
                ds = ds + (None,)

            if self.args.data_weights is not None:
                # There is only one weight variable (per-example vector)
                ds = ds + (d[self.args.data_weights],)
            else:
                ds = ds + (None,)

            # Tags: one key per tag variable
            if self.args.data_tag_examples is not None:
                tags = {c:d[c] for c in self.args.data_tag_examples}
                ds = ds + (tags,)
            else:
                ds = ds + (None,)

            # Groups: integer fold labels for group-by-example
            if self.args.data_groups is not None:
                ds = ds + (d[self.args.data_groups].astype(int),)
            else:
                ds = ds + (None,)

            # Stratify
            if self.args.data_stratify is not None:
                ds = ds + (d[self.args.data_stratify],)
            else:
                ds = ds + (None,)

            print_debug("xarray file %s: ins=%s outs=%s"%(fname, str(ins.shape),
                                                           str(None if ds[1] is None else ds[1].shape)),
                        2, self.args.debug)

            # Append this tuple to the datasets list
            data.append(ds)

        return data
            

    @staticmethod
    def parse_value_mapping(s:str)->CategoricalRule:
        '''
        from ChatGPT
        '''
        # TODO: should : be , ?
        key, raw_values = s.split(":", 1)
        items = [item.strip() for item in raw_values.split(",")]
        return key.strip(), {v: i for i, v in enumerate(items)}

    @staticmethod
    def parse_value_mapping_direct(s:str)->CategoricalRule:
        '''
        Parse a string of the form:
        VAR:STR0->INT0,STR1->INT1,...
        into:
        ('VAR', {'STR0': INT0, 'STR1': INT1, ...})
        '''
        # Extract variable name first
        key, raw_values = s.split(":", 1)
        # Split individual items
        items = [item.strip() for item in raw_values.split(",")]

        # Build the mapping
        mapping = {}

        # Iterate over each string/value pair
        for item in items:
            str_part, int_part = item.split("->")
            mapping[str_part.strip()] = int(int_part.strip())

        return key.strip(), mapping

    @staticmethod
    def parse_value_mapping_float(s:str)->CategoricalRule:
        '''
        Parse a string of the form:
        VAR:STR0->FLOAT0,STR1->FLOAT1,...
        into:
        ('VAR', {'STR0': FLOAT0, 'STR1': FLOAT1, ...})

        We will allow multiple instances of VAR
        '''
        # Extract variable name first
        key, raw_values = s.split(":", 1)
        # Split individual items
        items = [item.strip() for item in raw_values.split(",")]

        # Build the mapping
        mapping = {}

        # Iterate over each string/value pair
        for item in items:
            str_part, float_part = item.split("->")
            mapping[str_part.strip()] = float(float_part.strip())

        # Augment with float-string versions of integer-string keys
        # (e.g. '0' -> also add '0.0') so columns stored as floats match correctly
        for k, v in list(mapping.items()):
            if k.lstrip('-').isdecimal():
                mapping[str(float(int(k)))] = v

        return key.strip(), mapping

    def load_table_set(self)->list[DataTable]:
        # Right now, can only have one tabular file
        #assert len(self.args.data_files) == 1, "Only support loading single tabular files"


        ####
        data = []

        # List of file name, sheet name pairs (Sheet name is None if not specified)
        file_list = zip(self.args.data_files,
                        self.data_xlsx_sheet_names if self.data_xlsx_sheet_names is not None else [None]*len(self.args.data_files))
        
        for f, sn in file_list: 
            ins, outs, weights, tags, groups, stratify = self.load_table(self.args.dataset_directory,
                                                         f,
                                                         self.args.data_inputs,
                                                         self.args.data_outputs,
                                                         self.args.data_weights,
                                                         self.args.data_groups,
                                                         self.args.data_tag_examples,
                                                         self.args.data_stratify,
                                                         input_column_file_name=self.args.data_inputs_file_name,
                                                         input_column_file_type=self.args.data_inputs_file_type,
                                                         output_column_file_name=self.args.data_outputs_file_name,
                                                         output_column_file_type=self.args.data_outputs_file_type,
                                                         input_column_file_variables=getattr(self.args, 'data_inputs_file_variables', None),
                                                         output_column_file_variables=getattr(self.args, 'data_outputs_file_variables', None),
                                                         generic_column_file_name=self.args.data_generic_file_name,
                                                         generic_column_file_type=self.args.data_generic_file_type,
                                                         dataset_indirect_path=self.args.dataset_indirect_directory,
                                                         categorical_translation=self.categorical_translation,
                                                         categorical_feature_translation=self.categorical_feature_translation,
                                                         verbose_level=self.args.verbose,
                                                         tabular_xlsx_sheet_name=sn,
                                                         tabular_column_range=self.args.tabular_column_range,
                                                         tabular_column_list=self.args.tabular_column_list,
                                                         tabular_header_row=self.args.tabular_header_row,
                                                         tabular_header_names=self.args.tabular_header_names,
                                                         tabular_encoding=self.args.tabular_encoding,
                                                         debug=self.args.debug)
            data.append((ins, outs, weights, tags, groups, stratify))
        
        return data


    @staticmethod
    def _translate_categorical_variables(df:pd.DataFrame, categorical_translation:list[CategoricalRule])->None:
        '''
        Translate the defined categorical variables in the df into the 
        corresponding integer values

        :param df: DataFrame containing a csv or xlsx-derived table
        :param categorical_translation: List of tuples that describe the categorical translation rules for each column

        Note: df is destructively modified
        '''
        # Translate dataframe columns for categorical variables
        if categorical_translation is not None:
            for col, d in categorical_translation:
                if col in df.columns:
                    # col is a column in the DataFrame
                    # Keep a copy of the original values for this col:
                    original_values = df[col].copy()
                    
                    # Map the value in each cell to the corresponding int
                    #df[col] = df[col].map(d)
                    # First convert the value in the table to a string, then do the mapping
                    df[col] = df[col].map(lambda x: d.get(str(x)))
                
                    # Check to make sure there were not any extraneous categorical values
                    unmapped = df[df[col].isna()][col].index
                    if len(unmapped) > 0:
                        # There are some unrecognized categorical values
                        failed_values = original_values.loc[unmapped]
                        handle_error(f"data_columns_categorical_to_int error: unmapped values in column '{col}': {failed_values.unique().tolist()}",
                                     verbose_level)
                    


    def load_table(self,
                   dataset_path:str,
                   file_name:str,
                   input_columns:list[str],
                   output_columns:list[str]|None,
                   data_weights:str|None,
                   data_groups:str|None,
                   data_tags:list[str]|None=None,
                   data_stratify:str|None=None,
                   input_column_file_name:str|None=None,
                   input_column_file_type:str|None=None,
                   output_column_file_name:str|None=None,
                   output_column_file_type:str|None=None,
                   input_column_file_variables:list[str]|None=None,
                   output_column_file_variables:list[str]|None=None,
                   generic_column_file_name:str|None=None,
                   generic_column_file_type:str|None=None,
                   dataset_indirect_path:str|None=None,
                   categorical_translation:list[tuple[str, dict]]|None=None,
                   categorical_feature_translation:list[tuple[str, dict]]|None=None,
                   verbose_level:int=0,
                   tabular_xlsx_sheet_name:str|None=None,
                   tabular_column_range:list[int]|None=None,
                   tabular_column_list:list[int]|None=None,
                   tabular_header_row:int|None=None,
                   tabular_header_names:list[str]|None=None,
                   tabular_encoding:str|None=None,
                   debug:int=0)->DataTable:   
        '''
        Load a table.

        Assumptions:
        - input_columns and input_column_file_name are not simultaneously set
        - output_columns and output_column_file_name are not simultaneously set

        :return: is a tuple of the form (ins, outs, weights, tags, groups, stratify).  All are
           numpy arrays, except tags is a dict with numpy array values
        '''

        # TODO: assume that file_name is absolute path if it is needed
        if dataset_path is None:
            file_path = file_name
        else:
            # Fix path construction for any OS
            file_path = '%s/%s'%(dataset_path, file_name)

        # Load the dataframe
        df = SuperDataSet.load_tabular_file(file_path,
                                            col_range=tabular_column_range,
                                            col_list=tabular_column_list,
                                            skiprows=tabular_header_row,
                                            header_names=tabular_header_names,
                                            sheet_name=tabular_xlsx_sheet_name,
                                            encoding=tabular_encoding)

        SuperDataSet._translate_categorical_variables(df, categorical_translation)
                    
        ##
        ins = None
        outs = None
        weights = None
        groups = None
        tags = None
        stratify = None

        #output_mapping = None
        
        if input_columns is not None and len(input_columns) > 0:
            # Features are specified by input_columns

            # Check that all of the input columns are in the table
            diff = set(input_columns) - set(df.columns)
            
            if len(diff) > 0:
                handle_error("Columns %s not in file %s"%(str(diff), file_name), verbose_level)

            # Extract their values
            ins = df[input_columns].values
        else:
            if input_column_file_name is not None:
                # Alternative path: a file name has been specified for inputs

                # Check to make sure that the column exists
                if input_column_file_name in df.columns:
                    # It does: load the specified set of files
                    if input_column_file_type == 'image':
                        ins = SuperDataSet.load_image_set_np(dataset_indirect_path, df[input_column_file_name].values)
                    elif input_column_file_type == 'npy':
                        ins = SuperDataSet.load_npy_set_np(dataset_indirect_path, df[input_column_file_name].values)
                    elif input_column_file_type == 'xarray':
                        # One NetCDF/HDF5 file per row (one example per file), like images in core50
                        ins = SuperDataSet.load_xarray_set_np(dataset_indirect_path, df[input_column_file_name].values,
                                                              variables=input_column_file_variables,
                                                              engine=getattr(self.args, 'xarray_engine', None),
                                                              verbose=verbose_level)
                    elif input_column_file_type == 'plugin':
                        ins = self.load_plugin_set_np(dataset_indirect_path, df[input_column_file_name].values,
                                                      variables=input_column_file_variables)
                    else:
                        handle_error('Data inputs file type %s is unknown'%input_column_file_type, verbose_level)
                else:
                    # Column is missing
                    handle_error("Column %s not in table %s"%(input_column_file_name, file_name), verbose_level)

        # Input feature translation from categorical to float
        #  NOTE: we assume that the columns being translated are not in input_columns
        if categorical_feature_translation is not None:
            vecs = []
            # Loop over each translation rule
            for col, d in categorical_feature_translation:
                print_debug("Categorical feature translation: %s: %s"%(col,str(d)), 4, debug)

                # Check if there are any keys that are missing and raise an error
                #  (i.e., are their any values in the column that are not keys in the translation table)
                missing = set(df[col].astype(str)) - set(d.keys())
                if missing:
                    handle_error(f"data_columns_categorical_to_float_direct: missing key/s ({missing}) from column {col}",
                                     verbose_level)

                # Translate the values
                vec = df[col].map(lambda x: d.get(str(x))).values
                
                # Save the vector
                vecs.append(vec)

            # Translate list of vectors into examples x rules matrix
            mat = np.vstack(vecs).T
            ins = np.concatenate([ins, mat], axis=1)
            
        

        #######
        # Outputs
        if output_columns is not None and len(output_columns) > 0:
            # Columns have been specified explicitly

            # Interpret as ints or floats
            print_debug("Table dataframe columns: %s"%(df.columns), 4, debug)

            # Check that the output columns are all in the table
            diff = set(output_columns) - set(df.columns)
            if len(diff) > 0:
                handle_error("Columns %s not in %s"%(str(diff), file_name), verbose_level)
            
            outs = df[output_columns].values

        else:
            if output_column_file_name is not None:
                # Alternative path: the a file name has been specified for outputs

                # Check to make sure that the column exists
                if output_column_file_name in df.columns:
                    # It does: load the specified set of files
                    if output_column_file_type == 'image':
                        outs = SuperDataSet.load_image_set_np(dataset_indirect_path, df[output_column_file_name].values)
                    elif output_column_file_type == 'npy':
                        outs = SuperDataSet.load_npy_set_np(dataset_indirect_path, df[output_column_file_name].values)
                    elif output_column_file_type == 'xarray':
                        # One NetCDF/HDF5 file per row holds this example's target(s)
                        outs = SuperDataSet.load_xarray_set_np(dataset_indirect_path, df[output_column_file_name].values,
                                                               variables=output_column_file_variables,
                                                               engine=getattr(self.args, 'xarray_engine', None),
                                                               verbose=verbose_level)
                    elif output_column_file_type == 'plugin':
                        outs = self.load_plugin_set_np(dataset_indirect_path, df[output_column_file_name].values,
                                                       variables=output_column_file_variables)
                    else:
                        handle_error('Data outputs file type %s is unknown'%output_column_file_type, verbose_level)
                else:
                    # Column is missing
                    handle_error("Column %s not in table %s"%(output_column_file_name, file_name), verbose_level)

        ####
        # Some datasets will have weights associated with each example
        if data_weights is not None:
            # Check that the column exists
            if not data_weights in df.columns:
                handle_error("Column %s not in %s"%(data_weights, file_name), verbose_level)

            # Get the data
            weights = df[data_weights].values

        ####
        # In some cases, we will use a plugin to load ins/outs/weights from a set of files
        if generic_column_file_name is not None:
            if generic_column_file_type == 'plugin':
                if (ins is None) and (outs is None) and (weights is None):
                    ins, outs, weights = self.load_generic_plugin_set_np(dataset_indirect_path, df[generic_column_file_name].values)
                else:
                    handle_error("Load_table: cannot have tabular inputs/outputs/weights and also specify a dat_generic_file_type", 
                                verbose_level)
            else:
                handle_error("Invalid data_generic_file_type (%s)"%generic_column_file_type, 
                                verbose_level)

        ####

        # Dataset groups
        if data_groups is not None:
            # Check that the column exists
            if not data_groups in df.columns:
                handle_error("Column %s not in %s"%(data_weights, file_name), verbose_level)

            # Get the data
            groups = df[data_groups].values

        # Dataset tags
        if data_tags is not None:
            # Check that the tag columns are all in the table
            diff = set(data_tags) - set(df.columns)
            if len(diff) > 0:
                handle_error("Data tag columns %s not in %s"%(str(diff), file_name), verbose_level)

            # Create a dict: one key per data tag; associate each key with the corresponding table column values
            tags = {c:df[c].values for c in data_tags}
            
        # Stratification column
        if data_stratify is not None:
            # Check that this column exists in the table
            if not data_stratify in df.columns:
                handle_error("Data stratify column %s not in %s"%(data_stratify, file_name), verbose_level)

            # Extract the values
            stratify = df[data_stratify].values


        return ins, outs, weights, tags, groups, stratify

    def load_table_indirect_set(self)->list[DataTable]:
        '''
        Load a set of indirect tabular files.

        :return: List of tuples of the form (ins, outs, weights, tags, groups, stratify)

        Checks: input_columns must be exactly one
            categorical_feature_translation is None

        '''
        # Allow only one input column
        if len(self.args.data_inputs) != 1:
            handle_error('Tabular-indirect file: can only have one input column', self.args.verbose)

        # Input feature translation does not make sense with only a single input that contains a file
        if not self.categorical_feature_translation is None:
            handle_error('Tabular-indirect file: categorical_feature_translation is not supported', self.args.verbose)

        # Return value (accumulated)
        data = []

        # List of file name, sheet name pairs (Sheet name is None if not specified)
        file_list = zip(self.args.data_files,
                        self.data_xlsx_sheet_names if self.data_xlsx_sheet_names is not None else [None]*len(self.args.data_files))
        
        for f, sn in file_list:
            data_single = self.load_table_indirect_images(self.args.dataset_directory,
                                                          self.args.dataset_indirect_directory,
                                                                    f,
                                                                    self.args.data_inputs,
                                                                    self.args.data_outputs,
                                                                    data_weights=self.args.data_weights,
                                                                    data_groups=self.args.data_groups,
                                                                    data_tags=self.args.data_tag_examples,
                                                                    data_stratify=self.args.data_stratify,
                                                                    #categorical_translation=self.categorical_translation,
                                                                    #categorical_feature_translation=self.categorical_feature_translation,
                                                                    verbose_level=self.args.verbose,
                                                                    tabular_column_range=self.args.tabular_column_range,
                                                                    tabular_column_list=self.args.tabular_column_list,
                                                                    tabular_sheet_name=sn,
                                                                    tabular_header_row=self.args.tabular_header_row,
                                                                    tabular_encoding=self.args.tabular_encoding,
                                                                    debug=self.args.debug)
            
            data.append(data_single)

        # Return the full set of files
        return(data)
    
        # Right now, can only have one tabular file
        #assert len(self.args.data_files) == 1, "Only support loading single tabular-indirect files"
        #if len(self.args.data_files) != 1:
        #    handle_error('Zero2Neuro only supports loading of a single tabular-indirect file', self.args.verbose)

        #ins, outs, output_mapping = self.load_table_indirect_images(self.args.dataset_directory,
        #                                                            self.args.data_file,
        #                                                            self.args.data_inputs,
        #                                                            self.args.data_outputs,
        #                                                            data_weights=self.args.data_weights,
        #                                                            data_tags=self.args.data_tag_examples,
        #                                                            data_stratify=self.args.data_stratify,
        #                                                            categorical_translation=self.categorical_translation,
        #
        #                                                             categorical_feature_translation=self.categorical_feature_translation,
        #                                                            verbose_level=self.args.verbose,
        #                                                            tabular_column_range=self.args.tabular_column_range,
        #                                                            tabular_column_list=self.args.tabular_column_list,
        #                                                            tabular_sheet_name=self.args.tabular_xlsx_sheet_name,
        #                                                            tabular_header_row=self.args.tabular_header_row,
        #                                                            tabular_encoding=self.args.tabular_encoding,
        #                                                            debug=self.args.debug)
        #self.output_mapping = output_mapping
        #return [(ins, outs, None, None, None, None)] # TODO: add sample weights, group, tags

        
    @staticmethod
    def load_table_indirect_images(dataset_path:str,
                                   dataset_indirect_path:str,
                                   file_name:str,
                                   input_columns:list[str],
                                   output_columns:list[str]|None,
                                   data_weights:str|None=None,
                                   data_groups:str|None=None,
                                   data_tags:list[str]|None=None,
                                   data_stratify:str|None=None,
                                   #categorical_translation:list[tuple[str, dict]]=None,
                                   #categorical_feature_translation:list[tuple[str, dict]]=None,
                                   verbose_level:int=0,
                                   tabular_column_range:list[int]|None=None,
                                   tabular_column_list:list[int]|None=None,
                                   tabular_header_row:int|None=None,
                                   tabular_sheet_name:str|None=None,
                                   tabular_header_names:list[str]|None=None,
                                   tabular_encoding:str|None=None,
                                   debug:int=0)->DataTable:
        '''
        Load a table and interpret the input column as containing an image file name.
        Load each of these images as part of the inputs.

        :return: a numpy dataset of the form (ins, outs, weights, tags, groups, stratify)

        NOTE: this is deprecated (now covered by load_table)

        '''

        # TODO: assume that file_name is absolute path if it is needed
        if dataset_path is None:
            file_path = file_name
        else:
            # Fix path construction for any OS
            file_path = '%s/%s'%(dataset_path, file_name)
        

        # Load the table
        df = SuperDataSet.load_tabular_file(file_path,
                                            col_range=tabular_column_range,
                                            col_list=tabular_column_list,
                                            skiprows=tabular_header_row,
                                            sheet_name=tabular_sheet_name,
                                            header_names=tabular_header_names,
                                            encoding=tabular_encoding)
        
        # TODO: do we need this?
        # Default values
        outs = None
        weights = None
        groups = None
        tags = None
        stratify = None

        #        output_mapping = None
        
        #   if len(input_columns) > 0:
        #    assert len(input_columns) == 1, "Dataset only supports a single input column containing file names"
            
        ins = SuperDataSet.load_image_set_np(dataset_indirect_path, df[input_columns].values[:,0])

        #if len(output_columns) > 0:
        #    assert len(output_columns) == 1, "Dataset only supports a single output column"
            
        #    if output_sparse_categorical:
        #        # Interpret the column as sparse categorical
        #        categories = df[output_columns[0]].astype(pd.CategoricalDtype()).cat
        #        output_mapping = dict(enumerate(categories.categories))
        #        outs = categories.codes.astype(pd.SparseDtype("int", fill_value=-1)).values
                
        #    else:
        #        # Interpret as ints or floats
        #        outs = df[output_columns].values

        #######
        # Outputs
        if output_columns is not None and len(output_columns) > 0:
            # Interpret as ints or floats
            print_debug("Table dataframe columns: %s"%(df.columns), 4, debug)

            # Check that the output columns are all in the table
            diff = set(output_columns) - set(df.columns)
            if len(diff) > 0:
                handle_error("Columns %s not in %s"%(str(diff), file_name), verbose_level)
            
            outs = df[output_columns].values

        # Some datasets will have weights associated with each example
        if data_weights is not None:
            # Check that the column exists
            if not data_weights in df.columns:
                handle_error("Column %s not in %s"%(data_weights, file_name), verbose_level)

            # Get the data
            weights = df[data_weights].values

        # Dataset groups
        if data_groups is not None:
            # Check that the column exists
            if not data_groups in df.columns:
                handle_error("Column %s not in %s"%(data_weights, file_name), verbose_level)

            # Get the data
            groups = df[data_groups].values

        # Dataset tags
        if data_tags is not None:
            # Check that the tag columns are all in the table
            diff = set(data_tags) - set(df.columns)
            if len(diff) > 0:
                handle_error("Data tag columns %s not in %s"%(str(diff), file_name), verbose_level)

            # Create a dict: one key per data tag; associate each key with the corresponding table column values
            tags = {c:df[c].values for c in data_tags}
            
        # Stratification column
        if data_stratify is not None:
            # Check that this column exists in the table
            if not data_stratify in df.columns:
                handle_error("Data stratify column %s not in %s"%(data_stratify, file_name), verbose_level)

            # Extract the values
            stratify = df[data_stratify].values

        # Return all tables as a 6=tuple
        return ins, outs, weights, tags, groups, stratify


    def load_tf_set(self)->list[tf.data.Dataset]:
        # TODO: check to make sure it exists.
        tf_datasets = []
        for datafile in self.args.data_files:
            if self.args.dataset_directory is not None:
                datafile = os.path.join(self.args.dataset_directory, datafile)
            tf_datasets.append(tf.data.Dataset.load(datafile))
        
        return tf_datasets

    def load_via_plugin(self)->list[DataTable]:
        '''
        Delegate data loading to a plugin registered with role='dataloader'.

        Called when --data_format=plugin.  The plugin is responsible for opening
        the file(s), extracting the variables named in --data_inputs / --data_outputs /
        --data_weights / --data_groups / --data_tag_examples / --data_stratify, and returning them as numpy arrays.

        The plugin must return a dict containing the keys:
            data -- list of (ins, outs, weights, tags, groups, stratify) tuples, one per file
            OR fallback:
            ins     -- numpy array of inputs   (required)
            outs    -- numpy array of outputs  (or None)
            weights -- numpy array of weights  (or None)
            tags    -- dict of numpy arrays    (or None)
            groups  -- numpy array of groups   (or None)
            stratify-- numpy array of stratify (or None)

        :return: list of (ins, outs, weights, tags, groups, stratify) tuples
        '''
        if self.plugin_manager is None:
            handle_error(
                "data_format='plugin' requires a plugin with role='dataloader'.\n"
                "Add a dataloader plugin to --plugin_list (e.g. netcdf_loader-dataloader).",
                self.args.verbose
            )

        print_debug(f"load_via_plugin: delegating to plugin", 1, self.args.debug)

        result = self.plugin_manager.apply_plugins(
            'dataloader',
            debug_level=self.args.debug,
            args=self.args,
            dataset_directory=self.args.dataset_directory,
            # Pass parsed categorical rules so dataloader plugins can map string labels too
            categorical_translation=self.categorical_translation,
        )

        data = result.get('data')

        # Fallback for older plugins
        if data is None:
            ins     = result.get('ins')
            outs    = result.get('outs')
            weights = result.get('weights')
            tags    = result.get('tags')
            groups  = result.get('groups')
            stratify = result.get('stratify')

            if ins is None:
                handle_error(
                    "dataloader plugin returned no 'data' list or 'ins' array.\n"
                    "The plugin must set 'data' in its return dict.",
                    self.args.verbose
                )

            data = [(ins, outs, weights, tags, groups, stratify)]

        return data

    @staticmethod
    def _calculate_fold_indices_for_rotation(n_train_folds:int, nfolds:int, rotation:int, data_split:str,
                         verbose:int=0, debug:int=0, n_validation_folds:int=1)->tuple[np.ndarray, np.ndarray, int]:
        '''
        Given numbers of training, validation, and total folds; and rotation and splitting method,
        compute the list of folds for the training, validation, and testing data sets
        
        :param n_train_folds: Number of training folds
        :param nfolds: Total number of folds
        :param rotation: Cross-validation rotation
        :param data_split: Type of split (holistic-cross-validation, or hold-out-cross-validation)
        :param debug: Debug level  
        :param verbose: Verbosity level
        :param n_validation_folds: Number of validation folds

        :return: Tuple of [training fold list], [validation fold list], testing fold
        
        '''
        if nfolds < 3:
            handle_error('Cross-valication requires at least 3 folds of data.',
                         verbose)

        # TODO: Look at how rotations are handled (Should be rotations - 1 for this)
        if(data_split == 'hold-out-cross-validation'): 
            # Hold-out cross-validation
            # Use last fold for testing always
            # Rotate through folds 0 ... N-1 for training and validation
            
            # Error check for hold out
            if (rotation >= nfolds-1) or (rotation < 0):
                # Make error message and pass that along with debug level to the handle_error function.
                message = 'Rotation can be a maximum of {}; it cannot be {}'.format(nfolds - 2, rotation)
                handle_error(message, verbose)

            trainfolds = ((np.arange(n_train_folds) + rotation) % (nfolds - 1))

            # Validation rotates
            # valfold = (nfolds - 2 + rotation) % (nfolds - 1)
            valfolds = (np.arange(n_validation_folds) + nfolds - 1 - n_validation_folds +rotation) % (nfolds-1)

            # Fixed test
            testfold = nfolds - 1

        else:
            # Holistic cross-validation
            #print("- NFOLDS=%d; NTRAIN=%d; ROTATION=%d"%(nfolds, n_train_folds,rotation))
                
            if (rotation >= nfolds) or (rotation < 0):
                # Make error message and pass that along with debug level to the handle_error function.
                message = 'Rotation can be a maximum of {} cannot be {}'.format(nfolds - 1, rotation)
                handle_error(message, verbose)
                
            trainfolds = (np.arange(n_train_folds)+rotation) % nfolds
            #valfold = (nfolds - 2 + rotation) % nfolds
            valfolds = (np.arange(n_validation_folds) + nfolds - 1 - n_validation_folds +rotation) % nfolds
            testfold = (nfolds - 1 + rotation) % nfolds

        print_debug("TRAINING FOLDS: " + str(trainfolds), 2, debug)
        print_debug("VALIDATION FOLDS: " + str(valfolds), 2, debug)
        print_debug("TESTING FOLD: %d"%testfold, 2, debug)
        return trainfolds, valfolds, testfold

    # method takes in a fold index, number of folds, and total number of variables in data
    @staticmethod
    def calculate_indices(fold_i:int, nfolds:int, n:int)->np.ndarray:
        splices = n // nfolds # Calculates how much data one fold should use

        # Where to start, i.e a dataset of 10 folds with 100 values and 10 splices per fold the eigth fold would have 
        # 10 splices * 8 fold index = starting value of 80
        start_idx = splices * fold_i 
        # Continuing on that example thie would be 80 + 10, so the data for this fold would end at 90.
        end_idx_exclusive = start_idx + splices

        # If it is the last fold go ahead and set end index at the end of dataset
        if(fold_i == nfolds - 1):
            end_idx_exclusive = n
        return np.arange(start_idx, end_idx_exclusive)

    @staticmethod
    def get_normalization_divisor(dtype:np.dtype)->int|float:
        '''
        From chatgpt
        '''
        if np.issubdtype(dtype, np.integer):
            return np.iinfo(dtype).max
        elif np.issubdtype(dtype, np.floating):
            return 1.0  # already normalized or leave as-is
        else:
            raise TypeError(f"Unsupported dtype: {dtype}")
    
    @staticmethod
    def load_image_np(base_dir:str, fname:str, channels:str="RGB")->np.ndarray:

        # Construct the full path
        # TODO: generalize this implementation
        path = f'{base_dir}/{fname}'

        # Load image and convert to np
        image = Image.open(path).convert(channels)
        arr = np.array(image)

        # Normalize to 0 ... 1
        divisor = SuperDataSet.get_normalization_divisor(arr.dtype)
        arr = arr.astype(np.float32) / divisor

        
        return arr

    @staticmethod
    def load_image_set_np(base_dir:str, fnames:list[str], channels:str="RGB")->np.ndarray:
        '''
        Load a set of images.  We assume that all images are the same size

        :param base_dir: Base directory from which the file names are relative to
        :param fnames: List of file names
        :param channels: List of expected channels for the files
        :return: Numpy array, N x rows x cols x channels
        
        '''
        images = [SuperDataSet.load_image_np(base_dir, f, channels) for f in fnames]
        # TODO: validate that all images are the same size
        return np.stack(images, axis = 0)

    @staticmethod
    def load_npy_set_np(base_dir:str, fnames:list[str])->np.ndarray:
        '''
        Load a set of npy files.  We assume that all objects are the same size

        :param base_dir: Base directory from which the file names are relative to
        :param fnames: List of file names
        :return: Numpy array, N x rows x cols x channels
        
        '''
        dat = [SuperDataSet.load_npy_np(base_dir, f) for f in fnames]

        return np.stack(dat, axis = 0)

    @staticmethod
    def load_npy_np(base_dir:str, fname:str)->np.ndarray:
        '''
        Load a single npy file
        '''

        # Construct the full path
        # TODO: generalize this implementation
        path = f'{base_dir}/{fname}'

        # TODO: we are assuming that the loaded object is a numpy array (a good assumption), but
        #   we could have any python object.
        return np.load(path)

    @staticmethod
    def _stack_sample_arrays(dat:list[np.ndarray], fnames:list[str], label:str, verbose:int=0)->np.ndarray:
        '''
        Validate that every per-row sample array shares the same shape, then stack
        along axis 0 to produce (N_samples, ...). Shared by xarray and plugin loaders.
        '''
        shapes = {a.shape for a in dat}
        if len(shapes) > 1:
            bad = [(f, a.shape) for f, a in zip(fnames, dat) if a.shape != dat[0].shape][:5]
            handle_error("%s: per-row files have different shapes; expected %s, got (first few): %s"
                         %(label, str(dat[0].shape), str(bad)), verbose)

        return np.stack(dat, axis=0)

    @staticmethod
    def load_xarray_set_np(base_dir:str, fnames:list[str], variables:list[str]|None=None,
                           engine:str|None=None, verbose:int=0)->np.ndarray:
        '''
        Load a set of xarray-readable files (one example per file), e.g. a table whose
        'File' column lists NetCDF files the same way core50 lists image files.

        :param base_dir: Base directory from which the file names are relative to (--dataset_indirect_directory)
        :param fnames: List of file names (one per table row)
        :param variables: Variables to read from every file (None = all data variables, in file order)
        :param engine: xarray backend engine (None = let xarray choose)
        :param verbose: Verbosity level for error reporting
        :return: Numpy array, N x <variable shape> x C   (C = number of variables)
        '''
        dat = [SuperDataSet.load_xarray_np(base_dir, f, variables, engine, verbose) for f in fnames]
        return SuperDataSet._stack_sample_arrays(dat, fnames, 'xarray', verbose)

    @staticmethod
    def load_xarray_np(base_dir:str, fname:str, variables:list[str]|None=None,
                       engine:str|None=None, verbose:int=0)->np.ndarray:
        '''
        Load a single xarray-readable file that holds exactly one example.

        Each selected variable becomes one channel (trailing axis), e.g. two variables
        on an 8x8 grid -> array of shape (8, 8, 2), just like an RGB image is (rows, cols, 3).
        '''
        # Lazy import: xarray is only a requirement when this file type is actually used
        import xarray as xr

        path = fname if base_dir is None else os.path.join(base_dir, fname)
        if not os.path.exists(path):
            handle_error("xarray: file not found: %s"%path, verbose)

        # Context manager closes the file; .values materializes the data before closing
        with xr.open_dataset(path, engine=engine) as ds:
            names = list(ds.data_vars) if variables is None else list(variables)
            missing = set(names) - set(ds.variables)
            if len(missing) > 0:
                handle_error("xarray: variables %s are missing from %s"%(str(missing), path), verbose)

            arrays = [ds[n].values for n in names]

        # All variables of one example must share a shape to be stacked as channels
        if len({a.shape for a in arrays}) > 1:
            handle_error("xarray: variables in %s have different shapes %s"
                         %(path, str({n: a.shape for n, a in zip(names, arrays)})), verbose)

        return np.stack(arrays, axis=-1)

    def load_plugin_set_np(self, base_dir:str, fnames:list[str], variables:list[str]|None=None)->np.ndarray:
        '''
        Load a set of files with a plugin.  We assume that all objects are the same size

        :param base_dir: Base directory from which the file names are relative to
        :param fnames: List of file names
        :param variables: Optional variable list passed through to plugins that read named fields
        :return: Numpy array, N x ...
        
        '''
        dat = [self.load_plugin_np(base_dir, f, variables=variables) for f in fnames]
        return SuperDataSet._stack_sample_arrays(dat, fnames, 'plugin', self.args.verbose)

    def load_plugin_np(self, base_dir:str, fname:str, variables:list[str]|None=None)->np.ndarray:
        '''
        Load a single file using a plugin registered with role='nd_array_loader'.
        '''
        if self.plugin_manager is None:
            handle_error(
                "input/output_column_file_type='plugin' requires that the plugin manager is configured.\n",
                self.args.verbose
            )

        print_debug(f"load_plugin_np: delegating '{fname}' to nd_array_loader plugin", 2, self.args.debug)

        result = self.plugin_manager.apply_plugins(
            'nd_array_loader',
            debug_level=self.args.debug,
            args=self.args,
            dataset_directory=base_dir if base_dir is not None else self.args.dataset_directory,
            file_name=fname,
            variables=variables,
        )

        data = result.get('data')
        if data is None:
            handle_error(
                f"nd_array_loader plugin returned no 'data' for '{fname}'. "
                "Add a plugin with role='nd_array_loader' to --plugin_list "
                "(for NetCDF/HDF5 files, use the built-in --data_inputs_file_type=xarray instead).",
                self.args.verbose,
            )

        return data

    def load_generic_plugin_set_np(self, base_dir:str, fnames:list[str])->tuple[np.ndarray|None, np.ndarray|None, np.ndarray|None]:
        '''
        Load a set of files with a plugin; each file potentially contains ins, outs, weights.  
        We assume that all of these objects are the same size

        :param base_dir: Base directory from which the file names are relative to
        :param fnames: List of file names
        :return: Numpy array, N x ...
        
        '''
        # Load the data from the individual files
        dat = [self.load_generic_plugin_np(base_dir, f) for f in fnames]

        # Extract separate ins, outs, weights
        ins = [d[0] for d in dat]
        outs = [d[1] for d in dat]
        weights = [d[2] for d in dat]

        # Individual elements are either numpy arrays or None
        if ins[0] is None:
            ins = None
        else:
            ins = np.stack(ins, axis=0)

        # Outs
        if outs[0] is None:
            outs = None
        else:
            outs = np.stack(outs, axis=0)

        # Weights
        if weights[0] is None:
            weights = None
        else:
            weights = np.stack(weights, axis=0)

        return ins, outs, weights

    def load_generic_plugin_np(self, base_dir:str, fname:str)->tuple[np.ndarray|None, np.ndarray|None, np.ndarray|None]:
        '''
        Load a single file using a plugin.  
        This single file will provide ins, outs, and weights.  Each is either 
            a numpy array or None

        :param base_dir: Base directory from which the file names are relative to
        :param fnames: List of file names
        :return: Numpy array, N x ...
        '''
        if self.plugin_manager is None:
            # TODO: is this the right check and error message?
            handle_error(
                "generic_file_type='plugin' requires that the plugin manager is configured.\n",
                self.args.verbose
            )

        print_debug(f"load_plugin_np: delegating to plugin", 1, self.args.debug)

        # Call the plug-in
        result = self.plugin_manager.apply_plugins(
            'ins_outs_weights_loader',
            debug_level=self.args.debug,
            args=self.args,
            dataset_directory=base_dir if base_dir is not None else self.args.dataset_directory,
            file_name=fname,
        )

        ins = result.get('ins')
        outs = result.get('outs', None)
        weights = result.get('weights', None)

        return ins, outs, weights
