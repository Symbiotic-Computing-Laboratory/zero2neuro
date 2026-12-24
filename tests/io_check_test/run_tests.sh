#!/bin/bash
#
# Tests for the data/model compatibility checks (numpy and tf-dataset representations)
#
# Usage: ./run_tests.sh
#   Set PYTHON to choose the interpreter (default: python)
#   Set ZERO2NEURO_PATH to the zero2neuro src directory (default: ../../src)

PYTHON=${PYTHON:-python}
ZERO2NEURO_PATH=${ZERO2NEURO_PATH:-$(cd ../../src && pwd)}

mkdir -p results logs

$PYTHON generate_data.py || exit 1

N_PASS=0
N_FAIL=0
FAILED=""

pass() { echo "PASS: $1"; N_PASS=$((N_PASS+1)); }
fail() { echo "FAIL: $1"; N_FAIL=$((N_FAIL+1)); FAILED="$FAILED $1"; }

# A compatible case: must pass the check and train to completion
#   $1: label, $2: network config, $3: data config, remaining: extra arguments
expect_pass() {
    local label=$1 network=$2 data=$3
    shift 3
    local log=logs/${label}.txt

    rm -f results/${label}_results.pkl
    $PYTHON $ZERO2NEURO_PATH/zero2neuro.py @$network @$data @experiment.txt \
            --experiment_name=$label "$@" -v > $log 2>&1
    local status=$?

    if [ $status -ne 0 ]; then
        fail "$label (exit status $status; see $log)"
    elif [ ! -f results/${label}_results.pkl ]; then
        fail "$label (no results file; see $log)"
    else
        pass "$label"
    fi
}

# An incompatible case: must exit with a nonzero status and the expected message, before training
#   $1: label, $2: network config, $3: data config, $4: expected text, remaining: extra arguments
expect_error() {
    local label=$1 network=$2 data=$3 expected=$4
    shift 4
    local log=logs/${label}.txt

    rm -f results/${label}_results.pkl
    $PYTHON $ZERO2NEURO_PATH/zero2neuro.py @$network @$data @experiment.txt \
            --experiment_name=$label "$@" -v > $log 2>&1
    local status=$?

    if [ $status -ne 0 ] && grep -q -- "$expected" $log && [ ! -f results/${label}_results.pkl ]; then
        pass "$label"
    else
        fail "$label (expected nonzero exit and '$expected'; see $log)"
    fi
}

#####
# Single input array, with numpy and with tf-datasets converted from numpy
for rep in numpy tf; do
    data=data_${rep}.txt

    # Compatible
    expect_pass ${rep}_exact network_fc.txt $data --data_outputs y_reg
    expect_pass ${rep}_trailing_1 network_fc.txt $data --data_outputs y_flat
    expect_pass ${rep}_sparse_labels network_fc.txt $data --data_outputs y_class \
                --output_shape 3 --output_activation=softmax --loss=sparse_categorical_crossentropy
    expect_pass ${rep}_two_columns network_fc.txt $data --data_outputs y2 --output_shape 2

    # Incompatible
    expect_error ${rep}_err_input_size network_fc.txt $data \
                 "training inputs 'fcinput' has example shape (4,), but the model expects (5,)" \
                 --data_outputs y_reg --input_shape 5
    expect_error ${rep}_err_output_size network_fc.txt $data \
                 "training outputs 'fcoutput' has example shape (2,), but the model expects (3,)" \
                 --data_outputs y2 --output_shape 3
    expect_error ${rep}_err_input_count network_list.txt $data \
                 "data is a single array, but the model has 2 inputs" \
                 --data_outputs y_reg
done

#####
# Saved tf-datasets with dict and tuple elements
expect_pass tf_dict_by_name network_dict.txt data_tf_dict.txt
expect_pass tf_tuple_by_position network_list.txt data_tf_tuple.txt

expect_error tf_dict_err_names network_dict_bad_names.txt data_tf_dict.txt \
             "Data inputs do not match the model inputs"
expect_error tf_tuple_err_count network_fc.txt data_tf_tuple.txt \
             "data has 2 elements, but the model has 1 inputs" \
             --input_shape 3

#####
# Logging (--log_*_set) and xlsx reports
LOG_ALL="--log_training_set --log_validation_set --log_testing_set"
REPORT_ALL="--report --report_training --report_training_ins --report_validation --report_validation_ins --report_testing --report_testing_ins"

# A compatible case that also checks the logged data sets (and optionally the xlsx report)
#   $1: label, $2: kind for check_logs.py, $3: check the xlsx report (yes/no), remaining: as for expect_pass
expect_logs() {
    local label=$1 kind=$2 xlsx=$3
    shift 3
    local before=$N_FAIL
    rm -f results/${label}_report.xlsx
    expect_pass $label "$@"
    [ $N_FAIL -ne $before ] && return

    local xlsx_file=""
    [ $xlsx = yes ] && xlsx_file=results/${label}_report.xlsx
    if ! $PYTHON check_logs.py results/${label}_results.pkl $kind $xlsx_file; then
        N_PASS=$((N_PASS-1))
        fail "$label (logged data check)"
    fi
}

# Single arrays: numpy, and tf-dataset with shuffling (rows must stay aligned)
expect_logs numpy_logs_report array yes network_fc.txt data_numpy.txt --data_outputs y_reg $LOG_ALL $REPORT_ALL
expect_logs tf_logs_report array yes network_fc.txt data_tf.txt --data_outputs y_reg --data_tf_shuffle 100 \
            $LOG_ALL $REPORT_ALL

# Saved tf-datasets with dict and tuple elements
expect_logs tf_dict_logs dict no network_dict.txt data_tf_dict.txt $LOG_ALL
expect_logs tf_tuple_logs tuple no network_list.txt data_tf_tuple.txt $LOG_ALL

# xlsx reports need a single input and a single output
expect_error tf_dict_err_report network_dict.txt data_tf_dict.txt \
             "require a single input and a single output: the model has 2 inputs and 2 outputs" \
             --report --report_training
expect_error tf_tuple_err_report network_list.txt data_tf_tuple.txt \
             "require a single input and a single output: the model has 2 inputs and 2 outputs" \
             --report --report_testing

echo
echo "Passed: $N_PASS  Failed: $N_FAIL"
[ $N_FAIL -eq 0 ] || { echo "Failed:$FAILED"; exit 1; }
