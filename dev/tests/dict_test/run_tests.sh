#!/bin/bash
#
# Tests for --data_representation=dict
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

# Run one training case and check its results file
#   $1: data config, $2: rotation, $3: expected number of examples (train+val+test)
run_case() {
    local config=$1 rotation=$2 n_expected=$3
    local name=$(grep -m1 -- '--experiment_name=' $config | cut -d= -f2)
    local label="${config%.txt}_R${rotation}"
    local log=logs/${label}.txt
    local results=$(printf "results/%s_R%02d_results.pkl" $name $rotation)

    echo "=== $label"
    rm -f $results
    $PYTHON $ZERO2NEURO_PATH/zero2neuro.py @network_config.txt @$config @experiment_config.txt \
            --data_rotation=$rotation -v > $log 2>&1
    local status=$?

    if [ $status -ne 0 ]; then
        fail "$label (exit status $status; see $log)"
    elif [ ! -f $results ]; then
        fail "$label (no results file; see $log)"
    elif $PYTHON check_results.py $results $n_expected; then
        pass "$label"
    else
        fail "$label"
    fi
}

# Run a case that must stop with a nonzero exit status and an error message
#   $1: label, $2: network config, $3: expected text in the output, remaining: extra arguments
run_error_case() {
    local label=$1 network=$2 expected=$3
    shift 3
    local log=logs/${label}.txt

    echo "=== $label"
    $PYTHON $ZERO2NEURO_PATH/zero2neuro.py @$network @data_identity_fixed.txt @experiment_config.txt \
            --experiment_name=$label "$@" -v > $log 2>&1
    local status=$?

    if [ $status -ne 0 ] && grep -q -- "$expected" $log && [ ! -f results/${label}_R00_results.pkl ]; then
        pass "$label"
    else
        fail "$label (expected '$expected'; see $log)"
    fi
}

#####
# Fold split / data set type combinations
run_case data_identity_fixed.txt 0 360
run_case data_group_by_file_holistic.txt 0 600
run_case data_group_by_file_holistic.txt 2 600
run_case data_group_by_example_holdout.txt 0 600
run_case data_group_by_example_holdout.txt 1 600
run_case data_random_holistic.txt 0 600
run_case data_random_holistic.txt 3 600
run_case data_random_stratify_fixed.txt 0 600

#####
# Expected failures
run_error_case dict_err_input_names network_config_bad_names.txt "do not match the model inputs"
run_error_case dict_err_output_shape network_config_bad_shapes.txt "outputs 'y2' has example shape"
run_error_case dict_err_format network_config.txt "requires --data_format=pickle" --data_format=tabular
run_error_case dict_err_missing_key network_config.txt "missing from pickle file" --data_inputs c

echo
echo "Passed: $N_PASS  Failed: $N_FAIL"
[ $N_FAIL -eq 0 ] || { echo "Failed:$FAILED"; exit 1; }
