#!/bin/bash

# --data_representation=dict: all fold splits and data set types with a
# multi-input / multi-output model, plus expected-failure cases
# (see tests/dict_test/README.md)

set -euo pipefail

export ZERO2NEURO_PATH=$NEURO_REPOSITORY_PATH/zero2neuro/src

cd ../tests/dict_test

# Runs all cases; exits nonzero if any fails.  Output goes to stderr so that pytest shows it on failure
PYTHON=python ./run_tests.sh 1>&2
