#!/bin/bash

# Data/model compatibility checks, --log_*_set logging, and xlsx reports for the
# numpy and tf-dataset representations (see tests/io_check_test/README.md)

set -euo pipefail

export ZERO2NEURO_PATH=$NEURO_REPOSITORY_PATH/zero2neuro/src

cd ../tests/io_check_test

# Runs all cases; exits nonzero if any fails.  Output goes to stderr so that pytest shows it on failure
PYTHON=python ./run_tests.sh 1>&2
