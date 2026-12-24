'''
Check the logged data sets (--log_*_set) in a results pickle file, and optionally
an xlsx report, for the io_check_test cases.

Usage:
  python check_logs.py RESULTS_FILE KIND [XLSX_FILE]

  KIND: array  (single input x (N,4), single output y_reg = sum(x))
        dict   (inputs {a, b}, outputs {y1, y2})
        tuple  (inputs (a, b), outputs (y1, y2))

Checks, for each of training/validation/testing:
  - ins/outs/predict have the expected structure (array, dict, or tuple/list)
  - each data set has 100 examples, and the predictions have the outputs' shapes
  - the inputs and outputs are still aligned: y = sum(x) (array), y1 = sum(a) + b[:,0] (dict/tuple)
For an xlsx report: each sheet has 100 rows and y_reg equals the sum of the input columns.

Exits with a nonzero status if a check fails.
'''

import sys
import pickle
import numpy as np
import pandas as pd

# Examples per data set (see generate_data.py)
N = 100


def fail(msg):
    '''
    Report a failed check and exit with a nonzero status.

    :param msg: Description of the failure
    :type msg: str

    :return: Does not return
    :rtype: None
    '''
    print('FAIL: ' + msg)
    sys.exit(1)


def check_set(results:dict, s:str, kind:str):
    '''
    Check the logged inputs, outputs, and predictions for one data set.

    :param results: Contents of the results pickle file
    :type results: dict

    :param s: Data set: 'training', 'validation', or 'testing'
    :type s: str

    :param kind: Expected structure: 'array', 'dict', or 'tuple'
    :type kind: str

    :return: None (exits with a nonzero status if a check fails)
    :rtype: None
    '''
    # Logged data for this set
    ins = results['ins_' + s]
    outs = results['outs_' + s]
    preds = results['predict_' + s]

    if kind == 'array':
        # Single arrays with N rows
        for name, v in [('ins', ins), ('outs', outs), ('preds', preds)]:
            if not isinstance(v, np.ndarray) or v.shape[0] != N:
                fail('%s %s: expected an array with %d rows, got %s'%(s, name, N, type(v).__name__))
        if preds.shape != outs.shape:
            fail('%s: prediction shape %s != output shape %s'%(s, preds.shape, outs.shape))
        # Alignment: y_reg = sum(x) row by row
        if not np.allclose(outs[:, 0], ins.sum(axis=1), atol=1e-5):
            fail('%s: outputs are not aligned with inputs'%s)
        return

    if kind == 'dict':
        # Dicts with the expected keys
        for name, v, keys in [('ins', ins, ['a', 'b']), ('outs', outs, ['y1', 'y2']), ('preds', preds, ['y1', 'y2'])]:
            if not isinstance(v, dict) or sorted(v.keys()) != keys:
                fail('%s %s: expected a dict with keys %s, got %s'%(s, name, keys, type(v).__name__))
        # Pull out the arrays used in the remaining checks
        a, b, y1 = ins['a'], ins['b'], outs['y1']
        pairs = [(preds[k], outs[k]) for k in ['y1', 'y2']]
    else:
        # Tuples/lists of 2 arrays (inputs and outputs in model order)
        for name, v in [('ins', ins), ('outs', outs), ('preds', preds)]:
            if not isinstance(v, (tuple, list)) or len(v) != 2:
                fail('%s %s: expected a tuple/list of 2 arrays, got %s'%(s, name, type(v).__name__))
        # Pull out the arrays used in the remaining checks
        a, b, y1 = ins[0], ins[1], outs[0]
        pairs = list(zip(preds, outs))

    # Number of examples
    if a.shape[0] != N:
        fail('%s: expected %d examples, got %d'%(s, N, a.shape[0]))
    # Each prediction has the shape of its output
    for p, o in pairs:
        if p.shape != o.shape:
            fail('%s: prediction shape %s != output shape %s'%(s, p.shape, o.shape))
    # Alignment: y1 = sum(a) + b[:,0] row by row
    if not np.allclose(y1[:, 0], a.sum(axis=1) + b[:, 0], atol=1e-5):
        fail('%s: outputs are not aligned with inputs'%s)


def check_xlsx(fname:str):
    '''
    Check the training/validation/testing sheets of an xlsx report (single array case):
    each has N rows, the expected columns, and y_reg equal to the sum of the inputs.

    :param fname: xlsx report file name
    :type fname: str

    :return: None (exits with a nonzero status if a check fails)
    :rtype: None
    '''
    for sheet in ['Training Data', 'Validation Data', 'Testing Data']:
        df = pd.read_excel(fname, sheet_name=sheet)

        # One row per example
        if len(df) != N:
            fail('%s: expected %d rows, got %d'%(sheet, N, len(df)))
        # x has 4 columns but one name (--data_inputs x), so the inputs get generic names
        input_columns = ['Input_%d'%i for i in range(4)]
        for c in input_columns + ['y_reg', 'Prediction_0']:
            if c not in df.columns:
                fail('%s: missing column %s (columns: %s)'%(sheet, c, list(df.columns)))
        # Alignment: y_reg = sum of the input columns, row by row
        if not np.allclose(df['y_reg'], df[input_columns].sum(axis=1), atol=1e-4):
            fail('%s: rows are not aligned (y_reg != sum of inputs)'%sheet)


def main():
    '''
    Load the results file and check each data set, and the xlsx report if one is given.

    Command line: RESULTS_FILE KIND [XLSX_FILE]

    :return: None (exits with a nonzero status if a check fails)
    :rtype: None
    '''
    # Command line arguments
    fname, kind = sys.argv[1], sys.argv[2]
    with open(fname, 'rb') as fp:
        results = pickle.load(fp)

    # Logged data sets
    for s in ['training', 'validation', 'testing']:
        check_set(results, s, kind)

    # Optional xlsx report
    if len(sys.argv) > 3:
        check_xlsx(sys.argv[3])

    print('PASS: ' + fname)


if __name__ == '__main__':
    main()
