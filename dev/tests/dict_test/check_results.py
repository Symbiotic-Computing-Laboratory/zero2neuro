'''
Check a results pickle file produced with --data_representation=dict.

Usage:
  python check_results.py RESULTS_FILE N_EXPECTED

Checks:
  - training/validation/testing losses were recorded, including per-output losses
  - logged ins/outs/predictions are dicts with exactly the selected keys
    (the 'unused' key and the weights/groups/stratify keys are not given to the model)
  - prediction shapes match the output shapes
  - inputs and outputs are still aligned with the example tags (compared to dict_full.pkl)
  - training/validation/testing do not overlap, and together hold N_EXPECTED examples

Exits with a nonzero status if a check fails.
'''

import sys
import pickle
import numpy as np

# Keys given to the model (--data_inputs/--data_outputs in the data configs)
INPUTS = ['a', 'b']
OUTPUTS = ['y1', 'y2']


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


def main():
    '''
    Load the results file and the source data (dict_full.pkl), and run the checks
    described at the top of this file.

    Command line: RESULTS_FILE N_EXPECTED

    :return: None (exits with a nonzero status if a check fails)
    :rtype: None
    '''
    # Command line arguments
    fname = sys.argv[1]
    n_expected = int(sys.argv[2])

    with open(fname, 'rb') as fp:
        results = pickle.load(fp)

    # Source data: every example, indexed by its tag
    with open('dict_full.pkl', 'rb') as fp:
        source = pickle.load(fp)

    # Tags from all of the data sets (to check for overlaps and the total count)
    all_tags = []

    for s in ['training', 'validation', 'testing']:
        # Skip data sets that do not exist (the training set must)
        if s + '_loss' not in results:
            if s == 'training':
                fail('missing training_loss')
            continue

        # Per-output losses (from model.evaluate(..., return_dict=True))
        for k in OUTPUTS:
            if '%s_%s_loss'%(s, k) not in results:
                fail('missing %s_%s_loss'%(s, k))

        # Logged data for this set
        ins = results['ins_' + s]
        outs = results['outs_' + s]
        preds = results['predict_' + s]
        tags = results['tags_' + s]['tag']

        # Only the selected keys are given to the model (and logged)
        if not isinstance(ins, dict) or sorted(ins.keys()) != sorted(INPUTS):
            fail('%s inputs: expected dict with keys %s, got %s'%(s, INPUTS, getattr(ins, 'keys', lambda: type(ins))()))
        if not isinstance(outs, dict) or sorted(outs.keys()) != sorted(OUTPUTS):
            fail('%s outputs: expected dict with keys %s'%(s, OUTPUTS))
        if not isinstance(preds, dict) or sorted(preds.keys()) != sorted(OUTPUTS):
            fail('%s predictions: expected dict with keys %s'%(s, OUTPUTS))

        # Each prediction has the shape of its output
        for k in OUTPUTS:
            if preds[k].shape != outs[k].shape:
                fail('%s prediction %s shape %s != output shape %s'%(s, k, preds[k].shape, outs[k].shape))

        # Alignment: every row must match the source row with the same tag
        for k in INPUTS:
            if not np.array_equal(ins[k], source[k][tags]):
                fail('%s input %s is not aligned with tags'%(s, k))
        for k in OUTPUTS:
            if not np.array_equal(outs[k], source[k][tags]):
                fail('%s output %s is not aligned with tags'%(s, k))

        print('  %-10s n=%4d  loss=%.4f'%(s, len(tags), results[s + '_loss']))
        all_tags.append(tags)

    # The data sets must be disjoint and hold the expected number of examples
    all_tags = np.concatenate(all_tags)
    if len(np.unique(all_tags)) != len(all_tags):
        fail('training/validation/testing sets overlap')
    if len(all_tags) != n_expected:
        fail('expected %d total examples, got %d'%(n_expected, len(all_tags)))

    print('PASS: ' + fname)


if __name__ == '__main__':
    main()
