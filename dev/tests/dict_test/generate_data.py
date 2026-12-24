'''
Generate pickle data files for testing --data_representation=dict.

Each pickle file holds one dict of numpy arrays (all with the same number of rows):
  a:      (N, 3) model input
  b:      (N, 2) model input
  y1:     (N, 1) model output
  y2:     (N, 2) model output
  w:      (N,)   sample weights
  grp:    (N,)   per-example fold assignment (0..4) for group-by-example
  strat:  (N,)   stratification class (0/1) for random-stratify
  tag:    (N,)   unique example id (used by check_results.py to verify that
                 inputs/outputs/tags stay aligned when folds are built)
  unused: (N, 4) extra key that is kept in the dict but never given to the model

Files:
  dict_full.pkl:          all N=600 examples
  dict_part0..4.pkl:      five consecutive slices of 120 examples each
'''

import numpy as np
import pickle

# Total examples, and number of part files
N = 600
N_PARTS = 5

# Fixed seed: the same data every run
rng = np.random.default_rng(42)

# Inputs
a = rng.uniform(-1, 1, size=(N, 3)).astype(np.float32)
b = rng.uniform(-1, 1, size=(N, 2)).astype(np.float32)

# Outputs (functions of the inputs)
y1 = (a.sum(axis=1) + b[:, 0])[:, np.newaxis].astype(np.float32)
y2 = np.stack([a[:, 0] * b[:, 1], a[:, 1] - b[:, 0]], axis=1).astype(np.float32)

d = {
    'a': a,
    'b': b,
    'y1': y1,
    'y2': y2,
    'w': rng.uniform(0.5, 1.5, size=(N,)).astype(np.float32),
    # Fold 0..4, assigned round-robin
    'grp': np.arange(N) % 5,
    # Above/below the median of y1
    'strat': (y1[:, 0] > np.median(y1[:, 0])).astype(np.int32),
    'tag': np.arange(N),
    'unused': rng.normal(size=(N, 4)).astype(np.float32),
}

with open('dict_full.pkl', 'wb') as fp:
    pickle.dump(d, fp)

# Consecutive slices of the full data set
n_part = N // N_PARTS
for i in range(N_PARTS):
    part = {k: v[i*n_part:(i+1)*n_part] for k, v in d.items()}
    with open('dict_part%d.pkl'%i, 'wb') as fp:
        pickle.dump(part, fp)

print('Wrote dict_full.pkl and dict_part0..%d.pkl'%(N_PARTS-1))
