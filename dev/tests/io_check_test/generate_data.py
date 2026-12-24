'''
Generate data for testing the data/model compatibility checks with the
numpy and tf-dataset representations.

Pickle files io0.pkl, io1.pkl, io2.pkl (training, validation, testing; 100 examples each),
each a dict of numpy arrays:
  x:        (N, 4)  input
  y_reg:    (N, 1)  regression target
  y_flat:   (N,)    same target with no feature dimension
  y_class:  (N,)    class index in 0..2 (sparse labels)
  y2:       (N, 2)  two-column target

Saved tf-datasets (also 3 files each: training, validation, testing):
  tf_dict0..2.ds:   elements ({'a': (3,), 'b': (2,)}, {'y1': (1,), 'y2': (2,)})
  tf_tuple0..2.ds:  elements ((a (3,), b (2,)), (y1 (1,), y2 (2,)))
'''

import os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')

import pickle
import shutil
import numpy as np
import tensorflow as tf

# Examples per file
N = 100

# Fixed seed: the same data every run
rng = np.random.default_rng(7)

for i in range(3):
    ##### Pickle files (one input array)
    x = rng.uniform(-1, 1, size=(N, 4)).astype(np.float32)
    # Target: sum of the inputs
    s = x.sum(axis=1)
    d = {
        'x': x,
        'y_reg': s[:, np.newaxis].astype(np.float32),
        'y_flat': s.astype(np.float32),
        # Three classes by thresholding the sum
        'y_class': np.digitize(s, [-0.5, 0.5]).astype(np.int32),
        'y2': np.stack([x[:, 0] * x[:, 1], x[:, 2] - x[:, 3]], axis=1).astype(np.float32),
    }
    with open('io%d.pkl'%i, 'wb') as fp:
        pickle.dump(d, fp)

    ##### tf-datasets (two inputs, two outputs)
    a = rng.uniform(-1, 1, size=(N, 3)).astype(np.float32)
    b = rng.uniform(-1, 1, size=(N, 2)).astype(np.float32)
    y1 = (a.sum(axis=1) + b[:, 0])[:, np.newaxis].astype(np.float32)
    y2 = np.stack([a[:, 0] * b[:, 1], a[:, 1] - b[:, 0]], axis=1).astype(np.float32)

    # Same data saved with dict elements and with tuple elements
    for name, element in [('tf_dict', ({'a': a, 'b': b}, {'y1': y1, 'y2': y2})),
                          ('tf_tuple', ((a, b), (y1, y2)))]:
        path = '%s%d.ds'%(name, i)
        # Dataset.save() needs a fresh directory
        shutil.rmtree(path, ignore_errors=True)
        tf.data.Dataset.from_tensor_slices(element).save(path)

print('Wrote io0..2.pkl, tf_dict0..2.ds, tf_tuple0..2.ds')
