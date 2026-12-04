"""Leak test for evaluate_holdout.py.

1. Run evaluate_holdout.py with leak_test = False (saves holdout_predictions.pkl)
2. Run evaluate_holdout.py with leak_test = True (random points in the held-out season,
   saves holdout_predictions_leak_test.pkl)
3. Run this script

The features are the same in both runs, only the points (targets) of the held-out season
differ. If no model uses a target of the held-out season, all predictions are identical.
"""
import pandas as pd
import numpy as np

normal_path = r"\\platon.uio.no\med-imb-u1\jorgels\fantasy\holdout_predictions.pkl"
leak_test_path = r"\\platon.uio.no\med-imb-u1\jorgels\fantasy\holdout_predictions_leak_test.pkl"

normal = pd.read_pickle(normal_path)
leak_test = pd.read_pickle(leak_test_path)

if len(normal) != len(leak_test) or not normal.index.equals(leak_test.index):
    raise ValueError('The two files do not contain the same rows. Run both with the same data and holdout_season')

changed = int((normal['total_points'].astype(float) != leak_test['total_points'].astype(float)).sum())
print('Points changed in', changed, 'of', len(normal), 'held-out rows')
if changed == 0:
    print('WARNING: no points were changed. Was the second run made with leak_test = True?')

leak = False
for col in ['local_const_predictions', 'local_predictions', 'element_predictions', 'all_predictions']:
    a = normal[col].astype(float).values
    b = leak_test[col].astype(float).values
    identical = np.array_equal(np.isnan(a), np.isnan(b)) and np.array_equal(a[~np.isnan(a)], b[~np.isnan(b)])
    print(f'{col:26s}', 'identical' if identical else 'DIFFERENT')
    leak = leak or not identical

if leak:
    print('\nLEAK: a prediction depends on the points of the held-out season (the first DIFFERENT level or one below it)')
else:
    print('\nNo leak: no prediction depends on the points of the held-out season')
