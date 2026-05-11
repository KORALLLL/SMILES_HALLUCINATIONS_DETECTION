from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

N_FOLDS = 5
RANDOM_STATE = 42


def split_data(
    y,
    df=None,
    test_size=0.15,
    val_size=0.15,
    random_state=RANDOM_STATE,
):
    y = np.asarray(y).astype(int)
    indices = np.arange(len(y))

    splits = []
    kfold = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=random_state)
    for train_idx, test_idx in kfold.split(indices, y):
        splits.append((
            np.asarray(train_idx, dtype=np.int64),
            None,
            np.asarray(test_idx, dtype=np.int64)))

    return splits
