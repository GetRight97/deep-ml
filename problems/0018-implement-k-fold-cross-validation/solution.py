from typing import List, Tuple
import numpy as np


def k_fold_cross_validation(
    n_samples: int, k: int = 5, shuffle: bool = True
) -> List[Tuple[List[int], List[int]]]:
    """
    Generate train/test index splits for k-fold cross-validation.
    """
    indexes = np.arange(n_samples)

    if shuffle:
        np.random.shuffle(indexes)

    folds = np.array_split(indexes, k)

    splits = []
    for i in range(k):
        test_indices = folds[i].tolist()
        train_indices = np.concatenate(folds[:i] + folds[i + 1 :]).tolist()
        splits.append((train_indices, test_indices))

    return splits

        
