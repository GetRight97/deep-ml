import torch
import torch.nn as nn


def dropout_demo():
    """Demonstrate Dropout behavior in eval vs train mode.

    Returns:
        tuple: (eval_output, train_nonzero_count)
            eval_output: result of Dropout(ones) in eval mode (identity)
            train_nonzero_count: int count of nonzero elements after Dropout in train mode
    """
    # TODO: seed, ones(10), Dropout(0.5), eval output, train nonzero count
    seed = torch.manual_seed(0)
    x = torch.ones(10)
    drop = nn.Dropout(p=0.5)
    drop.eval()
    out_eval = drop(x)
    drop.train()
    out_train = drop(x)
    non_zero_count = 0
    for elem in out_train:
        if elem > 0:
           non_zero_count+=1
    return (out_eval, int(non_zero_count))












