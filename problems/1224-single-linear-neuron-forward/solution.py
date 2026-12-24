import torch
import torch.nn as nn
import numpy as np


def single_neuron_forward(x):
    X = np.array(x)
    b = 0.1
    w = np.array([[0.5, -0.2, 0.3]])

    Z = X @ w.T + b

    return Z.item()

