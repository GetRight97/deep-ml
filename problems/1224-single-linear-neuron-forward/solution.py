import torch
import torch.nn as nn


def single_neuron_forward(x):
    """Forward pass of one fixed linear neuron.

    Args:
        x: torch.Tensor of shape (1, 3).

    Returns:
        Python float, the neuron output.
    """
   
    neuron = nn.Linear(3, 1)      # 1) аргумент вход 3 — количество входных признаков.
                                  # 2) аргумент выход 1 — количество нейронов на выходе слоя.
    with torch.no_grad():
        neuron.weight.copy_(torch.tensor([[0.5, -0.2, 0.3]]))
        neuron.bias.copy_(torch.tensor([0.1]))
    Z = neuron(x)
    return Z.item()

