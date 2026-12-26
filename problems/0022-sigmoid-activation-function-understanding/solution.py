import numpy as np

def sigmoid(z: float) -> float:

    sigmo = 1/(1+ np.exp(-z))
    return round(float(sigmo), 4)