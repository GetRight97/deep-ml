import numpy as np

def prelu_forward(x: np.ndarray, alpha: float = 0.25) -> np.ndarray:
    return np.where(x > 0, x, alpha * x)


def prelu_backward(x: np.ndarray, alpha: float,
                   grad_output: np.ndarray) -> tuple[np.ndarray, float]:

    grad_x = grad_output * np.where(x > 0, 1, alpha)
    grad_alpha = np.sum(grad_output * np.where(x > 0, 0, x))

    return grad_x, float(grad_alpha)
    
    
    