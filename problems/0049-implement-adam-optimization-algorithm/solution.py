import numpy as np

def adam_optimizer(f, grad, x0, learning_rate=0.001, beta1=0.9, beta2=0.999, epsilon=1e-8, num_iterations=10):
    # Note: `f` is accepted only for interface parity with the PyTorch/Tinygrad
    # variants, which derive gradients from it via autograd. This version uses
    # `grad` only — the objective value `f` is never evaluated.
    # Your code here
    x = np.array(x0, dtype=float)
    m_t = 0
    v_t = 0
    for iter in range(1, num_iterations+1):

        g = grad(x)
    
        m_t = beta1 * m_t + (1-beta1) * g
        v_t = beta2 * v_t + (1-beta2) * (g**2) 
        m_c = m_t/(1-beta1**iter)
        v_c = v_t/(1-beta2**iter)
    


        x = x - (learning_rate/((v_c**(1/2)) + epsilon)) * m_c
    return x
    
