import numpy as np

def train_neuron(features, labels, initial_weights, initial_bias, learning_rate, epochs):

    features = np.array(features, dtype=float)
    labels = np.array(labels, dtype=float)

    weights = np.array(initial_weights, dtype=float)
    bias = initial_bias

    mse_values = []

    for epoch in range(epochs):

        # Forward Propagation
        z = features @ weights + bias
        a = 1 / (1 + np.exp(-z))
        y_pred = a

        # Loss
        mse = np.mean((y_pred - labels)**2)
        mse_values.append(round(float(mse), 4))

        # Backpropagation
        dl_da = 2 * (y_pred - labels) / len(features)
        da_dz = a * (1 - a)
        dz_dw = features
        dz_db = 1

        dl_dz = dl_da * da_dz

        dl_dw = dz_dw.T @ dl_dz
        dl_db = np.sum(dl_dz * dz_db)

        # Gradient Descent
        weights = weights - learning_rate * dl_dw
        bias = bias - learning_rate * dl_db

    return np.round(weights, 4), round(float(bias), 4), mse_values

 
                   



    