import numpy as np
import math

def adaboost_fit(X, y, n_clf):

    N, D = X.shape

    weights = np.full(N, 1 / N)

    classifiers = []

    for _ in range(n_clf):

        min_error = float("inf")

        for j in range(D):

            thresholds = np.unique(X[:, j])

            for t in thresholds:

                polarity = 1

                predictions = np.where(X[:, j] >= t, 1, -1)

                error = np.sum(weights[predictions != y])

                if error > 0.5:
                    polarity = -1
                    error = 1 - error

                if error < min_error:
                    min_error = error
                    best_feature = j
                    best_threshold = t
                    best_polarity = polarity

        alpha = 0.5 * np.log(
            (1 - min_error) / (min_error + 1e-10)
        )

        predictions = best_polarity * np.where(
            X[:, best_feature] >= best_threshold, 1, -1
        )

        weights *= np.exp(-alpha * y * predictions)
        weights /= np.sum(weights)

        classifiers.append({
            "polarity": best_polarity,
            "threshold": best_threshold,
            "feature_index": best_feature,
            "alpha": alpha
        })

    return classifiers