import numpy as np


class Perceptron:
    def __init__(self, lr=0.1, epochs=100):
        self.lr = lr
        self.epochs = epochs
        self.weights = None
        self.bias = None
        self.errors = []

    def fit(self, X, y):
        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features)
        self.bias = 0.0

        for epoch in range(self.epochs):
            errors = 0
            for xi, yi in zip(X, y):
                pred = self.predict(xi)
                update = self.lr * (yi - pred)
                self.weights += update * xi
                self.bias += update
                errors += int(update != 0.0)
            self.errors.append(errors)
            if errors == 0:
                break

        return self

    def predict(self, x):
        return np.where(np.dot(x, self.weights) + self.bias >= 0, 1, 0)

    def score(self, X, y):
        preds = np.array([self.predict(xi) for xi in X])
        return np.mean(preds == y)
