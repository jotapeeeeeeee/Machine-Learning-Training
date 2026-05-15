import numpy as np


def make_and_data():
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    y = np.array([0, 0, 0, 1])
    return X, y


def make_or_data():
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    y = np.array([0, 1, 1, 1])
    return X, y


def make_nand_data():
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    y = np.array([1, 1, 1, 0])
    return X, y


def make_xor_data():
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    y = np.array([0, 1, 1, 0])
    return X, y


def make_linear_data(n=100, seed=42):
    np.random.seed(seed)
    X = np.random.rand(n, 2)
    y = (X[:, 0] + X[:, 1] > 1).astype(int)
    return X, y


def make_circle_data(n=100, seed=42):
    np.random.seed(seed)
    X = np.random.rand(n, 2)
    center = 0.5
    radius = 0.3
    dist = np.sqrt((X[:, 0] - center) ** 2 + (X[:, 1] - center) ** 2)
    y = (dist < radius).astype(int)
    return X, y
