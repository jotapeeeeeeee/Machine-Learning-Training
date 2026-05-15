import matplotlib.pyplot as plt
import numpy as np


def plot_decision_boundary(perceptron, X, y, title=None):
    x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
    y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5

    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 100),
                         np.linspace(y_min, y_max, 100))
    Z = np.array([perceptron.predict(np.array([x, y]))
                  for x, y in zip(xx.ravel(), yy.ravel())])
    Z = Z.reshape(xx.shape)

    plt.figure(figsize=(8, 6))
    plt.contourf(xx, yy, Z, alpha=0.3, cmap='coolwarm')
    plt.scatter(X[:, 0], X[:, 1], c=y, edgecolors='k', cmap='coolwarm', s=100)
    plt.title(title or "Frontera de decision del Perceptron")
    plt.xlabel("X1")
    plt.ylabel("X2")
    plt.colorbar(label="Clase")
    plt.show()


def plot_errors(perceptron, title=None):
    plt.figure(figsize=(8, 4))
    plt.plot(perceptron.errors, marker='o', markersize=4)
    plt.xlabel("Epoca")
    plt.ylabel("Errores")
    plt.title(title or "Convergencia del Perceptron")
    plt.grid(True, alpha=0.3)
    plt.show()


def plot_comparison(datasets, titles):
    fig, axes = plt.subplots(1, len(datasets), figsize=(5 * len(datasets), 4))
    if len(datasets) == 1:
        axes = [axes]
    for ax, (X, y), title in zip(axes, datasets, titles):
        ax.scatter(X[:, 0], X[:, 1], c=y, edgecolors='k', cmap='coolwarm', s=100)
        ax.set_title(title)
        ax.set_xlabel("X1")
        ax.set_ylabel("X2")
    plt.tight_layout()
    plt.show()
