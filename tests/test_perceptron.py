import numpy as np
import pytest
from src.perceptron import Perceptron
from src.dataset import make_and_data, make_or_data, make_nand_data, make_xor_data


class TestPerceptron:
    def test_and_gate(self):
        X, y = make_and_data()
        p = Perceptron(lr=0.1, epochs=100)
        p.fit(X, y)
        assert p.score(X, y) == 1.0

    def test_or_gate(self):
        X, y = make_or_data()
        p = Perceptron(lr=0.1, epochs=100)
        p.fit(X, y)
        assert p.score(X, y) == 1.0

    def test_nand_gate(self):
        X, y = make_nand_data()
        p = Perceptron(lr=0.1, epochs=100)
        p.fit(X, y)
        assert p.score(X, y) == 1.0

    def test_xor_fails(self):
        X, y = make_xor_data()
        p = Perceptron(lr=0.1, epochs=100)
        p.fit(X, y)
        assert p.score(X, y) < 1.0

    def test_linear_data(self):
        from src.dataset import make_linear_data
        from sklearn.model_selection import train_test_split
        X, y = make_linear_data(n=200)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        p = Perceptron(lr=0.1, epochs=100)
        p.fit(X_train, y_train)
        assert p.score(X_test, y_test) >= 0.9

    def test_predict_returns_0_or_1(self):
        X, y = make_and_data()
        p = Perceptron(lr=0.1, epochs=100)
        p.fit(X, y)
        preds = np.array([p.predict(xi) for xi in X])
        assert set(np.unique(preds)).issubset({0, 1})
