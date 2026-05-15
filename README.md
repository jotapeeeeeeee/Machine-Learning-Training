# El Desafio del Perceptron

Implementacion desde cero del algoritmo Perceptron en Python con NumPy.

## Estructura

```
├── src/
│   ├── perceptron.py       # Clase del perceptron
│   ├── dataset.py          # Datasets de prueba
│   └── visualizer.py       # Visualizaciones
├── notebooks/
│   └── desafio.ipynb       # Notebook principal
├── tests/
│   └── test_perceptron.py  # Tests unitarios
├── requirements.txt
└── README.md
```

## Instalacion

```bash
pip install -r requirements.txt
```

## Desafios

1. **Nivel 1**: Puerta AND - linealmente separable
2. **Nivel 2**: Puerta OR - linealmente separable
3. **Nivel 3**: Puerta NAND - linealmente separable
4. **Nivel 4**: XOR - demostrar que NO converge (no es linealmente separable)
5. **Nivel 5**: Dataset lineal aleatorio con train/test split
6. **Nivel 6**: Dataset circular - demostrar limitaciones
7. **Nivel 7**: Comparar con sklearn.linear_model.Perceptron

## Uso

```python
from src.perceptron import Perceptron
from src.dataset import make_and_data

X, y = make_and_data()
p = Perceptron(lr=0.1, epochs=100)
p.fit(X, y)
print(f"Accuracy: {p.score(X, y)}")
```

## Tests

```bash
pytest tests/ -v
```
