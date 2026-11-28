"""Regresión logística binaria y clasificador Uno vs Resto desde cero.

Costo:     J = -(1/m) sum w_i [y_i ln h_i + (1-y_i) ln(1-h_i)] + (lam/2) sum_{j>=1} theta_j^2
Gradiente: dJ = (1/m) X^T (w * (h - y)) + lam * theta   (sin regularizar theta_0)
"""
import numpy as np

EPS = 1e-15  # evita log(0)


class RegresionLogisticaBinaria:
    def __init__(self, lam=0.0, ponderar=False):
        """lam: coeficiente L2. ponderar: compensa el desbalance entre 0 y 1."""
        self.lam = lam
        self.ponderar = ponderar
        self.theta = None
        self.historial = []

    @staticmethod
    def sigmoide(z):
        # Recortar z evita el desbordamiento de la exponencial.
        return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))

    def pesos_muestra(self, y):
        """Peso de cada muestra: 1, o m/(2*m_clase) si se pondera."""
        if not self.ponderar:
            return np.ones(len(y))
        m = len(y)
        positivos = np.sum(y == 1)
        negativos = m - positivos
        return np.where(y == 1, m / (2 * max(positivos, 1)), m / (2 * max(negativos, 1)))

    def _entropia(self, h, y, w):
        h = np.clip(h, EPS, 1 - EPS)
        return -np.mean(w * (y * np.log(h) + (1 - y) * np.log(1 - h)))

    def _regularizacion(self, theta):
        return 0.5 * self.lam * np.sum(theta[1:] ** 2)

    def _gradiente_desde_h(self, X, y, theta, h, w):
        grad = X.T @ (w * (h - y)) / len(y)
        penalizacion = self.lam * theta
        penalizacion[0] = 0.0  # el sesgo no se regulariza
        return grad + penalizacion

    def costo(self, X, y, theta):
        """Entropía cruzada binaria promedio más el término L2."""
        h = self.sigmoide(X @ theta)
        return self._entropia(h, y, self.pesos_muestra(y)) + self._regularizacion(theta)

    def gradiente(self, X, y, theta):
        h = self.sigmoide(X @ theta)
        return self._gradiente_desde_h(X, y, theta, h, self.pesos_muestra(y))

    def entrenar(self, X, y, lr, epocas, reiniciar=True):
        """Descenso de gradiente por lotes.

        Con reiniciar=False continúa desde el theta actual, lo que permite medir
        en validación cada cierto número de épocas.
        historial[i] es el costo tras i actualizaciones.
        """
        y = np.asarray(y, dtype=np.float64)
        w = self.pesos_muestra(y)
        nuevo = reiniciar or self.theta is None
        if nuevo:
            self.theta = np.zeros(X.shape[1])

        h = self.sigmoide(X @ self.theta)
        if nuevo:
            self.historial = [self._entropia(h, y, w) + self._regularizacion(self.theta)]

        for _ in range(epocas):
            self.theta = self.theta - lr * self._gradiente_desde_h(X, y, self.theta, h, w)
            h = self.sigmoide(X @ self.theta)
            self.historial.append(self._entropia(h, y, w) + self._regularizacion(self.theta))
        return self.historial

    def entropia(self, X, y):
        """Entropía cruzada sin L2; sirve para comparar train y validación."""
        y = np.asarray(y, dtype=np.float64)
        return self._entropia(self.sigmoide(X @ self.theta), y, self.pesos_muestra(y))

    def predecir_proba(self, X):
        return self.sigmoide(X @ self.theta)


class ClasificadorOvR:
    """Un clasificador binario por clase; predice la de mayor probabilidad."""

    def __init__(self, n_clases=7, lam=0.0, ponderar=False):
        self.clasificadores = [RegresionLogisticaBinaria(lam, ponderar)
                               for _ in range(n_clases)]

    def entrenar(self, X, y, lr, epocas, reiniciar=True):
        """Devuelve el historial de costo, de forma (n_clases, épocas+1)."""
        for k, clasificador in enumerate(self.clasificadores):
            clasificador.entrenar(X, (y == k).astype(np.float64), lr, epocas, reiniciar)
        return self.historial

    @property
    def historial(self):
        return np.array([c.historial for c in self.clasificadores])

    def entropia(self, X, y):
        """Promedio de la entropía binaria de los clasificadores."""
        return float(np.mean([c.entropia(X, (y == k).astype(np.float64))
                              for k, c in enumerate(self.clasificadores)]))

    def predecir_proba(self, X):
        """(N, n_clases). Cada columna es independiente; las filas no suman 1."""
        return np.column_stack([c.predecir_proba(X) for c in self.clasificadores])

    def predecir(self, X):
        return np.argmax(self.predecir_proba(X), axis=1)
