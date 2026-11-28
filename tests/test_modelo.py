"""Pruebas del clasificador y las métricas. Uso: python -m tests.test_modelo"""
import numpy as np

from src.metricas import confusiones_frecuentes, evaluar
from src.modelo import ClasificadorOvR, RegresionLogisticaBinaria


def datos_binarios():
    rng = np.random.default_rng(0)
    X = np.hstack([np.ones((60, 1)), rng.normal(size=(60, 4))])
    y = (X[:, 1] + X[:, 2] > 0.7).astype(float)
    return X, y, rng.normal(size=5)


def test_sigmoide_estable():
    with np.errstate(over="raise"):
        h = RegresionLogisticaBinaria.sigmoide(np.array([-1e6, 0.0, 1e6]))
    assert np.allclose(h, [0, 0.5, 1])


def test_costo_inicial():
    X, y, _ = datos_binarios()
    assert np.isclose(RegresionLogisticaBinaria().costo(X, y, np.zeros(5)), np.log(2))


def test_gradiente_numerico():
    X, y, theta = datos_binarios()
    for lam in (0.0, 0.5):
        for ponderar in (False, True):
            clf = RegresionLogisticaBinaria(lam, ponderar)
            paso = 1e-6
            numerico = np.array([
                (clf.costo(X, y, theta + paso * e) - clf.costo(X, y, theta - paso * e))
                / (2 * paso) for e in np.eye(5)])
            assert np.allclose(numerico, clf.gradiente(X, y, theta), atol=1e-6), (lam, ponderar)


def test_sesgo_sin_regularizar():
    X, y, theta = datos_binarios()
    sin = RegresionLogisticaBinaria(0.0).gradiente(X, y, theta)
    con = RegresionLogisticaBinaria(1.0).gradiente(X, y, theta)
    assert np.isclose(sin[0], con[0]) and np.allclose(con[1:] - sin[1:], theta[1:])


def test_entrenamiento_y_continuacion():
    X, y, _ = datos_binarios()
    seguido, tramos = RegresionLogisticaBinaria(), RegresionLogisticaBinaria()
    historial = seguido.entrenar(X, y, 0.1, 200)
    tramos.entrenar(X, y, 0.1, 120, reiniciar=False)
    tramos.entrenar(X, y, 0.1, 80, reiniciar=False)
    assert len(historial) == 201 and np.all(np.diff(historial) <= 0)
    assert np.allclose(seguido.theta, tramos.theta)
    assert np.allclose(seguido.historial, tramos.historial)


def test_ovr_separable():
    rng = np.random.default_rng(1)
    centros = np.array([[0, 5], [5, -3], [-5, -3]])
    y = np.repeat([0, 1, 2], 40)
    X = np.hstack([np.ones((120, 1)), centros[y] + rng.normal(size=(120, 2))])
    modelo = ClasificadorOvR(3)
    historial = modelo.entrenar(X, y, 0.1, 500)
    assert historial.shape == (3, 501)
    assert modelo.predecir_proba(X).shape == (120, 3)
    assert np.mean(modelo.predecir(X) == y) > 0.95


def test_metricas_a_mano():
    y = np.array([0, 0, 0, 0, 1, 1, 1, 2, 2, 2])
    p = np.array([0, 0, 0, 1, 1, 1, 0, 2, 0, 0])
    r = evaluar(y, p, 3)
    assert r["matriz"].tolist() == [[3, 1, 0], [1, 2, 0], [2, 0, 1]]
    assert np.isclose(r["exactitud"], 0.6)
    assert np.allclose(r["precision"], [3 / 6, 2 / 3, 1])
    assert np.allclose(r["recall"], [3 / 4, 2 / 3, 1 / 3])
    assert np.allclose(r["f1"], [0.6, 2 / 3, 0.5])
    assert np.isclose(r["f1_macro"], (0.6 + 2 / 3 + 0.5) / 3)
    assert np.isclose(r["f1_ponderado"], 0.4 * 0.6 + 0.3 * 2 / 3 + 0.3 * 0.5)
    assert np.isclose(r["exactitud_balanceada"], (3 / 4 + 2 / 3 + 1 / 3) / 3)
    assert confusiones_frecuentes(r["matriz"], 1) == [(2, 0, 2, 2 / 3)]


def test_metricas_clase_nunca_predicha():
    r = evaluar(np.array([0, 1, 2]), np.array([0, 0, 0]), 3)
    assert r["precision"][1] == 0 and r["f1"][2] == 0


if __name__ == "__main__":
    for nombre, prueba in list(globals().items()):
        if nombre.startswith("test_"):
            prueba()
            print("OK", nombre)
