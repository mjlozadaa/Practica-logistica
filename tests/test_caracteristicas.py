"""Pruebas de preprocesamiento, LBP y HOG. Uso: python -m tests.test_caracteristicas"""
import numpy as np

from src.datos import REPRESENTACIONES, a_gris, extraer, preparar
from src.hog import extraer_hog, histogramas_por_celda
from src.lbp import N_BINS, TABLA, codigos_lbp, extraer_lbp


def test_gris():
    img = np.array([[[[0, 0, 255], [255, 255, 255]]]], dtype=np.uint8)
    assert np.allclose(a_gris(img), [[[1 / 3, 1.0]]])


def test_lbp_tabla():
    assert len(np.unique(TABLA)) == N_BINS
    assert np.sum(TABLA != N_BINS - 1) == 58          # patrones uniformes
    assert TABLA[0b01010101] == N_BINS - 1            # 8 transiciones
    assert TABLA[0b00001111] != N_BINS - 1            # 2 transiciones


def test_lbp_a_mano():
    # Centro 5. En sentido horario: 9,1,7,2,8,3,6,4 -> 1,0,1,0,1,0,1,0
    img = np.array([[[9, 1, 7],
                     [4, 5, 2],
                     [6, 3, 8]]], dtype=float)
    assert codigos_lbp(img)[0, 0, 0] == 0b10101010


def test_lbp_imagen_constante():
    img = np.full((2, 28, 28), 0.5)
    assert np.all(codigos_lbp(img) == 255)            # vecino >= centro
    h = extraer_lbp(img, regiones=2)
    assert h.shape == (2, 236)
    assert np.allclose(h.reshape(2, 4, N_BINS).sum(axis=2), 1)
    assert np.allclose(h[:, TABLA[255]], 1)


def test_lbp_lote_igual_a_individual():
    img = np.random.default_rng(0).random((5, 28, 28))
    juntas = extraer_lbp(img)
    sueltas = np.vstack([extraer_lbp(img[i:i + 1]) for i in range(5)])
    assert np.allclose(juntas, sueltas)


def test_hog_borde_vertical():
    img = np.zeros((1, 28, 28))
    img[:, :, 14:] = 1.0                              # gradiente horizontal: 0 grados
    total = histogramas_por_celda(img).sum(axis=(0, 1, 2))
    assert total[0] > 0 and np.allclose(total[1:], 0)


def test_hog_borde_horizontal():
    img = np.zeros((1, 28, 28))
    img[:, 14:, :] = 1.0                              # 90 grados -> bin 4 (80 a 100)
    total = histogramas_por_celda(img).sum(axis=(0, 1, 2))
    assert total[4] > 0 and np.allclose(np.delete(total, 4), 0)


def test_hog_orientacion_sin_signo():
    img = np.zeros((1, 28, 28))
    img[:, :, :14] = 1.0                              # contraste invertido, mismo bin
    total = histogramas_por_celda(img).sum(axis=(0, 1, 2))
    assert total[0] > 0 and np.allclose(total[1:], 0)


def test_hog_dimensiones_y_norma():
    img = np.random.default_rng(0).random((3, 28, 28))
    d = extraer_hog(img)
    assert d.shape == (3, 324)
    assert np.allclose(np.linalg.norm(d.reshape(3, 9, 36), axis=2), 1)
    assert extraer_hog(img, bloque=None).shape == (3, 144)
    assert np.allclose(extraer_hog(np.zeros((1, 28, 28))), 0)   # sin dividir por cero


def test_representaciones_y_preparar():
    rng = np.random.default_rng(0)
    tr, va = rng.random((20, 28, 28)), rng.random((6, 28, 28))
    esperadas = {"pixeles": 784, "lbp": 236, "hog": 324, "hog_lbp": 560}
    for nombre in REPRESENTACIONES:
        X_tr, X_va = preparar(extraer(tr, nombre), extraer(va, nombre))
        assert X_tr.shape == (20, esperadas[nombre] + 1)
        assert X_va.shape == (6, esperadas[nombre] + 1)
        assert np.all(X_tr[:, 0] == 1) and np.allclose(X_tr[:, 1:].mean(axis=0), 0)
        assert np.isfinite(X_va).all()


if __name__ == "__main__":
    for nombre, prueba in list(globals().items()):
        if nombre.startswith("test_"):
            prueba()
            print("OK", nombre)
