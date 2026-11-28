"""Métricas multiclase desde cero."""
import numpy as np


def matriz_confusion(y_real, y_pred, n_clases=7):
    """Filas = clase real, columnas = clase predicha."""
    matriz = np.zeros((n_clases, n_clases), dtype=np.int64)
    np.add.at(matriz, (y_real, y_pred), 1)
    return matriz


def _dividir(numerador, denominador):
    """División elemento a elemento que devuelve 0 cuando el denominador es 0."""
    numerador = np.asarray(numerador, dtype=np.float64)
    return np.divide(numerador, denominador, out=np.zeros_like(numerador),
                     where=np.asarray(denominador) != 0)


def evaluar(y_real, y_pred, n_clases=7):
    """Todas las métricas pedidas, por clase y agregadas."""
    matriz = matriz_confusion(y_real, y_pred, n_clases)
    aciertos = np.diag(matriz)          # verdaderos positivos
    soporte = matriz.sum(axis=1)        # muestras reales de cada clase
    predichos = matriz.sum(axis=0)      # veces que se predijo cada clase

    precision = _dividir(aciertos, predichos)
    recall = _dividir(aciertos, soporte)
    f1 = _dividir(2 * precision * recall, precision + recall)
    pesos = soporte / soporte.sum()

    return {
        "matriz": matriz,
        "soporte": soporte,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "exactitud": float(aciertos.sum() / matriz.sum()),
        # Exactitud balanceada: recall medio de las clases presentes.
        "exactitud_balanceada": float(recall[soporte > 0].mean()),
        "precision_macro": float(precision.mean()),
        "recall_macro": float(recall.mean()),
        "f1_macro": float(f1.mean()),
        "precision_ponderada": float(np.sum(pesos * precision)),
        "recall_ponderado": float(np.sum(pesos * recall)),
        "f1_ponderado": float(np.sum(pesos * f1)),
    }


def confusiones_frecuentes(matriz, k=3):
    """Las k celdas fuera de la diagonal con más errores.

    Devuelve tuplas (real, predicha, cantidad, fracción de la clase real).
    """
    errores = matriz.copy()
    np.fill_diagonal(errores, 0)
    orden = np.argsort(errores, axis=None, kind="stable")[::-1][:k]
    salida = []
    for posicion in orden:
        i, j = np.unravel_index(posicion, errores.shape)
        if errores[i, j] == 0:
            break
        salida.append((int(i), int(j), int(errores[i, j]),
                       float(errores[i, j] / matriz[i].sum())))
    return salida
