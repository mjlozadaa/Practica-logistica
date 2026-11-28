"""Histogram of Oriented Gradients básico desde cero."""
import numpy as np


def gradientes(grises):
    """Magnitud y orientación en [0, pi) con diferencias centrales.

    En los bordes, donde no hay dos vecinos, el gradiente es 0.
    """
    gx = np.zeros_like(grises)
    gy = np.zeros_like(grises)
    gx[:, :, 1:-1] = grises[:, :, 2:] - grises[:, :, :-2]
    gy[:, 1:-1, :] = grises[:, 2:, :] - grises[:, :-2, :]
    magnitud = np.hypot(gx, gy)
    orientacion = np.mod(np.arctan2(gy, gx), np.pi)
    return magnitud, orientacion


def histogramas_por_celda(grises, celda=7, bins=9):
    """Voto de la magnitud en el bin de su orientación. -> (N, filas, cols, bins)."""
    n, alto, ancho = grises.shape
    if alto % celda or ancho % celda:
        raise ValueError("El tamaño de celda debe dividir exactamente la imagen")
    filas, columnas = alto // celda, ancho // celda

    magnitud, orientacion = gradientes(grises)
    # El módulo envía una orientación igual a pi (por redondeo) al bin 0.
    indice = np.floor(orientacion / (np.pi / bins)).astype(np.int64) % bins

    hist = np.zeros((n, filas, columnas, bins))
    for b in range(bins):
        aporte = np.where(indice == b, magnitud, 0.0)
        hist[..., b] = aporte.reshape(n, filas, celda, columnas, celda).sum(axis=(2, 4))
    return hist


def extraer_hog(grises, celda=7, bins=9, bloque=2, eps=1e-6):
    """Descriptor HOG con normalización L2 por bloques (paso de 1 celda).

    Con bloque=None se concatenan las celdas sin normalizar.
    Para 28x28, celda=7, bins=9, bloque=2: 3x3 bloques x 36 = 324 valores.
    """
    hist = histogramas_por_celda(grises, celda, bins)
    n, filas, columnas, _ = hist.shape
    if bloque is None:
        return hist.reshape(n, -1)

    descriptor = []
    for i in range(filas - bloque + 1):
        for j in range(columnas - bloque + 1):
            v = hist[:, i:i + bloque, j:j + bloque, :].reshape(n, -1)
            norma = np.sqrt(np.sum(v ** 2, axis=1, keepdims=True) + eps ** 2)
            descriptor.append(v / norma)
    return np.hstack(descriptor)
