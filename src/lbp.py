"""Local Binary Pattern uniforme (radio 1, 8 vecinos) desde cero."""
import numpy as np

# Desplazamientos (fila, columna) en sentido horario desde la esquina superior izquierda.
VECINOS = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]

N_BINS = 59  # 58 patrones uniformes + 1 para todos los no uniformes


def _tabla_uniforme():
    """Asigna a cada código 0..255 su bin del histograma.

    Un patrón es uniforme si tiene como máximo 2 transiciones 0/1 al recorrer
    sus 8 bits de forma circular.
    """
    tabla = np.empty(256, dtype=np.int64)
    siguiente = 0
    for codigo in range(256):
        bits = [(codigo >> i) & 1 for i in range(8)]
        transiciones = sum(bits[i] != bits[(i + 1) % 8] for i in range(8))
        if transiciones <= 2:
            tabla[codigo] = siguiente
            siguiente += 1
        else:
            tabla[codigo] = N_BINS - 1
    return tabla


TABLA = _tabla_uniforme()


def codigos_lbp(grises):
    """Código de 8 bits de cada píxel interior. (N,H,W) -> (N,H-2,W-2)."""
    _, alto, ancho = grises.shape
    centro = grises[:, 1:-1, 1:-1]
    codigos = np.zeros(centro.shape, dtype=np.int64)
    for i, (df, dc) in enumerate(VECINOS):
        vecino = grises[:, 1 + df:alto - 1 + df, 1 + dc:ancho - 1 + dc]
        codigos |= (vecino >= centro).astype(np.int64) << (7 - i)
    return codigos


def extraer_lbp(grises, regiones=2):
    """Histogramas LBP uniformes por región, concatenados.

    Cada histograma suma 1. Salida: (N, regiones * regiones * 59).
    """
    etiquetas = TABLA[codigos_lbp(grises)]
    n = len(grises)
    desfase = N_BINS * np.arange(n)[:, None]  # separa los conteos de cada imagen

    histogramas = []
    for franja in np.array_split(etiquetas, regiones, axis=1):
        for region in np.array_split(franja, regiones, axis=2):
            valores = region.reshape(n, -1)
            conteo = np.bincount((valores + desfase).ravel(), minlength=n * N_BINS)
            histogramas.append(conteo.reshape(n, N_BINS) / valores.shape[1])
    return np.hstack(histogramas)
