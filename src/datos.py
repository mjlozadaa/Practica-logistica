"""Carga y preprocesamiento de DermaMNIST."""
import numpy as np

from . import config
from .hog import extraer_hog
from .lbp import extraer_lbp

REPRESENTACIONES = ("pixeles", "lbp", "hog", "hog_lbp")


def cargar_datos(splits=("train", "val", "test")):
    """Devuelve {split: (imagenes (N,28,28,3) uint8, etiquetas (N,))}.

    medmnist descarga el archivo desde Zenodo la primera vez.
    """
    from medmnist import DermaMNIST  # import diferido: las pruebas no lo necesitan

    datos = {}
    for split in splits:
        conjunto = DermaMNIST(split=split, download=True)
        imagenes = np.asarray(conjunto.imgs)
        etiquetas = np.asarray(conjunto.labels).ravel().astype(np.int64)
        datos[split] = (imagenes, etiquetas)
    return datos


def a_gris(imagenes):
    """Promedio de canales y escala a [0, 1]. (N,H,W,3) -> (N,H,W)."""
    return imagenes.astype(np.float64).mean(axis=-1) / 255.0


def extraer_pixeles(grises):
    """Aplana cada imagen. (N,28,28) -> (N,784)."""
    return grises.reshape(len(grises), -1)


def extraer(grises, nombre):
    """Extrae la representación pedida a partir de imágenes en gris."""
    if nombre == "pixeles":
        return extraer_pixeles(grises)
    if nombre == "lbp":
        return extraer_lbp(grises, regiones=config.LBP_REGIONES)
    if nombre == "hog":
        return extraer_hog(grises, celda=config.HOG_CELDA, bins=config.HOG_BINS,
                           bloque=config.HOG_BLOQUE)
    if nombre == "hog_lbp":
        return np.hstack([extraer(grises, "hog"), extraer(grises, "lbp")])
    raise ValueError(f"Representación desconocida: {nombre}")


def preparar(X_train, *otros):
    """Estandariza con la media y desviación de TRAIN y añade la columna de unos.

    Devuelve una lista en el mismo orden en que se pasaron las matrices.
    """
    media = X_train.mean(axis=0)
    desviacion = X_train.std(axis=0)
    desviacion[desviacion < 1e-12] = 1.0   # columnas constantes

    salida = []
    for X in (X_train, *otros):
        Z = (X - media) / desviacion
        salida.append(np.hstack([np.ones((len(Z), 1)), Z]))
    return salida
