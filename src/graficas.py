"""Figuras del informe. Se guardan en PDF (para LaTeX) y PNG (para revisar).

Tamaños pensados para una columna IEEE (3.5 pulgadas). Las líneas se distinguen
por color y por trazo, para que se lean también impresas en gris.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import config

COLORES = ["#2a78d6", "#eb6834", "#1baf7a"]
TRAZOS = ["-", "--", ":"]

plt.rcParams.update({
    "font.size": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linewidth": 0.5,
    "legend.frameon": False,
    "pdf.fonttype": 42,
})


def _guardar(figura, nombre):
    config.RESULTADOS.mkdir(parents=True, exist_ok=True)
    figura.tight_layout()
    for extension in ("pdf", "png"):
        figura.savefig(config.RESULTADOS / f"{nombre}.{extension}", dpi=300)
    plt.close(figura)


def lineas(x, series, nombre, etiqueta_x, etiqueta_y):
    """series: lista de (leyenda, valores). Máximo 3 para que sean distinguibles."""
    if len(series) > len(COLORES):
        raise ValueError("Máximo 3 series por figura")
    figura, eje = plt.subplots(figsize=(3.5, 2.4))
    for (leyenda, valores), color, trazo in zip(series, COLORES, TRAZOS):
        eje.plot(x, valores, color=color, linestyle=trazo, linewidth=1.5, label=leyenda)
    eje.set_xlabel(etiqueta_x)
    eje.set_ylabel(etiqueta_y)
    if len(series) > 1:
        eje.legend()
    _guardar(figura, nombre)


def curvas_costo(historial, nombre):
    """Un panel por clase con su curva de costo. historial: (clases, épocas+1)."""
    figura, ejes = plt.subplots(2, 4, figsize=(7.0, 3.2), sharex=True)
    for k, eje in enumerate(ejes.ravel()):
        if k >= len(historial):
            eje.axis("off")
            continue
        eje.plot(historial[k], color=COLORES[0], linewidth=1.2)
        eje.set_title(config.ABREVIATURAS[k])
        eje.tick_params(labelbottom=True)
        eje.set_xlabel("Época")
    ejes[0, 0].set_ylabel("Costo")
    ejes[1, 0].set_ylabel("Costo")
    _guardar(figura, nombre)


def matriz_confusion_figura(matriz, nombre):
    """Color = fracción de la clase real (un solo tono); texto = número de casos."""
    fracciones = matriz / np.maximum(matriz.sum(axis=1, keepdims=True), 1)
    figura, eje = plt.subplots(figsize=(3.5, 3.1))
    imagen = eje.imshow(fracciones, cmap="Blues", vmin=0, vmax=1)
    for i in range(matriz.shape[0]):
        for j in range(matriz.shape[1]):
            eje.text(j, i, str(matriz[i, j]), ha="center", va="center", fontsize=7,
                     color="white" if fracciones[i, j] > 0.55 else "black")
    marcas = range(len(config.ABREVIATURAS))
    eje.set_xticks(marcas, config.ABREVIATURAS, rotation=45, ha="right")
    eje.set_yticks(marcas, config.ABREVIATURAS)
    eje.set_xlabel("Clase predicha")
    eje.set_ylabel("Clase real")
    eje.grid(False)
    figura.colorbar(imagen, ax=eje, fraction=0.046, pad=0.04,
                    label="Fracción de la clase real")
    _guardar(figura, nombre)


def distribucion_clases(conteos, nombre):
    """conteos: número de muestras por clase en entrenamiento."""
    figura, eje = plt.subplots(figsize=(3.5, 2.4))
    barras = eje.bar(config.ABREVIATURAS, conteos, color=COLORES[0], width=0.7)
    eje.bar_label(barras, fontsize=7)
    eje.set_ylabel("Imágenes de entrenamiento")
    eje.grid(axis="x", visible=False)
    _guardar(figura, nombre)


def ejemplos_por_clase(imagenes, etiquetas, nombre):
    """Primera imagen de cada clase: color arriba y gris abajo."""
    figura, ejes = plt.subplots(2, config.NUM_CLASES, figsize=(7.0, 2.3))
    for k in range(config.NUM_CLASES):
        imagen = imagenes[np.flatnonzero(etiquetas == k)[0]]
        ejes[0, k].imshow(imagen)
        ejes[1, k].imshow(imagen.mean(axis=-1), cmap="gray", vmin=0, vmax=255)
        ejes[0, k].set_title(config.ABREVIATURAS[k])
        for fila in range(2):
            ejes[fila, k].axis("off")
    _guardar(figura, nombre)
