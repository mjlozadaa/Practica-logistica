"""Distribución de clases y ejemplos. Uso: python -m experimentos.exp0_exploracion"""
import numpy as np

from src import config, graficas, utilidades
from src.datos import cargar_datos


def main():
    datos = cargar_datos()

    # Comprobar que el orden de las clases coincide con el de medmnist.
    from medmnist import INFO
    print("Etiquetas según medmnist:", INFO["dermamnist"]["label"])

    conteos = {s: np.bincount(y, minlength=config.NUM_CLASES) for s, (_, y) in datos.items()}
    filas = []
    for k, nombre in enumerate(config.CLASES):
        fila = {"clase": nombre}
        for split, c in conteos.items():
            fila[split] = int(c[k])
        fila["porcentaje_train"] = round(float(100 * conteos["train"][k] / conteos["train"].sum()), 2)
        filas.append(fila)
        print(fila)

    for split, (imagenes, y) in datos.items():
        print(split, imagenes.shape, y.shape)

    utilidades.guardar_csv("exp0_distribucion.csv", filas)
    imagenes, y = datos["train"]
    graficas.distribucion_clases(conteos["train"], "fig_distribucion")
    graficas.ejemplos_por_clase(imagenes, y, "fig_ejemplos")
    utilidades.registrar_entorno()


if __name__ == "__main__":
    main()
