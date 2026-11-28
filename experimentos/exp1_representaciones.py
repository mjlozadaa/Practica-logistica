"""Compara las 4 representaciones en VALIDACIÓN, con y sin ponderación de clases.

Uso: python -m experimentos.exp1_representaciones
"""
import time

import numpy as np

from src import config, graficas, utilidades
from src.datos import REPRESENTACIONES, a_gris, cargar_datos, extraer, preparar
from src.metricas import evaluar
from src.modelo import ClasificadorOvR


def main():
    np.random.seed(config.SEED)
    datos = cargar_datos(splits=("train", "val"))   # test no se toca aquí
    gris_tr, y_tr = a_gris(datos["train"][0]), datos["train"][1]
    gris_va, y_va = a_gris(datos["val"][0]), datos["val"][1]

    # Línea base: predecir siempre la clase mayoritaria de entrenamiento.
    mayoritaria = np.bincount(y_tr).argmax()
    base = evaluar(y_va, np.full_like(y_va, mayoritaria))
    filas = [{"representacion": "linea_base", "ponderado": False, "dimension": 0,
              **utilidades.resumen(base), "costo_estable": True, "segundos": 0.0}]
    por_clase = []

    for nombre in REPRESENTACIONES:
        X_tr, X_va = preparar(extraer(gris_tr, nombre), extraer(gris_va, nombre))
        dimension = X_tr.shape[1] - 1
        for ponderar in (False, True):
            inicio = time.time()
            modelo = ClasificadorOvR(config.NUM_CLASES, config.LAMBDA_BASE, ponderar)
            historial = modelo.entrenar(X_tr, y_tr, config.LR_BASE, config.EPOCAS_BASE)
            resultado = evaluar(y_va, modelo.predecir(X_va))
            estable = bool(np.all(np.diff(historial, axis=1) <= 1e-8))
            sufijo = f"{nombre}_{'pond' if ponderar else 'sinpond'}"

            fila = {"representacion": nombre, "ponderado": ponderar, "dimension": dimension,
                    **utilidades.resumen(resultado), "costo_estable": estable,
                    "segundos": round(time.time() - inicio, 1)}
            filas.append(fila)
            por_clase += [{"representacion": nombre, "ponderado": ponderar, **f}
                          for f in utilidades.filas_por_clase(resultado)]
            graficas.curvas_costo(historial, f"fig_costo_{sufijo}")

            print(f"{sufijo:18s} dim={dimension:4d} exact={resultado['exactitud']:.3f} "
                  f"F1macro={resultado['f1_macro']:.3f} "
                  f"balanceada={resultado['exactitud_balanceada']:.3f} "
                  f"({fila['segundos']} s)")
            if not estable:
                print("  AVISO: el costo subió en alguna época; la tasa de aprendizaje "
                      "es alta para esta representación.")

    utilidades.guardar_csv("exp1_representaciones.csv", filas)
    utilidades.guardar_csv("exp1_por_clase.csv", por_clase)
    utilidades.guardar_tabla_latex(
        "tabla_representaciones.tex",
        ["Representación", "Ponderado", "Dim.", "Exactitud", "F1 macro", "Exact. bal."],
        [[f["representacion"], "sí" if f["ponderado"] else "no", f["dimension"],
          f["exactitud"], f["f1_macro"], f["exactitud_balanceada"]] for f in filas])

    mejor = max(filas[1:], key=lambda f: f["f1_macro"])  # sin la línea base
    eleccion = {"representacion": mejor["representacion"], "ponderar": mejor["ponderado"],
                "criterio": "F1 macro en validación", "f1_macro": mejor["f1_macro"]}
    utilidades.guardar_json("mejor_representacion.json", eleccion)
    utilidades.registrar_entorno()
    print("\nMejor según F1 macro en validación:", eleccion)


if __name__ == "__main__":
    main()
