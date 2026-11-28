"""Evaluación final en TEST con la configuración elegida en exp2.

Uso: python -m experimentos.exp3_test
No cambien nada de la configuración después de ver estos números.
"""
import numpy as np

from src import config, graficas, utilidades
from src.datos import a_gris, cargar_datos, extraer, preparar
from src.metricas import confusiones_frecuentes, evaluar
from src.modelo import ClasificadorOvR


def main():
    np.random.seed(config.SEED)
    final = utilidades.leer_json("mejor_config.json",
                                 "experimentos.exp2_hiperparametros")
    print("Configuración:", final)

    datos = cargar_datos()
    y_tr, y_va, y_te = (datos[s][1] for s in ("train", "val", "test"))
    X_tr, X_va, X_te = preparar(*(extraer(a_gris(datos[s][0]), final["representacion"])
                                  for s in ("train", "val", "test")))

    modelo = ClasificadorOvR(config.NUM_CLASES, final["lam"], final["ponderar"])
    historial = modelo.entrenar(X_tr, y_tr, final["lr"], final["epocas"])
    val = evaluar(y_va, modelo.predecir(X_va))
    test = evaluar(y_te, modelo.predecir(X_te))

    confusiones = [{
        "real": config.ABREVIATURAS[i], "predicha": config.ABREVIATURAS[j],
        "casos": n, "porcentaje_de_la_clase_real": round(100 * fraccion, 1),
    } for i, j, n, fraccion in confusiones_frecuentes(test["matriz"], k=3)]

    utilidades.guardar_json("exp3_test.json", {
        "configuracion": final,
        "validacion": utilidades.resumen(val),
        "test": utilidades.resumen(test),
        "matriz_confusion_test": test["matriz"].tolist(),
        "confusiones_frecuentes": confusiones,
    })
    por_clase = utilidades.filas_por_clase(test)
    utilidades.guardar_csv("exp3_por_clase.csv", por_clase)
    utilidades.guardar_tabla_latex(
        "tabla_test_por_clase.tex",
        ["Clase", "Precisión", "Exhaustividad", "F1", "Soporte"],
        [[f["clase"], f["precision"], f["recall"], f["f1"], f["soporte"]] for f in por_clase])
    graficas.matriz_confusion_figura(test["matriz"], "fig_matriz_test")
    graficas.curvas_costo(historial, "fig_costo_final")
    utilidades.registrar_entorno()

    for etiqueta, resultado in (("Validación", val), ("Test", test)):
        print(f"\n{etiqueta}:")
        for clave, valor in utilidades.resumen(resultado).items():
            print(f"  {clave:22s} {valor:.4f}")
    print("\nPor clase (test):")
    for fila in por_clase:
        print(" ", fila)
    print("\nMatriz de confusión (filas = real):\n", test["matriz"])
    print("\nConfusiones más frecuentes:")
    for c in confusiones:
        print(" ", c)


if __name__ == "__main__":
    main()
