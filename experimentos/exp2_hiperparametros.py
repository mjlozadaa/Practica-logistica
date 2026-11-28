"""Tasa de aprendizaje, L2 y épocas para la mejor representación (VALIDACIÓN).

Uso: python -m experimentos.exp2_hiperparametros
"""
import numpy as np

from src import config, graficas, utilidades
from src.datos import a_gris, cargar_datos, extraer, preparar
from src.metricas import evaluar
from src.modelo import ClasificadorOvR


def entrenar_por_tramos(modelo, X_tr, y_tr, X_va, y_va, lr):
    """Entrena hasta EPOCAS_MAX midiendo en train y validación cada INTERVALO."""
    puntos = []
    epoca = 0
    while epoca < config.EPOCAS_MAX:
        tramo = min(config.INTERVALO, config.EPOCAS_MAX - epoca)
        modelo.entrenar(X_tr, y_tr, lr, tramo, reiniciar=(epoca == 0))
        epoca += tramo
        train = evaluar(y_tr, modelo.predecir(X_tr))
        val = evaluar(y_va, modelo.predecir(X_va))
        puntos.append({
            "epocas": epoca,
            "f1_macro_train": round(train["f1_macro"], 4),
            "f1_macro_val": round(val["f1_macro"], 4),
            "exactitud_val": round(val["exactitud"], 4),
            "balanceada_val": round(val["exactitud_balanceada"], 4),
            "entropia_train": round(modelo.entropia(X_tr, y_tr), 5),
            "entropia_val": round(modelo.entropia(X_va, y_va), 5),
        })
    return puntos


def main():
    np.random.seed(config.SEED)
    eleccion = utilidades.leer_json("mejor_representacion.json",
                                    "experimentos.exp1_representaciones")
    nombre, ponderar = eleccion["representacion"], eleccion["ponderar"]
    print(f"Representación: {nombre} | ponderado: {ponderar}")

    datos = cargar_datos(splits=("train", "val"))
    y_tr, y_va = datos["train"][1], datos["val"][1]
    X_tr, X_va = preparar(extraer(a_gris(datos["train"][0]), nombre),
                          extraer(a_gris(datos["val"][0]), nombre))

    curvas = {}
    todos, mejores = [], []
    for lr in config.LRS:
        for lam in config.LAMBDAS:
            modelo = ClasificadorOvR(config.NUM_CLASES, lam, ponderar)
            puntos = entrenar_por_tramos(modelo, X_tr, y_tr, X_va, y_va, lr)
            estable = bool(np.all(np.diff(modelo.historial, axis=1) <= 1e-8))
            curvas[lr, lam] = puntos
            todos += [{"lr": lr, "lambda": lam, **p} for p in puntos]
            mejor = max(puntos, key=lambda p: p["f1_macro_val"])
            mejores.append({"lr": lr, "lambda": lam, **mejor, "costo_estable": estable})
            print(f"lr={lr:<6} lambda={lam:<6} mejor F1 macro val={mejor['f1_macro_val']:.3f} "
                  f"en la época {mejor['epocas']}" + ("" if estable else " (costo oscila)"))

    utilidades.guardar_csv("exp2_curvas.csv", todos)
    utilidades.guardar_csv("exp2_resumen.csv", mejores)
    utilidades.guardar_tabla_latex(
        "tabla_hiperparametros.tex",
        ["lr", "lambda", "Épocas", "Exactitud", "F1 macro", "Exact. bal."],
        [[str(f["lr"]), str(f["lambda"]), f["epocas"], f["exactitud_val"],
          f["f1_macro_val"], f["balanceada_val"]] for f in mejores])

    ganador = max(mejores, key=lambda f: f["f1_macro_val"])
    final = {"representacion": nombre, "ponderar": ponderar, "lr": ganador["lr"],
             "lam": ganador["lambda"], "epocas": ganador["epocas"],
             "f1_macro_val": ganador["f1_macro_val"]}
    utilidades.guardar_json("mejor_config.json", final)

    # Figuras: cada una cambia un solo factor respecto a la configuración ganadora.
    epocas = [p["epocas"] for p in curvas[final["lr"], final["lam"]]]
    graficas.lineas(
        epocas,
        [(f"lr = {lr}", [p["f1_macro_val"] for p in curvas[lr, final["lam"]]])
         for lr in config.LRS[:3]],
        "fig_lr", "Épocas", "F1 macro (validación)")
    graficas.lineas(
        epocas,
        [(f"λ = {lam}", [p["f1_macro_val"] for p in curvas[final["lr"], lam]])
         for lam in config.LAMBDAS[:3]],
        "fig_lambda", "Épocas", "F1 macro (validación)")
    elegida = curvas[final["lr"], final["lam"]]
    graficas.lineas(
        epocas,
        [("Entrenamiento", [p["entropia_train"] for p in elegida]),
         ("Validación", [p["entropia_val"] for p in elegida])],
        "fig_sobreajuste", "Épocas", "Entropía cruzada media")

    utilidades.registrar_entorno()
    print("\nConfiguración elegida:", final)
    if final["epocas"] == config.EPOCAS_MAX:
        print("AVISO: la mejor época es la última; puede que aún no haya convergido.")
    if final["lr"] == max(config.LRS):
        print("AVISO: ganó la tasa más alta; conviene probar un valor mayor en config.LRS.")


if __name__ == "__main__":
    main()
