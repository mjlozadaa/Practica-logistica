"""Guardado de resultados (CSV, JSON, tablas LaTeX)."""
import csv
import json
import platform
from importlib import metadata

from . import config


def ruta(nombre):
    config.RESULTADOS.mkdir(parents=True, exist_ok=True)
    return config.RESULTADOS / nombre


def guardar_csv(nombre, filas):
    """filas: lista de diccionarios con las mismas claves."""
    with open(ruta(nombre), "w", newline="", encoding="utf-8") as archivo:
        escritor = csv.DictWriter(archivo, fieldnames=list(filas[0]))
        escritor.writeheader()
        escritor.writerows(filas)


def guardar_json(nombre, objeto):
    with open(ruta(nombre), "w", encoding="utf-8") as archivo:
        json.dump(objeto, archivo, indent=2, ensure_ascii=False)


def leer_json(nombre, paso_previo):
    archivo = config.RESULTADOS / nombre
    if not archivo.exists():
        raise SystemExit(f"Falta {archivo.name}. Ejecuta antes: python -m {paso_previo}")
    return json.loads(archivo.read_text(encoding="utf-8"))


def guardar_tabla_latex(nombre, encabezados, filas):
    """Escribe solo el entorno tabular; el caption se pone en main.tex."""
    def celda(valor):
        texto = f"{valor:.3f}" if isinstance(valor, float) else str(valor)
        return texto.replace("_", r"\_")

    lineas = [r"\begin{tabular}{l" + "c" * (len(encabezados) - 1) + "}", r"\hline",
              " & ".join(celda(e) for e in encabezados) + r" \\", r"\hline"]
    lineas += [" & ".join(celda(v) for v in fila) + r" \\" for fila in filas]
    lineas += [r"\hline", r"\end{tabular}"]
    ruta(nombre).write_text("\n".join(lineas) + "\n", encoding="utf-8")


def filas_por_clase(resultado):
    """Una fila por clase a partir del diccionario de evaluar()."""
    return [{
        "clase": config.ABREVIATURAS[k],
        "precision": round(float(resultado["precision"][k]), 4),
        "recall": round(float(resultado["recall"][k]), 4),
        "f1": round(float(resultado["f1"][k]), 4),
        "soporte": int(resultado["soporte"][k]),
    } for k in range(config.NUM_CLASES)]


def resumen(resultado):
    """Solo las métricas agregadas (valores escalares)."""
    return {clave: round(valor, 4) for clave, valor in resultado.items()
            if isinstance(valor, float)}


def registrar_entorno():
    """Versiones usadas, para la reproducibilidad."""
    versiones = {"python": platform.python_version()}
    for paquete in ("numpy", "matplotlib", "medmnist"):
        try:
            versiones[paquete] = metadata.version(paquete)
        except metadata.PackageNotFoundError:
            versiones[paquete] = "no instalado"
    guardar_json("entorno.json", versiones)
