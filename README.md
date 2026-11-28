# Regresión logística Uno vs Resto desde cero en DermaMNIST

Comparación de píxeles crudos, LBP, HOG y HOG+LBP con un mismo clasificador implementado en NumPy. No se usa `sklearn` ni `skimage` en el código del proyecto (la librería `medmnist` los instala como dependencias, pero solo se usa para cargar los datos).

## Ejecución en Colab

Abrir `notebooks/practica.ipynb`, poner el nombre del repo en la primera celda y usar *Ejecutar todo*.

## Ejecución en local

Desde la raíz del proyecto:

```powershell
pip install -r requirements.txt
```

```powershell
python -m tests.test_caracteristicas
```

```powershell
python -m tests.test_modelo
```

```powershell
python -m experimentos.exp0_exploracion
```

```powershell
python -m experimentos.exp1_representaciones
```

```powershell
python -m experimentos.exp2_hiperparametros
```

```powershell
python -m experimentos.exp3_test
```

Los scripts van en ese orden: `exp1` escribe la representación ganadora, `exp2` la configuración final y `exp3` la evalúa en test. DermaMNIST se descarga solo la primera vez.

**Tiempo estimado (CPU):** `exp1` unos 10 minutos como máximo; `exp2` entre 20 minutos y más de una hora, según la representación ganadora.

## Estructura

| Ruta | Contenido |
|---|---|
| `src/config.py` | Semilla, parámetros de los descriptores e hiperparámetros |
| `src/datos.py` | Carga, escala de grises, estandarización y sesgo |
| `src/lbp.py`, `src/hog.py` | Descriptores desde cero |
| `src/modelo.py` | `RegresionLogisticaBinaria` y `ClasificadorOvR` |
| `src/metricas.py` | Matriz de confusión y métricas |
| `src/graficas.py`, `src/utilidades.py` | Figuras y guardado de resultados |
| `experimentos/` | Scripts que reproducen las tablas y figuras |
| `tests/` | Pruebas |
| `resultados/` | Salidas generadas (CSV, JSON, tablas LaTeX, figuras) |
| `informe/` | Informe IEEE en LaTeX |

## Decisiones de diseño

- **Preprocesamiento:** promedio de canales, escala a [0, 1] y estandarización con media y desviación de entrenamiento.
- **LBP:** uniforme, radio 1, 8 vecinos, 59 bins en 2×2 regiones (236 valores).
- **HOG:** celdas de 7×7, 9 orientaciones en [0, π), bloques de 2×2 con norma L2 (324 valores).
- **Desbalance:** se usan todas las muestras y se compara la entropía sin ponderar con la ponderada por clase en cada clasificador binario.
- **Selección:** F1 macro en validación. Test se evalúa solo con la configuración final.
- **Reproducibilidad:** θ inicial en ceros y descenso por lotes, sin componentes aleatorios en el entrenamiento; semilla fija en `config.py`; versiones usadas en `resultados/entorno.json`.
