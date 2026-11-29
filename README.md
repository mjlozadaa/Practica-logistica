# Regresión logística Uno vs Resto desde cero en DermaMNIST

Comparación de píxeles crudos, LBP, HOG y HOG+LBP con un mismo clasificador implementado en NumPy. No se usa `sklearn` ni `skimage` en el código del proyecto (la librería `medmnist` los instala como dependencias, pero solo se usa para cargar los datos).

| Archivo | Contenido |
|---|---|
| `practica.ipynb` | Todo el código: datos, LBP, HOG, modelo, métricas, pruebas y experimentos |
| `informe/` | Informe IEEE en LaTeX (`main.tex`, `refs.bib`) |

## Ejecución

1. En Colab: *Archivo > Abrir cuaderno > GitHub* y elegir `practica.ipynb`.
2. *Entorno de ejecución > Ejecutar todo*.

DermaMNIST se descarga solo. Las tablas y figuras se guardan en `resultados/` y la última celda las descarga en un zip. La sección 6.1 tarda unos minutos y la 6.2 entre 20 minutos y más de una hora.

Para guardar cambios en el repo: *Archivo > Guardar una copia en GitHub*. Antes de entregar, ejecutar todo para que el notebook quede con sus salidas.

## Estado: base por completar

Faltan las funciones marcadas con `TODO`. Cada sección tiene pruebas que muestran `OK`, `PENDIENTE` o `FALLA`.

| Persona | Implementa | Ejecuta | Informe |
|---|---|---|---|
| A | Secciones 1 y 2: `a_gris`, `preparar`, LBP, HOG | 6.0 y 6.1 | Introducción, trabajos relacionados, metodología (datos y características), resultados IV.A, discusión 1 y 4 |
| B | Secciones 3 y 4: modelo y métricas | 6.2 y 6.3 | Metodología (clasificador, hiperparámetros, métricas), resultados IV.B y IV.C, discusión 2 y 3 |

Juntas: análisis de errores, limitaciones, resumen y conclusiones. Los números de la discusión son los de las preguntas de reflexión del enunciado.

**Trabajar sin pisarse:** cada persona usa su rama (`persona-a`, `persona-b`), modifica solo sus secciones y guarda sin salidas; se unen en `main` con Pull Requests. Los pasos están en [PLAN.md](PLAN.md).

**Entrega:** lunes 30 de noviembre de 2026, 23:59. Se sube el PDF, el código y este README. Antes, quitar los `TODO` y esta sección de estado.

## Reglas del enunciado

- Test se evalúa solo con la configuración elegida en validación; después no se cambia nada.
- Si 6.2 avisa que ganó el valor más alto o la última época, ampliar `LRS`, `LAMBDAS` o `EPOCAS_MAX` (máximo 4 valores por lista) y repetir antes de pasar a 6.3.
- Verificar las referencias de `refs.bib` en la fuente original.

## Decisiones de diseño

- **Preprocesamiento:** promedio de canales, escala a [0, 1] y estandarización con media y desviación de entrenamiento.
- **LBP:** uniforme, radio 1, 8 vecinos, 59 bins en 2×2 regiones (236 valores).
- **HOG:** celdas de 7×7, 9 orientaciones en [0, π), bloques de 2×2 con norma L2 (324 valores).
- **Desbalance:** se usan todas las muestras y se compara la entropía sin ponderar con la ponderada por clase en cada clasificador binario.
- **Selección:** F1 macro en validación.
- **Reproducibilidad:** θ inicial en ceros y descenso por lotes, sin componentes aleatorios en el entrenamiento; semilla fija; `medmnist==3.0.2`; versiones usadas en `resultados/entorno.json`.
