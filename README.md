# Regresión logística Uno vs Resto desde cero en DermaMNIST

Comparación de píxeles crudos, LBP, HOG y HOG+LBP para clasificar siete tipos de lesiones de piel con un mismo clasificador implementado en NumPy. El código del proyecto no usa `sklearn` ni `skimage` (la librería `medmnist` los instala como dependencias, pero aquí solo se usa para cargar los datos).

## Contenido

| Ruta | Contenido |
|---|---|
| `practica.ipynb` | Todo el código: datos, LBP, HOG, regresión logística OvR, métricas, pruebas y experimentos |
| `resultados/` | Tablas, cifras y figuras generadas por el notebook |
| `informe/` | Informe IEEE en LaTeX (`main.tex`, `refs.bib`) |

## Ejecución

**En local** (VS Code o Jupyter):

```powershell
pip install numpy matplotlib pandas jupyter medmnist==3.0.2
```

Abrir `practica.ipynb` y usar *Ejecutar todo* (*Run All*).

**En Colab:** *Archivo > Abrir cuaderno > GitHub*, elegir `practica.ipynb` y usar *Entorno de ejecución > Ejecutar todo*.

DermaMNIST se descarga solo desde Zenodo (licencia CC BY-NC 4.0). Los resultados se guardan en `resultados/`; la última celda genera además un zip.

Tiempo aproximado en el equipo usado (CPU): 9 minutos la sección 6.1 y 55 minutos la 6.2.

## Estructura del notebook

| Sección | Contenido |
|---|---|
| 0 | Instalación, importaciones y parámetros |
| 1 | Carga, escala de grises y estandarización |
| 2 | LBP, HOG y las cuatro representaciones |
| 3 | Regresión logística binaria y Uno vs Resto |
| 4 | Matriz de confusión y métricas |
| 5 | Gráficas y guardado de resultados |
| 6.0 | Exploración de los datos |
| 6.1 | Comparación de representaciones en validación |
| 6.2 | Tasa de aprendizaje, L2 y épocas en validación |
| 6.3 | Evaluación final en test |

Las secciones 1 a 4 incluyen pruebas que muestran `OK` cuando pasan.

## Decisiones de diseño

- **Preprocesamiento:** promedio de canales, escala a [0, 1] y estandarización con media y desviación de entrenamiento.
- **LBP:** uniforme, radio 1, 8 vecinos, 59 bins en 2×2 regiones (236 valores).
- **HOG:** celdas de 7×7, 9 orientaciones en [0, π), bloques de 2×2 con norma L2 (324 valores).
- **Desbalance:** se usan todas las muestras y se compara la entropía sin ponderar con la ponderada por clase en cada clasificador binario.
- **Selección:** F1 macro en validación. Test se evalúa con la configuración ya fijada.
- **Búsqueda:** tasas {0.001, 0.01, 0.1, 0.5}, λ {0, 0.001, 0.01, 0.1} y hasta 3000 épocas.

## Resultado final

HOG+LBP (560 valores), entropía ponderada, tasa 0.1, λ = 0.01 y 750 épocas.

| Métrica | Validación | Test |
|---|---|---|
| Exactitud | 0.548 | 0.536 |
| Exactitud balanceada | 0.329 | 0.278 |
| F1 macro | 0.282 | 0.252 |

Como referencia, predecir siempre la clase mayoritaria (nevus) da en test 0.669 de exactitud, 0.143 de exactitud balanceada y 0.115 de F1 macro.

## Reproducibilidad

θ inicial en ceros y descenso de gradiente por lotes, sin componentes aleatorios en el entrenamiento; semilla fija (42). Los resultados incluidos se obtuvieron con Python 3.14.7, NumPy 2.5.2, Matplotlib 3.11.1 y medmnist 3.0.2 (`resultados/entorno.json`).
