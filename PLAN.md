# Plan de trabajo: Regresión Logística OvR en DermaMNIST (en parejas)

**Plazo: lunes 30 de noviembre de 2026, 23:59.** Repo en GitHub + Colab. Ambas personas disponen de casi todo el día.

**Estado (sáb 28):** el código, las pruebas, el notebook, el README y la base del informe ya están en esta carpeta. Las pruebas pasan y los scripts corren con datos sintéticos; **falta ejecutarlos con DermaMNIST**.

## Dataset

DermaMNIST es público; no hay que pedirlo ni subirlo al repo. La librería `medmnist` lo descarga desde Zenodo la primera vez:

```python
!pip install -q medmnist
from medmnist import DermaMNIST

train = DermaMNIST(split="train", download=True)   # también "val" y "test"
imgs, y = train.imgs, train.labels.ravel()         # (7007, 28, 28, 3) y (7007,)
```

Usar el tamaño por defecto (28×28). En Colab se vuelve a descargar en cada sesión nueva. Licencia CC BY-NC 4.0 (uso no comercial). Fuentes: [Zenodo](https://zenodo.org/records/10519652), [GitHub de MedMNIST](https://github.com/MedMNIST/MedMNIST).

## 1. Qué hay que entregar

| Entregable | Detalle |
|---|---|
| Código | Carga y preprocesamiento, LBP, HOG, regresión logística OvR, métricas y experimentos, todo desde cero con NumPy |
| Informe | LaTeX formato IEEE, máximo 6 páginas |
| README | Instrucciones de ejecución |

**Prohibido:** `sklearn` (modelo y métricas), `skimage.feature.hog`, `skimage.feature.local_binary_pattern`. Tampoco usar `medmnist.Evaluator` (por dentro usa sklearn) ni `scipy.optimize.fmin_bfgs`, porque el bucle de entrenamiento debe ser propio.

## 2. Repo + Colab

El código vive en archivos `.py` dentro del repo. Colab solo ejecuta. Así se evitan los conflictos de Git al editar a la vez un mismo `.ipynb`.

```
README.md, requirements.txt, .gitignore, PLAN.md
src/            config, datos, lbp, hog (A) · modelo, metricas, graficas (B) · utilidades
experimentos/   exp0_exploracion, exp1_representaciones (A) · exp2_hiperparametros, exp3_test (B)
tests/          test_caracteristicas (A) · test_modelo (B)
notebooks/      practica.ipynb (clona, instala y ejecuta todo)
informe/        main.tex, refs.bib
resultados/     se crea al ejecutar
```

En la primera celda de `notebooks/practica.ipynb` hay que poner el usuario y el nombre del repo.

**Reglas de Git**
- `main` siempre ejecuta. Cada persona toca solo sus archivos, con commits pequeños y `git pull` antes de cada push.
- Por el plazo no hay Pull Requests obligatorios: la revisión cruzada se hace en la integración.
- Editar los `.py` en local (VS Code) y hacer push. En Colab, `git pull` y ejecutar.
- Un solo notebook, y lo edita una persona a la vez.
- Si el repo es privado, clonar con un token guardado en *Secrets* de Colab, nunca escrito en una celda.

## 3. Cómo funciona el código

### Interfaces

| Función | Entrada → salida |
|---|---|
| `cargar_datos(splits)` | → `{split: (imágenes (N,28,28,3), y (N,))}` |
| `a_gris(imgs)` | → `(N,28,28)` float en [0,1] |
| `extraer(G, nombre)` | `pixeles` 784, `lbp` 236, `hog` 324, `hog_lbp` 560 |
| `preparar(Xtr, *otros)` | estandariza con media y desviación **de train** y añade la columna de unos |
| `ClasificadorOvR(7, lam, ponderar).entrenar(X, y, lr, epocas)` | → historial de costo `(7, épocas+1)` |
| `.predecir_proba(X)` / `.predecir(X)` | → `(N,7)` / `(N,)` |
| `evaluar(y, y_pred)` | → matriz de confusión y todas las métricas |

### Decisiones de diseño (revísenlas y cámbienlas si no están de acuerdo)

| Tema | Decisión | Motivo |
|---|---|---|
| LBP | Uniforme, radio 1, 8 vecinos, 59 bins, 2×2 regiones → **236** | Cae en el rango pedido y conserva algo de ubicación |
| HOG | Celdas 7×7, 9 bins en [0, π), bloques 2×2 con norma L2 → **324** | Cae en el rango pedido |
| Estandarización | Después de llevar a [0,1], en las 4 representaciones | Escalas comparables y mejor convergencia |
| Desbalance | Todas las muestras; se compara sin ponderar y ponderado | Responde la entrega parcial con datos |
| Criterio de selección | **F1 macro en validación** | La exactitud la domina la clase mayoritaria |
| Hiperparámetros base | `lr=0.01`, 1000 épocas, `λ=0`, θ en ceros | Una tasa moderada reduce el riesgo de que el costo oscile; `exp1` avisa si ocurre |
| L2 | `(λ/2)·Σθ²`, **sin el sesgo** | Fórmula del enunciado |

**Referencia obligada:** los nevus son cerca del 67 % de entrenamiento (confirmarlo con `exp0`). Predecir siempre "nevus" ya da una exactitud parecida, pero solo 14 % de exactitud balanceada. `exp1` incluye esa línea base.

### Qué reutilizar y qué corregir del código de clase

| En los notebooks | Cambio necesario |
|---|---|
| `sigmoide` sin protección | `np.clip(z, -500, 500)` |
| `np.log(h)` puede dar `log(0)` | Recortar `h` a `[1e-15, 1-1e-15]` |
| `np.seterr(all='ignore')` | Quitarlo, porque oculta errores |
| `get_gradiente` (multiclase) regulariza θ₀ y `get_j` no | Excluir el sesgo en ambos |
| Regularización `λ/(2m)` | Usar `λ/2`; los valores de λ no son comparables con los de clase |
| `descenso_gradiente` para por `epsilon` | Número fijo de épocas y guardar el historial |
| `X.mean(0)`, `X.std(0)` sobre los datos que haya | Calcular en train, aplicar a val y test, y evitar dividir por 0 |
| `fmin_bfgs` | Reemplazar por descenso de gradiente propio |
| Bucle del último bloque de `logistica_en_bruto` | Sobrescribe `theta`; la versión correcta es `theta[i,:]` |
| `y.reshape(-1,1)` y `argmax` | Reutilizar; las etiquetas de medmnist vienen `(N,1)`, fijar una sola forma |

## 4. Reparto

| | **Persona A: datos y características** | **Persona B: modelo y evaluación** |
|---|---|---|
| Entiende y puede explicar | `datos.py`, `lbp.py`, `hog.py` | `modelo.py`, `metricas.py`, `graficas.py` |
| Ejecuta | `exp0`, `exp1` | `exp2`, `exp3` |
| Informe | Introducción, Trabajos relacionados, Metodología (datos y características), IV.A | Metodología (clasificador, hiperparámetros, métricas), IV.B, IV.C |
| Discusión | Preguntas 1 y 4 (HOG vs LBP, color) | Preguntas 2 y 3 (sesgo de OvR, métrica clínica) |
| Revisa | El código de B | El código de A |
| Juntas | Setup, IV.D, limitaciones, trabajo futuro, resumen, conclusiones | |

Ambas personas deben poder explicar todo el código, por si hay defensa oral.

## 5. Cronograma (2 días)

### Sábado 28: poner en marcha
- [ ] Juntas: crear el repo, subir la carpeta, invitar a la otra persona
- [ ] Colab: clonar, instalar y correr las pruebas
- [ ] A: `exp0` y después `exp1` (unos 10 min como máximo)
- [ ] Cada quien lee su parte del código y sus pruebas
- [ ] Juntas: revisar la tabla y las curvas de costo; confirmar representación y desbalance
- [ ] B: dejar corriendo `exp2` (20 min a más de 1 h)
- [ ] Abrir Overleaf y subir `informe/`

**Listo cuando:** existen `mejor_representacion.json` y `mejor_config.json`. No den por hecho que gana HOG o la combinación; reporten lo que salga.

### Domingo 29: test e informe

**Mañana**
- [ ] Juntas: revisar `exp2`. Si avisa que ganó la tasa más alta o la última época, ampliar `LRS` o `EPOCAS_MAX` y repetir
- [ ] B: `exp3` en test. Después de verlo no se cambia la configuración
- [ ] Subir `resultados/` al repo y a Overleaf
- [ ] Explicar a la otra persona la parte propia del código

**Tarde y noche: redactar**

| Sección | Páginas | Responsable |
|---|---|---|
| I. Introducción y II. Trabajos relacionados | 0.9 | A |
| III. Metodología | 1.3 | A + B |
| IV.A Representaciones | 0.5 | A |
| IV.B Hiperparámetros y IV.C Test | 1.2 | B |
| IV.D Análisis de errores | 0.4 | Juntas |
| V. Discusión | 0.9 | Repartida |
| Resumen (150–200 palabras, al final), VI. Conclusiones y referencias | 0.8 | Juntas |

**Listo al terminar el día:** borrador completo del PDF.

### Lunes 30: cierre, entregar antes de las 20:00
- [ ] Cada persona revisa lo que escribió la otra
- [ ] Cada tabla o figura lleva una frase que diga qué se observa
- [ ] La discusión responde: por qué ganó la representación, clases difíciles, validación vs. test, sobreajuste, limitaciones, mejoras
- [ ] Metodología declara la estandarización y la ponderación
- [ ] Verificar las 4 referencias de `refs.bib` en la fuente original
- [ ] Desde un Colab limpio, "Ejecutar todo" reproduce las cifras del informe
- [ ] PDF compila y tiene 6 páginas o menos
- [ ] Subir PDF, código y README a la plataforma

## 6. Control contra la rúbrica

| Criterio | Pts | Dónde se cubre | Responsable |
|---|---|---|---|
| Clasificador | 20 | `modelo.py` + prueba de gradiente | B |
| LBP y HOG | 15 | `lbp.py`, `hog.py` + pruebas | A |
| Experimentos | 15 | `exp1`, `exp2`, `exp3` | A + B |
| Métricas | 10 | `metricas.py` + ejemplo a mano | B |
| Resultados | 15 | Sección IV | A + B |
| Discusión | 15 | Sección V | A + B |
| Formato IEEE | 5 | `informe/` | Juntas |
| Reproducibilidad | 5 | README, semillas, versiones | Juntas |

Penalizaciones a evitar: usar sklearn (−30), omitir la matriz de confusión (−10), comparar menos de 3 representaciones (−15), no seguir la estructura IEEE (hasta −10).

## 7. Por confirmar
- Quién es A y quién es B.
- Si la "entrega parcial" sobre el desbalance se entrega aparte o va dentro del informe.
