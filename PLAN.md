# Plan de trabajo: Regresión Logística OvR en DermaMNIST

**Entrega: lunes 30 de noviembre de 2026, 23:59.** Meta: subir todo antes de las 20:00.
**Repo:** https://github.com/mjlozada2003/Practica-logistica

## 1. De qué se trata

Clasificar 7 tipos de lesiones de piel (DermaMNIST, imágenes 28×28) con regresión logística Uno vs Resto hecha desde cero, y comparar 4 representaciones: píxeles, LBP, HOG y HOG+LBP.

**Se entrega:** informe IEEE en PDF (máximo 6 páginas), código y README.

**Prohibido:** `sklearn`, `skimage.feature.hog`, `skimage.feature.local_binary_pattern`, `medmnist.Evaluator` (usa sklearn) y `scipy.optimize.fmin_bfgs` (el entrenamiento debe ser propio).

**Dataset:** es público. El notebook lo descarga solo con `medmnist`. Licencia CC BY-NC 4.0.

## 2. Qué hay en el repo

| Archivo | Contenido |
|---|---|
| `practica.ipynb` | Todo el código: base lista, funciones por implementar, pruebas y experimentos |
| `informe/main.tex`, `informe/refs.bib` | Estructura del informe IEEE |
| `README.md` | Cómo ejecutar |
| `PLAN.md` | Este plan |

## 3. Reparto

| | Persona A: datos y características | Persona B: modelo y evaluación |
|---|---|---|
| Nombre | | |
| Rama | `persona-a` | `persona-b` |
| Secciones del notebook | 1 y 2 | 3 y 4 |
| Informe | Introducción, trabajos relacionados, metodología (datos y características), IV.A | Metodología (clasificador, hiperparámetros, métricas), IV.B, IV.C |
| Discusión (preguntas de reflexión) | 1 (HOG vs LBP) y 4 (color) | 2 (sesgo de OvR) y 3 (métrica clínica) |
| Revisa | El código de B | El código de A |

**Juntas:** análisis de errores, limitaciones, trabajo futuro, resumen y conclusiones. Ambas deben poder explicar todo el código.

### Funciones por implementar

| Persona | Sección | Funciones |
|---|---|---|
| A | 1 | `a_gris`, `preparar` |
| A | 2 | `_tabla_uniforme`, `codigos_lbp`, `extraer_lbp`, `gradientes`, `histogramas_por_celda`, `extraer_hog` |
| B | 3 | En `RegresionLogisticaBinaria`: `sigmoide`, `pesos_muestra`, `costo`, `gradiente`, `entrenar`, `entropia`, `predecir_proba`. En `ClasificadorOvR`: `entrenar`, `historial`, `entropia`, `predecir_proba`, `predecir` |
| B | 4 | `matriz_confusion`, `evaluar`, `confusiones_frecuentes` |

Cada función explica en su docstring qué recibe y qué devuelve. Debajo hay pruebas que muestran `OK`, `PENDIENTE` o `FALLA`. Cada persona puede avanzar sin esperar a la otra.

## 4. Trabajo con ramas

### Preparación (una sola vez, antes de crear las ramas)
1. Subir la base a `main`.
2. En Colab: *Archivo > Abrir cuaderno > GitHub* (marcar repositorios privados si hace falta) y abrir `practica.ipynb` de `main`.
3. *Editar > Configuración del cuaderno*: activar **Omitir la salida de las celdas de código al guardar**.
4. *Archivo > Guardar una copia en GitHub*, rama `main`. Así las dos ramas parten del formato que usa Colab.
5. En GitHub, crear `persona-a` y `persona-b` a partir de `main`.

### Cada día
1. Abrir en Colab el notebook **de tu rama**.
2. Editar **solo las celdas de tus secciones**. No tocar parámetros ni celdas ajenas.
3. Guardar en **tu rama** con *Guardar una copia en GitHub*, **sin salidas**.

### Unir
1. Pull Request de `persona-a` a `main` y fusionar.
2. Pull Request de `persona-b` a `main` y fusionar.
3. Abrir `main` en Colab y comprobar que las 19 pruebas salen `OK`.

**Por qué sin salidas:** en una simulación local, dos ramas que editaban celdas distintas sin salidas se unieron sin conflictos; con salidas guardadas hubo conflictos. No se ha probado guardando desde Colab. Si aparece un conflicto, no editen el archivo a mano: abran `main` en Colab, peguen sus celdas y guarden.

## 5. Cronograma

### Domingo 29, mañana: implementar (4–5 h)

**A**
- [ ] `a_gris`, `preparar` (media y desviación solo de train; sin dividir por cero)
- [ ] LBP: píxeles interiores, 8 vecinos en sentido horario, bit = vecino ≥ centro, patrones con más de 2 transiciones a un solo bin
- [ ] HOG: diferencias centrales, orientación en [0, π), voto por magnitud, bloques con norma L2

**B**
- [ ] Sigmoide con `np.clip`, costo sin `log(0)`, gradiente sin regularizar el sesgo
- [ ] Descenso de gradiente por lotes con historial de costo, y OvR con `argmax`
- [ ] Matriz de confusión y métricas (división por cero = 0)

**Listo cuando:** cada quien tiene sus pruebas en `OK`.

### Domingo 29, tarde: unir y experimentar
- [ ] Revisión cruzada en los Pull Requests y fusión
- [ ] En `main`: ir a la celda 6.3 y usar *Entorno de ejecución > Ejecutar anteriores* (corre todo menos test)
- [ ] Revisar la tabla 6.1 y las curvas de costo
- [ ] Revisar los avisos de 6.2. Si gana el valor más alto o la última época, ampliar `LRS`, `LAMBDAS` (máximo 4 valores cada una) o `EPOCAS_MAX` y repetir
- [ ] Ejecutar 6.3 (test) y la celda de descarga. **Después de ver test no se cambia nada**

Hacer 6.1 a 6.3 en la misma sesión de Colab: cada paso lee archivos del anterior. 6.1 tarda unos minutos y 6.2 entre 20 minutos y más de una hora.

### Domingo 29, noche: informe
Subir `informe/` y la carpeta `resultados/` a Overleaf.

| Sección | Páginas | Responsable |
|---|---|---|
| I. Introducción y II. Trabajos relacionados | 0.9 | A |
| III. Metodología | 1.3 | A + B |
| IV.A Representaciones | 0.5 | A |
| IV.B Hiperparámetros y IV.C Test | 1.2 | B |
| IV.D Análisis de errores | 0.4 | Juntas |
| V. Discusión | 0.9 | Repartida |
| Resumen (150–200 palabras, al final), VI. Conclusiones y referencias | 0.8 | Juntas |

### Lunes 30: cierre
- [ ] Cada tabla o figura tiene una frase que dice qué se observa
- [ ] Metodología declara la estandarización y justifica el manejo del desbalance
- [ ] Nombres y afiliación en el informe
- [ ] Verificar las 4 referencias en la fuente original
- [ ] PDF compila y tiene 6 páginas o menos
- [ ] Desactivar "Omitir la salida", ejecutar todo en un Colab limpio y guardar el notebook **con salidas**
- [ ] Comprobar que las cifras coinciden con las del informe
- [ ] Quitar los comentarios `TODO` y la sección "Estado" del README
- [ ] Subir PDF, código y README a la plataforma

## 6. Decisiones de diseño (revisarlas juntas antes de empezar)

| Tema | Decisión |
|---|---|
| LBP | Uniforme, radio 1, 8 vecinos, 59 bins, 2×2 regiones → 236 valores |
| HOG | Celdas 7×7, 9 bins, bloques 2×2 con norma L2 → 324 valores |
| Estandarización | Después de llevar a [0,1], con estadísticas de train |
| Desbalance | Todas las muestras; comparar sin ponderar y ponderado |
| Criterio de selección | F1 macro en validación |
| Entrenamiento base | `lr=0.01`, 1000 épocas, `λ=0`, θ en ceros |
| L2 | `(λ/2)·Σθ²`, sin el sesgo |

La clase nevus domina el dataset (cerca del 67 %), así que una exactitud parecida se logra prediciendo siempre nevus. Por eso se mira F1 macro y exactitud balanceada.

## 7. Control de la rúbrica

| Criterio | Pts | Dónde | Quién |
|---|---|---|---|
| Clasificador | 20 | Sección 3 | B |
| LBP y HOG | 15 | Sección 2 | A |
| Experimentos | 15 | Secciones 6.1 y 6.2 | Juntas |
| Métricas | 10 | Sección 4 | B |
| Resultados | 15 | Informe IV | A + B |
| Discusión | 15 | Informe V | A + B |
| Formato IEEE | 5 | `informe/` | Juntas |
| Reproducibilidad | 5 | Notebook con salidas y README | Juntas |

**Penalizaciones:** usar sklearn (−30), sin matriz de confusión (−10), menos de 3 representaciones (−15), sin estructura IEEE (hasta −10).

## 8. Por confirmar
- Quién es A y quién es B.
- Si la "entrega parcial" sobre el desbalance se entrega aparte o va dentro del informe.
