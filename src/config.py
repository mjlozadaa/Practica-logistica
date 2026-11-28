"""Parámetros del proyecto. Los scripts los leen de aquí."""
from pathlib import Path

SEED = 42
NUM_CLASES = 7

# Mismo orden que las etiquetas 0..6 de medmnist (se comprueba en exp0).
CLASES = [
    "Queratosis actínica",
    "Carcinoma basocelular",
    "Queratosis benigna",
    "Dermatofibroma",
    "Melanoma",
    "Nevus melanocítico",
    "Lesión vascular",
]
ABREVIATURAS = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]

# Descriptores
LBP_REGIONES = 2      # 2x2 regiones x 59 bins = 236
HOG_CELDA = 7         # celdas de 7x7 píxeles
HOG_BINS = 9          # orientaciones en [0, pi)
HOG_BLOQUE = 2        # bloques de 2x2 celdas, paso 1 -> 324

# Entrenamiento base (igual para las 4 representaciones)
LR_BASE = 0.01
EPOCAS_BASE = 1000
LAMBDA_BASE = 0.0

# Búsqueda de hiperparámetros (exp2)
LRS = [0.001, 0.01, 0.1]
LAMBDAS = [0.0, 0.001, 0.01]
EPOCAS_MAX = 3000
INTERVALO = 50        # cada cuántas épocas se mide en validación

RESULTADOS = Path(__file__).resolve().parents[1] / "resultados"
