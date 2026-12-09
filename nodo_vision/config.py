# Modelo y aceleración OpenVINO
import os
from pathlib import Path

# Rutas relativas a esta carpeta (funcionan sin importar desde dónde se corra)
NODO_VISION_DIR = Path(__file__).resolve().parent

BASE_YOLO_WEIGHTS_PATH = NODO_VISION_DIR / "yolo26s.pt"
INFERENCE_IMAGE_SIZE = 640

# Precisión del modelo: "INT8" (default del proyecto) o "FP16".
# Cada precisión tiene su propia carpeta exportada con export_openvino.py.
# Se puede cambiar sin editar el archivo con la variable de entorno VISION_MODEL_PRECISION.
MODEL_PRECISION = os.environ.get("VISION_MODEL_PRECISION", "INT8").upper()
MODEL_PATHS = {
    "FP16": NODO_VISION_DIR / "yolo26s_openvino_model",
    "INT8": NODO_VISION_DIR / "yolo26s_int8_openvino_model",
}
if MODEL_PRECISION not in MODEL_PATHS:
    raise ValueError(f"MODEL_PRECISION debe ser una de {list(MODEL_PATHS)}, no {MODEL_PRECISION!r}")
OPENVINO_MODEL_PATH = MODEL_PATHS[MODEL_PRECISION]

# INT8: imágenes de calibración de COCO *train* (coco128, ~7 MB; Ultralytics lo descarga solo),
# distintas de val2017 que se usa para medir mAP.
INT8_CALIBRATION_DATA = "coco128.yaml"

# Dispositivo de inferencia: "CPU" o "GPU" (iGPU Intel; la dGPU NVIDIA NO se usa).
# También se puede cambiar con la variable de entorno VISION_DEVICE.
INFERENCE_DEVICE = os.environ.get("VISION_DEVICE", "CPU").upper()

# Núcleos de la CPU híbrida (propiedades de OpenVINO, sin taskset; igual en Windows):
#   "DEFAULT"     no se toca nada (OpenVINO decide; con FP16 llegó a usar 24 hilos)
#   "PCORE_ONLY"  SCHEDULING_CORE_TYPE = PCORE_ONLY
#   "THREADS_8"   INFERENCE_NUM_THREADS = 8
# Con INT8 las tres quedaron dentro de ~3 % (el default ya usa 8 hilos), por eso el default es "DEFAULT".
# Con FP16, "THREADS_8" bajó el p95 y la CPU a la mitad (ver benchmarks/results/RESULTADOS_FP16_vs_INT8.md).
CPU_CORE_MODE = os.environ.get("VISION_CPU_CORE_MODE", "DEFAULT").upper()
CPU_CORE_PROPERTIES = {
    "DEFAULT": {},
    "PCORE_ONLY": {"SCHEDULING_CORE_TYPE": "PCORE_ONLY"},
    "THREADS_8": {"INFERENCE_NUM_THREADS": 8},
}
if CPU_CORE_MODE not in CPU_CORE_PROPERTIES:
    raise ValueError(f"CPU_CORE_MODE debe ser una de {list(CPU_CORE_PROPERTIES)}, no {CPU_CORE_MODE!r}")

# Condición de misión (Intel)
CONFIDENCE_THRESHOLD = 0.30


# Despues se implementara aqui algo para detectar colores de ropa, por ahora solo se detectaremos personas en general
