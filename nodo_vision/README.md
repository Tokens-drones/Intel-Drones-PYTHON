# nodo_vision — detección de personas con YOLO26s + OpenVINO

El modelo del proyecto es **YOLO26s en OpenVINO INT8** (calibrado con `coco128`), corriendo en CPU.
Cada precisión vive en su carpeta (ignoradas por git; se generan localmente):

| Precisión | Carpeta | Cómo se genera |
|---|---|---|
| INT8 (default) | `yolo26s_int8_openvino_model/` | `python export_openvino.py INT8` |
| FP16 | `yolo26s_openvino_model/` | `python export_openvino.py FP16` |

## Instalación

```bash
cd nodo_vision
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt   # versiones fijas: detector, exportación (NNCF), benchmark y pruebas
python export_openvino.py FP16 INT8
```

Necesitas `yolo26s.pt` en esta carpeta. La calibración INT8 usa `coco128` (imágenes de COCO *train*,
~7 MB): Ultralytics lo descarga solo la primera vez.

### Windows: UTF-8

Los scripts leen y escriben texto en español con `encoding="utf-8"`, pero la consola y los `print`
de Windows usan otra codificación por defecto. Corre siempre con UTF-8 activado:

```powershell
$env:PYTHONUTF8=1          # PowerShell (en cmd: set PYTHONUTF8=1)
python export_openvino.py INT8
# o, sin variable de entorno:
python -X utf8 export_openvino.py INT8
```

## Configuración (`config.py`)

| Opción | Valor por defecto | Variable de entorno | Para qué |
|---|---|---|---|
| `MODEL_PRECISION` | `"INT8"` | `VISION_MODEL_PRECISION` | `"INT8"` o `"FP16"`; elige la carpeta del modelo en `MODEL_PATHS` |
| `INFERENCE_DEVICE` | `"CPU"` | `VISION_DEVICE` | `"CPU"` o `"GPU"` (iGPU Intel; la dGPU NVIDIA no se usa) |
| `CPU_CORE_MODE` | ver `config.py` | `VISION_CPU_CORE_MODE` | configuración de núcleos de la CPU híbrida |
| `CONFIDENCE_THRESHOLD` | `0.30` | — | umbral de confianza |

Las rutas se resuelven respecto a esta carpeta con `pathlib`, así que el detector se puede importar
desde cualquier directorio.

## Uso

```bash
python detector.py                 # prueba local con videoplayback.mp4
VISION_MODEL_PRECISION=FP16 python detector.py   # Windows PowerShell: $env:VISION_MODEL_PRECISION="FP16"
```

El nodo conectado al hub es `../websocket/vision_node.py` (ver el README de la raíz).

## Benchmarks (`benchmarks/`)

Todo se corre desde `nodo_vision/`, con el venv activado y `PYTHONUTF8=1` en Windows.

| Script | Qué hace |
|---|---|
| `benchmarks/validate_coco.py [modelo...]` | mAP/Precision/Recall en COCO val2017 (clase persona) |
| `benchmarks/run_benchmark_app.py [--only-gpu]` | `benchmark_app` de OpenVINO, 1000 inferencias, CPU (+ iGPU si aparece) |
| `benchmarks/benchmark_fp16_int8.py --suite ultra\|cores\|gpu\|letterbox-check` | video, letterbox 640×640, 1000 frames, 5 corridas |
| `benchmarks/e2e_test.py --label int8_cpu --precision INT8 --device CPU --fps 5` | hub + visión + control + `fake_unity --video` |
| `benchmarks/make_report_fp16_int8.py` | genera `results/RESULTADOS_FP16_vs_INT8.md`, la gráfica y `results_fp16_int8.json` |

`benchmarks/benchmark.py`, `export_variants.py` y `make_report.py` son la comparación anterior
(Base vs. OpenVINO FP32/FP16/INT8); sus resultados siguen en `benchmarks/results/RESULTADOS.md`.
`e2e_test.py` necesita Agentpy para `control_node.py` (está en `../control_central/requirements.txt`).

### Precisión y la dGPU NVIDIA

OpenVINO puede listar la RTX 4060 como `GPU` (por OpenCL de NVIDIA). **No se usa**: los scripts
solo aceptan un dispositivo GPU cuyo nombre contenga "Intel". Para la iGPU hace falta el runtime
OpenCL de Intel (Fedora: `sudo dnf install intel-opencl intel-level-zero intel-compute-runtime`).
