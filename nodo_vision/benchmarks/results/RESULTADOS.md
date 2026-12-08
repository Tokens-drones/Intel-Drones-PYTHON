# Resultados: modelo base vs. OpenVINO (FP32 / FP16 / INT8), YOLO26s, personas

Todos los números salen de ejecuciones reales (ver `results.json` / `results.csv`). Medianas de 5 corridas.

## Tabla principal: Base vs. OpenVINO FP16 (el modelo del proyecto)

| Métrica | Modelo Normal (Base) | Modelo Optimizado (OpenVINO FP16) | Cambio / Mejora (%) |
|---|---|---|---|
| Latencia promedio por frame (ms) | 42.42 | 60.02 | +41.5 % |
| Latencia percentil p95 (ms) | 45.43 | 70.73 | +55.7 % |
| Rendimiento / Throughput (FPS) | 23.56 | 16.66 | 0.71× speedup |
| Precisión del modelo (mAP@50 en COCO, persona) | 82.13 % | 81.78 % | −0.44 % (-0.36 pp) |
| Confianza promedio en el video | 0.5885 | 0.5873 | −0.20 % |
| Uso promedio de CPU / RAM | 793 % / 734 MB | 1522 % / 834 MB | CPU 1.92× · RAM +13.6 % |
| Tamaño del modelo en disco (MB) | 20.42 | 19.52 | −4.4 % |

CPU % = porcentaje de un núcleo lógico (100 % = 1 núcleo; >100 % son varios núcleos). RAM = RSS del proceso.

## Comparación completa de todos los modos

| Modelo | FPS | vs. base | Latencia media (ms) | p95 (ms) | mAP@50 | Conf. media | Detecciones |
|---|---|---|---|---|---|---|---|
| Base (PyTorch .pt) | 23.56 | 1.00× | 42.42 | 45.43 | 82.13 % | 0.5885 | 4212 |
| OpenVINO FP32 | 16.85 | 0.72× | 59.32 | 70.18 | 81.79 % | 0.5867 | 4485 |
| OpenVINO FP16 | 16.66 | 0.71× | 60.02 | 70.73 | 81.78 % | 0.5873 | 4493 |
| OpenVINO INT8 | 39.80 | 1.69× | 25.11 | 27.45 | 81.45 % | 0.5887 | 4953 |

## Peso del modelo y uso de recursos

| Modelo | Peso en disco (MB) | vs. base | RAM media (MB) | RAM pico (MB) | CPU media (%) | CPU pico (%) |
|---|---|---|---|---|---|---|
| Base (PyTorch .pt) | 20.42 | +0.0 % | 734 | 742 | 793 | 808 |
| OpenVINO FP32 | 38.44 | +88.2 % | 851 | 855 | 1537 | 1696 |
| OpenVINO FP16 | 19.52 | −4.4 % | 834 | 838 | 1522 | 1694 |
| OpenVINO INT8 | 10.48 | −48.7 % | 789 | 794 | 654 | 684 |

Peso en disco: `.pt` para el base; suma de `.xml` + `.bin` para OpenVINO. RAM = RSS del proceso completo (incluye Python, torch/openvino y los 300 frames cargados).

## Desglose de latencia (`results[0].speed`, medias en ms)

| Modelo | Preprocess | Inference | Postprocess |
|---|---|---|---|
| Base (PyTorch .pt) | 0.38 | 40.15 | 0.57 |
| OpenVINO FP32 | 2.22 | 56.29 | 0.76 |
| OpenVINO FP16 | 2.28 | 56.71 | 0.77 |
| OpenVINO INT8 | 2.68 | 21.31 | 0.86 |

## Precisión en COCO val2017 (solo clase persona)

`model.val(classes=[0], imgsz=640, batch=1, device="cpu", conf=0.001, iou=0.7)` sobre las 5,000 imágenes de val2017.

| Modelo | Precision | Recall | mAP@50 | mAP@50-95 | Inference `val` (ms/img) |
|---|---|---|---|---|---|
| Base (PyTorch .pt) | 83.72 % | 72.36 % | 82.13 % | 59.57 % | 66.97 |
| OpenVINO FP32 | 84.36 % | 71.46 % | 81.79 % | 59.54 % | 60.44 |
| OpenVINO FP16 | 84.26 % | 71.47 % | 81.78 % | 59.54 % | 66.74 |
| OpenVINO INT8 | 83.44 % | 71.73 % | 81.45 % | 58.77 % | 19.74 |

![PR](coco_PR_curve_openvino_fp16.png)

## Ficha de hardware

Pruebas realizadas en Intel(R) Core(TM) i9-14900HX (24 núcleos físicos / 32 lógicos), NVIDIA GeForce RTX 4060 Laptop GPU (dGPU) (visible para OpenVINO, no usada), 15.2 GB RAM, Fedora Linux 45 (Workstation Edition) (kernel Linux 7.3.6-300.fc45.x86_64), resolución 640×640, OpenVINO en CPU.

OpenVINO reporta `GPU` = «NVIDIA GeForce RTX 4060 Laptop GPU (dGPU)», que no es una iGPU/GPU Intel, por lo que **no** se corrió la variante en GPU (N/D).

## Condiciones exactas

- Video: `videoplayback.mp4` (640×360, 25 fps), primeros 300 frames, cargados en memoria antes de medir.
- Warm-up: 20 frames que no cuentan. Repeticiones: 5 (mediana), cada corrida en un proceso nuevo, una tras otra (nunca en paralelo).
- `imgsz=640`, `classes=[0]`, `conf=0.3`, `device="cpu"` en todos los modelos.
- Latencia: `time.perf_counter()` alrededor de `model.predict` (extremo a extremo); FPS = frames / tiempo total.
- Recursos: `psutil`, hilo aparte, muestreo cada 0.1 s durante la fase medida.
- Versiones: Python 3.15.2, ultralytics 8.4.230, openvino 2026.5.0-23836-f36b4c17f38-releases/2026/5, torch 2.15.0+cpu, opencv 5.1.0.
- FP16: `export_openvino.py` del proyecto (FP16, 640, estático, batch 1). FP32: `half=False`. INT8: `int8=True` (NNCF) con calibración de ~300 imágenes de COCO val2017 (`fraction=0.06`), **el mismo conjunto con el que se mide el mAP**, lo que puede favorecer ligeramente al INT8.

## Variabilidad de las corridas

| Modelo | Corrida | FPS | Latencia media (ms) | p95 (ms) |
|---|---|---|---|---|
| Base (PyTorch .pt) | 1 | 25.04 | 39.92 | 45.43 |
| Base (PyTorch .pt) | 2 | 23.45 | 42.63 | 45.27 |
| Base (PyTorch .pt) | 3 | 23.56 | 42.42 | 47.60 |
| Base (PyTorch .pt) | 4 | 24.23 | 41.27 | 44.26 |
| Base (PyTorch .pt) | 5 | 22.61 | 44.20 | 47.40 |
| OpenVINO FP32 | 1 | 17.83 | 56.07 | 66.78 |
| OpenVINO FP32 | 2 | 17.14 | 58.35 | 70.18 |
| OpenVINO FP32 | 3 | 16.79 | 59.54 | 71.21 |
| OpenVINO FP32 | 4 | 16.85 | 59.32 | 67.97 |
| OpenVINO FP32 | 5 | 16.73 | 59.75 | 71.29 |
| OpenVINO FP16 | 1 | 16.68 | 59.92 | 68.37 |
| OpenVINO FP16 | 2 | 16.24 | 61.58 | 72.12 |
| OpenVINO FP16 | 3 | 16.66 | 60.02 | 70.73 |
| OpenVINO FP16 | 4 | 16.84 | 59.38 | 69.84 |
| OpenVINO FP16 | 5 | 16.07 | 62.20 | 80.98 |
| OpenVINO INT8 | 1 | 38.92 | 25.68 | 27.53 |
| OpenVINO INT8 | 2 | 39.64 | 25.21 | 27.45 |
| OpenVINO INT8 | 3 | 39.80 | 25.11 | 27.45 |
| OpenVINO INT8 | 4 | 41.35 | 24.17 | 25.60 |
| OpenVINO INT8 | 5 | 40.69 | 24.56 | 26.43 |

![chart](benchmark_chart.png)
