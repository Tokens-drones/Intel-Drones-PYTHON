# FP16 vs INT8 (OpenVINO) en CPU e iGPU Intel — YOLO26s, personas

Todos los números salen de ejecuciones reales (`results_fp16_int8.json` y las salidas crudas de `benchmark_app/`). Lo que no se pudo medir aparece como **N/D** con su razón. Base PyTorch y FP32 ya no entran en esta comparación (sus resultados siguen en `RESULTADOS.md`).

## 0. Problema de la entrada distinta (rect vs. cuadrado)

Con un frame crudo de 640×360, el tensor que llega al modelo es: `.pt` → `[1, 3, 384, 640]`, OpenVINO FP16 → `[1, 3, 640, 640]`, OpenVINO INT8 → `[1, 3, 640, 640]`. **El problema existía**: OpenVINO procesaba 66.7 % más píxeles que `.pt`. En esta comparación cada frame se pasa por letterbox a 640×640 **antes** de `predict`, así FP16 e INT8 reciben exactamente la misma imagen.

## 1. Tabla principal: FP16 vs. INT8 en CPU (benchmark con video)

Mediana de 5 corridas de 1000 frames; entrada letterbox 640×640; Ultralytics `predict`, configuración de núcleos por defecto.

| Métrica | OpenVINO FP16 (antes) | OpenVINO INT8 (calibración limpia) | Cambio / Mejora |
|---|---|---|---|
| Latencia promedio por frame (ms) | 56.69 | 23.18 | −59.1 % |
| Latencia p95 (ms) | 69.65 | 25.31 | −63.7 % |
| Rendimiento (FPS) | 17.64 | 43.12 | 2.45× speedup |
| mAP@50 (COCO val2017, persona) | 81.78 % | 81.48 % | -0.29 pp |
| mAP@50-95 | 59.54 % | 58.85 % | -0.68 pp |
| Precision | 84.26 % | 83.35 % | -0.91 pp |
| Recall | 71.47 % | 71.67 % | +0.20 pp |
| CPU media / RAM media | 1556 % / 1054 MB | 662 % / 1009 MB | CPU −57 % · RAM −4.2 % |
| Confianza promedio / detecciones en 1000 frames | 0.5878 / 14930 | 0.5879 / 16122 | +0.01 % / +8.0 % |
| Tamaño en disco (`.xml` + `.bin`, MB) | 19.52 | 10.48 | −46.3 % |

CPU % = porcentaje de un núcleo lógico (100 % = 1 núcleo). RAM = RSS del proceso completo.

Desglose de latencia (`results[0].speed`, ms): FP16 preprocess 2.07 / inference 53.62 / postprocess 0.73; INT8 preprocess 2.41 / inference 19.98 / postprocess 0.80.

Variabilidad de las corridas:

| Modelo | Corrida | FPS | Latencia media (ms) | p95 (ms) | CPU % | Hilos |
|---|---|---|---|---|---|---|
| FP16 | 1 | 18.40 | 54.34 | 65.33 | 1574 | 24 |
| FP16 | 2 | 17.64 | 56.69 | 73.14 | 1552 | 24 |
| FP16 | 3 | 18.01 | 55.52 | 68.04 | 1563 | 24 |
| FP16 | 4 | 17.58 | 56.87 | 69.65 | 1556 | 24 |
| FP16 | 5 | 17.34 | 57.64 | 70.76 | 1541 | 24 |
| INT8 | 1 | 44.42 | 22.50 | 23.65 | 695 | 8 |
| INT8 | 2 | 41.76 | 23.93 | 28.14 | 653 | 8 |
| INT8 | 3 | 43.12 | 23.18 | 24.87 | 662 | 8 |
| INT8 | 4 | 43.62 | 22.91 | 25.31 | 690 | 8 |
| INT8 | 5 | 42.77 | 23.36 | 25.67 | 658 | 8 |

### Precisión en COCO val2017 (solo clase persona)

`model.val(data="benchmarks/coco_val_person.yaml", classes=[0], imgsz=640, batch=1, device="cpu")` sobre las 5,000 imágenes de val2017.

| Modelo | Precision | Recall | mAP@50 | mAP@50-95 |
|---|---|---|---|---|
| OpenVINO FP16 | 84.26 % | 71.47 % | 81.78 % | 59.54 % |
| OpenVINO INT8 nuevo (calibración coco128, limpia) | 83.35 % | 71.67 % | 81.48 % | 58.85 % |
| OpenVINO INT8 viejo (**calibración sesgada**: val2017, el mismo set del mAP; solo referencia) | 83.44 % | 71.73 % | 81.45 % | 58.77 % |

Calibración del INT8 nuevo: 128 imágenes de `coco128` (COCO **train**, ajenas a val2017), NNCF vía Ultralytics, `int8=True`, `imgsz=640`, estático, batch 1. Ultralytics avisa que recomienda >300 imágenes; coco128 trae 128. Peso en disco: FP16 19.52 MB, INT8 nuevo 10.48 MB, INT8 viejo 10.48 MB.

## 2. `benchmark_app` de OpenVINO (1000 inferencias, entrada fija 1×3×640×640)

| Modelo | Dispositivo | Hint | Núcleos | Iteraciones (línea del log) | Lat. media (ms) | Mediana (ms) | Mín (ms) | Máx (ms) | Throughput (FPS) | Hilos |
|---|---|---|---|---|---|---|---|---|---|---|
| FP16 | CPU | latency | default | `Count:            1000 iterations` | 52.34 | 51.32 | 41.14 | 127.49 | 19.00 | 24 |
| FP16 | CPU | latency | pcore_only | `Count:            1000 iterations` | 58.50 | 56.78 | 52.13 | 96.37 | 16.99 | 8 |
| FP16 | CPU | latency | threads_8 | `Count:            1000 iterations` | 54.70 | 54.42 | 50.71 | 87.94 | 18.16 | 8 |
| FP16 | CPU | throughput | default | `Count:            1000 iterations` | 335.85 | 303.81 | 163.21 | 609.26 | 23.74 | 32 |
| INT8 | CPU | latency | default | `Count:            1000 iterations` | 18.97 | 18.91 | 16.87 | 23.97 | 51.96 | 8 |
| INT8 | CPU | latency | pcore_only | `Count:            1000 iterations` | 18.89 | 18.82 | 17.22 | 21.14 | 52.18 | 8 |
| INT8 | CPU | latency | threads_8 | `Count:            1000 iterations` | 18.77 | 18.75 | 17.19 | 24.29 | 52.52 | 8 |
| INT8 | CPU | throughput | default | `Count:            1000 iterations` | 108.90 | 79.17 | 60.51 | 270.71 | 73.09 | 32 |
| FP16 / INT8 | iGPU | latency / throughput | — | N/D | N/D | N/D | N/D | N/D | N/D | N/D |

iGPU: N/D — los dispositivos GPU de OpenVINO no son Intel: {'GPU': 'NVIDIA GeForce RTX 4060 Laptop GPU (dGPU)'}. Ver sección 4.

En `-hint throughput` OpenVINO redondea las iteraciones al número de peticiones en paralelo; la columna de iteraciones es la línea literal del log. Las salidas crudas están en `benchmark_app/`.

Speedup de INT8 sobre FP16 en CPU con `benchmark_app`: latencia (mediana) 2.71×, throughput 3.08×.

## 3. Núcleos de la CPU (i9-14900HX híbrida): default / `PCORE_ONLY` / 8 hilos

Benchmark de video (5 corridas × 1000 frames, mediana) con el mismo modelo compilado por `openvino.Core().compile_model` y reemplazado dentro de Ultralytics (mismo pre/postproceso en las 3). `benchmark_app` con `-hint latency -niter 1000` y `-load_config`.

| Modelo | Configuración | Hilos reales | Lat. media video (ms) | p95 video (ms) | FPS video | CPU % video | `benchmark_app` mediana (ms) | `benchmark_app` FPS |
|---|---|---|---|---|---|---|---|---|
| FP16 | Default (sin tocar) | 24 | 56.69 | 70.85 | 17.64 | 1556 | 51.32 | 19.00 |
| FP16 | `SCHEDULING_CORE_TYPE: PCORE_ONLY` | 8 | 56.42 | 59.63 | 17.72 | 735 | 56.78 | 16.99 |
| FP16 | `INFERENCE_NUM_THREADS: 8` | 8 | 55.15 | 57.14 | 18.13 | 736 | 54.42 | 18.16 |
| INT8 | Default (sin tocar) | 8 | 22.31 | 24.31 | 44.80 | 661 | 18.91 | 51.96 |
| INT8 | `SCHEDULING_CORE_TYPE: PCORE_ONLY` | 8 | 21.73 | 23.33 | 45.98 | 691 | 18.82 | 52.18 |
| INT8 | `INFERENCE_NUM_THREADS: 8` | 8 | 21.99 | 23.21 | 45.44 | 691 | 18.75 | 52.52 |

- **FP16**: gana `threads_8` por latencia media en video: media 55.15 ms vs. 56.69 ms del default (-2.7 %), p95 57.14 vs. 70.85 ms (-19.4 %), CPU 736 % vs. 1556 % (−53 %); mejora clara (en la media o en el p95).
- **INT8**: gana `pcore_only` por latencia media en video: media 21.73 ms vs. 22.31 ms del default (-2.6 %), p95 23.33 vs. 24.31 ms (-4.0 %), CPU 691 % vs. 661 % (+5 %); diferencia pequeña (<10 %), cercana al ruido de las corridas: no justifica cambiar el default.

## 4. iGPU Intel

Decisión del equipo: por ahora no se usará la iGPU; por eso no hay pruebas de punta a punta en GPU.

**N/D.** OpenVINO no ve la iGPU Intel: los dispositivos GPU de OpenVINO no son Intel: {'GPU': 'NVIDIA GeForce RTX 4060 Laptop GPU (dGPU)'}.

- Dispositivos OpenVINO en esta máquina: `{'CPU': 'Intel(R) Core(TM) i9-14900HX', 'GPU': 'NVIDIA GeForce RTX 4060 Laptop GPU (dGPU)'}`. El `GPU` que aparece es la **NVIDIA RTX 4060 (dGPU)**, que no cuenta para esta comparación y no se usó.
- Hardware PCI: Intel Corporation Raptor Lake-S UHD Graphics (rev 04); NVIDIA Corporation AD107M [GeForce RTX 4060 Max-Q / Mobile] (rev a1). La iGPU existe pero falta el runtime OpenCL de Intel.
- Falta instalar en Fedora (necesita `sudo`, no se instaló):

```bash
sudo dnf install intel-opencl intel-level-zero intel-compute-runtime
```

  Después hay que **abrir una sesión/terminal nueva** (y, si hace falta, estar en el grupo `render`: `sudo usermod -aG render $USER`). Se comprueba con `python -c "import openvino as ov; c=ov.Core(); [print(d, c.get_property(d,'FULL_DEVICE_NAME')) for d in c.available_devices]"`; debe aparecer un `GPU` (o `GPU.0`) llamado «Intel(R) Graphics [RPL-S]». Con la dGPU NVIDIA también visible, los scripts eligen por nombre el dispositivo Intel.
- Cuando esté instalado solo se corre este paso: `python benchmarks/run_benchmark_app.py --only-gpu`, `python benchmarks/benchmark_fp16_int8.py --suite gpu`, `python benchmarks/e2e_test.py --label int8_gpu --precision INT8 --device GPU --fps 5` (y `fp16_gpu`, 5 y 10 fps) y `python benchmarks/make_report_fp16_int8.py`. Con `CACHE_DIR` activo, el reporte separa el tiempo de compilación de la primera carga.

## 5. Prueba de punta a punta (hub + visión + control + `fake_unity --video`)

3 drones, 60 s, `fake_unity --video videoplayback.mp4 --height 360`; frames/s es **por dron**. "Latencia de visión (hub)" es `vision_rtt_ms` del snapshot de `stats` del hub (últimas 500 respuestas), como en la referencia de FP16.

### A 5 fps por dron

| Métrica | FP16 (reportado antes) | FP16 CPU (re-medido) | INT8 CPU | FP16 iGPU | INT8 iGPU |
|---|---|---|---|---|---|
| Frames recibidos / a visión | 913 / 785 | 860 / 860 | 860 / 860 | N/D | N/D |
| `frames_dropped` | 128 | 0 | 0 | N/D | N/D |
| Latencia de visión en el hub (prom / p95, ms) | 85.9 / 102.8 | 53.7 / 63.2 | 17.9 / 21.2 | N/D | N/D |
| `inference_ms` (prom / p95) | 79.7 / 95.1 | 51.2 / 60.3 | 16.2 / 19.3 | N/D | N/D |
| Captura → detección en Unity (prom / p95, ms) | 259.7 / 299.2 | 55.0 / 65.4 | 19.3 / 22.8 | N/D | N/D |
| Errores (contador del hub / líneas de error en logs) | N/D (dato previo) | 0 / 0 | 0 / 0 | N/D | N/D |

### A 10 fps por dron

| Métrica | FP16 (reportado antes) | FP16 CPU (re-medido) | INT8 CPU | FP16 iGPU | INT8 iGPU |
|---|---|---|---|---|---|
| Frames recibidos / a visión | 1689 / 719 | 1643 / 943 | 1646 / 1646 | N/D | N/D |
| `frames_dropped` | 967 | 700 | 0 | N/D | N/D |
| Latencia de visión en el hub (prom / p95, ms) | 90.9 / 123.6 | 65.8 / 81.7 | 18.9 / 20.1 | N/D | N/D |
| `inference_ms` (prom / p95) | 86.3 / 113.0 | 61.5 / 76.9 | 16.9 / 17.9 | N/D | N/D |
| Captura → detección en Unity (prom / p95, ms) | 188.8 / 223.4 | 157.1 / 179.7 | 20.5 / 21.8 | N/D | N/D |
| Errores (contador del hub / líneas de error en logs) | N/D (dato previo) | 0 / 0 | 0 / 0 | N/D | N/D |

Nota sobre FP16: la columna "reportado antes" son los datos que el equipo ya tenía; no se pudieron reproducir en esta sesión (el FP16 re-medido es más rápido: `inference_ms` ~51 ms vs. ~80 ms a 5 fps). Se desconocen las condiciones de esa corrida (carga de la máquina, otra configuración); la comparación justa es FP16 re-medido vs. INT8, medidos hoy en la misma máquina y con el mismo procedimiento. La gráfica usa los datos re-medidos.

Nota: con 3 drones a 10 fps entran 30 frames/s al hub; si visión no alcanza, el hub reemplaza el frame pendiente por uno más nuevo (`frames_dropped`) y la latencia captura → detección sube por la espera, no por la inferencia.

## Ficha de hardware

- CPU: Intel(R) Core(TM) i9-14900HX — 8 P-cores + 16 E-cores (24 núcleos físicos, 32 hilos) (`lscpu`: 24 núcleos físicos / 32 lógicos). CPU híbrida; OpenVINO usa AVX2 + DL Boost (VNNI) para INT8 (sin AMX en este procesador).
- GPU (PCI): Intel Corporation Raptor Lake-S UHD Graphics (rev 04); NVIDIA Corporation AD107M [GeForce RTX 4060 Max-Q / Mobile] (rev a1)
- Dispositivos que ve OpenVINO: `{'CPU': 'Intel(R) Core(TM) i9-14900HX', 'GPU': 'NVIDIA GeForce RTX 4060 Laptop GPU (dGPU)'}` (la dGPU NVIDIA no se usó en ninguna prueba)
- RAM: 15.2 GB · SO: Fedora Linux 45 (Workstation Edition) · kernel 7.3.6-300.fc45.x86_64
- Equipo: laptop ASUS ROG Strix G16.

## Condiciones exactas

- Video: `videoplayback.mp4` (640×360, 25 fps, 341 frames únicos); cada frame pasa por letterbox a **640×640** (relleno gris 114, centrado) **antes** de `predict`, fuera del tiempo medido.
- 1000 frames medidos por corrida (el video en ciclo), 20 de warm-up que no cuentan, 5 repeticiones (mediana), cada una en un proceso nuevo, una tras otra, nunca en paralelo.
- `imgsz=640`, `classes=[0]`, `conf=0.3`, `device="cpu"`. Latencia: `time.perf_counter()` alrededor de `model.predict`. FPS = frames / tiempo total. CPU % y RAM con `psutil` en un hilo aparte (cada 0.1 s).
- `PERFORMANCE_HINT: LATENCY` en todas las configuraciones (el de Ultralytics y el de `benchmark_app -hint latency`).
- `benchmark_app`: entrada fija 1×3×640×640 (valores aleatorios), `-niter 1000`.
- Versiones: Python 3.15.2, ultralytics 8.4.230, openvino 2026.5.0-23836-f36b4c17f38-releases/2026/5, nncf 3.5.0, torch 2.15.0+cpu, opencv 5.1.0, numpy 2.5.5.
- FP16: `export_openvino.py FP16` (640, estático, batch 1). INT8: `export_openvino.py INT8` (`int8=True`, `data="coco128.yaml"`, 640, estático, batch 1). mAP medido en COCO val2017, conjunto distinto del de calibración.
- Comparaciones: INT8 puede cambiar el número de detecciones por el umbral `conf=0.3`; la precisión real se juzga con el mAP.

Sobre la gráfica: a 5 fps por dron (15 frames/s en total) tanto FP16 como INT8 alcanzan la carga ofrecida, por eso los paneles de FPS y `frames_dropped` empatan (14.3 FPS y 0); la diferencia a 5 fps está en la latencia. A 10 fps sí se separan (sección 5).

![chart](fp16_vs_int8_chart.png)
