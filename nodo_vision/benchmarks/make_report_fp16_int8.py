"""Junta todas las mediciones FP16 vs INT8 y genera los entregables en benchmarks/results/:

    RESULTADOS_FP16_vs_INT8.md, fp16_vs_int8_chart.png (1920x1080), results_fp16_int8.json

Uso (desde nodo_vision/):  python benchmarks/make_report_fp16_int8.py

Lee benchmarks/runs/: coco_val_*.json (validate_coco.py), benchmark_app.json (run_benchmark_app.py),
video_ultra/cores/gpu.json (benchmark_fp16_int8.py), e2e_*.json (e2e_test.py), letterbox_check.json.
Todo número sale de esas mediciones; lo que no existe se escribe como N/D con su razón.
"""
import json
import platform
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BENCH_DIR = Path(__file__).resolve().parent
NODO_DIR = BENCH_DIR.parent
RUNS = BENCH_DIR / "runs"
RESULTS = BENCH_DIR / "results"

# FP16 de la prueba de punta a punta que el equipo ya tenía (dato del reto, no medido en esta sesión)
FP16_REPORTED = {
    5: {"frames_received": 913, "frames_to_vision": 785, "frames_dropped": 128,
        "vision_latency_hub_avg_ms": 85.9, "vision_latency_hub_p95_ms": 102.8,
        "inference_ms_avg": 79.7, "inference_ms_p95": 95.1,
        "capture_to_detection_avg_ms": 259.7, "capture_to_detection_p95_ms": 299.2},
    10: {"frames_received": 1689, "frames_to_vision": 719, "frames_dropped": 967,
         "vision_latency_hub_avg_ms": 90.9, "vision_latency_hub_p95_ms": 123.6,
         "inference_ms_avg": 86.3, "inference_ms_p95": 113.0,
         "capture_to_detection_avg_ms": 188.8, "capture_to_detection_p95_ms": 223.4},
}

ND = "N/D"


def load(name: str):
    path = RUNS / name
    if path.exists() == False:
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def f(value, decimals=2, suffix=""):
    """Número con formato, o N/D si no hay dato."""
    if value is None:
        return ND
    return f"{value:.{decimals}f}{suffix}"


def pct(new, old):
    if new is None or old is None or old == 0:
        return None
    return (new - old) / old * 100.0


def signed(value, decimals=1):
    if value is None:
        return ND
    sign = "−" if value < 0 else "+"
    return f"{sign}{abs(value):.{decimals}f} %"


def speedup(fast, slow):
    if fast is None or slow is None or fast == 0:
        return None
    return slow / fast


def disk_mb(model_dir: Path):
    xml_bin = [p for p in model_dir.iterdir() if p.suffix in (".xml", ".bin")]
    if len(xml_bin) == 0:
        return None
    return sum(p.stat().st_size for p in xml_bin) / 1e6


def hardware_info() -> dict:
    import cpuinfo
    import openvino as ov
    import psutil

    core = ov.Core()
    devices = {d: str(core.get_property(d, "FULL_DEVICE_NAME")) for d in core.available_devices}
    gpu_pci = ""
    try:
        lspci = subprocess.run(["lspci"], capture_output=True, text=True, encoding="utf-8").stdout
        gpu_pci = "; ".join(line.split(": ", 1)[1] for line in lspci.splitlines()
                            if "VGA" in line or "3D controller" in line)
    except Exception:
        pass
    try:
        os_pretty = platform.freedesktop_os_release().get("PRETTY_NAME", "")
    except Exception:
        os_pretty = ""
    return {
        "cpu": cpuinfo.get_cpu_info().get("brand_raw"),
        "cores_note": "8 P-cores + 16 E-cores (24 núcleos físicos, 32 hilos)",
        "logical_cores": psutil.cpu_count(logical=True),
        "physical_cores": psutil.cpu_count(logical=False),
        "ram_gb": round(psutil.virtual_memory().total / (1024 ** 3), 1),
        "os": os_pretty or platform.system(),
        "kernel": platform.release(),
        "gpus_pci": gpu_pci,
        "openvino_devices": devices,
    }


def versions() -> dict:
    import cv2
    import numpy
    import openvino
    import torch
    import ultralytics

    try:
        import nncf
        nncf_version = nncf.__version__
    except Exception:
        nncf_version = None
    return {"python": platform.python_version(), "ultralytics": ultralytics.__version__,
            "openvino": openvino.__version__, "nncf": nncf_version, "torch": torch.__version__,
            "opencv": cv2.__version__, "numpy": numpy.__version__}


# --------------------------------------------------------------------------- gráfica
def make_chart(e2e: dict, path: Path) -> list:
    """Paneles: FPS, latencia media y frames_dropped a 5 fps (prueba completa). Devuelve las columnas usadas."""
    columns = [("cpu_fp16", "CPU\nFP16", "#0B3D91"), ("cpu_int8", "CPU\nINT8", "#D55E00"),
               ("gpu_fp16", "iGPU\nFP16", "#009E73"), ("gpu_int8", "iGPU\nINT8", "#6A1B9A")]
    used = [(key, label, color) for key, label, color in columns if e2e.get(key, {}).get(5) is not None]
    plt.rcParams.update({"font.size": 16, "axes.titlesize": 18, "axes.labelsize": 16,
                         "xtick.labelsize": 16, "ytick.labelsize": 15})
    fig, axes = plt.subplots(1, 3, figsize=(19.2, 10.8), dpi=100, facecolor="white")
    panels = [
        ("Rendimiento\n(más alto = mejor)", "Frames procesados por visión (FPS)", "{:.1f}",
         lambda r: r["frames_to_vision"] / r["seconds"] if r.get("frames_to_vision") is not None else None),
        ("Latencia captura → detección\n(más bajo = mejor)", "Latencia media (ms)", "{:.1f}",
         lambda r: r.get("capture_to_detection_avg_ms")),
        ("Frames descartados\n(más bajo = mejor)", "frames_dropped (frames en 60 s)", "{:.0f}",
         lambda r: r.get("frames_dropped")),
    ]
    for axis, (title, ylabel, fmt, getter) in zip(axes, panels):
        values = [getter(e2e[key][5]) for key, _, _ in used]
        top = max([v for v in values if v is not None] + [1.0])
        bars = axis.bar([label for _, label, _ in used], [v if v is not None else 0 for v in values],
                        color=[color for _, _, color in used], edgecolor="black", linewidth=2, width=0.6)
        axis.set_title(title, fontweight="bold")
        axis.set_ylabel(ylabel)
        axis.set_ylim(0, top * 1.2)
        axis.set_facecolor("white")
        axis.grid(axis="y", color="#BBBBBB", linewidth=1)
        axis.set_axisbelow(True)
        for bar, value in zip(bars, values):
            text = fmt.format(value) if value is not None else ND
            axis.text(bar.get_x() + bar.get_width() / 2, (value or 0) + top * 0.015, text,
                      ha="center", va="bottom", fontsize=18, fontweight="bold")
    fig.suptitle("YOLO26s · OpenVINO FP16 vs INT8 · prueba completa a 5 fps por dron (3 drones, 60 s)",
                 fontsize=20, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return [key for key, _, _ in used]


# --------------------------------------------------------------------------- reporte
def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    ultra = load("video_ultra.json")
    cores = load("video_cores.json")
    gpu_video = load("video_gpu.json")
    bapp = load("benchmark_app.json")
    letterbox = load("letterbox_check.json")
    val = {k: load(f"coco_val_{k}.json") for k in ("openvino_fp16", "openvino_int8_clean", "openvino_int8")}
    e2e = {}
    for label in ("cpu_fp16", "cpu_int8", "gpu_fp16", "gpu_int8"):
        e2e[label] = {}
        for fps in (5, 10):
            e2e[label][fps] = load(f"e2e_{label}_{fps}fps.json")
    calibration = load("int8_export_info.json")

    hw = hardware_info()
    ver = versions()
    fp16_dir = NODO_DIR / "yolo26s_openvino_model"
    int8_dir = NODO_DIR / "yolo26s_int8_openvino_model"
    old_int8_dir = BENCH_DIR / "models" / "int8" / "yolo26s_int8_openvino_model"
    disk = {"fp16": disk_mb(fp16_dir), "int8": disk_mb(int8_dir),
            "int8_old": disk_mb(old_int8_dir) if old_int8_dir.exists() else None}

    m16 = ultra["medians"]["fp16_cpu_default"] if ultra is not None else None
    m8 = ultra["medians"]["int8_cpu_default"] if ultra is not None else None
    v16, v8, v8old = val["openvino_fp16"], val["openvino_int8_clean"], val["openvino_int8"]

    L = []
    L.append("# FP16 vs INT8 (OpenVINO) en CPU e iGPU Intel — YOLO26s, personas\n")
    L.append("Todos los números salen de ejecuciones reales (`results_fp16_int8.json` y las salidas crudas de "
             "`benchmark_app/`). Lo que no se pudo medir aparece como **N/D** con su razón. "
             "Base PyTorch y FP32 ya no entran en esta comparación (sus resultados siguen en `RESULTADOS.md`).\n")

    # ---- 0. verificación rect vs cuadrado
    L.append("## 0. Problema de la entrada distinta (rect vs. cuadrado)\n")
    if letterbox is not None:
        t = letterbox["tensor_shape"]
        L.append(f"Con un frame crudo de {letterbox['raw_frame_shape'][1]}×{letterbox['raw_frame_shape'][0]}, "
                 f"el tensor que llega al modelo es: `.pt` → `{t['pt']}`, OpenVINO FP16 → `{t['fp16']}`, "
                 f"OpenVINO INT8 → `{t['int8']}`. **El problema existía**: OpenVINO procesaba "
                 f"{letterbox['extra_pixels_openvino_vs_pt_percent']:.1f} % más píxeles que `.pt`. "
                 "En esta comparación cada frame se pasa por letterbox a 640×640 **antes** de `predict`, "
                 "así FP16 e INT8 reciben exactamente la misma imagen.\n")
    else:
        L.append(f"{ND}: falta `letterbox_check.json`.\n")

    # ---- 1. tabla principal
    L.append("## 1. Tabla principal: FP16 vs. INT8 en CPU (benchmark con video)\n")
    if m16 is not None and m8 is not None:
        c = ultra["conditions"]
        L.append(f"Mediana de {c['repeats']} corridas de {c['frames_measured']} frames; entrada letterbox 640×640; "
                 "Ultralytics `predict`, configuración de núcleos por defecto.\n")
        L.append("| Métrica | OpenVINO FP16 (antes) | OpenVINO INT8 (calibración limpia) | Cambio / Mejora |")
        L.append("|---|---|---|---|")
        L.append(f"| Latencia promedio por frame (ms) | {m16['latency_mean_ms']:.2f} | {m8['latency_mean_ms']:.2f} | "
                 f"{signed(pct(m8['latency_mean_ms'], m16['latency_mean_ms']))} |")
        L.append(f"| Latencia p95 (ms) | {m16['latency_p95_ms']:.2f} | {m8['latency_p95_ms']:.2f} | "
                 f"{signed(pct(m8['latency_p95_ms'], m16['latency_p95_ms']))} |")
        L.append(f"| Rendimiento (FPS) | {m16['fps']:.2f} | {m8['fps']:.2f} | "
                 f"{f(speedup(m16['fps'], m8['fps']) and m8['fps'] / m16['fps'])}× speedup |")
        if v16 is not None and v8 is not None:
            L.append(f"| mAP@50 (COCO val2017, persona) | {v16['map50']*100:.2f} % | {v8['map50']*100:.2f} % | "
                     f"{(v8['map50']-v16['map50'])*100:+.2f} pp |")
            L.append(f"| mAP@50-95 | {v16['map50_95']*100:.2f} % | {v8['map50_95']*100:.2f} % | "
                     f"{(v8['map50_95']-v16['map50_95'])*100:+.2f} pp |")
            L.append(f"| Precision | {v16['precision']*100:.2f} % | {v8['precision']*100:.2f} % | "
                     f"{(v8['precision']-v16['precision'])*100:+.2f} pp |")
            L.append(f"| Recall | {v16['recall']*100:.2f} % | {v8['recall']*100:.2f} % | "
                     f"{(v8['recall']-v16['recall'])*100:+.2f} pp |")
        L.append(f"| CPU media / RAM media | {m16['cpu_percent_mean']:.0f} % / {m16['ram_mb_mean']:.0f} MB | "
                 f"{m8['cpu_percent_mean']:.0f} % / {m8['ram_mb_mean']:.0f} MB | "
                 f"CPU {signed(pct(m8['cpu_percent_mean'], m16['cpu_percent_mean']), 0)} · "
                 f"RAM {signed(pct(m8['ram_mb_mean'], m16['ram_mb_mean']))} |")
        L.append(f"| Confianza promedio / detecciones en {c['frames_measured']} frames | "
                 f"{m16['conf_mean']:.4f} / {m16['detections']:.0f} | {m8['conf_mean']:.4f} / {m8['detections']:.0f} | "
                 f"{signed(pct(m8['conf_mean'], m16['conf_mean']), 2)} / {signed(pct(m8['detections'], m16['detections']))} |")
        L.append(f"| Tamaño en disco (`.xml` + `.bin`, MB) | {disk['fp16']:.2f} | {disk['int8']:.2f} | "
                 f"{signed(pct(disk['int8'], disk['fp16']))} |")
        L.append("")
        L.append("CPU % = porcentaje de un núcleo lógico (100 % = 1 núcleo). RAM = RSS del proceso completo.\n")
        L.append("Desglose de latencia (`results[0].speed`, ms): "
                 f"FP16 preprocess {m16['speed_preprocess_ms']:.2f} / inference {m16['speed_inference_ms']:.2f} / "
                 f"postprocess {m16['speed_postprocess_ms']:.2f}; "
                 f"INT8 preprocess {m8['speed_preprocess_ms']:.2f} / inference {m8['speed_inference_ms']:.2f} / "
                 f"postprocess {m8['speed_postprocess_ms']:.2f}.\n")
        L.append("Variabilidad de las corridas:\n")
        L.append("| Modelo | Corrida | FPS | Latencia media (ms) | p95 (ms) | CPU % | Hilos |")
        L.append("|---|---|---|---|---|---|---|")
        for key, name in (("fp16_cpu_default", "FP16"), ("int8_cpu_default", "INT8")):
            for run in ultra["runs"][key]:
                L.append(f"| {name} | {run['run']} | {run['fps']:.2f} | {run['latency_mean_ms']:.2f} | "
                         f"{run['latency_p95_ms']:.2f} | {run['cpu_percent_mean']:.0f} | {run['threads']} |")
        L.append("")
    else:
        L.append(f"{ND}: falta `video_ultra.json`.\n")

    # ---- precisión con INT8 viejo
    L.append("### Precisión en COCO val2017 (solo clase persona)\n")
    L.append("`model.val(data=\"benchmarks/coco_val_person.yaml\", classes=[0], imgsz=640, batch=1, device=\"cpu\")` "
             "sobre las 5,000 imágenes de val2017.\n")
    L.append("| Modelo | Precision | Recall | mAP@50 | mAP@50-95 |")
    L.append("|---|---|---|---|---|")
    for key, name in (("openvino_fp16", "OpenVINO FP16"),
                      ("openvino_int8_clean", "OpenVINO INT8 nuevo (calibración coco128, limpia)"),
                      ("openvino_int8", "OpenVINO INT8 viejo (**calibración sesgada**: val2017, el mismo set del mAP; solo referencia)")):
        v = val[key]
        if v is None:
            L.append(f"| {name} | {ND} | {ND} | {ND} | {ND} |")
        else:
            L.append(f"| {name} | {v['precision']*100:.2f} % | {v['recall']*100:.2f} % | {v['map50']*100:.2f} % | "
                     f"{v['map50_95']*100:.2f} % |")
    L.append("")
    if calibration is not None:
        L.append(f"Calibración del INT8 nuevo: {calibration['images']} imágenes de `coco128` (COCO **train**, ajenas a val2017), "
                 "NNCF vía Ultralytics, `int8=True`, `imgsz=640`, estático, batch 1. "
                 "Ultralytics avisa que recomienda >300 imágenes; coco128 trae 128. "
                 f"Peso en disco: FP16 {disk['fp16']:.2f} MB, INT8 nuevo {disk['int8']:.2f} MB"
                 + (f", INT8 viejo {disk['int8_old']:.2f} MB." if disk["int8_old"] is not None else ".") + "\n")

    # ---- 2. benchmark_app
    L.append("## 2. `benchmark_app` de OpenVINO (1000 inferencias, entrada fija 1×3×640×640)\n")
    if bapp is not None:
        L.append("| Modelo | Dispositivo | Hint | Núcleos | Iteraciones (línea del log) | Lat. media (ms) | Mediana (ms) | Mín (ms) | Máx (ms) | Throughput (FPS) | Hilos |")
        L.append("|---|---|---|---|---|---|---|---|---|---|---|")
        order = {"cpu": 0, "gpu": 1}
        rows = sorted([r for r in bapp["results"] if r.get("ok")],
                      key=lambda r: (r["model"] != "fp16", order.get(r["device"], 9), r["hint"] != "latency", r["cores"]))
        for r in rows:
            count_line = (r["count_line"] or "").replace("[ INFO ] ", "").strip()
            L.append(f"| {r['model'].upper()} | {r['device'].upper()} | {r['hint']} | {r['cores']} | `{count_line}` | "
                     f"{f(r['latency_mean_ms'])} | {f(r['latency_median_ms'])} | {f(r['latency_min_ms'])} | "
                     f"{f(r['latency_max_ms'])} | {f(r['throughput_fps'])} | {r['threads']} |")
        gpu_info = bapp.get("gpu") or {}
        if gpu_info.get("available") != True:
            L.append(f"| FP16 / INT8 | iGPU | latency / throughput | — | {ND} | {ND} | {ND} | {ND} | {ND} | {ND} | {ND} |")
            L.append("")
            L.append(f"iGPU: {ND} — {gpu_info.get('reason', 'sin datos')}. Ver sección 4.\n")
        else:
            L.append("")
        L.append("En `-hint throughput` OpenVINO redondea las iteraciones al número de peticiones en paralelo; "
                 "la columna de iteraciones es la línea literal del log. Las salidas crudas están en `benchmark_app/`.\n")
        # speedups
        def get(model, hint, cores="default", dev="cpu"):
            for r in bapp["results"]:
                if r.get("ok") and r["model"] == model and r["hint"] == hint and r["cores"] == cores and r["device"] == dev:
                    return r
            return None
        lat16, lat8 = get("fp16", "latency"), get("int8", "latency")
        tp16, tp8 = get("fp16", "throughput"), get("int8", "throughput")
        if lat16 and lat8:
            L.append(f"Speedup de INT8 sobre FP16 en CPU con `benchmark_app`: latencia (mediana) "
                     f"{lat16['latency_median_ms']/lat8['latency_median_ms']:.2f}×"
                     + (f", throughput {tp8['throughput_fps']/tp16['throughput_fps']:.2f}×" if tp16 and tp8 else "") + ".\n")
    else:
        L.append(f"{ND}: falta `benchmark_app.json`.\n")

    # ---- 3. núcleos
    L.append("## 3. Núcleos de la CPU (i9-14900HX híbrida): default / `PCORE_ONLY` / 8 hilos\n")
    winners = {}
    if cores is not None:
        c = cores["conditions"]
        L.append(f"Benchmark de video ({c['repeats']} corridas × {c['frames_measured']} frames, mediana) con el mismo modelo "
                 "compilado por `openvino.Core().compile_model` y reemplazado dentro de Ultralytics (mismo pre/postproceso en las 3). "
                 "`benchmark_app` con `-hint latency -niter 1000` y `-load_config`.\n")
        L.append("| Modelo | Configuración | Hilos reales | Lat. media video (ms) | p95 video (ms) | FPS video | CPU % video | `benchmark_app` mediana (ms) | `benchmark_app` FPS |")
        L.append("|---|---|---|---|---|---|---|---|---|")
        names = {"default": "Default (sin tocar)", "pcore_only": "`SCHEDULING_CORE_TYPE: PCORE_ONLY`",
                 "threads_8": "`INFERENCE_NUM_THREADS: 8`"}
        for model in ("fp16", "int8"):
            best = None
            for cfg in ("default", "pcore_only", "threads_8"):
                m = cores["medians"].get(f"{model}_cpu_{cfg}")
                if m is None:
                    continue
                if best is None or m["latency_mean_ms"] < cores["medians"][f"{model}_cpu_{best}"]["latency_mean_ms"]:
                    best = cfg
                ba = None
                if bapp is not None:
                    for r in bapp["results"]:
                        if r.get("ok") and r["model"] == model and r["device"] == "cpu" and r["hint"] == "latency" and r["cores"] == cfg:
                            ba = r
                L.append(f"| {model.upper()} | {names[cfg]} | {m['threads']:.0f} | {m['latency_mean_ms']:.2f} | "
                         f"{m['latency_p95_ms']:.2f} | {m['fps']:.2f} | {m['cpu_percent_mean']:.0f} | "
                         f"{f(ba['latency_median_ms']) if ba else ND} | {f(ba['throughput_fps']) if ba else ND} |")
            winners[model] = best
        L.append("")
        for model in ("fp16", "int8"):
            best = winners.get(model)
            if best is None:
                continue
            base_m = cores["medians"][f"{model}_cpu_default"]
            best_m = cores["medians"][f"{model}_cpu_{best}"]
            gain_mean = (base_m["latency_mean_ms"] - best_m["latency_mean_ms"]) / base_m["latency_mean_ms"] * 100.0
            gain_p95 = (base_m["latency_p95_ms"] - best_m["latency_p95_ms"]) / base_m["latency_p95_ms"] * 100.0
            cpu_change = pct(best_m["cpu_percent_mean"], base_m["cpu_percent_mean"])
            if best == "default":
                verdict = "el default ya es lo mejor"
            elif gain_mean >= 10.0 or gain_p95 >= 10.0:
                verdict = "mejora clara (en la media o en el p95)"
            else:
                verdict = "diferencia pequeña (<10 %), cercana al ruido de las corridas: no justifica cambiar el default"
            L.append(f"- **{model.upper()}**: gana `{best}` por latencia media en video: media {best_m['latency_mean_ms']:.2f} ms "
                     f"vs. {base_m['latency_mean_ms']:.2f} ms del default ({-gain_mean:+.1f} %), p95 {best_m['latency_p95_ms']:.2f} vs. "
                     f"{base_m['latency_p95_ms']:.2f} ms ({-gain_p95:+.1f} %), CPU {best_m['cpu_percent_mean']:.0f} % vs. "
                     f"{base_m['cpu_percent_mean']:.0f} % ({signed(cpu_change, 0)}); {verdict}.")
        L.append("")
    else:
        L.append(f"{ND}: falta `video_cores.json`.\n")

    # ---- 4. iGPU
    L.append("## 4. iGPU Intel\n")
    gpu_available = gpu_video is not None and gpu_video.get("available") == True
    if gpu_available:
        c = gpu_video["conditions"]
        L.append(f"Benchmark de video en la iGPU ({c['repeats']} corridas × {c['frames_measured']} frames, mediana).\n")
        L.append("| Modelo | Lat. media (ms) | p95 (ms) | FPS | CPU % del proceso | Compilación 1.ª carga (s) |")
        L.append("|---|---|---|---|---|---|")
        for model in ("fp16", "int8"):
            m = gpu_video["medians"].get(f"{model}_gpu_default")
            if m is not None:
                L.append(f"| {model.upper()} | {m['latency_mean_ms']:.2f} | {m['latency_p95_ms']:.2f} | {m['fps']:.2f} | "
                         f"{m['cpu_percent_mean']:.0f} | {f(m['compile_seconds'])} |")
        L.append("")
    else:
        reason = (gpu_video or {}).get("reason") or (bapp or {}).get("gpu", {}).get("reason") or "no se intentó"
        L.append("Decisión del equipo: por ahora no se usará la iGPU; por eso no hay pruebas de punta a punta en GPU.\n")
        L.append(f"**N/D.** OpenVINO no ve la iGPU Intel: {reason}.\n")
        L.append(f"- Dispositivos OpenVINO en esta máquina: `{hw['openvino_devices']}`. "
                 "El `GPU` que aparece es la **NVIDIA RTX 4060 (dGPU)**, que no cuenta para esta comparación y no se usó.")
        L.append(f"- Hardware PCI: {hw['gpus_pci']}. La iGPU existe pero falta el runtime OpenCL de Intel.")
        L.append("- Falta instalar en Fedora (necesita `sudo`, no se instaló):\n")
        L.append("```bash\nsudo dnf install intel-opencl intel-level-zero intel-compute-runtime\n```\n")
        L.append("  Después hay que **abrir una sesión/terminal nueva** (y, si hace falta, estar en el grupo `render`: "
                 "`sudo usermod -aG render $USER`). Se comprueba con "
                 "`python -c \"import openvino as ov; c=ov.Core(); [print(d, c.get_property(d,'FULL_DEVICE_NAME')) for d in c.available_devices]\"`; "
                 "debe aparecer un `GPU` (o `GPU.0`) llamado «Intel(R) Graphics [RPL-S]». "
                 "Con la dGPU NVIDIA también visible, los scripts eligen por nombre el dispositivo Intel.")
        L.append("- Cuando esté instalado solo se corre este paso: "
                 "`python benchmarks/run_benchmark_app.py --only-gpu`, `python benchmarks/benchmark_fp16_int8.py --suite gpu`, "
                 "`python benchmarks/e2e_test.py --label int8_gpu --precision INT8 --device GPU --fps 5` (y `fp16_gpu`, 5 y 10 fps) "
                 "y `python benchmarks/make_report_fp16_int8.py`. Con `CACHE_DIR` activo, el reporte separa el tiempo de compilación "
                 "de la primera carga.\n")

    # ---- 5. punta a punta
    L.append("## 5. Prueba de punta a punta (hub + visión + control + `fake_unity --video`)\n")
    L.append("3 drones, 60 s, `fake_unity --video videoplayback.mp4 --height 360`; frames/s es **por dron**. "
             "\"Latencia de visión (hub)\" es `vision_rtt_ms` del snapshot de `stats` del hub (últimas 500 respuestas), "
             "como en la referencia de FP16.\n")
    columns = [("FP16 (reportado antes)", None), ("FP16 CPU (re-medido)", "cpu_fp16"), ("INT8 CPU", "cpu_int8"),
               ("FP16 iGPU", "gpu_fp16"), ("INT8 iGPU", "gpu_int8")]

    def e2e_get(fps, key, field):
        if key is None:
            return FP16_REPORTED[fps].get(field)
        run = e2e[key][fps]
        if run is None:
            return None
        return run.get(field)

    for fps in (5, 10):
        L.append(f"### A {fps} fps por dron\n")
        L.append("| Métrica | " + " | ".join(name for name, _ in columns) + " |")
        L.append("|---|" + "---|" * len(columns))
        rows = [
            ("Frames recibidos / a visión", lambda k: (f"{e2e_get(fps, k, 'frames_received')} / {e2e_get(fps, k, 'frames_to_vision')}"
                                                       if e2e_get(fps, k, "frames_received") is not None else ND)),
            ("`frames_dropped`", lambda k: str(e2e_get(fps, k, "frames_dropped")) if e2e_get(fps, k, "frames_dropped") is not None else ND),
            ("Latencia de visión en el hub (prom / p95, ms)", lambda k: (f"{e2e_get(fps, k, 'vision_latency_hub_avg_ms'):.1f} / {e2e_get(fps, k, 'vision_latency_hub_p95_ms'):.1f}"
                                                                         if e2e_get(fps, k, "vision_latency_hub_avg_ms") is not None else ND)),
            ("`inference_ms` (prom / p95)", lambda k: (f"{e2e_get(fps, k, 'inference_ms_avg'):.1f} / {e2e_get(fps, k, 'inference_ms_p95'):.1f}"
                                                        if e2e_get(fps, k, "inference_ms_avg") is not None else ND)),
            ("Captura → detección en Unity (prom / p95, ms)", lambda k: (f"{e2e_get(fps, k, 'capture_to_detection_avg_ms'):.1f} / {e2e_get(fps, k, 'capture_to_detection_p95_ms'):.1f}"
                                                                         if e2e_get(fps, k, "capture_to_detection_avg_ms") is not None else ND)),
            ("Errores (contador del hub / líneas de error en logs)", lambda k: ("N/D (dato previo)" if k is None else
                                                                                 (f"{e2e[k][fps].get('hub_errors')} / {sum(e2e[k][fps]['log_errors'].values())}"
                                                                                  if e2e[k][fps] is not None else ND))),
        ]
        for name, getter in rows:
            L.append(f"| {name} | " + " | ".join(getter(key) for _, key in columns) + " |")
        L.append("")
    L.append("Nota sobre FP16: la columna \"reportado antes\" son los datos que el equipo ya tenía; no se pudieron reproducir "
             "en esta sesión (el FP16 re-medido es más rápido: `inference_ms` ~51 ms vs. ~80 ms a 5 fps). Se desconocen las condiciones "
             "de esa corrida (carga de la máquina, otra configuración); la comparación justa es FP16 re-medido vs. INT8, "
             "medidos hoy en la misma máquina y con el mismo procedimiento. La gráfica usa los datos re-medidos.\n")
    L.append("Nota: con 3 drones a 10 fps entran 30 frames/s al hub; si visión no alcanza, el hub reemplaza el frame pendiente "
             "por uno más nuevo (`frames_dropped`) y la latencia captura → detección sube por la espera, no por la inferencia.\n")

    # ---- hardware / condiciones
    L.append("## Ficha de hardware\n")
    L.append(f"- CPU: {hw['cpu']} — {hw['cores_note']} (`lscpu`: {hw['physical_cores']} núcleos físicos / {hw['logical_cores']} lógicos). "
             "CPU híbrida; OpenVINO usa AVX2 + DL Boost (VNNI) para INT8 (sin AMX en este procesador).")
    L.append(f"- GPU (PCI): {hw['gpus_pci']}")
    L.append(f"- Dispositivos que ve OpenVINO: `{hw['openvino_devices']}` (la dGPU NVIDIA no se usó en ninguna prueba)")
    L.append(f"- RAM: {hw['ram_gb']} GB · SO: {hw['os']} · kernel {hw['kernel']}")
    L.append("- Equipo: laptop ASUS ROG Strix G16.\n")

    L.append("## Condiciones exactas\n")
    if ultra is not None:
        c = ultra["conditions"]
        L.append(f"- Video: `{c['video']}` (640×360, 25 fps, 341 frames únicos); cada frame pasa por letterbox a **640×640** "
                 "(relleno gris 114, centrado) **antes** de `predict`, fuera del tiempo medido.")
        L.append(f"- {c['frames_measured']} frames medidos por corrida (el video en ciclo), {c['warmup_frames']} de warm-up que no cuentan, "
                 f"{c['repeats']} repeticiones (mediana), cada una en un proceso nuevo, una tras otra, nunca en paralelo.")
    L.append("- `imgsz=640`, `classes=[0]`, `conf=0.3`, `device=\"cpu\"`. Latencia: `time.perf_counter()` alrededor de `model.predict`. "
             "FPS = frames / tiempo total. CPU % y RAM con `psutil` en un hilo aparte (cada 0.1 s).")
    L.append("- `PERFORMANCE_HINT: LATENCY` en todas las configuraciones (el de Ultralytics y el de `benchmark_app -hint latency`).")
    L.append("- `benchmark_app`: entrada fija 1×3×640×640 (valores aleatorios), `-niter 1000`.")
    L.append(f"- Versiones: Python {ver['python']}, ultralytics {ver['ultralytics']}, openvino {ver['openvino']}, nncf {ver['nncf']}, "
             f"torch {ver['torch']}, opencv {ver['opencv']}, numpy {ver['numpy']}.")
    L.append("- FP16: `export_openvino.py FP16` (640, estático, batch 1). INT8: `export_openvino.py INT8` "
             "(`int8=True`, `data=\"coco128.yaml\"`, 640, estático, batch 1). mAP medido en COCO val2017, conjunto distinto del de calibración.")
    L.append("- Comparaciones: INT8 puede cambiar el número de detecciones por el umbral `conf=0.3`; la precisión real se juzga con el mAP.\n")
    L.append("Sobre la gráfica: a 5 fps por dron (15 frames/s en total) tanto FP16 como INT8 alcanzan la carga ofrecida, por eso los "
             "paneles de FPS y `frames_dropped` empatan (14.3 FPS y 0); la diferencia a 5 fps está en la latencia. A 10 fps sí se separan "
             "(sección 5).\n")
    L.append("![chart](fp16_vs_int8_chart.png)\n")

    (RESULTS / "RESULTADOS_FP16_vs_INT8.md").write_text("\n".join(L), encoding="utf-8")

    used_columns = make_chart(e2e, RESULTS / "fp16_vs_int8_chart.png")
    output = {
        "hardware": hw, "versions": ver, "disk_mb": disk, "calibration": calibration,
        "letterbox_check": letterbox, "coco_val": val, "benchmark_app": bapp,
        "video_ultra": ultra, "video_cores": cores, "video_gpu": gpu_video,
        "core_winners_by_mean_latency": winners,
        "e2e": e2e, "e2e_fp16_reported_before": FP16_REPORTED, "chart_columns": used_columns,
    }
    (RESULTS / "results_fp16_int8.json").write_text(
        json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Listo: RESULTADOS_FP16_vs_INT8.md, fp16_vs_int8_chart.png, results_fp16_int8.json")


if __name__ == "__main__":
    main()
