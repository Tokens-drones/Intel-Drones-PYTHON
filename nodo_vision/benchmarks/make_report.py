"""Paso 4: genera RESULTADOS.md, benchmark_chart.png y copia la curva PR / matriz de confusion.

Lee results/results.json (benchmark.py) y results/coco_val_*.json (validate_coco.py).
Uso (desde nodo_vision/):  python benchmarks/make_report.py
"""
import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BENCH_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BENCH_DIR / "results"

COLOR_BASE = "#0B3D91"
COLOR_OV = "#D55E00"


def pct_change(new: float, old: float) -> float:
    return (new - old) / old * 100.0


def fmt_signed(value: float, decimals: int = 1) -> str:
    sign = "−" if value < 0 else "+"
    return f"{sign}{abs(value):.{decimals}f} %"


LABELS = {
    "base_pt_cpu": "Base (PyTorch .pt)",
    "openvino_fp32_cpu": "OpenVINO FP32",
    "openvino_fp16_cpu": "OpenVINO FP16",
    "openvino_int8_cpu": "OpenVINO INT8",
}
VAL_KEYS = {
    "base_pt_cpu": "base",
    "openvino_fp32_cpu": "openvino_fp32",
    "openvino_fp16_cpu": "openvino_fp16",
    "openvino_int8_cpu": "openvino_int8",
}
COLORS = ["#0B3D91", "#009E73", "#D55E00", "#6A1B9A"]


def bar_panel(axis, names, values, title, ylabel, fmt):
    short = [LABELS[n].replace(" (PyTorch .pt)", "\n(PyTorch)").replace("OpenVINO ", "OpenVINO\n") for n in names]
    bars = axis.bar(short, values, color=COLORS[: len(names)], edgecolor="black", linewidth=2, width=0.6)
    axis.set_title(title, fontweight="bold")
    axis.set_ylabel(ylabel)
    axis.set_ylim(0, max(values) * 1.18)
    axis.set_facecolor("white")
    axis.grid(axis="y", color="#BBBBBB", linewidth=1)
    axis.set_axisbelow(True)
    for bar, value in zip(bars, values):
        axis.text(bar.get_x() + bar.get_width() / 2, value + max(values) * 0.015, fmt.format(value),
                  ha="center", va="bottom", fontsize=20, fontweight="bold")


def make_charts(out_dir: Path, medians: dict, disk: dict, names: list, n_runs: int, n_frames: int) -> None:
    plt.rcParams.update({"font.size": 16, "axes.titlesize": 19, "axes.labelsize": 17})
    fig, axes = plt.subplots(1, 2, figsize=(19.2, 10.8), dpi=100, facecolor="white")
    bar_panel(axes[0], names, [medians[n]["fps"] for n in names],
              "Rendimiento (más alto = mejor)", "FPS (frames/s)", "{:.1f}")
    bar_panel(axes[1], names, [medians[n]["latency_mean_ms"] for n in names],
              "Latencia promedio por frame (más bajo = mejor)", "Latencia (ms)", "{:.1f}")
    fig.suptitle(f"YOLO26s · personas · CPU (mediana de {n_runs} corridas, {n_frames} frames, 640×640)",
                 fontsize=20, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_dir / "benchmark_chart.png", facecolor="white")
    plt.close(fig)


def main() -> None:
    run_dir = RESULTS_DIR
    data = json.loads((run_dir / "results.json").read_text(encoding="utf-8"))
    names = list(data["medians"].keys())
    med = data["medians"]
    disk = data["disk"]
    hw = data["hardware"]
    ver = data["versions"]
    cond = data["conditions"]
    val = {n: json.loads((BENCH_DIR / "runs" / f"coco_val_{VAL_KEYS[n]}.json").read_text(encoding="utf-8")) for n in names}
    data["coco_val"] = val
    (RESULTS_DIR / "results.json").write_text(
        json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

    make_charts(run_dir, med, disk, names, cond["repeats"], cond["frames"])
    shutil.copy(BENCH_DIR / "runs" / "coco_val" / "openvino_fp16" / "BoxPR_curve.png",
                RESULTS_DIR / "coco_PR_curve_openvino_fp16.png")

    b, o = med["base_pt_cpu"], med["openvino_fp16_cpu"]
    vb, vo = val["base_pt_cpu"], val["openvino_fp16_cpu"]
    map_rel = pct_change(vo["map50"], vb["map50"])
    map_pp = (vo["map50"] - vb["map50"]) * 100.0

    gpu_name = hw["openvino_devices"].get("GPU")
    if gpu_name is None:
        gpu_line = "N/D (OpenVINO no reporta GPU)"
        gpu_note = "OpenVINO no reporta ninguna GPU: no se corrió la variante en GPU."
    else:
        gpu_line = f"{gpu_name} (visible para OpenVINO, no usada)"
        gpu_note = (f"OpenVINO reporta `GPU` = «{gpu_name}», que no es una iGPU/GPU Intel, "
                    "por lo que **no** se corrió la variante en GPU (N/D).")
    hardware_line = (f"Pruebas realizadas en {hw['cpu']} ({hw['physical_cores']} núcleos físicos / "
                     f"{hw['logical_cores']} lógicos), {gpu_line}, {hw['ram_gb']} GB RAM, "
                     f"{hw['os_pretty'] or hw['os']} (kernel {hw['os']}), resolución 640×640, OpenVINO en CPU.")

    L = []
    L.append("# Resultados: modelo base vs. OpenVINO (FP32 / FP16 / INT8), YOLO26s, personas\n")
    L.append(f"Todos los números salen de ejecuciones reales (ver `results.json` / `results.csv`). "
             f"Medianas de {cond['repeats']} corridas.\n")
    L.append("## Tabla principal: Base vs. OpenVINO FP16 (el modelo del proyecto)\n")
    L.append("| Métrica | Modelo Normal (Base) | Modelo Optimizado (OpenVINO FP16) | Cambio / Mejora (%) |")
    L.append("|---|---|---|---|")
    L.append(f"| Latencia promedio por frame (ms) | {b['latency_mean_ms']:.2f} | {o['latency_mean_ms']:.2f} | "
             f"{fmt_signed(pct_change(o['latency_mean_ms'], b['latency_mean_ms']))} |")
    L.append(f"| Latencia percentil p95 (ms) | {b['latency_p95_ms']:.2f} | {o['latency_p95_ms']:.2f} | "
             f"{fmt_signed(pct_change(o['latency_p95_ms'], b['latency_p95_ms']))} |")
    L.append(f"| Rendimiento / Throughput (FPS) | {b['fps']:.2f} | {o['fps']:.2f} | {o['fps']/b['fps']:.2f}× speedup |")
    L.append(f"| Precisión del modelo (mAP@50 en COCO, persona) | {vb['map50']*100:.2f} % | {vo['map50']*100:.2f} % | "
             f"{fmt_signed(map_rel, 2)} ({map_pp:+.2f} pp) |")
    L.append(f"| Confianza promedio en el video | {b['conf_mean']:.4f} | {o['conf_mean']:.4f} | "
             f"{fmt_signed(pct_change(o['conf_mean'], b['conf_mean']), 2)} |")
    L.append(f"| Uso promedio de CPU / RAM | {b['cpu_percent_mean']:.0f} % / {b['ram_mb_mean']:.0f} MB | "
             f"{o['cpu_percent_mean']:.0f} % / {o['ram_mb_mean']:.0f} MB | "
             f"CPU {o['cpu_percent_mean']/b['cpu_percent_mean']:.2f}× · RAM {fmt_signed(pct_change(o['ram_mb_mean'], b['ram_mb_mean']))} |")
    L.append(f"| Tamaño del modelo en disco (MB) | {disk['base_pt_cpu']:.2f} | {disk['openvino_fp16_cpu']:.2f} | "
             f"{fmt_signed(pct_change(disk['openvino_fp16_cpu'], disk['base_pt_cpu']))} |")
    L.append("")
    L.append("CPU % = porcentaje de un núcleo lógico (100 % = 1 núcleo; >100 % son varios núcleos). "
             "RAM = RSS del proceso.\n")

    L.append("## Comparación completa de todos los modos\n")
    L.append("| Modelo | FPS | vs. base | Latencia media (ms) | p95 (ms) | mAP@50 | Conf. media | Detecciones |")
    L.append("|---|---|---|---|---|---|---|---|")
    for n in names:
        m = med[n]
        L.append(f"| {LABELS[n]} | {m['fps']:.2f} | {m['fps']/b['fps']:.2f}× | {m['latency_mean_ms']:.2f} | "
                 f"{m['latency_p95_ms']:.2f} | {val[n]['map50']*100:.2f} % | {m['conf_mean']:.4f} | {m['detections']:.0f} |")
    L.append("")

    L.append("## Peso del modelo y uso de recursos\n")
    L.append("| Modelo | Peso en disco (MB) | vs. base | RAM media (MB) | RAM pico (MB) | CPU media (%) | CPU pico (%) |")
    L.append("|---|---|---|---|---|---|---|")
    for n in names:
        m = med[n]
        L.append(f"| {LABELS[n]} | {disk[n]:.2f} | {fmt_signed(pct_change(disk[n], disk['base_pt_cpu']))} | "
                 f"{m['ram_mb_mean']:.0f} | {m['ram_mb_peak']:.0f} | {m['cpu_percent_mean']:.0f} | {m['cpu_percent_peak']:.0f} |")
    L.append("")
    L.append("Peso en disco: `.pt` para el base; suma de `.xml` + `.bin` para OpenVINO. "
             "RAM = RSS del proceso completo (incluye Python, torch/openvino y los 300 frames cargados).\n")

    L.append("## Desglose de latencia (`results[0].speed`, medias en ms)\n")
    L.append("| Modelo | Preprocess | Inference | Postprocess |")
    L.append("|---|---|---|---|")
    for n in names:
        m = med[n]
        L.append(f"| {LABELS[n]} | {m['speed_preprocess_ms']:.2f} | {m['speed_inference_ms']:.2f} | {m['speed_postprocess_ms']:.2f} |")
    L.append("")

    L.append("## Precisión en COCO val2017 (solo clase persona)\n")
    L.append("`model.val(classes=[0], imgsz=640, batch=1, device=\"cpu\", conf=0.001, iou=0.7)` sobre las 5,000 imágenes de val2017.\n")
    L.append("| Modelo | Precision | Recall | mAP@50 | mAP@50-95 | Inference `val` (ms/img) |")
    L.append("|---|---|---|---|---|---|")
    for n in names:
        v = val[n]
        L.append(f"| {LABELS[n]} | {v['precision']*100:.2f} % | {v['recall']*100:.2f} % | {v['map50']*100:.2f} % | "
                 f"{v['map50_95']*100:.2f} % | {v['speed_ms_per_image']['inference']:.2f} |")
    L.append("")
    L.append("![PR](coco_PR_curve_openvino_fp16.png)\n")

    L.append("## Ficha de hardware\n")
    L.append(hardware_line + "\n")
    L.append(gpu_note + "\n")

    L.append("## Condiciones exactas\n")
    L.append(f"- Video: `{cond['video']}` (640×360, 25 fps), primeros {cond['frames']} frames, cargados en memoria antes de medir.")
    L.append(f"- Warm-up: {cond['warmup_frames']} frames que no cuentan. Repeticiones: {cond['repeats']} (mediana), "
             "cada corrida en un proceso nuevo, una tras otra (nunca en paralelo).")
    L.append(f"- `imgsz={cond['imgsz']}`, `classes=[0]`, `conf={cond['conf']}`, `device=\"cpu\"` en todos los modelos.")
    L.append("- Latencia: `time.perf_counter()` alrededor de `model.predict` (extremo a extremo); FPS = frames / tiempo total.")
    L.append("- Recursos: `psutil`, hilo aparte, muestreo cada 0.1 s durante la fase medida.")
    L.append(f"- Versiones: Python {ver['python']}, ultralytics {ver['ultralytics']}, openvino {ver['openvino']}, "
             f"torch {ver['torch']}, opencv {ver['opencv']}.")
    L.append("- FP16: `export_openvino.py` del proyecto (FP16, 640, estático, batch 1). FP32: `half=False`. "
             "INT8: `int8=True` (NNCF) con calibración de ~300 imágenes de COCO val2017 "
             "(`fraction=0.06`), **el mismo conjunto con el que se mide el mAP**, lo que puede favorecer ligeramente al INT8.\n")

    L.append("## Variabilidad de las corridas\n")
    L.append("| Modelo | Corrida | FPS | Latencia media (ms) | p95 (ms) |")
    L.append("|---|---|---|---|---|")
    for n in names:
        for run in data["runs"][n]:
            L.append(f"| {LABELS[n]} | {run['run']} | {run['fps']:.2f} | {run['latency_mean_ms']:.2f} | {run['latency_p95_ms']:.2f} |")
    L.append("")
    L.append("![chart](benchmark_chart.png)\n")

    (run_dir / "RESULTADOS.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
