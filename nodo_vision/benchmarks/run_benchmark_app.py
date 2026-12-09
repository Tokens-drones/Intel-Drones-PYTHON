"""Corre `benchmark_app` de OpenVINO (1000 inferencias) para FP16 e INT8 y guarda la salida cruda.

Uso (desde nodo_vision/):
    python benchmarks/run_benchmark_app.py            # CPU (+ iGPU Intel si aparece)
    python benchmarks/run_benchmark_app.py --only-gpu # solo la iGPU (Paso 4)

Misma entrada fija 1x3x640x640 en todos los modelos (benchmark_app la llena con valores aleatorios).
Salidas:
    benchmarks/results/benchmark_app/<modelo>_<dispositivo>_<hint>_<nucleos>.txt   (salida cruda)
    benchmarks/runs/benchmark_app.json                                             (resumen parseado)

Las configuraciones de núcleos se pasan con -load_config y un JSON (propiedades de OpenVINO,
sin taskset), igual en Linux y Windows.
"""
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parent
NODO_DIR = BENCH_DIR.parent
OUT_DIR = BENCH_DIR / "results" / "benchmark_app"
SUMMARY_PATH = BENCH_DIR / "runs" / "benchmark_app.json"
CACHE_DIR = BENCH_DIR / "runs" / "ov_cache"

NITER = 1000
BENCHMARK_APP_ENTRY = "import sys; from openvino.tools.benchmark.main import main; sys.exit(main())"
MODELS = {
    "fp16": NODO_DIR / "yolo26s_openvino_model" / "yolo26s.xml",
    "int8": NODO_DIR / "yolo26s_int8_openvino_model" / "yolo26s.xml",
}
CORE_CONFIGS = {
    "default": None,
    "pcore_only": {"SCHEDULING_CORE_TYPE": "PCORE_ONLY"},
    "threads_8": {"INFERENCE_NUM_THREADS": 8},
}


def find_intel_gpu():
    """(id OpenVINO, nombre) de la iGPU Intel o (None, razón). La dGPU NVIDIA no cuenta."""
    import openvino as ov

    core = ov.Core()
    found = {d: str(core.get_property(d, "FULL_DEVICE_NAME")) for d in core.available_devices if d.startswith("GPU")}
    for device, name in found.items():
        if "intel" in name.lower():
            return device, name
    if len(found) == 0:
        return None, "OpenVINO no reporta ningún dispositivo GPU"
    return None, f"los dispositivos GPU de OpenVINO no son Intel: {found}"


def parse_output(text: str) -> dict:
    """Extrae iteraciones, latencia, throughput e hilos de la salida de benchmark_app."""

    def grab(pattern, cast=float):
        match = re.search(pattern, text)
        if match is None:
            return None
        return cast(match.group(1))

    return {
        "count_line": (re.search(r"\[ INFO \] Count:.*", text) or [None])[0],
        "iterations": grab(r"Count:\s+(\d+) iterations", int),
        "duration_ms": grab(r"Duration:\s+([\d.]+) ms"),
        "latency_median_ms": grab(r"Median:\s+([\d.]+) ms"),
        "latency_mean_ms": grab(r"Average:\s+([\d.]+) ms"),
        "latency_min_ms": grab(r"Min:\s+([\d.]+) ms"),
        "latency_max_ms": grab(r"Max:\s+([\d.]+) ms"),
        "throughput_fps": grab(r"Throughput:\s+([\d.]+) FPS"),
        "threads": grab(r"INFERENCE_NUM_THREADS:\s+(\d+)", int),
        "streams": grab(r"NUM_STREAMS:\s+(\d+)", int),
        "infer_requests": grab(r"OPTIMAL_NUMBER_OF_INFER_REQUESTS:\s+(\d+)", int),
        "core_type": grab(r"SCHEDULING_CORE_TYPE:\s+(\S+)", str),
        "hyper_threading": grab(r"ENABLE_HYPER_THREADING:\s+(\S+)", str),
        "compile_ms": grab(r"Compile model took ([\d.]+) ms"),
        "first_inference_ms": grab(r"First inference took ([\d.]+) ms"),
    }


def run_one(model: str, device_id: str, device_label: str, hint: str, cores: str) -> dict:
    name = f"{model}_{device_label}_{hint}_{cores}"
    # equivale a ejecutar `benchmark_app`; así funciona igual en Linux y Windows
    command = [sys.executable, "-c", BENCHMARK_APP_ENTRY,
               "-m", str(MODELS[model]), "-d", device_id, "-hint", hint, "-niter", str(NITER)]
    config_values = CORE_CONFIGS[cores]
    tmp_config = None
    if config_values is not None:
        tmp_config = OUT_DIR / f"_{name}_config.json"
        tmp_config.write_text(json.dumps({device_id: config_values}), encoding="utf-8")
        command += ["-load_config", str(tmp_config)]
    if device_label == "gpu":
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        command += ["-cache_dir", str(CACHE_DIR)]
    print("-->", " ".join(command[3:]), flush=True)
    completed = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", cwd=str(NODO_DIR))
    raw = completed.stdout + completed.stderr
    (OUT_DIR / f"{name}.txt").write_text(
        "# comando: benchmark_app " + " ".join(command[3:]) + "\n" + raw, encoding="utf-8")
    if tmp_config is not None:
        config_copy = OUT_DIR / f"{name}_config.json"
        tmp_config.replace(config_copy)
    if completed.returncode != 0:
        return {"name": name, "ok": False, "returncode": completed.returncode}
    result = parse_output(raw)
    result.update({"name": name, "ok": True, "model": model, "device": device_label, "hint": hint, "cores": cores})
    print(f"    {result['count_line']} | mediana {result['latency_median_ms']} ms | "
          f"{result['throughput_fps']} FPS | hilos {result['threads']}", flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only-gpu", action="store_true")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    previous = {}
    if SUMMARY_PATH.exists():
        previous = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    results = previous.get("results", [])
    gpu_info = previous.get("gpu", None)

    jobs = []
    if args.only_gpu == False:
        for model in MODELS:
            jobs.append((model, "CPU", "cpu", "latency", "default"))
            jobs.append((model, "CPU", "cpu", "throughput", "default"))
            jobs.append((model, "CPU", "cpu", "latency", "pcore_only"))
            jobs.append((model, "CPU", "cpu", "latency", "threads_8"))

    gpu_id, gpu_name = find_intel_gpu()
    if gpu_id is None:
        gpu_info = {"available": False, "reason": gpu_name}
        print(f"N/D iGPU: {gpu_name}")
    else:
        gpu_info = {"available": True, "device_id": gpu_id, "name": gpu_name}
        for model in MODELS:
            for hint in ("latency", "throughput"):
                jobs.append((model, gpu_id, "gpu", hint, "default"))

    for model, device_id, label, hint, cores in jobs:  # una tras otra, nunca en paralelo
        result = run_one(model, device_id, label, hint, cores)
        results = [r for r in results if r["name"] != result["name"]] + [result]

    SUMMARY_PATH.write_text(
        json.dumps({"niter": NITER, "gpu": gpu_info, "results": results}, indent=2, ensure_ascii=False),
        encoding="utf-8")
    print(f"Listo: {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
