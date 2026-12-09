"""Paso 2-3: benchmark de velocidad Base (.pt) vs OpenVINO FP16, y ficha de hardware.

Uso (desde nodo_vision/):
    python benchmarks/benchmark.py [--video videoplayback.mp4] [--frames 300] [--warmup 20] [--repeats 3]

Cada corrida (variante x repeticion) se ejecuta en su propio proceso, una despues de otra.
Escribe benchmarks/results/results.json y results.csv.
"""
import argparse
import json
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parent
NODO_DIR = BENCH_DIR.parent
RESULTS_DIR = BENCH_DIR / "results"

IMGSZ = 640
CONF = 0.30
SAMPLE_INTERVAL_S = 0.1

PT_PATH = NODO_DIR / "yolo26s.pt"
OV_DIR = NODO_DIR / "yolo26s_openvino_model"  # FP16 (el del proyecto)
OV_FP32_DIR = BENCH_DIR / "models" / "fp32" / "yolo26s_openvino_model"
OV_INT8_DIR = BENCH_DIR / "models" / "int8" / "yolo26s_int8_openvino_model"

# nombre -> (modelo, device de ultralytics, dispositivo OpenVINO para la ficha)
VARIANTS = {
    "base_pt_cpu": (PT_PATH, "cpu", None),
    "openvino_fp32_cpu": (OV_FP32_DIR, "cpu", "CPU"),
    "openvino_fp16_cpu": (OV_DIR, "cpu", "CPU"),
    "openvino_int8_cpu": (OV_INT8_DIR, "cpu", "CPU"),
    "openvino_fp16_gpu": (OV_DIR, "intel:gpu", "GPU"),
}


# --------------------------------------------------------------------------- worker
class ResourceSampler(threading.Thread):
    """Muestrea CPU % (de un nucleo: 100 % = 1 nucleo, puede pasar de 100) y RSS en MB del proceso."""

    def __init__(self):
        super().__init__(daemon=True)
        import psutil

        self.proc = psutil.Process()
        self.stop_event = threading.Event()
        self.cpu_samples = []
        self.rss_samples = []

    def run(self):
        self.proc.cpu_percent(interval=None)  # primer llamado solo inicializa
        while self.stop_event.is_set() == False:
            time.sleep(SAMPLE_INTERVAL_S)
            self.cpu_samples.append(self.proc.cpu_percent(interval=None))
            self.rss_samples.append(self.proc.memory_info().rss / (1024 * 1024))

    def stop(self):
        self.stop_event.set()
        self.join()


def load_frames(video_path: str, n_frames: int):
    import cv2

    capture = cv2.VideoCapture(video_path)
    if capture.isOpened() == False:
        raise RuntimeError(f"No se pudo abrir el video: {video_path}")
    frames = []
    while len(frames) < n_frames:
        ok, frame = capture.read()
        if ok == False:
            break
        frames.append(frame)
    capture.release()
    if len(frames) < n_frames:
        raise RuntimeError(f"El video solo tiene {len(frames)} frames, se pidieron {n_frames}")
    return frames


def run_worker(variant: str, video: str, n_frames: int, warmup: int, out_file: str) -> None:
    from ultralytics import YOLO

    model_path, device, _ = VARIANTS[variant]
    if model_path.suffix == ".pt":
        model = YOLO(str(model_path))
    else:
        model = YOLO(str(model_path), task="detect")

    frames = load_frames(video, n_frames)

    def predict(frame):
        return model.predict(source=frame, imgsz=IMGSZ, conf=CONF, classes=[0], device=device, verbose=False)

    for index in range(warmup):  # warm-up: no cuenta
        predict(frames[index % len(frames)])

    sampler = ResourceSampler()
    sampler.start()

    latencies_ms = []
    speed_pre, speed_inf, speed_post = [], [], []
    confidences = []
    t_start = time.perf_counter()
    for frame in frames:
        t0 = time.perf_counter()
        results = predict(frame)
        t1 = time.perf_counter()
        latencies_ms.append((t1 - t0) * 1000.0)
        speed = results[0].speed
        speed_pre.append(speed["preprocess"])
        speed_inf.append(speed["inference"])
        speed_post.append(speed["postprocess"])
        for conf_value in results[0].boxes.conf.tolist():
            confidences.append(float(conf_value))
    total_s = time.perf_counter() - t_start
    sampler.stop()

    sorted_lat = sorted(latencies_ms)
    p95_index = min(len(sorted_lat) - 1, int(round(0.95 * (len(sorted_lat) - 1))))
    output = {
        "variant": variant,
        "frames": len(frames),
        "total_time_s": total_s,
        "latency_mean_ms": statistics.fmean(latencies_ms),
        "latency_p95_ms": sorted_lat[p95_index],
        "fps": len(frames) / total_s,
        "speed_preprocess_ms": statistics.fmean(speed_pre),
        "speed_inference_ms": statistics.fmean(speed_inf),
        "speed_postprocess_ms": statistics.fmean(speed_post),
        "detections": len(confidences),
        "conf_mean": statistics.fmean(confidences) if len(confidences) > 0 else None,
        "cpu_percent_mean": statistics.fmean(sampler.cpu_samples) if len(sampler.cpu_samples) > 0 else None,
        "cpu_percent_peak": max(sampler.cpu_samples) if len(sampler.cpu_samples) > 0 else None,
        "ram_mb_mean": statistics.fmean(sampler.rss_samples) if len(sampler.rss_samples) > 0 else None,
        "ram_mb_peak": max(sampler.rss_samples) if len(sampler.rss_samples) > 0 else None,
        "n_resource_samples": len(sampler.cpu_samples),
    }
    Path(out_file).write_text(json.dumps(output, ensure_ascii=False), encoding="utf-8")


# --------------------------------------------------------------------------- orquestador
def disk_size_mb() -> dict:
    """Tamano en disco por variante: .pt, o suma de .xml + .bin de la carpeta OpenVINO (MB)."""
    sizes = {}
    for name, (model_path, _, _) in VARIANTS.items():
        if model_path.suffix == ".pt":
            sizes[name] = model_path.stat().st_size / 1e6
        else:
            total = sum(path.stat().st_size for path in model_path.iterdir() if path.suffix in (".xml", ".bin"))
            sizes[name] = total / 1e6
    return sizes


def hardware_info() -> dict:
    import platform

    import cpuinfo
    import openvino as ov
    import psutil

    core = ov.Core()
    devices = {}
    for device in core.available_devices:
        devices[device] = str(core.get_property(device, "FULL_DEVICE_NAME"))
    return {
        "cpu": cpuinfo.get_cpu_info().get("brand_raw"),
        "logical_cores": psutil.cpu_count(logical=True),
        "physical_cores": psutil.cpu_count(logical=False),
        "ram_gb": round(psutil.virtual_memory().total / (1024 ** 3), 1),
        "os": f"{platform.system()} {platform.release()}",
        "os_pretty": _os_pretty_name(),
        "openvino_devices": devices,
    }


def _os_pretty_name() -> str:
    try:
        import platform

        info = platform.freedesktop_os_release()
        return info.get("PRETTY_NAME", "")
    except Exception:
        return ""


def versions() -> dict:
    import platform

    import cv2
    import openvino
    import torch
    import ultralytics

    return {
        "python": platform.python_version(),
        "ultralytics": ultralytics.__version__,
        "openvino": openvino.__version__,
        "torch": torch.__version__,
        "opencv": cv2.__version__,
    }


def select_variants(hardware: dict) -> list:
    chosen = ["base_pt_cpu", "openvino_fp32_cpu", "openvino_fp16_cpu", "openvino_int8_cpu"]
    gpu_name = hardware["openvino_devices"].get("GPU")
    if gpu_name is None:
        print("OpenVINO no reporta GPU: se omite la variante GPU.")
    elif "intel" not in gpu_name.lower():
        print(f"OpenVINO reporta GPU '{gpu_name}', que NO es una iGPU/GPU Intel: se omite la variante GPU.")
    else:
        chosen.append("openvino_fp16_gpu")
    return chosen


def median_of(runs: list, key: str):
    values = [run[key] for run in runs if run[key] is not None]
    if len(values) == 0:
        return None
    return statistics.median(values)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", default=str(NODO_DIR / "videoplayback.mp4"))
    parser.add_argument("--frames", type=int, default=300)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--worker", default=None)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    if args.worker is not None:
        run_worker(args.worker, args.video, args.frames, args.warmup, args.out)
        return

    import pandas as pd

    run_dir = RESULTS_DIR
    run_dir.mkdir(parents=True, exist_ok=True)
    hardware = hardware_info()
    chosen = select_variants(hardware)
    tmp_dir = run_dir / "_tmp"
    tmp_dir.mkdir(exist_ok=True)

    runs_by_variant = {name: [] for name in chosen}
    # variante por variante, repeticion por repeticion, nunca en paralelo
    for name in chosen:
        for rep in range(1, args.repeats + 1):
            out_file = tmp_dir / f"{name}_{rep}.json"
            print(f"--> {name} corrida {rep}/{args.repeats}", flush=True)
            completed = subprocess.run(
                [sys.executable, __file__, "--worker", name, "--video", args.video,
                 "--frames", str(args.frames), "--warmup", str(args.warmup), "--out", str(out_file)],
                cwd=str(NODO_DIR),
            )
            if completed.returncode != 0:
                print(f"Fallo {name} corrida {rep} (codigo {completed.returncode})")
                sys.exit(completed.returncode)
            run = json.loads(out_file.read_text(encoding="utf-8"))
            run["run"] = rep
            runs_by_variant[name].append(run)
            print(f"    fps={run['fps']:.2f} lat_mean={run['latency_mean_ms']:.2f} ms", flush=True)

    numeric_keys = [
        "latency_mean_ms", "latency_p95_ms", "fps", "speed_preprocess_ms", "speed_inference_ms",
        "speed_postprocess_ms", "detections", "conf_mean", "cpu_percent_mean", "cpu_percent_peak",
        "ram_mb_mean", "ram_mb_peak", "total_time_s",
    ]
    medians = {name: {key: median_of(runs, key) for key in numeric_keys} for name, runs in runs_by_variant.items()}

    output = {
        "conditions": {
            "video": str(Path(args.video).name),
            "frames": args.frames,
            "warmup_frames": args.warmup,
            "repeats": args.repeats,
            "imgsz": IMGSZ,
            "conf": CONF,
            "classes": [0],
            "device_cpu_variants": "cpu",
            "cpu_percent_note": "100 % = un nucleo logico; valores >100 indican varios nucleos",
        },
        "versions": versions(),
        "hardware": hardware,
        "disk": disk_size_mb(),
        "runs": runs_by_variant,
        "medians": medians,
    }
    (run_dir / "results.json").write_text(
        json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")

    rows = []
    for name, runs in runs_by_variant.items():
        for run in runs:
            row = {"variant": name, "run": run["run"]}
            row.update({key: run[key] for key in numeric_keys})
            rows.append(row)
        row = {"variant": name, "run": "median"}
        row.update(medians[name])
        rows.append(row)
    pd.DataFrame(rows).to_csv(run_dir / "results.csv", index=False)

    for path in tmp_dir.glob("*.json"):
        path.unlink()
    tmp_dir.rmdir()
    print("Listo: results.json y results.csv")


if __name__ == "__main__":
    main()
