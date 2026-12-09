"""Benchmark de video FP16 vs INT8 (OpenVINO) con entrada idéntica y condiciones justas.

Uso (desde nodo_vision/):
    python benchmarks/benchmark_fp16_int8.py --suite ultra   # FP16 e INT8 en CPU, config por defecto (Paso 3b)
    python benchmarks/benchmark_fp16_int8.py --suite cores   # default / PCORE_ONLY / 8 hilos (Paso 3c)
    python benchmarks/benchmark_fp16_int8.py --suite gpu     # iGPU Intel (Paso 4; N/D si no aparece)
    python benchmarks/benchmark_fp16_int8.py --suite letterbox-check  # verifica rect vs cuadrado

Condiciones: cada frame de videoplayback.mp4 pasa por letterbox a 640x640 ANTES de llamar a
`predict`, así ambos modelos reciben exactamente la misma imagen. 1000 frames medidos (el video
en ciclo), 20 de warm-up que no cuentan, 5 repeticiones, cada una en un proceso nuevo, una tras
otra (nunca en paralelo). La latencia es perf_counter() alrededor de `model.predict`.

Para las configuraciones de núcleos, Ultralytics no deja pasar propiedades de OpenVINO, así que
el modelo se compila con openvino.Core().compile_model y se reemplaza dentro del backend de
Ultralytics: el pre y postproceso son idénticos en las tres configuraciones.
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
RAW_DIR = BENCH_DIR / "runs"          # intermedios (ignorado por git)

IMGSZ = 640
CONF = 0.30
SAMPLE_INTERVAL_S = 0.1

MODELS = {
    "fp16": NODO_DIR / "yolo26s_openvino_model",
    "int8": NODO_DIR / "yolo26s_int8_openvino_model",
}

# Configuración de núcleos de la CPU (solo propiedades de OpenVINO; sin taskset)
CORE_CONFIGS = {
    "default": {},
    "pcore_only": {"SCHEDULING_CORE_TYPE": "PCORE_ONLY"},
    "threads_8": {"INFERENCE_NUM_THREADS": 8},
}

GPU_CACHE_DIR = BENCH_DIR / "runs" / "ov_cache"


# --------------------------------------------------------------------------- utilidades
def letterbox_square(frame, size: int = IMGSZ, color: int = 114):
    """Letterbox a size x size (centrado, relleno gris 114), igual que Ultralytics con auto=False."""
    import cv2
    import numpy as np

    height, width = frame.shape[:2]
    ratio = min(size / height, size / width)
    new_w, new_h = round(width * ratio), round(height * ratio)
    if (new_w, new_h) != (width, height):
        frame = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), color, dtype=np.uint8)
    top, left = (size - new_h) // 2, (size - new_w) // 2
    canvas[top:top + new_h, left:left + new_w] = frame
    return canvas


def load_letterboxed_frames(video_path: str) -> list:
    """Lee todo el video una vez y deja cada frame ya en 640x640 (fuera de la medición)."""
    import cv2

    capture = cv2.VideoCapture(video_path)
    if capture.isOpened() == False:
        raise RuntimeError(f"No se pudo abrir el video: {video_path}")
    frames = []
    while True:
        ok, frame = capture.read()
        if ok == False:
            break
        frames.append(letterbox_square(frame))
    capture.release()
    if len(frames) == 0:
        raise RuntimeError("El video no tiene frames legibles")
    return frames


def find_intel_gpu():
    """Devuelve (id de dispositivo OpenVINO, nombre) de la iGPU Intel, o (None, razón)."""
    import openvino as ov

    core = ov.Core()
    candidates = {}
    for device in core.available_devices:
        if device.startswith("GPU"):
            candidates[device] = str(core.get_property(device, "FULL_DEVICE_NAME"))
    for device, name in candidates.items():
        if "intel" in name.lower():
            return device, name
    if len(candidates) == 0:
        return None, "OpenVINO no reporta ningún dispositivo GPU"
    return None, f"los dispositivos GPU de OpenVINO no son Intel: {candidates}"


class ResourceSampler(threading.Thread):
    """Muestrea CPU % (100 % = un núcleo lógico; puede pasar de 100) y RSS en MB del proceso."""

    def __init__(self):
        super().__init__(daemon=True)
        import psutil

        self.proc = psutil.Process()
        self.stop_event = threading.Event()
        self.cpu_samples = []
        self.rss_samples = []

    def run(self):
        self.proc.cpu_percent(interval=None)
        while self.stop_event.is_set() == False:
            time.sleep(SAMPLE_INTERVAL_S)
            self.cpu_samples.append(self.proc.cpu_percent(interval=None))
            self.rss_samples.append(self.proc.memory_info().rss / (1024 * 1024))

    def stop(self):
        self.stop_event.set()
        self.join()


# --------------------------------------------------------------------------- worker
def run_worker(model_name: str, device: str, cores: str, video: str, n_frames: int,
               warmup: int, out_file: str) -> None:
    import openvino as ov
    from ultralytics import YOLO

    frames = load_letterboxed_frames(video)
    model_dir = MODELS[model_name]
    xml_path = model_dir / "yolo26s.xml"

    t_load = time.perf_counter()
    model = YOLO(str(model_dir), task="detect")
    dummy = frames[0]

    if device == "CPU":
        ultra_device = "cpu"
    else:
        ultra_device = "intel:cpu"  # la compilación real en GPU se hace abajo con el id de la iGPU Intel

    def predict(frame):
        return model.predict(source=frame, imgsz=IMGSZ, conf=CONF, classes=[0],
                             device=ultra_device, verbose=False)

    predict(dummy)  # crea el predictor/backend de Ultralytics
    backend = model.predictor.model.backend

    extra_config = dict(CORE_CONFIGS[cores]) if device == "CPU" else {}
    gpu_id = None
    if device != "CPU":
        gpu_id, gpu_name = find_intel_gpu()
        if gpu_id is None:
            raise RuntimeError(f"No hay iGPU Intel: {gpu_name}")
        extra_config["CACHE_DIR"] = str(GPU_CACHE_DIR)
        GPU_CACHE_DIR.mkdir(parents=True, exist_ok=True)

    compile_seconds = None
    if len(extra_config) > 0:
        core = ov.Core()
        config = {"PERFORMANCE_HINT": "LATENCY", **extra_config}
        t_compile = time.perf_counter()
        backend.ov_compiled_model = core.compile_model(
            core.read_model(str(xml_path)), gpu_id if gpu_id is not None else "CPU", config)
        compile_seconds = time.perf_counter() - t_compile
    load_seconds = time.perf_counter() - t_load

    compiled = backend.ov_compiled_model
    threads = None
    try:
        threads = int(compiled.get_property("INFERENCE_NUM_THREADS"))
    except Exception:
        pass
    core_type = None
    try:
        core_type = str(compiled.get_property("SCHEDULING_CORE_TYPE"))
    except Exception:
        pass
    execution_devices = [str(d) for d in compiled.get_property("EXECUTION_DEVICES")] \
        if hasattr(compiled, "get_property") else None

    for index in range(warmup):  # warm-up: no cuenta
        predict(frames[index % len(frames)])

    sampler = ResourceSampler()
    sampler.start()

    latencies_ms = []
    speed_pre, speed_inf, speed_post = [], [], []
    confidences = []
    input_shapes = set()
    t_start = time.perf_counter()
    for index in range(n_frames):
        frame = frames[index % len(frames)]  # el video en ciclo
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
        "model": model_name,
        "device": device,
        "cores": cores,
        "frames": n_frames,
        "unique_frames_in_video": len(frames),
        "input_shape_to_predict": list(dummy.shape),
        "tensor_shape_model": [int(v) for v in compiled.input().get_shape()],
        "threads": threads,
        "scheduling_core_type": core_type,
        "execution_devices": execution_devices,
        "load_seconds": load_seconds,
        "compile_seconds": compile_seconds,
        "total_time_s": total_s,
        "latency_mean_ms": statistics.fmean(latencies_ms),
        "latency_p95_ms": sorted_lat[p95_index],
        "fps": n_frames / total_s,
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


# --------------------------------------------------------------------------- verificación rect vs cuadrado
def letterbox_check() -> None:
    """Muestra la forma del tensor que recibe cada modelo con un frame crudo de 640x360."""
    import cv2
    from ultralytics import YOLO

    capture = cv2.VideoCapture(str(NODO_DIR / "videoplayback.mp4"))
    ok, frame = capture.read()
    capture.release()
    if ok == False:
        raise RuntimeError("No se pudo leer el video")
    print(f"Frame crudo del video: {frame.shape}")
    checks = {"pt": NODO_DIR / "yolo26s.pt", "fp16": MODELS["fp16"], "int8": MODELS["int8"]}
    output = {"raw_frame_shape": list(frame.shape), "tensor_shape": {}}
    # Forma real del tensor que llega al modelo: se captura con un hook en el preproceso
    for name, path in checks.items():
        model = YOLO(str(path), task="detect")
        model.predict(source=frame, imgsz=IMGSZ, device="cpu", verbose=False)
        captured = {}
        original = model.predictor.model.forward

        def spy(im, *args, _orig=original, _cap=captured, **kwargs):
            _cap["shape"] = list(im.shape)
            return _orig(im, *args, **kwargs)

        model.predictor.model.forward = spy
        model.predict(source=frame, imgsz=IMGSZ, device="cpu", verbose=False)
        output["tensor_shape"][name] = captured.get("shape")
        print(f"{name}: tensor de entrada al modelo = {captured.get('shape')}")
    pt_shape, ov_shape = output["tensor_shape"]["pt"], output["tensor_shape"]["fp16"]
    if pt_shape is not None and ov_shape is not None:
        pixels_pt = pt_shape[2] * pt_shape[3]
        pixels_ov = ov_shape[2] * ov_shape[3]
        output["extra_pixels_openvino_vs_pt_percent"] = (pixels_ov / pixels_pt - 1.0) * 100.0
        print(f"OpenVINO procesa {output['extra_pixels_openvino_vs_pt_percent']:.1f} % más píxeles que .pt")
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    (RAW_DIR / "letterbox_check.json").write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")


# --------------------------------------------------------------------------- orquestador
def median_of(runs: list, key: str):
    values = [run[key] for run in runs if run[key] is not None]
    if len(values) == 0:
        return None
    return statistics.median(values)


NUMERIC_KEYS = [
    "latency_mean_ms", "latency_p95_ms", "fps", "speed_preprocess_ms", "speed_inference_ms",
    "speed_postprocess_ms", "detections", "conf_mean", "cpu_percent_mean", "cpu_percent_peak",
    "ram_mb_mean", "ram_mb_peak", "total_time_s", "threads", "load_seconds", "compile_seconds",
]


def build_plan(suite: str) -> list:
    """Lista de (modelo, device, cores) a correr, en orden."""
    if suite == "ultra":
        return [(m, "CPU", "default") for m in ("fp16", "int8")]
    if suite == "cores":
        return [(m, "CPU", c) for m in ("fp16", "int8") for c in CORE_CONFIGS]
    if suite == "gpu":
        return [(m, "GPU", "default") for m in ("fp16", "int8")]
    raise ValueError(f"suite desconocida: {suite}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=["ultra", "cores", "gpu", "letterbox-check"], default=None)
    parser.add_argument("--video", default=str(NODO_DIR / "videoplayback.mp4"))
    parser.add_argument("--frames", type=int, default=1000)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--worker", default=None, help="interno: nombre del modelo")
    parser.add_argument("--device", default="CPU")
    parser.add_argument("--cores", default="default")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    if args.worker is not None:
        run_worker(args.worker, args.device, args.cores, args.video, args.frames, args.warmup, args.out)
        return
    if args.suite == "letterbox-check":
        letterbox_check()
        return
    if args.suite is None:
        parser.error("indica --suite")

    if args.suite == "gpu":
        gpu_id, gpu_name = find_intel_gpu()
        if gpu_id is None:
            print(f"N/D: no hay iGPU Intel ({gpu_name}). No se corre el benchmark en GPU.")
            RAW_DIR.mkdir(parents=True, exist_ok=True)
            (RAW_DIR / "video_gpu.json").write_text(
                json.dumps({"available": False, "reason": gpu_name}, ensure_ascii=False, indent=2),
                encoding="utf-8")
            return

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    tmp_dir = RAW_DIR / f"_tmp_{args.suite}"
    tmp_dir.mkdir(exist_ok=True)
    runs_by_key = {}
    # configuración por configuración, repetición por repetición, nunca en paralelo
    for model_name, device, cores in build_plan(args.suite):
        key = f"{model_name}_{device.lower()}_{cores}"
        runs_by_key[key] = []
        for rep in range(1, args.repeats + 1):
            out_file = tmp_dir / f"{key}_{rep}.json"
            print(f"--> {key} corrida {rep}/{args.repeats}", flush=True)
            completed = subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), "--worker", model_name, "--device", device,
                 "--cores", cores, "--video", args.video, "--frames", str(args.frames),
                 "--warmup", str(args.warmup), "--out", str(out_file)],
                cwd=str(NODO_DIR),
            )
            if completed.returncode != 0:
                print(f"Fallo {key} corrida {rep} (código {completed.returncode})")
                sys.exit(completed.returncode)
            run = json.loads(out_file.read_text(encoding="utf-8"))
            run["run"] = rep
            runs_by_key[key].append(run)
            print(f"    fps={run['fps']:.2f} lat_mean={run['latency_mean_ms']:.2f} ms "
                  f"p95={run['latency_p95_ms']:.2f} cpu={run['cpu_percent_mean']:.0f} % threads={run['threads']}",
                  flush=True)

    medians = {key: {k: median_of(runs, k) for k in NUMERIC_KEYS} for key, runs in runs_by_key.items()}
    output = {
        "available": True,
        "suite": args.suite,
        "conditions": {
            "video": Path(args.video).name,
            "frames_measured": args.frames,
            "warmup_frames": args.warmup,
            "repeats": args.repeats,
            "input_to_predict": "letterbox 640x640 aplicado antes de predict",
            "imgsz": IMGSZ,
            "conf": CONF,
            "classes": [0],
        },
        "runs": runs_by_key,
        "medians": medians,
    }
    (RAW_DIR / f"video_{args.suite}.json").write_text(
        json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    for path in tmp_dir.glob("*.json"):
        path.unlink()
    tmp_dir.rmdir()
    print(f"Listo: {RAW_DIR / f'video_{args.suite}.json'}")


if __name__ == "__main__":
    main()
