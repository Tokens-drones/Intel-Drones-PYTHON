"""Prueba de punta a punta: hub + vision_node + control_node + fake_unity con video real.

Uso (desde nodo_vision/):
    python benchmarks/e2e_test.py --label int8_cpu --precision INT8 --device CPU --fps 5
    python benchmarks/e2e_test.py --label int8_cpu --precision INT8 --device CPU --fps 10

Levanta los 4 procesos (uno tras otro, en este orden), corre `--seconds` (60 por defecto) con
3 drones y frames de videoplayback.mp4 a 640x360, y escribe benchmarks/runs/e2e_<label>_<fps>fps.json.
Un cliente "monitor" escucha al hub para juntar `inference_ms`, la latencia de visión en el hub y
los contadores (frames recibidos, mandados a visión, descartados).

La precisión y el dispositivo del nodo de visión se pasan con VISION_MODEL_PRECISION / VISION_DEVICE
(ver nodo_vision/config.py). `control_node.py` necesita Agentpy: usa --control-python si vive en
otro entorno virtual.
"""
import argparse
import ast
import asyncio
import json
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parent
NODO_DIR = BENCH_DIR.parent
REPO_DIR = NODO_DIR.parent
WS_DIR = REPO_DIR / "websocket"
CONTROL_DIR = REPO_DIR / "control_central"
RAW_DIR = BENCH_DIR / "runs"

sys.path.insert(0, str(WS_DIR))
import protocol as P  # noqa: E402
from client import HubClient  # noqa: E402


def p95(values: list):
    if len(values) == 0:
        return None
    ordered = sorted(values)
    return ordered[int(0.95 * (len(ordered) - 1))]


def avg(values: list):
    if len(values) == 0:
        return None
    return statistics.fmean(values)


class Monitor:
    """Cliente monitor: guarda el último `stats` del hub y todas las detecciones que pasan."""

    def __init__(self):
        self.last_stats = None
        self.inference_ms = []
        self.rtt_ms = []
        self.detection_messages = 0

    async def run(self, url: str, stop: asyncio.Event) -> None:
        async with HubClient(P.MONITOR, url, name="e2e-monitor", reconnect=True) as hub:
            while stop.is_set() == False:
                try:
                    msg = await hub.recv(timeout=0.5)
                except asyncio.TimeoutError:
                    continue
                if msg["type"] == P.STATS:
                    self.last_stats = msg
                elif msg["type"] == P.DETECTIONS:
                    self.detection_messages += 1
                    if "inference_ms" in msg:
                        self.inference_ms.append(float(msg["inference_ms"]))
                    if "vision_rtt_ms" in msg:
                        self.rtt_ms.append(float(msg["vision_rtt_ms"]))


def start_process(command: list, cwd: Path, log_path: Path, env: dict):
    log_file = open(log_path, "w", encoding="utf-8")
    process = subprocess.Popen(command, cwd=str(cwd), stdout=log_file, stderr=subprocess.STDOUT, env=env)
    return process, log_file


async def wait_for_role(monitor: Monitor, role: str, timeout_s: float) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        stats = monitor.last_stats
        if stats is not None and stats.get("clients", {}).get(role, 0) >= 1:
            return True
        await asyncio.sleep(0.5)
    return False


async def run_test(args) -> dict:
    url = f"ws://127.0.0.1:{args.port}"
    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    env["VISION_MODEL_PRECISION"] = args.precision
    env["VISION_DEVICE"] = args.device
    log_dir = RAW_DIR / "e2e_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{args.label}_{args.fps:g}fps"
    processes = []
    log_files = []

    def launch(name: str, command: list, cwd: Path):
        process, log_file = start_process(command, cwd, log_dir / f"{tag}_{name}.log", env)
        processes.append((name, process))
        log_files.append(log_file)
        return process

    monitor = Monitor()
    stop = asyncio.Event()
    monitor_task = None
    result = {"label": args.label, "precision": args.precision, "device": args.device,
              "fps_per_drone": args.fps, "seconds": args.seconds, "drones": 3}
    try:
        launch("hub", [sys.executable, "server.py", "--port", str(args.port), "--stats-every", "1"], WS_DIR)
        await asyncio.sleep(2.0)
        monitor_task = asyncio.create_task(monitor.run(url, stop))
        launch("vision", [sys.executable, "vision_node.py", "--url", url], WS_DIR)
        if await wait_for_role(monitor, P.VISION, 120) == False:
            raise RuntimeError("el nodo de visión no se conectó al hub (¿falló la carga del modelo?)")
        launch("control", [args.control_python, "control_node.py", "--url", url], CONTROL_DIR)
        if await wait_for_role(monitor, P.CONTROL, 30) == False:
            raise RuntimeError("el control central no se conectó al hub")
        unity = launch(
            "unity",
            [sys.executable, "-m", "sim.fake_unity", "--url", url, "--drones", "3", "--fps", str(args.fps),
             "--video", str(NODO_DIR / "videoplayback.mp4"), "--height", "360",
             "--duration", str(args.seconds)],
            WS_DIR)
        t_start = time.monotonic()
        while unity.poll() is None:
            await asyncio.sleep(0.5)
            if time.monotonic() - t_start > args.seconds + 60:
                raise RuntimeError("fake_unity no terminó a tiempo")
        await asyncio.sleep(2.5)  # que el hub mande un último `stats`
        stats = dict(monitor.last_stats or {})
        result["hub_stats"] = {k: v for k, v in stats.items() if k not in ("type", "ts")}
    finally:
        stop.set()
        if monitor_task is not None:
            await asyncio.gather(monitor_task, return_exceptions=True)
        for _, process in reversed(processes):
            if process.poll() is None:
                process.terminate()
        for _, process in processes:
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
        for log_file in log_files:
            log_file.close()

    # resumen de fake_unity: "resumen {...}" en su log
    unity_log = (log_dir / f"{tag}_unity.log").read_text(encoding="utf-8")
    summary_match = re.findall(r"resumen (\{.*\})", unity_log)
    if len(summary_match) > 0:
        result["unity_summary"] = ast.literal_eval(summary_match[-1])  # dict simple con números
    else:
        result["unity_summary"] = None

    hub = result["hub_stats"]
    result["frames_received"] = hub.get("frames_in")
    result["frames_to_vision"] = hub.get("frames_to_vision")
    result["frames_dropped"] = hub.get("frames_dropped")
    result["vision_latency_hub_avg_ms"] = hub.get("vision_rtt_ms_avg")      # últimas 500 respuestas (snapshot del hub)
    result["vision_latency_hub_p95_ms"] = hub.get("vision_rtt_ms_p95")
    result["vision_latency_full_avg_ms"] = avg(monitor.rtt_ms)               # todas las respuestas de la prueba
    result["vision_latency_full_p95_ms"] = p95(monitor.rtt_ms)
    result["inference_ms_avg"] = avg(monitor.inference_ms)
    result["inference_ms_p95"] = p95(monitor.inference_ms)
    result["detection_messages"] = monitor.detection_messages
    if result["unity_summary"] is not None:
        result["capture_to_detection_avg_ms"] = result["unity_summary"].get("capture_to_detection_ms_avg")
        result["capture_to_detection_p95_ms"] = result["unity_summary"].get("capture_to_detection_ms_p95")
    # errores: contador del hub + líneas de Traceback / ERROR en los logs de los 4 procesos
    log_errors = {}
    for name in ("hub", "vision", "control", "unity"):
        text = (log_dir / f"{tag}_{name}.log").read_text(encoding="utf-8")
        log_errors[name] = len(re.findall(r"Traceback|\bERROR\b|\bCRITICAL\b", text))
    result["hub_errors"] = hub.get("errors")
    result["log_errors"] = log_errors
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", required=True, help="nombre de la configuración, ej. int8_cpu")
    parser.add_argument("--precision", default="INT8", choices=["FP16", "INT8"])
    parser.add_argument("--device", default="CPU", choices=["CPU", "GPU"])
    parser.add_argument("--fps", type=float, default=5.0, help="frames por segundo POR dron")
    parser.add_argument("--seconds", type=float, default=60.0)
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--control-python", default=sys.executable,
                        help="intérprete con Agentpy para control_node.py")
    args = parser.parse_args()

    result = asyncio.run(run_test(args))
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RAW_DIR / f"e2e_{args.label}_{args.fps:g}fps.json"
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    print(f"Guardado en {out_path}")


if __name__ == "__main__":
    main()
