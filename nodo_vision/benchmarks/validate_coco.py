"""Paso 1: validacion en COCO val2017 (solo clase persona) del modelo base y del OpenVINO FP16.

Uso (desde nodo_vision/):  python benchmarks/validate_coco.py
Cada modelo se valida en su propio proceso, uno despues del otro.
"""
import json
import subprocess
import sys
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parent
NODO_DIR = BENCH_DIR.parent
RESULTS_DIR = BENCH_DIR / "runs"  # intermedios (ignorado por git); make_report.py los incluye en results.json
DATA_YAML = BENCH_DIR / "coco_val_person.yaml"

MODELS = {
    "base": NODO_DIR / "yolo26s.pt",
    "openvino_fp32": BENCH_DIR / "models" / "fp32" / "yolo26s_openvino_model",
    "openvino_fp16": NODO_DIR / "yolo26s_openvino_model",
    # INT8 viejo: calibrado con COCO val2017 (el mismo set del mAP), sesgado; solo de referencia
    "openvino_int8": BENCH_DIR / "models" / "int8" / "yolo26s_int8_openvino_model",
    # INT8 nuevo: calibrado con coco128 (COCO train), el que usa el proyecto
    "openvino_int8_clean": NODO_DIR / "yolo26s_int8_openvino_model",
}


def validate_one(label: str, model_path: str) -> None:
    from ultralytics import YOLO

    if label.startswith("openvino"):
        model = YOLO(model_path, task="detect")
    else:
        model = YOLO(model_path)

    metrics = model.val(
        data=str(DATA_YAML),
        classes=[0],
        imgsz=640,
        batch=1,
        device="cpu",
        conf=0.001,
        iou=0.7,
        plots=True,
        project=str(BENCH_DIR / "runs" / "coco_val"),
        name=label,
        exist_ok=True,
        verbose=False,
    )
    box = metrics.box
    output = {
        "model": label,
        "precision": float(box.mp),
        "recall": float(box.mr),
        "map50": float(box.map50),
        "map50_95": float(box.map),
        "speed_ms_per_image": {k: float(v) for k, v in metrics.speed.items()},
        "save_dir": str(metrics.save_dir),
        "n_images": int(getattr(metrics, "seen", 0)),
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / f"coco_val_{label}.json").write_text(
        json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        validate_one(sys.argv[2], str(MODELS[sys.argv[2]]))
        sys.exit(0)

    only = sys.argv[1:]
    for label in MODELS:
        if len(only) > 0 and label not in only:
            continue
        completed = subprocess.run([sys.executable, __file__, "--worker", label], cwd=str(NODO_DIR))
        if completed.returncode != 0:
            print(f"Fallo la validacion de {label} (codigo {completed.returncode})")
            sys.exit(completed.returncode)
