"""Exporta variantes OpenVINO (FP32, INT8) a benchmarks/models/ sin tocar el modelo FP16 del proyecto.

Uso (desde nodo_vision/):  python benchmarks/export_variants.py
INT8: calibracion con COCO val2017 (fraction=0.06 -> ~300 imagenes), el mismo conjunto con el que se mide mAP.
"""
import shutil
import sys
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parent
NODO_DIR = BENCH_DIR.parent
MODELS_DIR = BENCH_DIR / "models"
DATA_YAML = BENCH_DIR / "coco_val_person.yaml"


def export_variant(name: str, **export_args) -> None:
    from ultralytics import YOLO

    target_dir = MODELS_DIR / name
    if target_dir.exists():
        shutil.rmtree(target_dir)
    target_dir.mkdir(parents=True)
    shutil.copy(NODO_DIR / "yolo26s.pt", target_dir / "yolo26s.pt")
    model = YOLO(str(target_dir / "yolo26s.pt"))
    exported = model.export(format="openvino", imgsz=640, **export_args)
    print(f"{name}: {exported}")


if __name__ == "__main__":
    which = sys.argv[1:] if len(sys.argv) > 1 else ["fp32", "int8"]
    if "fp32" in which:
        export_variant("fp32", half=False)
    if "int8" in which:
        export_variant("int8", int8=True, data=str(DATA_YAML), fraction=0.06)
