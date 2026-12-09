"""Exporta el modelo base a OpenVINO. Se ejecuta una sola vez por precisión.

Uso (desde nodo_vision/):
    python export_openvino.py            # la precisión de config.MODEL_PRECISION (INT8 por defecto)
    python export_openvino.py FP16       # FP16 (yolo26s_openvino_model/)
    python export_openvino.py INT8       # INT8 con calibración de coco128 (yolo26s_int8_openvino_model/)
    python export_openvino.py FP16 INT8  # ambas

Todas las exportaciones son estáticas, batch 1, imgsz=config.INFERENCE_IMAGE_SIZE.
"""
import sys

from ultralytics import YOLO

import config


def export_precision(precision: str) -> str:
    base_yolo_model = YOLO(str(config.BASE_YOLO_WEIGHTS_PATH))
    if precision == "FP16":
        return base_yolo_model.export(
            format="openvino",
            imgsz=config.INFERENCE_IMAGE_SIZE,
            half=True,
        )
    if precision == "INT8":
        # int8=True usa NNCF; la calibración es con coco128 (train), no con val2017
        return base_yolo_model.export(
            format="openvino",
            imgsz=config.INFERENCE_IMAGE_SIZE,
            int8=True,
            data=config.INT8_CALIBRATION_DATA,
            batch=1,
        )
    raise ValueError(f"Precisión no soportada: {precision} (usa FP16 o INT8)")


if __name__ == "__main__":
    requested = [value.upper() for value in sys.argv[1:]]
    if len(requested) == 0:
        requested = [config.MODEL_PRECISION]
    for precision_name in requested:
        exported_model_path = export_precision(precision_name)
        print(f"Modelo OpenVINO {precision_name} listo en: {exported_model_path}")
