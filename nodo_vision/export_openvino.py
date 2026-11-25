from ultralytics import YOLO
import config
#Este script es para exportar el modelo YOLOv8 a OpenVINO, se ejecuta una sola vez para generar el modelo optimizado

if __name__ == "__main__":
    base_yolo_model = YOLO(config.BASE_YOLO_WEIGHTS_PATH)
    exported_model_path = base_yolo_model.export(
        format="openvino",
        imgsz=config.INFERENCE_IMAGE_SIZE,
        half=config.USE_FP16_QUANTIZATION
    )
    print(f"Modelo OpenVINO listo en: {exported_model_path}")