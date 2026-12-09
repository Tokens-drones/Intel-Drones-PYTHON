import cv2
import numpy as np
from ultralytics import YOLO
import config


def ultralytics_device() -> str:
    """Dispositivo que entiende Ultralytics para un modelo OpenVINO."""
    if config.INFERENCE_DEVICE == "GPU":
        return "intel:gpu"
    return "cpu"


class VisionDetector:
    def __init__(self):
        self.openvino_model = YOLO(str(config.OPENVINO_MODEL_PATH), task="detect")
        self.device = ultralytics_device()
        # Warm-up inicial para evitar latencia alta en el primer frame de Unity
        warmup_dummy_frame = np.zeros(
            (config.INFERENCE_IMAGE_SIZE, config.INFERENCE_IMAGE_SIZE, 3),
            dtype=np.uint8
        )
        self.openvino_model.predict(
            source=warmup_dummy_frame,
            imgsz=config.INFERENCE_IMAGE_SIZE,
            device=self.device,
            verbose=False
        )
        self._apply_cpu_core_mode()
        # Segundo warm-up: ya con el modelo compilado con la configuración de núcleos
        self.openvino_model.predict(
            source=warmup_dummy_frame,
            imgsz=config.INFERENCE_IMAGE_SIZE,
            device=self.device,
            verbose=False
        )

    def _apply_cpu_core_mode(self) -> None:
        """Si config.CPU_CORE_MODE no es DEFAULT, recompila el modelo con esas propiedades de OpenVINO.
        Ultralytics no deja pasarlas, así que se reemplaza el modelo compilado de su backend."""
        extra_properties = config.CPU_CORE_PROPERTIES[config.CPU_CORE_MODE]
        if len(extra_properties) == 0 or config.INFERENCE_DEVICE != "CPU":
            return
        import openvino as ov

        core = ov.Core()
        backend = self.openvino_model.predictor.model.backend
        xml_path = config.OPENVINO_MODEL_PATH / "yolo26s.xml"
        backend.ov_compiled_model = core.compile_model(
            core.read_model(str(xml_path)), "CPU", {"PERFORMANCE_HINT": "LATENCY", **extra_properties})

    def detect_candidates(self, frame_bgr: np.ndarray) -> list[dict]:
        prediction_results = self.openvino_model.predict(
            source=frame_bgr,
            imgsz=config.INFERENCE_IMAGE_SIZE,
            conf=config.CONFIDENCE_THRESHOLD,
            classes=[0],  # Clase 0 en COCO = persona
            device=self.device,
            verbose=False
        )

        detected_people = []

        for prediction in prediction_results:
            for detected_box in prediction.boxes:
                confidence_score = float(detected_box.conf[0])
                detected_people.append({
                    "confidence": round(confidence_score, 3),
                    "bounding_box": list(map(int, detected_box.xyxy[0].tolist()))
                })

        # Ordenar de mayor a menor confianza
        detected_people.sort(key=lambda item: item["confidence"], reverse=True)
        return detected_people


if __name__ == "__main__":
    # Bloque de prueba local con webcam (0) o video grabado sin necesitar Unity
    local_detector = VisionDetector()
    video_capture = cv2.VideoCapture(str(config.NODO_VISION_DIR / "videoplayback.mp4"))

    while video_capture.isOpened():
        frame_read_ok, current_frame = video_capture.read()
        if not frame_read_ok:
            break

        detections = local_detector.detect_candidates(current_frame)
        print(f"Personas detectadas ({len(detections)}):", detections)

        for detection in detections:
            box_left, box_top, box_right, box_bottom = detection["bounding_box"]
            confidence_score = detection["confidence"]

            cv2.rectangle(
                current_frame,
                (box_left, box_top),
                (box_right, box_bottom),
                (0, 255, 0),
                2
            )
            cv2.putText(
                current_frame,
                f"Person {confidence_score:.2f}",
                (box_left, max(box_top - 8, 15)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

        cv2.imshow("Test Local VisionDetector", current_frame)
        if cv2.waitKey(1) & 0xFF == 27:  # Tecla ESC para salir
            break

    video_capture.release()
    cv2.destroyAllWindows()