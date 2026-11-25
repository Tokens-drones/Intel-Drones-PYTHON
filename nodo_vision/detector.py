import cv2
import numpy as np
from ultralytics import YOLO
import config


class VisionDetector:
    def __init__(self):
        self.openvino_model = YOLO(config.OPENVINO_MODEL_PATH, task="detect")
        # Warm-up inicial para evitar latencia alta en el primer frame de Unity
        warmup_dummy_frame = np.zeros(
            (config.INFERENCE_IMAGE_SIZE, config.INFERENCE_IMAGE_SIZE, 3),
            dtype=np.uint8
        )
        self.openvino_model.predict(
            source=warmup_dummy_frame,
            imgsz=config.INFERENCE_IMAGE_SIZE,
            device=config.INFERENCE_DEVICE,
            verbose=False
        )

    def detect_candidates(self, frame_bgr: np.ndarray) -> list[dict]:
        prediction_results = self.openvino_model.predict(
            source=frame_bgr,
            imgsz=config.INFERENCE_IMAGE_SIZE,
            conf=config.CONFIDENCE_THRESHOLD,
            classes=[0],  # Clase 0 en COCO = persona
            device=config.INFERENCE_DEVICE,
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
    video_capture = cv2.VideoCapture("videoplayback.mp4")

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