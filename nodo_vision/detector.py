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

    def detect_target_person(self, frame_bgr: np.ndarray) -> dict | None:
        prediction_results = self.openvino_model.predict(
            source=frame_bgr,
            imgsz=config.INFERENCE_IMAGE_SIZE,
            conf=config.CONFIDENCE_THRESHOLD,
            classes=[0],  # Clase 0  = persona
            device=config.INFERENCE_DEVICE,
            verbose=False
        )

        best_detection = None
        highest_confidence = 0.0

        for prediction in prediction_results:
            for detected_box in prediction.boxes:
                confidence_score = float(detected_box.conf[0])
                if confidence_score > highest_confidence:
                    highest_confidence = confidence_score
                    best_detection = {
                        "confidence": round(confidence_score, 3),
                        "bounding_box": list(map(int, detected_box.xyxy[0].tolist()))
                    }

        return best_detection


# Bloque de prueba local con webcam (0) o video grabado sin necesitar Unity 

if __name__ == "__main__":
    
    local_detector = VisionDetector()
    video_capture = cv2.VideoCapture(0) #reemplaza el 0 por el path del video a probar :p

    while video_capture.isOpened():
        frame_read_ok, current_frame = video_capture.read()
        if not frame_read_ok:
            break
        detection_output = local_detector.detect_target_person(current_frame)
        print(detection_output)
        cv2.imshow("Test Local VisionDetector", current_frame)
        if cv2.waitKey(1) & 0xFF == 27:  # ESQ para salir de la simulacion local
            break

    video_capture.release()
    cv2.destroyAllWindows()