# Modelo y aceleración OpenVINO
BASE_YOLO_WEIGHTS_PATH = "yolo26s.pt"
OPENVINO_MODEL_PATH = "yolo26s_openvino_model/"
INFERENCE_IMAGE_SIZE = 640
USE_FP16_QUANTIZATION = True
INFERENCE_DEVICE = "CPU"  # Cambia a "GPU" si corres en Intel Arc / Iris Xe iGPU

# Condición de misión (Intel)
CONFIDENCE_THRESHOLD = 0.30


# Despues se implementara aqui algo para detectar colores de ropa, por ahora solo se detectaremos personas en general