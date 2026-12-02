# Intel Edge AI — Simulación de Enjambre de Drones (Digital Twin)

Sistema multiagente descentralizado para búsqueda y rescate autónomo mediante visión computacional optimizada en el borde (**YOLO + OpenVINO**), coordinación de enjambre (**AgentPy**) y visualización 3D (**Unity**).

---

## Estructura del Repositorio

```text
Intel-Drones-CV/
├── nodo_control/               # Lógica multiagente y toma de decisiones (AgentPy)
├── nodo_vision/                # Módulo de visión computacional (YOLO + OpenVINO)
│   ├── config.py               # Parámetros del modelo, dispositivo y umbral de confianza
│   ├── detector.py             # Clase VisionDetector (inferencia OpenVINO)
│   ├── export_openvino.py      # Script único para exportar y cuantizar el modelo
│   ├── requirements.txt        # Dependencias de Python para el nodo de visión
│   └── vision_server.py        # Cliente WebSocket base para conectar con el servidor central
├── websocket/                  # Hub WebSocket: protocolo, servidor, clientes y simuladores (ver websocket/README.md)
├── .gitignore                  # Excluye pesos pesados (*.pt, *_openvino_model/)
└── README.md
```

---

## Instalación y Configuración (`nodo_vision`)

1. **Crear entorno virtual e instalar dependencias:**
   ```bash
   cd nodo_vision
   python -m venv venv
   # En Linux/macOS:
   source venv/bin/activate
   # En Windows:
   venv\Scripts\activate

   pip install -r requirements.txt
   ```

2. **Exportar el modelo a OpenVINO (ejecutar una sola vez):**
   Asegúrate de tener el archivo de pesos base (ej. `yolo26s.pt` o `best.pt`) configurado en `config.py` y ejecuta:
   ```bash
   python export_openvino.py
   ```
   Esto generará localmente la carpeta `yolo26s_openvino_model/` con la cuantización configurada (`FP16` por defecto). *Nota: Esta carpeta está ignorada en Git para mantener ligero el repositorio.*

---

## Ejecución y Pruebas

### 1. Prueba local de visión (sin Unity ni WebSockets)
Puedes validar el modelo y medir los FPS usando tu webcam o un video grabado ejecutando directamente `detector.py`:
```bash
python detector.py
```
*(Para probar con un video, cambia el `0` en `cv2.VideoCapture(0)` por la ruta de tu archivo `.mp4` y presiona `ESC` para salir).*

### 2. Ejecución del nodo conectado por WebSocket
Una vez que el servidor WebSocket esté activo en `ws://localhost:8766`, inicia el nodo de visión:
```bash
python vision_server.py
```

---

## Interfaz del Módulo de Visión (Para integración WebSocket / AgentPy)

El nodo expone la clase `VisionDetector` en `detector.py`:

* **Entrada (`detect_candidates(frame_bgr)`):** Recibe un frame decodificado de OpenCV (`numpy.ndarray` en formato BGR).
* **Salida:** Devuelve una lista vacía (`[]`) si no hay detecciones por encima del umbral (`CONFIDENCE_THRESHOLD = 0.30`), o una lista de diccionarios ordenada de mayor a menor confianza:
  ```json
  {
    "detections": [
      {
        "confidence": 0.842,
        "bounding_box": [412, 195, 489, 340]
      },
      {
        "confidence": 0.615,
        "bounding_box": [120, 210, 175, 310]
      }
    ]
  }
