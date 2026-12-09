# Intel Edge AI — Simulación de Enjambre de Drones (Digital Twin)

Sistema multiagente descentralizado para búsqueda y rescate autónomo mediante visión computacional optimizada en el borde (**YOLO + OpenVINO**), coordinación de enjambre (**AgentPy**) y visualización 3D (**Unity**).

---

## Estado del proyecto

| Entregable | Responsable | Estado |
|---|---|---|
| Gemelo digital fotorealista en Unity | Valeria Castellanos, Abraham Olivas | **Pendiente de integrar** (no está en este repo todavía) |
| Control manual del dron (joystick o teclado) | Unity | **Pendiente**; el control central ya respeta el modo `manual` y no manda órdenes a ese dron |
| Swarm de 3 drones: separación, división del espacio, navegación 3D con A\* | Jazmín | **Implementado y probado en simulación** (`control_central/`) y conectado al hub (`control_node.py`, probado con el Unity falso); falta probarlo con Unity real |
| Detección con YOLO + OpenVINO (caja, clase, confianza) | Santiago | Detector (**INT8 en CPU por defecto**, FP16 opcional) y benchmark en `nodo_vision/`; conexión al hub en `websocket/vision_node.py`, probada de punta a punta con el modelo real y video |
| Si la confianza es baja, el dron revisa el objeto | Jazmín | **Implementado y probado en simulación** (modos `VERIFY` y `CONVERGE`, descarte de señuelos) |
| Métricas OpenVINO FP16 vs INT8 con `benchmark_app`, ~1000 inferencias, tabla comparativa | Santiago | **Hecho**: `benchmark_app` con 1000 inferencias y benchmark de video (1000 frames × 5 corridas, entrada letterbox 640×640) en `nodo_vision/benchmarks/results/RESULTADOS_FP16_vs_INT8.md`; INT8 es hasta 2.7× más rápido que FP16 en `benchmark_app` y 2.45× en video. La iGPU Intel quedó N/D (falta el runtime OpenCL; por ahora no se usará). La comparación anterior con PyTorch/FP32 sigue en `RESULTADOS.md` |
| Comunicación WebSocket Unity ↔ visión ↔ control | Ricardo Becerra, Abraham Olivas | Hub, protocolo, simuladores y monitor web **implementados y probados** (`websocket/`); falta el cliente C# de Unity |
| Documentar avances en GitHub con tags en los commits | Todos | En curso (`modulo/tipo: mensaje`) |

---

## Estructura del Repositorio

```text
Intel-Drones-CV/
├── control_central/            # Swarm de 3 drones con agentes AgentPy (ver control_central/README.md)
│   ├── drone_agent.py          # Un dron como agente: percibe, decide el modo, decide el movimiento, actúa
│   ├── verification.py         # Verificación de detecciones dudosas (VERIFY / CONVERGE)
│   ├── pathfinding.py          # A* en 3D que rodea edificios
│   ├── geolocation.py          # De la caja 2D del detector a un punto 3D
│   ├── control_adapter.py      # Une los mensajes del hub con los agentes
│   ├── control_node.py         # Proceso que se conecta al hub WebSocket
│   └── tests/                  # 123 pruebas
├── nodo_vision/                # Módulo de visión computacional (YOLO + OpenVINO)
│   ├── config.py               # Precisión (INT8 por defecto), dispositivo, núcleos de CPU y umbral de confianza
│   ├── detector.py             # Clase VisionDetector (inferencia OpenVINO)
│   ├── export_openvino.py      # Exporta el modelo: FP16 o INT8 (calibración con coco128)
│   ├── requirements.txt        # Dependencias de Python para el nodo de visión
│   ├── vision_server.py        # Cliente WebSocket base (el nodo conectado al hub es websocket/vision_node.py)
│   └── benchmarks/             # FP16 vs INT8 (results/RESULTADOS_FP16_vs_INT8.md); comparación anterior en results/RESULTADOS.md
├── websocket/                  # Hub WebSocket: protocolo, servidor, clientes y simuladores (ver websocket/README.md)
├── .gitignore                  # Excluye pesos pesados (*.pt, *_openvino_model/)
└── README.md
```

---

## Cómo probar cada parte

Cada carpeta tiene su propio entorno y su propio README. Desde la raíz del repo:

**macOS / Linux**

```bash
# Control central: simulación del swarm con visión falsa y 123 pruebas
cd control_central && pip install -r requirements.txt
python3 main.py
python3 -m pytest -q

# Hub WebSocket: pruebas y demo con Unity, visión y control falsos
cd ../websocket && pip install -r requirements.txt
python3 -m pytest -q
python3 demo.py --seconds 10
```

**Windows (PowerShell)**

```powershell
# Control central: simulación del swarm con visión falsa y 123 pruebas
cd control_central
pip install -r requirements.txt
python main.py
python -m pytest -q

# Hub WebSocket: pruebas y demo con Unity, visión y control falsos
cd ..\websocket
pip install -r requirements.txt
python -m pytest -q
python demo.py --seconds 10
```

> En Windows usa `python` (o `py`) en lugar de `python3`: `python3` suele ser un acceso
> directo a la Microsoft Store y no ejecuta nada. Si `python` no se reconoce, instala Python
> desde python.org marcando **Add python.exe to PATH**. Los comandos de Windows están
> escritos a partir de los de macOS/Linux; todavía no se han corrido en una máquina Windows.

Cada módulo se prueba por separado, sin Unity y sin el modelo.

### Todo junto (hub + control + Unity falso)

Tres terminales, en este orden, siempre **desde la raíz del repo**:

**macOS / Linux**

```bash
(cd websocket && python3 server.py)                 # 1. hub en ws://127.0.0.1:8766
(cd control_central && python3 control_node.py)     # 2. control central conectado al hub
(cd websocket && python3 -m sim.fake_unity)         # 3. Unity falso (se reemplaza por Unity real)
```

**Windows (PowerShell)** — abre tres ventanas de PowerShell en la raíz del repo:

```powershell
# Ventana 1: hub en ws://127.0.0.1:8766
cd websocket; python server.py
# Ventana 2: control central conectado al hub
cd control_central; python control_node.py
# Ventana 3: Unity falso (se reemplaza por Unity real)
cd websocket; python -m sim.fake_unity
```

#### Con el modelo real de visión y un video con personas

Cuatro terminales, en este orden (con el entorno virtual de `nodo_vision` activado, que ya trae `opencv`, `ultralytics`, `openvino` y `websockets`; para `control_central` falta `pip install Agentpy==0.1.5`):

```bash
(cd websocket && python server.py)                  # 1. hub en ws://127.0.0.1:8766
(cd websocket && python vision_node.py)             # 2. nodo de visión con YOLO + OpenVINO (espera al warm-up)
(cd control_central && python control_node.py)      # 3. control central
(cd websocket && python -m sim.fake_unity --drones 3 --fps 5 \
     --video ../nodo_vision/videoplayback.mp4)      # 4. Unity falso con frames de un video real
```

`--video` reemplaza las imágenes de color sólido (que el modelo nunca detecta) por frames del video, en ciclo y con un desfase distinto por dron. Los videos no se suben al repo (`*.mp4` está en `.gitignore`). La pose de cámara que manda `fake_unity` no corresponde a lo que muestra el video, así que la posición 3D estimada de las personas no tiene sentido físico: sirve para comprobar el flujo (detecciones → control → cambio de modo), no la geolocalización.

Para ver los drones en vivo hay un monitor web (`websocket/monitor.html`); cómo abrirlo está en `websocket/README.md`.

---

## Instalación y Configuración (`nodo_vision`)

1. **Crear entorno virtual e instalar dependencias:**
   ```bash
   cd nodo_vision
   python -m venv venv
   # En Linux/macOS:
   source venv/bin/activate
   # En Windows (PowerShell):
   venv\Scripts\Activate.ps1
   # En Windows (cmd):
   venv\Scripts\activate.bat

   pip install -r requirements.txt
   ```
   *Si PowerShell dice que la ejecución de scripts está deshabilitada, corre una vez `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` y vuelve a activar el entorno.*

2. **Exportar el modelo a OpenVINO (ejecutar una sola vez):**
   Asegúrate de tener el archivo de pesos base (ej. `yolo26s.pt` o `best.pt`) configurado en `config.py` y ejecuta:
   ```bash
   python export_openvino.py FP16 INT8
   ```
   Genera localmente `yolo26s_openvino_model/` (FP16) y `yolo26s_int8_openvino_model/` (INT8, calibrado con `coco128`, que Ultralytics descarga solo, ~7 MB). El modelo del proyecto es **INT8 en CPU** (`MODEL_PRECISION` en `config.py`; también `VISION_MODEL_PRECISION=FP16`). *Estas carpetas están ignoradas en Git.*

   **Windows:** corre los scripts con UTF-8 activado: `$env:PYTHONUTF8=1` (PowerShell) o `python -X utf8 script.py`. Más detalles en `nodo_vision/README.md`.

---

## Ejecución y Pruebas

### 1. Prueba local de visión (sin Unity ni WebSockets)
Puedes validar el modelo y medir los FPS usando tu webcam o un video grabado ejecutando directamente `detector.py`:
```bash
python detector.py
```
*(Para probar con un video, cambia el `0` en `cv2.VideoCapture(0)` por la ruta de tu archivo `.mp4` y presiona `ESC` para salir).*

### 2. Ejecución del nodo conectado por WebSocket
Una vez que el hub WebSocket esté activo en `ws://localhost:8766`, inicia el nodo de visión conectado al hub (desde la raíz del repo):
```bash
cd websocket
python vision_node.py
```
`vision_node.py` carga el `VisionDetector` de `nodo_vision/` por su cuenta (se cambia a esa carpeta para resolver las rutas del modelo), así que se puede correr desde `websocket/` con el entorno virtual de `nodo_vision` activado.
> `nodo_vision/vision_server.py` está **obsoleto** (llama a `detect_target_person`, un método que no existe). No lo uses.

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
  ```

