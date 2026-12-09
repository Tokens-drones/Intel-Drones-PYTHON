# WebSocket (hub de comunicación)

Un solo servidor en Python al que se conectan **Unity**, el **nodo de visión** y el
**control central**. Cada cliente dice quién es al conectarse y el hub reenvía cada
mensaje a quien le toca. Se puede probar completo **sin Unity y sin el modelo**, con
simuladores.

```text
                 frames (binario: cabecera JSON + JPEG)
   ┌──────────┐ ─────────────────────────────────────▶ ┌──────────────────┐
   │  Unity   │                                        │  Visión          │
   │  (C#)    │ ◀──── detections (+ pose de cámara) ── │  YOLO + OpenVINO │
   └──────────┘                                        └──────────────────┘
      │    ▲                    ┌─────────┐                     │
state │    │ command            │   HUB   │      detections     │
      ▼    │                    │ :8766   │                     ▼
   ┌───────────────────────────────────────────────────────────────────┐
   │                 Control central (AgentPy)                         │
   └───────────────────────────────────────────────────────────────────┘
          (todas las flechas pasan por el hub; aquí se dibujan directas)
```

## Estado actual

| Componente | Estado |
|---|---|
| Protocolo de mensajes (`protocol.py`) con validación | Implementado y probado |
| Hub con ruteo por rol y tipo de mensaje (`server.py`) | Implementado y probado |
| Control de flujo: solo el frame más reciente por dron, 1 frame en vuelo por visión | Implementado y probado |
| Reparto de frames entre varios clientes de visión | Implementado y probado |
| Pose de cámara del frame pegada a las detecciones | Implementado y probado |
| Métricas: latencia de visión (promedio y p95), frames descartados, timeouts | Implementado |
| Cliente Python reutilizable (`client.py`), con reconexión automática opcional | Implementado y probado |
| Simuladores: Unity, visión y control falsos (`sim/`) | Implementado y probado |
| Monitor web en vivo (`monitor.html`): mapa, detecciones, latencia, enviar misión | Implementado; probado a mano en el navegador |
| Nodo de visión conectado al hub (`vision_node.py`) | Implementado y probado de punta a punta con el modelo real (YOLO26s OpenVINO FP16, CPU) y frames de un video con personas (`fake_unity --video`): detecciones llegan al hub, al control y al monitor; ~80 ms de inferencia por frame con hub + control + Unity falso corriendo en la misma máquina |
| Validación estricta: números finitos, rangos de detección, versión del protocolo, 4 MiB por mensaje, un solo control | Implementado y probado |
| Pruebas automáticas (84) | Implementado |
| Cliente C# para Unity (`unity/Hub/`), se conecta solo a la escena | Implementado; probado con la escena real del parque (Unity 6000.6), YOLO real y el control real: un dron confirmó a una persona y los tres convergieron |
| Control central conectado al hub | Hecho en `control_central/control_node.py` |

## Cómo ejecutarlo

```bash
cd websocket
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest -v                          # pruebas (correrlas desde websocket/)
python demo.py --seconds 10        # hub + los 3 simuladores en un solo comando
```

Por separado, como se correrá con los módulos reales (una terminal cada uno, desde
`websocket/`):

```bash
python server.py                                   # hub en ws://127.0.0.1:8766 (solo esta computadora)
python -m sim.fake_vision                          # o: python vision_node.py (modelo real)
python -m sim.fake_control
python -m sim.fake_unity --drones 3 --fps 5 --manual 2
# con frames de un video real (para el modelo real; en ciclo, desfasado por dron):
python -m sim.fake_unity --drones 3 --fps 5 --video ../nodo_vision/videoplayback.mp4
```

`--video RUTA` usa los frames del video (redimensionados a `--width`/`--height`, 640x480
por defecto; con un video 16:9 usa `--height 360` para no deformarlo) en lugar de las
imágenes de color sólido. La pose de cámara sigue siendo la falsa de `fake_unity`.

Si Unity u otro módulo corre en otra computadora, arranca el hub con
`python server.py --host 0.0.0.0` y conéctalo a `ws://<IP de la máquina del hub>:8766`.
Por defecto el hub solo acepta conexiones de su propia computadora porque no tiene
contraseña: cualquiera en la red que se conecte como `control` podría mandar velocidades.

`vision_node.py` y los simuladores (corridos por separado) **esperan al hub y se
reconectan solos** si se reinicia, así que no importa en qué orden se arranquen.

### Ver el hub funcionando (monitor web)

Con el hub corriendo, en otra terminal desde `websocket/`:

```bash
python -m http.server 8000
```

y abre <http://localhost:8000/monitor.html>. La página se conecta como `monitor` y muestra
en vivo: la vista superior con los drones y su rastro (el cuadro amarillo marca los que
están en `manual`), el último comando de velocidad, las cajas de la última detección de
cada dron, los contadores del hub, la gráfica de latencia de visión y la lista de
detecciones con la pose de la cámara. Desde ahí también se puede **enviar la misión**.
Para otro hub: `monitor.html?url=ws://192.168.1.20:8766`. Los frames no se ven en el
monitor porque solo van a visión.

## Unity: conectar la escena al hub

Los scripts están en `unity/Hub/` (C#, sin paquetes extra; usan `ClientWebSocket` de .NET).
**No hay que tocar la escena ni los scripts de Unity que ya existen:**

1. Copiar la carpeta `unity/Hub/` (con su subcarpeta `Resources/`) a `Assets/Hub/` del
   proyecto de Unity.
2. Arrancar el hub (`python server.py`) y darle Play.

Al darle Play, `HubAutoSetup` busca el `DroneManager` y el `CameraSwitcher` de la escena:
a cada dron de `drones` le pone un `HubDrone` (dron 0, 1, 2… en ese orden), a su cámara
de `cameras` un `HubCamera`, y crea el `HubClient` que se conecta a `ws://localhost:8766`.
En la consola debe salir `[Hub] Listo: 3 dron(es), 3 cámara(s)` y `[Hub] Conectado a ...`.

- **Cámaras:** `HubCamera` no toca la cámara de pantalla. Crea una cámara hija copiada
  de ella (`HubCapture`) que renderiza 640×480 a 5 FPS solo para visión, así que
  `CameraSwitcher` sigue cambiando de cámara y visión recibe imágenes de los tres drones
  aunque no se estén viendo.
- **Manual:** `HubDrone` no lee el teclado. Si el `DroneManager` mueve o gira un dron
  (WASD, Space/Ctrl, flechas), ese dron pasa a `manual`, control deja de moverlo y vuelve
  a `auto` 2 s después de soltar las teclas.
- **Sin órdenes:** si un dron en `auto` pasa 0.5 s sin `command`, frena y se queda flotando.
- **H** oculta o muestra la vista de las cámaras con las cajas de YOLO.
- **Escala:** el protocolo va en metros, pero la escena del parque está en otra escala
  (una persona mide ~278 unidades, así que hay ~159 unidades por metro). `HubClient`
  convierte al mandar (`pos`, `vel`, `cam_pos`) y al recibir (`command`). El valor está en
  `Resources/HubConfig.json`, junto con la dirección del hub:
  `{"url": "ws://localhost:8766", "unitsPerMeter": 159}`. Si se reescala la escena, hay
  que cambiarlo ahí.
- Sin tocar archivos: `HUB_URL` / `-hubUrl ws://IP:8766` y `HUB_UNITS_PER_METER` /
  `-hubUnitsPerMeter 159`. Con `HUB_AUTO=0` no se conecta nada.

Si se prefiere armarlo a mano, basta con poner un `HubDrone` en cualquier dron: entonces
`HubAutoSetup` respeta los que haya y solo completa cámaras y `HubClient`.

| Script | Qué hace |
|---|---|
| `HubAutoSetup` | Al darle Play conecta los drones y cámaras de la escena al hub |
| `HubClient` | Conexión con el hub (y reconexión), manda `state` a 10 Hz y los frames, recibe `command`, `detections` y `mission` |
| `HubDrone` | Aplica la velocidad de control, detecta el modo manual y frena sin órdenes |
| `HubCamera` | Captura para visión con la pose de la cámara (`cam_pos`, `cam_rot`, `fov`) |
| `HubCameraOverlay` | Muestra lo que ve cada dron con las cajas detectadas |
| `HubMessages` | Los mensajes del protocolo para `JsonUtility` |

## Protocolo

Ejes como en Unity: **Y es arriba** (mano izquierda). Posición `[x, y, z]` en metros,
tiempo en segundos. Todos los mensajes JSON llevan `type`. El hub les agrega `ts_hub`
(milisegundos) al reenviarlos.

### 1. Conexión

El primer mensaje de cada cliente es un `hello`. Si no llega en 5 s o es inválido, el
hub cierra la conexión.

```json
// cliente -> hub
{"type": "hello", "role": "unity", "name": "escena-principal", "version": 1}
// hub -> cliente
{"type": "welcome", "client_id": 3, "role": "unity", "version": 1}
```

Roles: `unity`, `vision`, `control`, `monitor`. El monitor recibe todo menos los frames
(y también `stats`); lo único que puede mandar es `mission`, para que la persona que
opera la demo cargue la descripción de Intel desde `monitor.html`.

- `version` es opcional; si viene y no es la del hub (hoy `1`), el hub responde `error`
  y cierra la conexión.
- Solo puede haber **un** cliente `control` a la vez: dos mandarían órdenes
  contradictorias a los mismos drones. El segundo recibe `error` y se cierra. Si el
  primero se cayó sin cerrar (red caída), el hub lo nota con el ping en ~40 s; un
  `HubClient(..., reconnect=True)` reintenta solo hasta entonces.

### 2. Ruteo

| Mensaje | Lo manda | Lo recibe |
|---|---|---|
| `state` | unity | control, monitor |
| `frame` (binario) | unity | **un** cliente de visión libre |
| `detections` | vision | control, unity, monitor |
| `command` | control | unity, monitor |
| `mission` | cualquiera | control, unity, vision, monitor (y a quien se conecte después) |
| `error` | hub | el cliente que mandó algo inválido |
| `stats` | hub | monitor |

Si un rol manda algo que no le toca (por ejemplo visión manda `command`), el hub
responde `error` y no lo reenvía. Un mensaje inválido **no** cierra la conexión.
`drone_id`, `frame_id` y los `id` de dron deben ser enteros (sin repetir dentro de un
mismo `state` o `command`), `t` debe ser número, `vel` (si viene) un vector `[x, y, z]`,
y `width`/`height` del frame van juntos y son enteros positivos. En `detections`,
`confidence` va de 0 a 1 y la caja cumple `x1 < x2` y `y1 < y2`. Los números deben ser
finitos: `NaN`, `Infinity` y valores como `1e999` no se aceptan (no son JSON válido y
los parsers de C# fallan con ellos). Un mensaje de más de **4 MiB** cierra la conexión
de quien lo mandó (un frame de 640×480 pesa ~50 KB).

### 3. Mensajes

```json
// unity -> control: estado de todos los drones, cada tick (ej. 10 Hz)
{"type": "state", "t": 12.4, "drones": [
  {"id": 0, "pos": [0, 10, 0], "vel": [0, 0, 0], "mode": "auto"},
  {"id": 2, "pos": [20, 18, 5], "vel": [0, 0, 0], "mode": "manual"}
]}

// control -> unity: velocidad deseada por dron. Llegan en orden (una sola conexión
// TCP), así que Unity aplica siempre el último. "tick" es solo informativo: NO filtrar
// por tick, porque si control se reinicia vuelve a empezar en 1.
// Unity no aplica comandos a drones en "manual": su velocidad la da el joystick (cero si
// nadie lo mueve). Al pasar de "manual" a "auto", Unity usa el siguiente comando.
// Si a un dron en "auto" no le llega comando en ~0.5 s (control caído), Unity lo deja
// flotando en su lugar en vez de seguir con la última velocidad. Así lo hace el Unity falso.
{"type": "command", "tick": 431, "drones": [{"id": 0, "velocity": [1.0, 0.0, 2.0]}]}

// vision -> control y unity. El hub le agrega "frame" (cabecera del frame original,
// con la pose de la cámara) y "vision_rtt_ms". OJO: "frame" puede faltar si la
// respuesta llega muy tarde (más de 8 frames después); control debe ignorar esas
// detecciones para ubicar al objetivo en 3D
{"type": "detections", "drone_id": 1, "frame_id": 4821, "image_size": [640, 480],
 "inference_ms": 23.4,
 "detections": [{"class": "person", "confidence": 0.84, "bounding_box": [412, 195, 489, 340]}],
 "frame": {"drone_id": 1, "frame_id": 4821, "width": 640, "height": 480,
           "cam_pos": [12.0, 14.0, 30.5], "cam_rot": [0.7071, 0, 0, 0.7071], "fov": 60},
 "vision_rtt_ms": 31.2}

// cualquiera -> todos: la descripción que da Intel
{"type": "mission", "description": "Persona con chaqueta naranja, cuadrante Norte"}
```

### 4. Frames (binario)

Las imágenes **no** van en JSON/base64 (33 % más pesado). Cada frame es un mensaje
binario:

```text
[4 bytes: largo N de la cabecera, entero sin signo big-endian][N bytes: cabecera JSON UTF-8][bytes JPEG]
```

Cabecera:

```json
{"type": "frame", "drone_id": 1, "frame_id": 4821, "width": 640, "height": 480,
 "encoding": "jpeg", "ts": 1764612345678.0,
 "cam_pos": [12.0, 14.0, 30.5], "cam_rot": [0.7071, 0, 0, 0.7071], "fov": 60}
```

`cam_pos` (posición de la cámara en el mundo), `cam_rot` (cuaternión `[x, y, z, w]` de
Unity) y `fov` (vertical, en grados) son opcionales para el hub, pero **control los
necesita** para pasar la caja 2D del detector a una posición 3D. `ts` es la hora de
captura en milisegundos (`DateTimeOffset.UtcNow.ToUnixTimeMilliseconds()` en C#).

En C#, armar el mensaje es:

```csharp
byte[] header = Encoding.UTF8.GetBytes(headerJson);
byte[] len = BitConverter.GetBytes(header.Length);
if (BitConverter.IsLittleEndian) Array.Reverse(len);   // big-endian
// mensaje = len + header + jpg   (jpg = texture.EncodeToJPG(75))
```

## Control de flujo (por qué no se acumula latencia)

- El hub guarda **solo el frame más reciente de cada dron**. Si llega uno nuevo antes
  de que visión tome el anterior, el anterior se descarta (`frames_dropped`).
- Cada cliente de visión tiene **un frame en vuelo como máximo**; recibe el siguiente
  cuando responde con `detections`. Si no responde en `--vision-timeout` (2 s), se libera.
  Si después llega la respuesta tardía, se reenvía con la pose de cámara de su propio
  frame (sin `vision_rtt_ms`), pero no libera al cliente del frame que tiene asignado
  ahora (`stale_detections`).
- Un frame que espera más de `--max-frame-age` (1 s) sin visión libre se descarta
  (`frames_expired`): su pose de cámara ya no corresponde a donde está el dron.
- Entre drones se atiende primero el frame que lleva más tiempo esperando, para que
  ningún dron se quede sin visión.
- Con varios clientes de visión (`vision_node.py` corrido dos veces), los frames se
  reparten entre los que estén libres.

Medido con `python demo.py --seconds 6` y `python demo.py --seconds 6 --vision-workers 2`
en una Mac (simuladores, **no** con el modelo real; 3 drones a 10 FPS, inferencia
simulada de 40 ms):

| Visión | Frames recibidos / descartados | Latencia de visión (prom.) | Captura → detección en Unity (prom. / p95) |
|---|---|---|---|
| 1 cliente | 155 / 23 | 46.5 ms | 141.7 / 162.4 ms |
| 2 clientes | 164 / 0 | 45.0 ms | 45.7 / 53.1 ms |

Con un solo cliente, 3 cámaras a 10 FPS piden más de lo que visión procesa (~21 FPS),
así que los frames esperan su turno. Estas cifras sirven para elegir FPS de cámara y
número de clientes de visión una vez que se mida el modelo real.

Medido con el modelo real (YOLO26s OpenVINO FP16 en CPU, un solo `vision_node.py`) y
`fake_unity --drones 3 --video ../nodo_vision/videoplayback.mp4`, 65 s por corrida, con
hub, visión, control y Unity falso en la misma máquina (el video es una multitud: ~13
personas por frame):

| FPS por dron | Frames recibidos / descartados | Inferencia (prom. / p95) | Latencia de visión en el hub (prom. / p95) | Captura → detección en Unity (prom. / p95) |
|---|---|---|---|---|
| 5 | 913 / 128 | 79.7 / 95.1 ms | 85.9 / 102.8 ms | 259.7 / 299.2 ms |
| 10 | 1689 / 967 | 86.3 / 113.0 ms | 90.9 / 123.6 ms | 188.8 / 223.4 ms |

`frames_expired`, `vision_timeouts` y `stale_detections` fueron 0 en ambas. Un solo nodo
de visión procesa ~12 frames/s en esta máquina: a 5 FPS por dron (15 en total) ya
descarta un poco, y a 10 FPS (30 en total) descarta más de la mitad; para 10 FPS o más
hace falta un segundo `vision_node.py` o menos FPS.

## Estructura

```text
websocket/
├── protocol.py       # Tipos de mensaje, validación, empaquetado de frames binarios
├── server.py         # Hub: conexión, ruteo, control de flujo y métricas
├── client.py         # HubClient: cliente Python (visión, control, simuladores)
├── vision_node.py    # Nodo de visión real: frames -> VisionDetector -> detections
├── demo.py           # Hub + simuladores en un solo comando, imprime métricas
├── monitor.html      # Monitor web en vivo (se conecta como "monitor")
├── unity/Hub/        # Cliente C# para Unity (copiar a Assets/Hub/)
├── sim/
│   ├── fake_unity.py    # Manda estado y frames, aplica comandos, mide latencia
│   ├── fake_vision.py   # Detector falso con la misma interfaz que nodo_vision
│   ├── fake_control.py  # Patrullaje trivial para cerrar el ciclo
│   └── common.py
├── conftest.py
├── requirements.txt
└── tests/
    ├── test_protocol.py
    ├── test_hub.py
    ├── test_clients.py
    ├── test_review_fixes.py   # arreglos de la revisión del PR
    ├── test_hardening.py      # versión, tamaño máximo, reconexión, watchdog
    └── test_end_to_end.py
```

## Pendientes

### Por acordar con el equipo

Lo que falta para correr todo junto:

- [ ] **Unity (Valeria):** copiar `unity/Hub/` (con `Resources/`) a `Assets/Hub/` del proyecto.
- [ ] **Precisión de la ubicación (Valeria y Jazmín):** en la prueba con la escena real el
  punto confirmado quedó a ~7 m de la persona. El suelo no es plano (de −5 a +6.6 m) y
  las cámaras miran casi al frente con fov 25°, así que un error pequeño de altura del
  suelo se vuelve un error grande de distancia. Ayudaría inclinar más las cámaras hacia
  abajo y que control conozca la altura del suelo (o que el terreno tenga collider).
- [x] **Visión (Santiago):** `vision_node.py` ya reemplaza a `nodo_vision/vision_server.py`
  (que llama a `detect_target_person`, un método que no existe; quedó marcado como obsoleto,
  se puede borrar) y está probado con el modelo real.
- [x] **Control (Jazmín):** `control_central/control_node.py` ya está conectado.
- [ ] **Filtro por descripción (Santiago/Abraham):** la misión (ej. "Persona con chaqueta
  naranja") ya le llega a visión. `vision_node.py` se la pasa al detector si tiene un método
  `set_mission(description)`; falta que el detector la use (por ejemplo, filtrar por color de ropa).
- [ ] **Todos:** confirmar que todo corre en una sola computadora (así el hub se queda con
  su `--host` por defecto; si no, `--host 0.0.0.0`).

## Limitaciones conocidas

- Sin autenticación ni cifrado (`ws://`): pensado para una red local de laboratorio.
- La latencia entre procesos (`ts`) se mide con el reloj de pared; entre computadoras
  distintas hay que sincronizar relojes o medir solo ida y vuelta (`vision_rtt_ms`). Las
  edades y timeouts internos del hub usan un reloj monótono, que no salta si cambia la hora.
- Si un cliente de visión se desconecta con un frame en vuelo, ese frame se pierde (el
  siguiente frame de ese dron lo reemplaza).
- Si el detector lanza una excepción con un frame, `vision_node.py` lo registra y responde
  con una lista vacía para ese frame en lugar de cerrarse.
- Si un cliente deja de leer y su buffer de escritura pasa de 1 MB, el hub le deja de
  mandar mensajes (`skipped_slow_client`) hasta que lo vacíe; si sigue sin responder, el
  ping de websockets cierra la conexión (~40 s).
