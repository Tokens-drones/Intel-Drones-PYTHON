# Control central (swarm de drones)

Módulo de control del proyecto **Drones inteligentes** (reto Intel, Tec de Monterrey).
Cada dron es un **agente de AgentPy** que percibe, decide y actúa, y los agentes se
**comunican entre sí con mensajes**. Juntos reparten el área de búsqueda, recorren su
sector, evitan colisiones, verifican detecciones dudosas y convergen al objetivo
confirmado. Se puede probar completo **sin Unity**.

## Estado actual

| Componente | Estado |
|---|---|
| División del área en sectores (franjas) con carriles centrados | Implementado |
| Rutas de búsqueda en zigzag, altitud distinta por dron | Implementado |
| Agentes AgentPy que perciben, deciden y actúan | Implementado |
| Comunicación entre agentes por mensajes (`TARGET_CONFIRMED`, `TARGET_REJECTED`) | Implementado |
| Evitación de colisiones entre drones (separación) | Implementado y probado con cruce frontal |
| Respeto del modo `MANUAL` (no se mandan órdenes) | Implementado y probado |
| Verificación de detecciones de baja confianza (`VERIFY`) | Implementado, con visión simulada |
| Convergencia al objetivo confirmado (`CONVERGE`) | Implementado, con visión simulada |
| Memoria de lugares descartados (señuelos) | Implementado |
| Frenado gradual al acercarse a un punto de verificación o convergencia | Implementado |
| Simulación offline con gráfica de trayectorias | Implementado |
| Pruebas automáticas (33) | Implementado |
| Ruta más corta con A* en 3D | **Pendiente** (hoy la ruta es una línea recta) |
| Comunicación WebSocket con Unity y con el nodo de visión | **Pendiente** |
| Integración con el detector real (YOLO/OpenVINO) | **Pendiente** (hoy hay una visión falsa) |

## Estructura

```text
control_central/
├── control_config.py  # Todos los parámetros (velocidades, radios, umbrales, alturas)
├── state.py           # DroneState: posición, velocidad, modo, waypoints, objetivo
├── coverage.py        # División del área en sectores y generación del zigzag
├── separation.py      # Vector de evitación entre drones (con componente lateral)
├── navigation.py      # Matemática de movimiento hacia un punto (con frenado)
├── goals.py           # A qué punto debe ir un dron según su modo
├── controller.py      # SwarmController: produce una orden de velocidad por dron
├── detections.py      # Detection y best_detection: lee mensajes de visión
├── verification.py    # VerificationPolicy: decide el modo y reporta CONFIRMED / DISCARDED
├── rejected.py        # RejectedZones: memoria de un agente sobre lugares descartados
├── messages.py        # Message y MessageBus: comunicación entre agentes
├── convergence.py     # apply_message: cómo reacciona un dron al mensaje de otro
├── drone_agent.py     # DroneAgent: percibe, decide el modo, decide el movimiento y actúa
├── fake_vision.py     # Visión simulada (sustituye al nodo de Santiago en pruebas)
├── sim_physics.py     # Integración de posiciones (solo simulación offline)
├── swarm_model.py     # Modelo AgentPy: crea los agentes y ejecuta cada tick
├── main.py            # Ejecuta la simulación y grafica trayectorias
├── conftest.py        # Hace importables los módulos desde pytest
├── requirements.txt
└── tests/
    ├── test_controller.py
    ├── test_crossing.py
    ├── test_verification.py
    ├── test_scenarios.py
    ├── test_robustness.py
    └── test_communication.py
```

Cada archivo tiene **una sola responsabilidad** (principio SRP). La lógica de cada
decisión vive en piezas sin estado (`verification`, `goals`, `controller`); el agente las
usa y se comunica con los demás. Un comportamiento nuevo se agrega como archivo nuevo.

El módulo se llama `control_config.py` (no `config.py`) para no chocar con el `config.py`
de `nodo_vision`.

## Cómo ejecutarlo

```bash
cd control_central
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python3 main.py                  # simulación + gráfica
pytest -v                        # pruebas (correrlas desde control_central/)
```

`main.py` imprime la distancia mínima entre drones, los modos finales, cuántos mensajes
envió cada tipo y en qué tiempo convergieron. En `main.py` se puede cambiar `max_conf`
del objetivo a `0.5` para simular un **señuelo** (algo que parece persona pero no se
confirma).

## Cómo funciona un tick

`SwarmModel.step()` ejecuta, en orden:

1. **Entrega de mensajes:** llegan los mensajes enviados en el tick anterior.
2. **`perceive`** (cada agente): procesa sus mensajes y consulta su cámara (hoy simulada).
3. **`decide_mode`** (cada agente): `VerificationPolicy` decide si sigue buscando, verifica,
   confirma o descarta. Si confirmó o descartó, **avisa a los demás** por mensaje.
4. **`decide_motion`** (cada agente): `SwarmController` calcula su velocidad según su meta
   y la posición de sus vecinos.
5. **`act`** (cada agente): publica su orden (los drones en `MANUAL` no reciben ninguna).
6. **Física:** `sim_physics` mueve los drones (**solo offline**; con Unity la posición llega de Unity).

### Comunicación entre agentes

| Mensaje | Quién lo manda | Qué provoca en los demás |
|---|---|---|
| `TARGET_CONFIRMED` | El dron que confirmó el objetivo | Los drones en `SEARCH` o `VERIFY` pasan a `CONVERGE` hacia esa posición |
| `TARGET_REJECTED` | El dron que descartó una detección | Todos anotan ese lugar en su memoria; el que estaba verificando lo mismo lo abandona |

- Los mensajes llegan **un tick después** de enviarse (0.1 s en la simulación).
- Cada agente tiene su **propia memoria** de lugares descartados y solo se entera de lo
  demás por mensajes.
- Un dron en `MANUAL` ignora los mensajes de confirmación.

### Modos de un dron

| Modo | Qué hace |
|---|---|
| `SEARCH` | Sigue su zigzag dentro de su sector |
| `VERIFY` | Vuela sobre el objetivo estimado para obtener una detección más clara |
| `CONVERGE` | Va a su lugar en un círculo alrededor del objetivo confirmado |
| `MANUAL` | Controlado por una persona; el control central **no le manda órdenes** |

### Reglas de decisión (valores en `control_config.py`)

| Situación | Resultado |
|---|---|
| Confianza ≥ 0.75 | Cuenta una confirmación; con 2 seguidas pasa a `CONVERGE` |
| Confianza entre 0.30 y 0.75 | `VERIFY` |
| Confianza < 0.30 | Se ignora (0.30 es el piso del detector) |
| 30 frames **en posición** sin confirmar (tope total de 250 frames en `VERIFY`) | Se descarta y vuelve a `SEARCH` |
| Objetivo descartado | Se avisa a todos; se ignoran detecciones a menos de 8 m de ese punto |

El timeout cuenta solo los frames en que el dron ya está sobre el punto de verificación,
para no descartar un objetivo real por el tiempo de traslado. Los umbrales son valores de
arranque y hay que recalibrarlos con el detector real.

## Decisiones de diseño (y por qué)

- **Agentes que perciben, deciden y se comunican:** la coordinación del swarm sale de los
  mensajes entre agentes y no de un coordinador central.
- **Altitud distinta por dron en la búsqueda** (10, 14 y 18 m): las colisiones son casi
  imposibles por construcción y la separación queda como red de seguridad.
- **La separación incluye una componente lateral** (`sep_swirl`). Sin ella, dos drones
  volando de frente por la misma línea se quedaban trabados a 2 m (lo detectó
  `test_crossing.py`). Si dos drones coinciden exactamente en el mismo punto, se
  desempata por id.
- **El radio de separación (6 m) es de comodidad, no una garantía.** La distancia segura
  que se prueba es `SAFE_DIST = 1.5 m`; falta fijarla con el tamaño real del dron.
- **Confirmación en 2 frames seguidos:** evita que una sola detección con suerte mande
  a todo el swarm al mismo punto.
- **Memoria de descartes compartida por mensajes:** sin ella, un señuelo atrapaba a un dron
  varias veces (medido: 3 veces en 10 minutos simulados; ahora 1).
- **Carriles centrados en cada franja:** drones vecinos no recorren la misma línea del borde.
- **Círculo de convergencia con radio dependiente del número de drones:** así los puntos de
  espera siempre quedan a más de `sep_radius` entre sí.
- **`SwarmController.command()` casi no tiene estado:** entra el estado de los drones,
  sale una velocidad. Por eso se usa igual en simulación y con Unity. (Su única
  mutación es avanzar `wp_i` al llegar a un waypoint.)

## Convenciones

- Ejes como en Unity: **Y es arriba** (sistema de mano izquierda). Posición `[x, y, z]`.
- Unidades en metros y segundos.
- Commits con tag de módulo y tipo: `control_central/feat: ...`, `control_central/fix: ...`.

## Pendientes

### 1. Preguntas abiertas para el equipo (bloquean la integración)

Hoy todo corre con visión falsa y posiciones calculadas en Python. Para conectar con lo
real hay que acordar:

- [ ] **Unity → control:** que Unity mande cada tick `id`, posición `[x,y,z]`, velocidad y
  modo (`auto`/`manual`) de cada dron, en ejes de Unity.
- [ ] **Posición 3D del objetivo:** la caja del detector es 2D (píxeles). ¿Unity manda el
  punto 3D (raycast desde el centro de la caja) o la pose de la cámara? Sin esto,
  `DroneState.target_pos` no se puede llenar con datos reales.
- [ ] **Tamaño del dron** (radio del collider en Unity), para fijar la distancia mínima segura.
- [ ] **Obstáculos:** ¿hay edificios o árboles que los drones deban esquivar? ¿Se pueden
  exportar como cajas (centro y tamaño)? Se necesita para A*.
- [ ] **WebSocket:** quién hospeda el servidor, en qué puerto, y cómo viajan las imágenes
  y los mensajes de control.
- [ ] **Contrato del nodo de visión:** acordar con Santiago el formato final. El detector
  hoy devuelve una lista y `vision_server.py` llama a un método que no existe; faltan
  `class`, `drone_id`, `frame_id` e `image_size` en el mensaje.

#### Contrato de mensajes propuesto (aún no implementado ni validado)

Estos son los mensajes entre **procesos** (Unity, visión, control). Los mensajes entre
**agentes** (`TARGET_CONFIRMED`, `TARGET_REJECTED`) viven dentro del proceso de control
y no viajan por WebSocket.

```json
// Unity -> control
{"type": "state", "t": 12.4, "drones": [
  {"id": 0, "pos": [0, 10, 0], "vel": [0, 0, 0], "mode": "auto"}
]}

// visión -> control
{"type": "detections", "drone_id": 1, "frame_id": 4821, "image_size": [640, 480],
 "detections": [{"class": "person", "confidence": 0.84, "bounding_box": [412, 195, 489, 340]}]}

// control -> Unity
{"type": "command", "drones": [{"id": 0, "velocity": [1.0, 0.0, 2.0]}]}
```

`detections.py` ya sabe leer el mensaje de visión (`best_detection`) y tolera que falte `class`.

### 2. Siguiente bloque de código: A* 3D

Hoy `VERIFY` y `CONVERGE` van en línea recta al destino. El entregable pide la ruta más
corta, así que falta:

- [ ] `pathfinding.py`: cuadrícula 3D (voxels de 2-5 m) con obstáculos como cajas y A* con
  distancia euclidiana como heurística.
- [ ] Que `goals.py` o el controlador usen esa ruta como lista de waypoints.
- [ ] Prueba con un edificio inventado entre el dron y el objetivo.
- [ ] Empezar con obstáculos inventados; ajustar cuando el equipo defina cómo exportarlos.

### 3. Después

- [ ] Cliente WebSocket (dejarlo hasta tener las respuestas de la sección 1).
- [ ] Reemplazar `fake_vision.py` por mensajes reales del nodo de visión.
- [ ] Pruebas de integración con Unity y recalibrar umbrales de confianza.
- [ ] Probar el bus de mensajes con latencia mayor a un tick.

## Limitaciones conocidas

- La visión simulada es perfecta: posición exacta del objetivo y confianza que sube
  suavemente al acercarse. El detector real tendrá ruido y falsos positivos intermitentes.
- `sim_physics.py` es una física trivial; en producción las posiciones las entrega Unity.
- Un lugar descartado se ignora **para siempre**. Si el descarte fue un error (una persona
  real descartada), nadie lo vuelve a revisar. Con el detector real conviene un
  vencimiento o una segunda revisión desde otro dron, y `reject_radius` (8 m) debe ser
  mayor que el ruido de la posición estimada.
- Si dos drones confirman objetivos distintos casi a la vez, cada uno se queda con el que
  le llegó primero.
- El retraso de mensajes entre agentes (un tick) es una suposición; con una red real será
  mayor y variable.
- Un dron que sale de `VERIFY` vuelve a su siguiente waypoint en línea recta, aunque
  cruce el sector de otro (es seguro por la separación y las alturas).
- Los tiempos de verificación (30 y 250 frames) son valores de arranque.
- No hay todavía pruebas de integración ni cliente WebSocket.

## Para quien continúe el desarrollo

- Empieza por `swarm_model.py` y `drone_agent.py`: ahí está el flujo completo. Después
  lee `verification.py`, `goals.py` y `controller.py`, que son las decisiones.
- Antes de cambiar un umbral o comportamiento, corre `pytest -v` desde `control_central/`;
  los escenarios de `tests/test_scenarios.py` cubren objetivo real, señuelo y dron en
  `MANUAL`, y `tests/test_communication.py` cubre los mensajes entre agentes.
- Mantén una responsabilidad por archivo; si algo nuevo no cabe en uno existente,
  crea un archivo nuevo.
- No presentes como implementado lo que está en la sección de pendientes.