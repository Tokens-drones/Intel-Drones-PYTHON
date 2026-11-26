# Control central (swarm de drones)

Módulo de control del proyecto **Drones inteligentes** (reto Intel, Tec de Monterrey).
Decide el movimiento de un swarm de 3 drones: reparte el área de búsqueda, genera rutas
de recorrido, evita colisiones entre drones, verifica detecciones dudosas y hace que el
swarm converja al objetivo confirmado. Está desarrollado con
[AgentPy](https://agentpy.readthedocs.io/) y se puede probar completo **sin Unity**.

## Estado actual

| Componente | Estado |
|---|---|
| División del área en sectores (franjas) | Implementado |
| Rutas de búsqueda en zigzag, altitud distinta por dron | Implementado |
| Evitación de colisiones entre drones (separación) | Implementado y probado con cruce frontal |
| Respeto del modo `MANUAL` (no se mandan órdenes) | Implementado y probado |
| Verificación de detecciones de baja confianza (`VERIFY`) | Implementado, con visión simulada |
| Convergencia al objetivo confirmado (`CONVERGE`) | Implementado, con visión simulada |
| Simulación offline con gráfica de trayectorias | Implementado |
| Pruebas automáticas (17) | Implementado |
| Ruta más corta con A* en 3D | **Pendiente** (hoy la ruta es una línea recta) |
| Comunicación WebSocket con Unity y con el nodo de visión | **Pendiente** |
| Integración con el detector real (YOLO/OpenVINO) | **Pendiente** (hoy hay una visión falsa) |

## Estructura

```text
control_central/
├── config.py          # Todos los parámetros (velocidades, radios, umbrales, alturas)
├── state.py           # DroneState: posición, velocidad, modo, waypoints, objetivo
├── coverage.py        # División del área en sectores y generación del zigzag
├── separation.py      # Vector de evitación entre drones (con componente lateral)
├── navigation.py      # Matemática de movimiento hacia un punto
├── goals.py           # A qué punto debe ir un dron según su modo
├── controller.py      # SwarmController: produce una orden de velocidad por dron
├── detections.py      # Detection y best_detection: lee mensajes de visión
├── verification.py    # VerificationPolicy: SEARCH -> VERIFY -> CONVERGE / descartar
├── convergence.py     # Cuando un dron confirma, los demás convergen
├── fake_vision.py     # Visión simulada (sustituye al nodo de Santiago en pruebas)
├── sim_physics.py     # Integración de posiciones (solo simulación offline)
├── swarm_runner.py    # Un tick completo: visión -> verificación -> órdenes -> física
├── swarm_model.py     # Modelo AgentPy que conecta las piezas
├── main.py            # Ejecuta la simulación y grafica trayectorias
├── requirements.txt
└── tests/
    ├── test_controller.py
    ├── test_crossing.py
    ├── test_verification.py
    └── test_scenarios.py
```

Cada archivo tiene **una sola responsabilidad** (principio SRP). Un comportamiento nuevo
se agrega como archivo nuevo y `controller.py` o `swarm_runner.py` solo lo invocan.

## Cómo ejecutarlo

```bash
cd control_central
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python3 main.py                  # simulación + gráfica
pytest -v                        # pruebas
```

`main.py` imprime la distancia mínima entre drones, los modos finales y el tiempo en que
convergieron. En `main.py` se puede cambiar `max_conf` del objetivo a `0.5` para simular un
**señuelo** (algo que parece persona pero no se confirma).

## Cómo funciona un tick

`SwarmRunner.tick()` ejecuta, en orden, para todos los drones:

1. **Visión:** por cada dron en `SEARCH` o `VERIFY`, se obtiene una detección (hoy simulada).
2. **Verificación:** `VerificationPolicy` actualiza el modo según la confianza.
3. **Convergencia:** si algún dron confirmó, los demás pasan a `CONVERGE`.
4. **Órdenes:** `SwarmController` calcula la velocidad deseada de cada dron.
5. **Física:** `sim_physics` mueve los drones (**solo offline**; con Unity la posición llega de Unity).

### Modos de un dron

| Modo | Qué hace |
|---|---|
| `SEARCH` | Sigue su zigzag dentro de su sector |
| `VERIFY` | Vuela sobre el objetivo estimado para obtener una detección más clara |
| `CONVERGE` | Va a su lugar en un círculo alrededor del objetivo confirmado |
| `MANUAL` | Controlado por una persona; el control central **no le manda órdenes** |

### Reglas de decisión (valores en `config.py`)

| Situación | Resultado |
|---|---|
| Confianza ≥ 0.75 | Cuenta una confirmación; con 2 seguidas pasa a `CONVERGE` |
| Confianza entre 0.30 y 0.75 | `VERIFY` |
| Confianza < 0.30 | Se ignora (0.30 es el piso del detector) |
| 80 frames en `VERIFY` sin confirmar | Se descarta y vuelve a `SEARCH` |
| Tras descartar | 50 frames ignorando detecciones (anti-rebote) |

Los umbrales son valores de arranque y hay que recalibrarlos con el detector real.

## Decisiones de diseño (y por qué)

- **Altitud distinta por dron en la búsqueda** (10, 14 y 18 m): las colisiones son casi
  imposibles por construcción y la separación queda como red de seguridad.
- **La separación incluye una componente lateral** (`sep_swirl`). Sin ella, dos drones
  volando de frente por la misma línea se quedaban trabados a 2 m (lo detectó
  `test_crossing.py`).
- **El radio de separación (6 m) es de comodidad, no una garantía.** La distancia segura
  que se prueba es `SAFE_DIST = 1.5 m`; falta fijarla con el tamaño real del dron.
- **Confirmación en 2 frames seguidos:** evita que una sola detección con suerte mande
  a todo el swarm al mismo punto.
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

## Limitaciones conocidas

- La visión simulada es perfecta: posición exacta del objetivo y confianza que sube
  suavemente al acercarse. El detector real tendrá ruido y falsos positivos intermitentes.
- `sim_physics.py` es una física trivial; en producción las posiciones las entrega Unity.
- Si dos drones confirman objetivos distintos a la vez, gana el primero de la lista.
- Un dron que sale de `VERIFY` vuelve a su siguiente waypoint en línea recta, aunque
  cruce el sector de otro (es seguro por la separación y las alturas).
- No hay todavía pruebas de integración ni cliente WebSocket.

## Para quien continúe el desarrollo

- Empieza por `swarm_runner.py` y `controller.py`: ahí está el flujo completo.
- Antes de cambiar un umbral o comportamiento, corre `pytest -v`; los escenarios de
  `tests/test_scenarios.py` cubren objetivo real, señuelo y dron en `MANUAL`.
- Mantén una responsabilidad por archivo; si algo nuevo no cabe en uno existente,