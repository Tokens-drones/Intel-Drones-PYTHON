# Control central (swarm de drones)

Módulo de control del proyecto **Drones inteligentes** (reto Intel, Tec de Monterrey).
Cada dron es un **agente de AgentPy** que percibe, decide y actúa, y los agentes se
**comunican entre sí con mensajes**. Juntos reparten el área de búsqueda, recorren su
sector, **rodean edificios con A\* en 3D**, evitan colisiones, verifican detecciones
dudosas y convergen al objetivo confirmado. Se puede probar completo **sin Unity**.

## Estado actual

| Componente | Estado |
|---|---|
| División del área en sectores (franjas) con carriles centrados | Implementado |
| Rutas de búsqueda en zigzag, altitud distinta por dron | Implementado |
| Agentes AgentPy que perciben, deciden y actúan | Implementado |
| Comunicación entre agentes por mensajes (`TARGET_CONFIRMED`, `TARGET_REJECTED`) | Implementado |
| Evitación de colisiones entre drones (separación) | Implementado y probado con cruce frontal |
| Respeto del modo `MANUAL` (no se mandan órdenes) | Implementado y probado |
| Verificación de detecciones de baja confianza (`VERIFY`), con límites en **segundos** | Implementado y probado |
| Convergencia al objetivo confirmado (`CONVERGE`) | Implementado y probado |
| Memoria de lugares descartados (señuelos) | Implementado |
| **Ruta más corta con A\* en 3D** que rodea obstáculos (cajas) | Implementado y probado (comparado contra Dijkstra) |
| La separación entre drones no empuja contra edificios | Implementado y probado |
| Un dron dentro del margen de un edificio planea la salida (no se rinde) | Implementado y probado |
| Carriles de `SEARCH` bloqueados por un edificio: se acortan hasta el obstáculo, y lo que queda sin cubrir se avisa y se cuenta | Implementado y probado |
| De caja 2D del detector a punto 3D en el suelo (`geolocation.py`) | Implementado y probado |
| Adaptador que une los mensajes del hub con los agentes (`control_adapter.py`) | Implementado y probado con un mundo simulado |
| Simulación offline con gráfica de trayectorias | Implementado |
| Proceso de red que se conecta al hub (`control_node.py`), con reconexión automática | Implementado; probado con el hub real y el Unity falso de `websocket/` |
| Pruebas automáticas (123 en esta carpeta) | Implementado |
| Probado con Unity real | **Pendiente** (depende de Unity) |
| Probado con el detector real (YOLO/OpenVINO) | **Pendiente** (hoy hay visión falsa y un mundo simulado) |

## Estructura

```text
control_central/
├── control_config.py  # Todos los parámetros (velocidades, radios, umbrales, tiempos, A*)
├── state.py           # DroneState: posición, velocidad, modo, waypoints, objetivo, relojes de VERIFY
├── coverage.py        # División del área en sectores y generación del zigzag
├── separation.py      # Vector de evitación entre drones (con componente lateral)
├── navigation.py      # Matemática de movimiento hacia un punto (con frenado)
├── goals.py           # A qué punto debe ir un dron según su modo
├── obstacles.py       # Obstáculos como cajas (AABB), segmentos contra cajas, "deslizar" por una pared
├── pathfinding.py     # A* en cuadrícula 3D de vóxeles, con string pulling y margen de seguridad
├── navigator.py       # Una ruta por dron: la reutiliza, replanea si cambia la meta o se desvía
├── controller.py      # SwarmController: produce una orden de velocidad por dron
├── detections.py      # Detection y best_detection: lee mensajes de visión
├── geolocation.py     # Caja 2D + pose de cámara -> punto 3D en el suelo (convenciones de Unity)
├── lane_repair.py     # Acorta un carril de SEARCH cuyo extremo quedó dentro de un edificio
├── coverage_report.py # Resumen de carriles acortados y waypoints saltados (zonas sin cubrir), por dron
├── verification.py    # VerificationPolicy: decide el modo y reporta CONFIRMED / DISCARDED
├── rejected.py        # RejectedZones: memoria de un agente sobre lugares descartados
├── messages.py        # Message y MessageBus: comunicación entre agentes
├── convergence.py     # apply_message: cómo reacciona un dron al mensaje de otro
├── drone_agent.py     # DroneAgent: percibe, decide el modo, decide el movimiento y actúa
├── fake_vision.py     # Visión simulada (para pruebas y main.py)
├── hub_vision.py      # Visión real: mismas llamadas que fake_vision, alimentada por el hub
├── control_adapter.py # Une mensajes del hub (state, detections) con los agentes y devuelve órdenes
├── control_node.py    # Proceso que se conecta al hub (WebSocket) y corre el adaptador a 10 Hz
├── sim_physics.py     # Integración de posiciones (solo simulación offline)
├── swarm_model.py     # Modelo AgentPy: crea los agentes y ejecuta cada tick
├── main.py            # Ejecuta la simulación y grafica trayectorias
├── conftest.py        # Hace importables los módulos desde pytest
├── requirements.txt
└── tests/
    ├── test_controller.py       test_crossing.py       test_verification.py
    ├── test_scenarios.py        test_robustness.py     test_communication.py
    ├── test_obstacles.py        test_pathfinding.py    test_navigation.py
    ├── test_geolocation.py      test_hub_vision.py     test_control_adapter.py
    ├── test_control_node.py     # con red real: hub + Unity falso + este nodo
    ├── test_coverage_gaps.py    # carriles acortados o saltados: reparación, aviso, conteo y reporte
    └── world_sim.py             # mundo simulado (drones, cámara, detector) para probar el adaptador
```

Cada archivo tiene **una sola responsabilidad** (principio SRP). La lógica de cada
decisión vive en piezas sin estado (`verification`, `goals`, `controller`); el agente las
usa y se comunica con los demás. Un comportamiento nuevo se agrega como archivo nuevo.

El módulo se llama `control_config.py` (no `config.py`) para no chocar con el `config.py`
de `nodo_vision`.

## Cómo ejecutarlo

**macOS / Linux**

```bash
cd control_central
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python3 main.py                  # simulación + gráfica
python3 -m pytest -q             # pruebas (correrlas desde control_central/)
```

**Windows (PowerShell)**

```powershell
cd control_central
python -m venv .venv
.venv\Scripts\Activate.ps1      # si bloquea scripts: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
pip install -r requirements.txt
python main.py                   # simulación + gráfica
python -m pytest -q              # pruebas (correrlas desde control_central\)
```

En Windows usa `python` (o `py`) y no `python3`, que suele ser un acceso directo a la
Microsoft Store. En `cmd` el activador es `.venv\Scripts\activate.bat`. Estos comandos de
Windows no se han corrido todavía en una máquina Windows.

Para conectarlo al hub (una terminal cada uno; el hub y el Unity falso son de `websocket/`):

**macOS / Linux**

```bash
# terminal 1, desde websocket/
python3 server.py
# terminal 2, desde control_central/
python3 control_node.py --width 90 --depth 60            # --url ws://127.0.0.1:8766 por defecto
# terminal 3, desde websocket/ (o Unity)
python3 -m sim.fake_unity
```

**Windows (PowerShell)**

```powershell
# ventana 1, desde websocket\
python server.py
# ventana 2, desde control_central\
python control_node.py --width 90 --depth 60             # --url ws://127.0.0.1:8766 por defecto
# ventana 3, desde websocket\ (o Unity)
python -m sim.fake_unity
```

Opciones de `control_node.py`: `--url`, `--hz` (10), `--width`, `--depth`, `--origin-x`,
`--origin-z` y `--obstacles archivo.json`. Usa `HubClient("control", url, reconnect=True)`: si
el hub no está, espera; si se cae, se reconecta solo. Solo puede haber un control a la vez;
si se cayó uno sin cerrar, el nuevo reintenta hasta que el hub lo detecta (unos 40 s).

`main.py` imprime la distancia mínima entre drones, los modos finales, cuántos mensajes
envió cada tipo y en qué tiempo convergieron. En `main.py` se puede cambiar `max_conf`
del objetivo a `0.5` para simular un **señuelo** (algo que parece persona pero no se
confirma).

## Cómo funciona un tick

`SwarmModel.run_agents()` ejecuta, en orden:

1. **Entrega de mensajes:** llegan los mensajes enviados en el tick anterior.
2. **`perceive`** (cada agente): procesa sus mensajes y consulta su cámara. Si no llegó
   ningún dato nuevo de la cámara, no hay nada que decidir ese tick.
3. **`decide_mode`** (cada agente): `VerificationPolicy` decide si sigue buscando, verifica,
   confirma o descarta. Si confirmó o descartó, **avisa a los demás** por mensaje.
4. **`decide_motion`** (cada agente): `SwarmController` calcula su velocidad según su meta
   (rodeando edificios con el `Navigator`) y la posición de sus vecinos.
5. **`act`** (cada agente): publica su orden (los drones en `MANUAL` no reciben ninguna).
6. **Física:** `sim_physics` mueve los drones (**solo offline**; con Unity la posición llega de Unity).

El modelo lleva su propio reloj (`model.now`, en segundos): offline avanza `cfg.dt` por
paso y con el hub lo fija el adaptador con su reloj. Todos los tiempos de decisión usan
ese reloj, no el número de cuadros.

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
| Confianza ≥ 0.75 | Cuenta una confirmación; con 2 detecciones seguidas pasa a `CONVERGE` |
| Confianza entre 0.30 y 0.75 | `VERIFY` |
| Confianza < 0.30 | Se ignora (0.30 es el piso del detector) |
| 3 s **en posición** sin confirmar (tope total de 25 s en `VERIFY`) | Se descarta y vuelve a `SEARCH` |
| Visión sin responder 2 s mientras verifica | Cuenta como "no vi nada" y el reloj de `VERIFY` sigue corriendo |
| Objetivo descartado | Se avisa a todos; se ignoran detecciones a menos de 8 m de ese punto |

El tiempo en `VERIFY` se mide en **segundos**, no en cuadros de cámara, para que no dependa
de los fps del detector. Medido con un señuelo: a 10, 5 y 2 fps de detección el dron pasa
6.2, 6.2 y 6.0 s en `VERIFY` (antes, contando cuadros, eran 6.3, 9.4 y 18.5 s). Solo cuenta
el tiempo en que el dron ya está sobre el punto de verificación, para no descartar un
objetivo real por el tiempo de traslado. Los umbrales son valores de arranque y hay que
recalibrarlos con el detector real.

## Navegación 3D con A\*

`VERIFY`, `CONVERGE` y los waypoints de `SEARCH` rodean los edificios en vez de ir en línea
recta. El `Navigator` guarda **una ruta por dron** y la reutiliza.

- **Cuadrícula:** vóxeles de 2 m, 26 vecinos, costo euclidiano y heurística euclidiana
  (admisible: la ruta es la más corta *en la cuadrícula*; se probó contra Dijkstra).
- **String pulling:** se quitan los puntos intermedios mientras haya línea de vista libre
  (con las cajas exactas, no con vóxeles), para no volar en zigzag de vóxeles.
- **Margen de seguridad:** los obstáculos se agrandan 2.5 m. Altitud permitida: 3 a 40 m.
- **Sin obstáculos o con línea recta libre no se corre A\*.**
- **Replaneo:** si la meta se mueve más de 1.5 m, o el dron se desvía más de 4 m de su ruta.
  Si la meta solo se corrige un poco (estimación nueva del objetivo), se ajusta el último punto.
- **Meta dentro de un edificio:** en `VERIFY` y `CONVERGE` se va al punto libre más
  cercano; en `SEARCH` ese waypoint se salta y queda registrado (ver más abajo).
- **Dron dentro del margen** (lo empujó algo, o la posición tiene ruido): sale por el vóxel
  libre más cercano en vez de declarar la meta inalcanzable.
- **La separación entre drones no empuja contra edificios:** se le quita la parte que
  apunta hacia un obstáculo y queda el movimiento paralelo a la pared. Dos drones que se
  cruzan junto a una pared se mantienen a 2.6 m de ella (sin esto llegaban a 0.46 m,
  adentro del margen de 2.5 m).
- **Costo medido:** con 2 edificios y los 3 drones planeando a la vez, el peor tick fue de
  23 ms (mediana 0.1 ms). Hay que repetir la medición con los edificios reales.

### Zonas sin cubrir en `SEARCH`

Cada carril del zigzag son dos waypoints (inicio y fin). Si uno no se puede alcanzar (cae
dentro de un edificio o su margen, o A\* agota la búsqueda), antes se saltaba y el dron se iba
en diagonal al carril siguiente: **se perdía el carril entero** (medido: volaba 11 m de un
carril de 60 m). Ahora:

1. **Se acorta el carril** (`lane_repair.py`): el waypoint se mueve a lo largo de su carril,
   hacia el otro extremo, hasta el primer punto libre y alcanzable (se prueba cada 2 m). El dron
   cubre todo el carril salvo lo que está dentro del edificio y su margen (medido: llega a
   z = 51.8 m de un máximo de ~53.5 m con el edificio en z = 56-60 m).
2. **Si el carril entero está bloqueado**, entonces sí se salta ese waypoint.
3. **En los dos casos queda constancia:** un aviso en el log (`control.coverage`) y los
   contadores `DroneState.adjusted` (carriles acortados y cuántos metros) y `DroneState.skipped`
   (waypoints saltados). `adapter.coverage_gaps()` (por id de Unity) y `model.coverage_gaps()`
   los resumen, y `control_node.py` imprime el resumen al cerrarse, por ejemplo
   `cobertura: dron 0: carriles acortados: 1 (8 m sin cubrir)`.

Se puede apagar con `ControlConfig(repair_lanes=False)` (así se hace el experimento de control
en las pruebas). Lo que sigue sin cubrirse es el interior de los edificios y los carriles
bloqueados de punta a punta: ningún dron puede volar ahí.

### Formato de los obstáculos

Cajas alineadas con los ejes, pensadas para exportarse desde Unity (`Collider.bounds`):

```json
[
  {"center": [22, 15, 30], "size": [10, 30, 30]},
  {"min": [38, 0, 20],     "max": [40, 20, 40]}
]
```

Un edificio girado se aproxima con su caja envolvente (más grande, o sea conservadora).
Se pasan con `SwarmModel({"obstacles": [...]})` o `ControlAdapter(obstacles=[...])`.
`obstacles.load_obstacles(ruta)` lee un archivo JSON con esa lista.

## Conexión con el hub (WebSocket)

El protocolo lo define `websocket/README.md`; aquí solo se usa. El módulo **no sabe de
red**: `ControlAdapter` recibe diccionarios y devuelve órdenes, así se prueba sin
WebSocket.

| Llega del hub | Qué hace el adaptador |
|---|---|
| `state` (`id`, `pos`, `vel`, `mode`) | Crea el modelo con el primer `state` (ahí se sabe cuántos drones hay); actualiza posiciones; `manual` pone al dron en `MANUAL` y al volver a `auto` retoma su waypoint o se une a la convergencia |
| `detections` con `frame` (`cam_pos`, `cam_rot`, `fov`) e `image_size` | `HubVision` ubica la caja en 3D (`geolocation.py`) y entrega cada detección **una sola vez** al dron |

- Los ids de Unity pueden ser cualquiera: internamente los drones son `0..n-1` y las
  órdenes salen con el id de Unity.
- Sin `state` nuevo en 1 s: una orden de velocidad cero (una sola vez) y silencio hasta que vuelva.
- Una detección sin pose de cámara no se puede ubicar y se descarta (se cuenta en `dropped_no_pose`).
- **Geometría (convenciones de Unity):** Y arriba, mano izquierda, cámara mirando a +Z local,
  cuaternión `[x, y, z, w]`, `fov` vertical, el píxel `(0, 0)` es la esquina superior
  izquierda y `v` crece hacia abajo. El punto 3D es el cruce del rayo del píxel con el plano
  `y = 0` (distancia máxima 200 m).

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
- **Confirmación en 2 detecciones seguidas:** evita que una sola detección con suerte mande
  a todo el swarm al mismo punto. Se cuentan detecciones distintas, nunca la misma dos veces.
- **Límites de `VERIFY` en segundos:** no dependen de los fps del detector.
- **Memoria de descartes compartida por mensajes:** sin ella, un señuelo atrapaba a un dron
  varias veces (medido: 3 veces en 10 minutos simulados; ahora 1).
- **Carriles centrados en cada franja:** drones vecinos no recorren la misma línea del borde.
- **Círculo de convergencia con radio dependiente del número de drones:** así los puntos de
  espera siempre quedan a más de `sep_radius` entre sí.
- **`SwarmController.command()` casi no tiene estado:** entra el estado de los drones,
  sale una velocidad. Por eso se usa igual en simulación y con Unity. (Su única
  mutación es avanzar `wp_i` al llegar a un waypoint; el `Navigator` guarda las rutas.)
- **Cómo se probó:** cada mecanismo tiene un *experimento de control* (la misma prueba con
  el mecanismo apagado, que debe fallar), para que ninguna prueba pase "por vacío".

## Convenciones

- Ejes como en Unity: **Y es arriba** (sistema de mano izquierda). Posición `[x, y, z]`.
- Unidades en metros y segundos.
- Commits con tag de módulo y tipo: `control_central/feat: ...`, `control_central/fix: ...`.

## Pendientes

### 1. Preguntas abiertas para el equipo (bloquean la integración)

- [ ] **Valeria y Abraham (Unity):** confirmar que `cam_rot` es el cuaternión de la cámara
  en el mundo y `fov` el vertical; hacia dónde apunta la cámara (¿hacia abajo? cambia
  el `anchor` de `HubVision`); tamaño y origen del área de búsqueda (`width`, `depth`,
  `origin`); altitudes de los drones; altura del suelo (`plane_y`, hoy 0).
- [ ] **Valeria y Abraham:** radio del collider del dron, para fijar la distancia mínima segura.
- [ ] **Valeria y Abraham:** cómo exportar los edificios (formato de arriba). Con los reales
  hay que repetir la medición del costo de A\* y ajustar el margen (2.5 m).
- [ ] **Santiago:** que las detecciones traigan `class`; latencia real del detector, para
  recalibrar `vision_stale_s` y los umbrales de confianza.

### 2. Mejoras conocidas (no bloquean)

- [ ] **Carriles bloqueados de punta a punta:** se saltan y se avisan, pero nadie los
  recorre por otro lado (por ejemplo, un edificio que cruza todo el sector de un dron). Se
  podría repartir ese trabajo a otro dron o replantear los carriles alrededor del edificio.
- [ ] **Drones que se conectan tarde:** el modelo se crea con el primer `state`; un dron
  que aparece después se ignora (con una advertencia).
- [ ] **`plane_y` desde Unity:** hoy el suelo es `y = 0` fijo; con terreno irregular la
  posición 3D del objetivo tendría error.
- [ ] **Planeación en otro hilo:** si con los edificios reales un tick supera ~100 ms,
  mover A\* a `asyncio.to_thread` en `control_node.py` (con 2 edificios el peor tick fue 23 ms).
- [ ] Probar el bus de mensajes con latencia mayor a un tick.

### 3. Siguiente paso

- [ ] Probar con Unity real y con el detector real (`websocket/vision_node.py` + YOLO/OpenVINO).
- [ ] Recalibrar umbrales de confianza y tiempos con la latencia real del detector.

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
- Los obstáculos son cajas alineadas con los ejes; un edificio girado se aproxima con una
  caja mayor y el dron lo rodea con más holgura de la necesaria.
- Los tiempos de verificación (3 s en posición, 25 s en total) y de visión muda (2 s) son
  valores de arranque.
- Todavía no hay pruebas con Unity real ni con el detector real: `control_node.py` solo se probó con el Unity falso.

## Para quien continúe el desarrollo

- Empieza por `swarm_model.py` y `drone_agent.py`: ahí está el flujo completo. Después
  lee `verification.py`, `goals.py` y `controller.py`, que son las decisiones, y
  `navigator.py` para las rutas.
- Antes de cambiar un umbral o comportamiento, corre `python3 -m pytest -q` desde
  `control_central/`; `tests/test_scenarios.py` cubre objetivo real, señuelo y dron en
  `MANUAL`; `tests/test_communication.py`, los mensajes entre agentes;
  `tests/test_navigation.py`, el vuelo con edificios; y `tests/test_control_adapter.py`,
  el flujo completo con un mundo simulado.
- Mantén una responsabilidad por archivo; si algo nuevo no cabe en uno existente,
  crea un archivo nuevo.
- No presentes como implementado lo que está en la sección de pendientes.
