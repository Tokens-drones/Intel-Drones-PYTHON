# Control central (swarm de drones)

Módulo de control del proyecto **Drones inteligentes** (reto Intel, Tec de Monterrey).
Decide el movimiento de un swarm de 3 drones: reparte el área de búsqueda, genera rutas
de recorrido y evita colisiones entre drones. Está desarrollado con
[AgentPy](https://agentpy.readthedocs.io/) y se puede probar sin Unity.

## Estado actual

| Componente | Estado |
|---|---|
| División del área en sectores (franjas) | Implementado |
| Rutas de búsqueda en zigzag a altitud distinta por dron | Implementado |
| Evitación de colisiones entre drones (separación) | Implementado, falta probarlo en un caso de cruce |
| Respeto del modo `MANUAL` (no se mandan órdenes) | Implementado |
| Simulación offline con gráfica de trayectorias | Implementado |
| Pruebas unitarias del controlador | Implementado (básicas) |
| Verificación de detecciones de baja confianza (`VERIFY`) | Planeado |
| Convergencia al objetivo confirmado (`CONVERGE`) | Planeado |
| Ruta más corta con A* en 3D | Planeado |
| Comunicación WebSocket con Unity y con el nodo de visión | Planeado |

## Estructura

```text
control_central/
├── config.py          # Parámetros (velocidad, radios, altitudes)
├── state.py           # DroneState: posición, velocidad, modo, waypoints
├── coverage.py        # División del área y generación de waypoints
├── separation.py      # Vector de evitación entre drones
├── navigation.py      # Matemática de movimiento hacia un punto
├── controller.py      # SwarmController: produce una orden por dron
├── sim_physics.py     # Integración de posiciones (solo simulación offline)
├── swarm_model.py     # Modelo AgentPy que conecta las piezas
├── main.py            # Ejecuta la simulación y grafica trayectorias
├── requirements.txt
└── tests/
    └── test_controller.py
```

Cada archivo tiene una sola responsabilidad (principio SRP). Nuevos comportamientos
se agregan como archivos nuevos y `controller.py` solo los invoca.

## Cómo ejecutarlo

```bash
cd control_central
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python3 main.py                  # simulación + gráfica
pytest                           # pruebas
```

`main.py` imprime la distancia mínima entre drones durante la simulación y muestra
las trayectorias vistas desde arriba.

## Cómo funciona

En cada tick el controlador recibe el estado de los drones y devuelve una velocidad
deseada por dron:

1. Si el dron está en modo `MANUAL`, no se le manda orden (devuelve `None`).
2. Si ya llegó a su waypoint actual, avanza al siguiente.
3. Calcula la velocidad hacia el waypoint y le suma el vector de separación respecto
   a los otros drones.
4. Limita la velocidad al máximo configurado.

Durante la búsqueda cada dron usa una altitud distinta (`base_alt + alt_step * id`),
así que la colisión entre drones es improbable por construcción y la separación
funciona como red de seguridad.

## Convenciones

- Ejes como en Unity: **Y es arriba** (sistema de mano izquierda). Posición `[x, y, z]`.
- Unidades en metros y segundos.
- Modos de un dron: `SEARCH`, `VERIFY`, `CONVERGE`, `MANUAL`.

## Contrato de mensajes (propuesta, pendiente de acordar con el equipo)

Esto **aún no está implementado ni validado** con Unity ni con el nodo de visión.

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

## Limitaciones conocidas

- `sim_physics.py` es una física trivial solo para pruebas; en producción las
  posiciones las entrega Unity.
- La posición 3D de un objetivo detectado requiere que Unity (o el mensaje) aporte
  la pose de la cámara o un raycast; la caja de visión es 2D.
- Aún no hay pruebas de integración ni cliente WebSocket.

## Roadmap

1. Prueba de separación con trayectorias que se cruzan.
2. Máquina de estados `SEARCH → VERIFY → CONVERGE` con detecciones simuladas.
3. A* 3D para la ruta más corta hacia el objetivo.
4. Cliente WebSocket y pruebas de integración con Unity y el nodo de visión.