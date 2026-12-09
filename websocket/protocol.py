"""Protocolo de mensajes entre Unity, visión y control central.

Hay dos tipos de mensaje sobre el WebSocket:

1. **Texto (JSON)**: todo lo que no es imagen. Siempre lleva un campo "type".
2. **Binario (frames de cámara)**: una cabecera JSON + los bytes de la imagen:

       [4 bytes: largo N de la cabecera, big-endian][N bytes: cabecera JSON UTF-8][JPEG]

   La cabecera lleva "type": "frame", el dron, el número de frame y la pose de la
   cámara. Así no se mete la imagen en base64 (33 % más pesado y más lento).

Ejes como en Unity: Y es arriba (mano izquierda). Unidades: metros, segundos.
"""
import json
import math
import struct
import time

PROTOCOL_VERSION = 1
DEFAULT_PORT = 8766
# Tamaño máximo de un mensaje. Un frame JPEG de 640x480 pesa ~50 KB y uno de 1920x1080
# ~500 KB; 4 MiB deja margen sin dejar que un cliente mande cualquier cosa.
MAX_MESSAGE_BYTES = 4 * 1024 * 1024

# Roles que puede declarar un cliente en el "hello"
UNITY = "unity"        # simulación: manda frames y estado, recibe comandos
VISION = "vision"      # YOLO/OpenVINO: recibe frames, manda detecciones
CONTROL = "control"    # AgentPy: recibe estado y detecciones, manda comandos
MONITOR = "monitor"    # solo escucha (logs, dashboard, métricas)
ROLES = {UNITY, VISION, CONTROL, MONITOR}

# Tipos de mensaje
HELLO = "hello"            # cliente -> hub   (primer mensaje obligatorio)
WELCOME = "welcome"        # hub -> cliente   (respuesta al hello)
STATE = "state"            # unity -> control, monitor
FRAME = "frame"            # unity -> vision  (binario)
DETECTIONS = "detections"  # vision -> control, unity, monitor
COMMAND = "command"        # control -> unity, monitor
MISSION = "mission"        # cualquiera -> control, unity, vision, monitor (descripción del objetivo)
ERROR = "error"            # hub -> cliente
STATS = "stats"            # hub -> monitor (contadores y latencias, cada pocos segundos)

DRONE_MODES = {"auto", "manual"}

# Campos obligatorios por tipo (se valida en el hub antes de reenviar)
REQUIRED_FIELDS = {
    HELLO: ("role",),
    STATE: ("t", "drones"),
    FRAME: ("drone_id", "frame_id"),
    DETECTIONS: ("drone_id", "frame_id", "detections"),
    COMMAND: ("drones",),
    MISSION: ("description",),
}

_HEADER_LEN = struct.Struct(">I")


class ProtocolError(ValueError):
    """Mensaje mal formado. El hub responde con un mensaje "error" y no lo reenvía."""


def now_ms():
    """Reloj de pared en milisegundos, para medir latencia entre procesos ("ts")."""
    return time.time() * 1000.0


def mono_ms():
    """Reloj monótono en milisegundos, para edades y timeouts dentro de un proceso.
    No salta si alguien cambia la hora de la computadora (el reloj de pared sí)."""
    return time.monotonic() * 1000.0


# ---------------------------------------------------------------- JSON

def _reject_constant(name):
    # json.loads acepta NaN/Infinity, pero no son JSON válido y los parsers de C# truenan
    raise ProtocolError(f"{name} no es un número JSON válido")


def _loads(text):
    return json.loads(text, parse_constant=_reject_constant)


def encode_json(msg):
    return json.dumps(msg, separators=(",", ":"), allow_nan=False)


def decode_json(text):
    try:
        msg = _loads(text)
    except json.JSONDecodeError as e:
        raise ProtocolError(f"JSON inválido: {e.msg}") from None
    if not isinstance(msg, dict):
        raise ProtocolError("el mensaje debe ser un objeto JSON")
    validate(msg)
    return msg


# ---------------------------------------------------------------- frames binarios

def encode_frame(header, image_bytes):
    """Empaqueta cabecera + imagen. `header` debe tener al menos drone_id y frame_id."""
    header = {"type": FRAME, **header}
    validate(header)
    raw = json.dumps(header, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return _HEADER_LEN.pack(len(raw)) + raw + bytes(image_bytes)


def decode_frame(data):
    """Devuelve (cabecera, bytes_de_imagen)."""
    if len(data) < _HEADER_LEN.size:
        raise ProtocolError("frame binario demasiado corto")
    (n,) = _HEADER_LEN.unpack_from(data)
    end = _HEADER_LEN.size + n
    if n == 0 or end > len(data):
        raise ProtocolError("largo de cabecera inválido en frame binario")
    try:
        header = _loads(data[_HEADER_LEN.size:end].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise ProtocolError("cabecera de frame no es JSON válido") from None
    if not isinstance(header, dict) or header.get("type") != FRAME:
        raise ProtocolError('la cabecera del frame debe tener "type": "frame"')
    validate(header)
    return header, data[end:]


# ---------------------------------------------------------------- validación

def _is_num(x):
    """Número JSON finito. json.loads convierte 1e999 en inf sin pasar por parse_constant."""
    if isinstance(x, bool):
        return False
    if isinstance(x, int):
        return True
    return isinstance(x, float) and math.isfinite(x)


def _is_int(x):
    return isinstance(x, int) and not isinstance(x, bool)


def _is_vec3(v):
    return isinstance(v, (list, tuple)) and len(v) == 3 and all(_is_num(x) for x in v)


def _check_unique_ids(drones, kind):
    ids = [d["id"] for d in drones]
    if len(ids) != len(set(ids)):
        raise ProtocolError(f'ids de dron repetidos en "{kind}"')


def _require_ints(msg, *fields):
    for f in fields:
        if not _is_int(msg[f]):
            raise ProtocolError(f'"{f}" debe ser un entero')


def validate(msg):
    """Revisa lo mínimo para que el receptor no truene. Lanza ProtocolError."""
    kind = msg.get("type")
    if not isinstance(kind, str):
        raise ProtocolError('falta el campo "type"')
    missing = [f for f in REQUIRED_FIELDS.get(kind, ()) if f not in msg]
    if missing:
        raise ProtocolError(f'"{kind}" sin campos obligatorios: {", ".join(missing)}')

    if kind == HELLO and (not isinstance(msg["role"], str) or msg["role"] not in ROLES):
        raise ProtocolError(f'rol desconocido "{msg["role"]}"; usa uno de {sorted(ROLES)}')

    if kind == STATE:
        if not _is_num(msg["t"]):
            raise ProtocolError('"t" debe ser un número (segundos de simulación)')
        if not isinstance(msg["drones"], list):
            raise ProtocolError('"drones" debe ser una lista')
        for d in msg["drones"]:
            if not isinstance(d, dict) or not _is_int(d.get("id")) or not _is_vec3(d.get("pos")):
                raise ProtocolError('cada dron en "state" necesita "id" entero y "pos" [x, y, z]')
            if "vel" in d and not _is_vec3(d["vel"]):
                raise ProtocolError('"vel" debe ser [vx, vy, vz]')
            if "mode" in d and (not isinstance(d["mode"], str) or d["mode"] not in DRONE_MODES):
                raise ProtocolError(f'modo de dron inválido "{d["mode"]}"; usa auto o manual')
        _check_unique_ids(msg["drones"], kind)

    if kind == COMMAND:
        if not isinstance(msg["drones"], list):
            raise ProtocolError('"drones" debe ser una lista')
        for d in msg["drones"]:
            if not isinstance(d, dict) or not _is_int(d.get("id")) or not _is_vec3(d.get("velocity")):
                raise ProtocolError('cada dron en "command" necesita "id" entero y "velocity" [vx, vy, vz]')
        _check_unique_ids(msg["drones"], kind)

    if kind in (FRAME, DETECTIONS):
        _require_ints(msg, "drone_id", "frame_id")

    if kind == FRAME:
        if ("width" in msg) != ("height" in msg):
            raise ProtocolError('el frame debe traer "width" y "height" juntos')
        for f in ("width", "height"):
            if f in msg and not (_is_int(msg[f]) and msg[f] > 0):
                raise ProtocolError(f'"{f}" debe ser un entero positivo')

    if kind == DETECTIONS:
        if not isinstance(msg["detections"], list):
            raise ProtocolError('"detections" debe ser una lista')
        for d in msg["detections"]:
            if (not isinstance(d, dict) or not _is_num(d.get("confidence"))
                    or not isinstance(d.get("bounding_box"), (list, tuple)) or len(d["bounding_box"]) != 4
                    or not all(_is_num(x) for x in d["bounding_box"])):
                raise ProtocolError('cada detección necesita "confidence" y "bounding_box" [x1, y1, x2, y2]')
            if not 0.0 <= d["confidence"] <= 1.0:
                raise ProtocolError('"confidence" debe estar entre 0 y 1')
            x1, y1, x2, y2 = d["bounding_box"]
            if not (x1 < x2 and y1 < y2):
                raise ProtocolError('"bounding_box" debe cumplir x1 < x2 y y1 < y2')
    return msg


# ---------------------------------------------------------------- constructores

def hello(role, name=None):
    msg = {"type": HELLO, "role": role, "version": PROTOCOL_VERSION}
    if name:
        msg["name"] = name
    return msg


def state(t, drones):
    """drones: [{"id": 0, "pos": [x,y,z], "vel": [x,y,z], "mode": "auto"}, ...]"""
    return {"type": STATE, "t": t, "drones": drones, "ts": now_ms()}


def detections(drone_id, frame_id, dets, image_size=None, inference_ms=None):
    """dets: [{"class": "person", "confidence": 0.84, "bounding_box": [x1,y1,x2,y2]}, ...]"""
    msg = {"type": DETECTIONS, "drone_id": drone_id, "frame_id": frame_id,
           "detections": dets, "ts": now_ms()}
    if image_size is not None:
        msg["image_size"] = list(image_size)
    if inference_ms is not None:
        msg["inference_ms"] = round(inference_ms, 2)
    return msg


def command(drones, tick=None):
    """drones: [{"id": 0, "velocity": [vx, vy, vz]}, ...]"""
    msg = {"type": COMMAND, "drones": drones, "ts": now_ms()}
    if tick is not None:
        msg["tick"] = tick
    return msg


def mission(description):
    return {"type": MISSION, "description": description, "ts": now_ms()}


def frame_header(drone_id, frame_id, width, height, cam_pos=None, cam_rot=None, fov=None,
                 encoding="jpeg"):
    """Cabecera de un frame. cam_pos [x,y,z] y cam_rot (cuaternión [x,y,z,w]) son la pose
    de la cámara en el momento de la captura: con ellas control puede pasar la caja 2D
    del detector a una posición 3D en el mundo."""
    h = {"drone_id": drone_id, "frame_id": frame_id, "width": width, "height": height,
         "encoding": encoding, "ts": now_ms()}
    if cam_pos is not None:
        h["cam_pos"] = list(cam_pos)
    if cam_rot is not None:
        h["cam_rot"] = list(cam_rot)
    if fov is not None:
        h["fov"] = fov
    return h
