// Mensajes del protocolo del hub (websocket/README.md, sección "Protocolo").
// Son clases [Serializable] para usarlas con JsonUtility. Los nombres de los campos
// son los del JSON, por eso van en snake_case.
using System;

namespace TokensDrones.Hub
{
    [Serializable]
    public class TypeOnly
    {
        public string type;
    }

    [Serializable]
    public class HelloMsg
    {
        public string type = "hello";
        public string role = "unity";
        public string name = "unity";
        public int version = 1;
    }

    [Serializable]
    public class DroneStateMsg
    {
        public int id;
        public float[] pos;     // [x, y, z] en ejes de Unity, metros
        public float[] vel;     // [x, y, z] m/s
        public string mode;     // "auto" o "manual"
    }

    [Serializable]
    public class StateMsg
    {
        public string type = "state";
        public float t;         // segundos de simulación (Time.time)
        public DroneStateMsg[] drones;
    }

    // Cabecera de un frame binario: [4 bytes largo big-endian][esta cabecera en JSON][JPEG]
    [Serializable]
    public class FrameHeader
    {
        public string type = "frame";
        public int drone_id;
        public int frame_id;
        public int width;
        public int height;
        public string encoding = "jpeg";
        public double ts;       // ms desde 1970 (para medir latencia)
        public float[] cam_pos; // posición de la cámara al capturar
        public float[] cam_rot; // transform.rotation de la cámara: [x, y, z, w]
        public float fov;       // Camera.fieldOfView (vertical, grados)
    }

    [Serializable]
    public class DroneCommand
    {
        public int id;
        public float[] velocity;    // [vx, vy, vz] m/s
    }

    [Serializable]
    public class CommandMsg
    {
        public string type;
        public int tick;
        public DroneCommand[] drones;
    }

    [Serializable]
    public class Detection
    {
        public string @class;           // "person"
        public float confidence;
        public float[] bounding_box;    // [x1, y1, x2, y2] en píxeles, origen arriba a la izquierda
    }

    [Serializable]
    public class DetectionsMsg
    {
        public string type;
        public int drone_id;
        public int frame_id;
        public Detection[] detections;
        public int[] image_size;        // [ancho, alto]
        public FrameHeader frame;       // la cabecera del frame que se analizó (la pega el hub)
    }

    [Serializable]
    public class MissionMsg
    {
        public string type = "mission";
        public string description;
    }

    [Serializable]
    public class ErrorMsg
    {
        public string type;
        public string reason;
    }
}
