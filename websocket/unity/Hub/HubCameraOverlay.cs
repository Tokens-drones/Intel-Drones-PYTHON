// Muestra en pantalla lo que ve cada HubCamera, con las cajas que detectó YOLO, el modo
// del dron y la misión. Sirve para la demo y para depurar. Va en el mismo GameObject
// que HubClient (o en cualquiera). La tecla H lo oculta o lo muestra.
using System.Collections.Generic;
using UnityEngine;
#if ENABLE_INPUT_SYSTEM
using UnityEngine.InputSystem;
#endif

namespace TokensDrones.Hub
{
    public class HubCameraOverlay : MonoBehaviour
    {
        public bool show = true;
        [Tooltip("Ancho en pantalla de cada vista de cámara, en píxeles")]
        public int thumbnailWidth = 320;
        [Tooltip("Segundos que se muestra una caja después de la última detección")]
        public float boxSeconds = 0.6f;
        public Color boxColor = new Color(0.2f, 1f, 0.3f);

        readonly Dictionary<int, DetectionsMsg> _last = new Dictionary<int, DetectionsMsg>();
        readonly Dictionary<int, float> _lastTime = new Dictionary<int, float>();
        HubClient _hub;
        GUIStyle _label;

        void OnEnable() => TrySubscribe();

        void OnDisable()
        {
            if (_hub != null) _hub.DetectionsReceived -= OnDetections;
            _hub = null;
        }

        void TrySubscribe()
        {
            if (_hub != null || HubClient.Instance == null) return;
            _hub = HubClient.Instance;
            _hub.DetectionsReceived += OnDetections;
        }

        void OnDetections(DetectionsMsg msg)
        {
            _last[msg.drone_id] = msg;
            _lastTime[msg.drone_id] = Time.unscaledTime;
        }

        void Update()
        {
            TrySubscribe();
#if ENABLE_INPUT_SYSTEM
            if (Keyboard.current != null && Keyboard.current.hKey.wasPressedThisFrame) show = !show;
#elif ENABLE_LEGACY_INPUT_MANAGER
            if (Input.GetKeyDown(KeyCode.H)) show = !show;
#endif
        }

        void OnGUI()
        {
            if (!show) return;
            if (_label == null)
                _label = new GUIStyle(GUI.skin.label) { fontSize = 13, normal = { textColor = Color.white } };

            float x = 10, y = 10;
            var hub = HubClient.Instance;
            string status = hub == null ? "sin HubClient" : hub.IsConnected ? "conectado" : "desconectado";
            GUI.Label(new Rect(x, y, 600, 20), $"Hub: {status}" +
                      (hub != null && hub.LastMission != null ? $"   Misión: {hub.LastMission}" : ""), _label);
            y += 22;

            foreach (var cam in HubCamera.All)
            {
                if (cam.Texture == null) continue;
                float scale = thumbnailWidth / (float)cam.width;
                var rect = new Rect(x, y, thumbnailWidth, cam.height * scale);
                GUI.DrawTexture(rect, cam.Texture, ScaleMode.StretchToFill, false);

                var drone = HubDrone.Find(cam.DroneId);
                string mode = drone == null ? "?" : drone.manual ? "MANUAL" : "auto";
                GUI.Label(new Rect(rect.x + 4, rect.y + 2, rect.width, 20), $"Dron {cam.DroneId} ({mode})", _label);

                if (_last.TryGetValue(cam.DroneId, out var det) && det.detections != null &&
                    Time.unscaledTime - _lastTime[cam.DroneId] <= boxSeconds)
                {
                    // las cajas vienen en píxeles de la imagen enviada (origen arriba a la izquierda)
                    float sx = rect.width / (det.image_size != null && det.image_size.Length == 2 ? det.image_size[0] : cam.width);
                    float sy = rect.height / (det.image_size != null && det.image_size.Length == 2 ? det.image_size[1] : cam.height);
                    foreach (var d in det.detections)
                    {
                        if (d.bounding_box == null || d.bounding_box.Length != 4) continue;
                        var box = new Rect(rect.x + d.bounding_box[0] * sx, rect.y + d.bounding_box[1] * sy,
                                           (d.bounding_box[2] - d.bounding_box[0]) * sx,
                                           (d.bounding_box[3] - d.bounding_box[1]) * sy);
                        DrawBox(box, boxColor);
                        GUI.Label(new Rect(box.x, box.y - 18, 120, 18), $"{d.confidence:0.00}", _label);
                    }
                }

                y += rect.height + 6;
                if (y + rect.height > Screen.height) { y = 32; x += thumbnailWidth + 6; }
            }
        }

        static void DrawBox(Rect r, Color c)
        {
            var old = GUI.color;
            GUI.color = c;
            const float t = 2f;
            GUI.DrawTexture(new Rect(r.x, r.y, r.width, t), Texture2D.whiteTexture);
            GUI.DrawTexture(new Rect(r.x, r.yMax - t, r.width, t), Texture2D.whiteTexture);
            GUI.DrawTexture(new Rect(r.x, r.y, t, r.height), Texture2D.whiteTexture);
            GUI.DrawTexture(new Rect(r.xMax - t, r.y, t, r.height), Texture2D.whiteTexture);
            GUI.color = old;
        }
    }
}
