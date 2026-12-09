// Cámara de un dron para visión: a `fps` captura lo que ve, lo codifica en JPEG y lo manda
// al hub con la pose de la cámara (posición, rotación y fov) en el momento de la captura.
// Con esa pose control pasa la caja 2D de YOLO a un punto 3D en el mundo.
//
// HubAutoSetup la agrega sola a la cámara de cada dron (las de CameraSwitcher). Va en la
// misma Camera que ya ve la persona en pantalla, pero NO la toca: crea una cámara hija
// copiada de ella ("HubCapture") que renderiza a su propia RenderTexture, y solo la prende
// en los frames en que captura. Así CameraSwitcher puede seguir prendiendo y apagando las
// cámaras de pantalla, y la imagen para visión sale aunque esa cámara no se esté viendo.
using System.Collections.Generic;
using UnityEngine;

namespace TokensDrones.Hub
{
    [RequireComponent(typeof(Camera))]
    public class HubCamera : MonoBehaviour
    {
        static readonly List<HubCamera> _all = new List<HubCamera>();
        public static IReadOnlyList<HubCamera> All => _all;

        [Tooltip("Si se deja vacío, se usa el HubDrone de algún padre")]
        public HubDrone drone;
        public int width = 640;
        public int height = 480;
        [Tooltip("Frames por segundo que se mandan a visión (por dron)")]
        public float fps = 5f;
        [Range(10, 100)] public int jpegQuality = 75;

        /// <summary>Última imagen capturada para visión (la usa HubCameraOverlay).</summary>
        public RenderTexture Texture => _rt;
        public int DroneId => Drone != null ? Drone.droneId : -1;
        public int FramesSent { get; private set; }

        HubDrone Drone => drone != null ? drone : (drone = GetComponentInParent<HubDrone>());

        Camera _source;
        Camera _capture;
        RenderTexture _rt;
        Texture2D _readback;
        float _nextCapture;
        bool _pending;
        Vector3 _pos;
        Quaternion _rot;
        float _fov;
        bool _warnedNoDrone;

        void Awake()
        {
            _source = GetComponent<Camera>();
            _rt = new RenderTexture(width, height, 24) { name = $"HubCamera {name}" };
            _readback = new Texture2D(width, height, TextureFormat.RGB24, false);

            var go = new GameObject("HubCapture");
            go.transform.SetParent(transform, false);
            _capture = go.AddComponent<Camera>();
            _capture.enabled = false;
            _nextCapture = Random.value / Mathf.Max(fps, 0.1f);   // reparte las capturas de los drones
        }

        void OnEnable() => _all.Add(this);

        void OnDisable()
        {
            _all.Remove(this);
            _pending = false;
            if (_capture != null) _capture.enabled = false;
        }

        void OnDestroy()
        {
            if (_capture != null) Destroy(_capture.gameObject);
            if (_rt != null) _rt.Release();
            Destroy(_rt);
            Destroy(_readback);
        }

        // Las cámaras renderizan al final del frame, después de LateUpdate. Por eso:
        //   frame N:   se prende HubCapture y se guarda la pose con la que va a renderizar;
        //   frame N+1: la RenderTexture ya tiene esa imagen, se lee, se manda y se apaga.
        // (No se usa WaitForEndOfFrame porque no se dispara en batchmode ni siempre en el Editor.)
        void LateUpdate()
        {
            var hub = HubClient.Instance;
            if (_pending)
            {
                _pending = false;
                _capture.enabled = false;
                if (hub != null && hub.IsConnected && Drone != null) Send(hub);
            }

            if (fps <= 0 || hub == null || !hub.IsConnected || Time.unscaledTime < _nextCapture) return;
            if (Drone == null)
            {
                if (!_warnedNoDrone) Debug.LogError($"[Hub] {name}: HubCamera necesita un HubDrone en el dron.");
                _warnedNoDrone = true;
                return;
            }

            _nextCapture = Time.unscaledTime + 1f / fps;
            _capture.CopyFrom(_source);             // mismos ajustes que la cámara de pantalla
            _capture.targetTexture = _rt;
            _capture.ResetAspect();                 // aspecto de la RenderTexture; el fov vertical no cambia
            _capture.rect = new Rect(0f, 0f, 1f, 1f);
            _capture.depth = _source.depth - 1;
            _capture.transform.localPosition = Vector3.zero;
            _capture.transform.localRotation = Quaternion.identity;
            _capture.enabled = true;
            _pos = _capture.transform.position;
            _rot = _capture.transform.rotation;
            _fov = _capture.fieldOfView;
            _pending = true;
        }

        void Send(HubClient hub)
        {
            var previous = RenderTexture.active;
            RenderTexture.active = _rt;
            _readback.ReadPixels(new Rect(0, 0, width, height), 0, 0, false);
            _readback.Apply(false);
            RenderTexture.active = previous;
            byte[] jpeg = _readback.EncodeToJPG(jpegQuality);

            FramesSent++;
            hub.SendFrame(new FrameHeader
            {
                drone_id = Drone.droneId,
                frame_id = FramesSent,
                width = width,
                height = height,
                ts = HubClient.NowMs(),
                cam_pos = new[] { _pos.x / HubClient.Units, _pos.y / HubClient.Units, _pos.z / HubClient.Units },
                cam_rot = new[] { _rot.x, _rot.y, _rot.z, _rot.w },
                fov = _fov,
            }, jpeg);
        }
    }
}
