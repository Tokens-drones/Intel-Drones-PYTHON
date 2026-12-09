// Cliente WebSocket de Unity para el hub de Python (websocket/server.py).
//
// Va en UN GameObject de la escena (por ejemplo "Hub"). Se encarga de:
//   - conectarse a ws://<IP del hub>:8766 como rol "unity" y reconectarse si se cae;
//   - mandar el "state" de todos los HubDrone de la escena a stateHz;
//   - mandar los frames que le pasan las HubCamera (solo el más reciente de cada dron);
//   - recibir "command" y aplicar la velocidad a cada HubDrone, y avisar de
//     "detections" y "mission" con eventos.
//
// La red corre en tareas de fondo; todo lo que toca la escena pasa en Update().
using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.IO;
using System.Net.WebSockets;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using UnityEngine;

namespace TokensDrones.Hub
{
    public class HubClient : MonoBehaviour
    {
        public static HubClient Instance { get; private set; }

        [Tooltip("ws://<IP de la computadora del hub>:8766")]
        public string url = "ws://localhost:8766";
        public string clientName = "unity";
        [Tooltip("Unidades de la escena por metro. El protocolo va en metros: posiciones y " +
                 "velocidades se dividen entre esto al mandar y las órdenes se multiplican al recibir.")]
        public float unitsPerMeter = 1f;
        [Tooltip("Veces por segundo que se manda el estado de los drones")]
        public float stateHz = 10f;
        public float reconnectSeconds = 2f;
        public bool logDetections = true;

        public event Action<CommandMsg> CommandReceived;
        public event Action<DetectionsMsg> DetectionsReceived;
        public event Action<string> MissionReceived;

        /// <summary>Conectado y aceptado por el hub (ya llegó el "welcome").</summary>
        public bool IsConnected => _welcomed && _ws != null && _ws.State == WebSocketState.Open;

        public string LastMission { get; private set; }

        const int MaxQueuedJson = 64;

        ClientWebSocket _ws;
        CancellationTokenSource _cts;
        volatile bool _welcomed;
        bool _warnedDuplicateIds;
        float _nextState;

        readonly ConcurrentQueue<string> _inbox = new ConcurrentQueue<string>();
        readonly ConcurrentQueue<byte[]> _outJson = new ConcurrentQueue<byte[]>();
        readonly Dictionary<int, byte[]> _outFrames = new Dictionary<int, byte[]>();
        readonly SemaphoreSlim _outSignal = new SemaphoreSlim(0);

        void Awake()
        {
            if (Instance != null && Instance != this)
            {
                Debug.LogWarning("[Hub] Ya hay un HubClient en la escena; se desactiva este.");
                enabled = false;
                return;
            }
            Instance = this;
            Application.runInBackground = true;     // que no se pause al cambiar de ventana
        }

        void OnEnable()
        {
            if (Instance != this) return;
            _cts = new CancellationTokenSource();
            _ = RunAsync(_cts.Token);
        }

        void OnDisable()
        {
            _cts?.Cancel();
            _welcomed = false;
        }

        void OnDestroy()
        {
            if (Instance == this) Instance = null;
        }

        void Update()
        {
            while (_inbox.TryDequeue(out var json)) Dispatch(json);

            if (IsConnected && stateHz > 0 && Time.unscaledTime >= _nextState)
            {
                _nextState = Time.unscaledTime + 1f / stateHz;
                SendState();
            }
        }

        // ------------------------------------------------------------ enviar

        public void SendMission(string description)
        {
            SendJson(JsonUtility.ToJson(new MissionMsg { description = description }));
        }

        /// <summary>Manda un frame. Si el anterior de ese dron no ha salido, lo reemplaza.</summary>
        public void SendFrame(FrameHeader header, byte[] jpeg)
        {
            if (!IsConnected) return;
            var buf = EncodeFrame(header, jpeg);
            lock (_outFrames) _outFrames[header.drone_id] = buf;
            _outSignal.Release();
        }

        /// <summary>[4 bytes: largo de la cabecera, big-endian][cabecera JSON UTF-8][JPEG]</summary>
        public static byte[] EncodeFrame(FrameHeader header, byte[] jpeg)
        {
            var head = Encoding.UTF8.GetBytes(JsonUtility.ToJson(header));
            var buf = new byte[4 + head.Length + jpeg.Length];
            buf[0] = (byte)(head.Length >> 24);
            buf[1] = (byte)(head.Length >> 16);
            buf[2] = (byte)(head.Length >> 8);
            buf[3] = (byte)head.Length;
            Buffer.BlockCopy(head, 0, buf, 4, head.Length);
            Buffer.BlockCopy(jpeg, 0, buf, 4 + head.Length, jpeg.Length);
            return buf;
        }

        void SendJson(string json)
        {
            if (!IsConnected || _outJson.Count >= MaxQueuedJson) return;   // red lenta: se descarta
            _outJson.Enqueue(Encoding.UTF8.GetBytes(json));
            _outSignal.Release();
        }

        void SendState()
        {
            var drones = HubDrone.All;
            if (drones.Count == 0) return;
            var list = new List<DroneStateMsg>(drones.Count);
            var seen = new HashSet<int>();
            foreach (var d in drones)
            {
                if (!seen.Add(d.droneId))
                {
                    if (!_warnedDuplicateIds)
                        Debug.LogError($"[Hub] Dos drones tienen el id {d.droneId}; cada HubDrone necesita un id distinto.");
                    _warnedDuplicateIds = true;
                    continue;
                }
                var p = d.transform.position / Units;      // protocolo en metros
                var v = d.Velocity;                         // HubDrone ya la da en m/s
                if (!IsFinite(p) || !IsFinite(v)) continue;     // el hub no acepta NaN
                list.Add(new DroneStateMsg
                {
                    id = d.droneId,
                    pos = new[] { p.x, p.y, p.z },
                    vel = new[] { v.x, v.y, v.z },
                    mode = d.manual ? "manual" : "auto",
                });
            }
            list.Sort((a, b) => a.id.CompareTo(b.id));
            SendJson(JsonUtility.ToJson(new StateMsg { t = Time.time, drones = list.ToArray() }));
        }

        static bool IsFinite(Vector3 v) =>
            !(float.IsNaN(v.x) || float.IsNaN(v.y) || float.IsNaN(v.z) ||
              float.IsInfinity(v.x) || float.IsInfinity(v.y) || float.IsInfinity(v.z));

        public static double NowMs() => DateTimeOffset.UtcNow.ToUnixTimeMilliseconds();

        /// <summary>Unidades de la escena por metro (1 si no hay HubClient o el valor no sirve).</summary>
        public static float Units =>
            Instance != null && Instance.unitsPerMeter > 0f && !float.IsInfinity(Instance.unitsPerMeter)
                ? Instance.unitsPerMeter : 1f;

        // ------------------------------------------------------------ recibir (hilo principal)

        void Dispatch(string json)
        {
            string type;
            try { type = JsonUtility.FromJson<TypeOnly>(json).type; }
            catch (Exception) { return; }

            switch (type)
            {
                case "command":
                    var cmd = JsonUtility.FromJson<CommandMsg>(json);
                    if (cmd.drones != null)
                        foreach (var c in cmd.drones)
                            if (c.velocity != null && c.velocity.Length == 3)
                                HubDrone.Find(c.id)?.ApplyCommand(new Vector3(c.velocity[0], c.velocity[1], c.velocity[2]));
                    CommandReceived?.Invoke(cmd);
                    break;

                case "detections":
                    var det = JsonUtility.FromJson<DetectionsMsg>(json);
                    if (logDetections && det.detections != null && det.detections.Length > 0)
                        Debug.Log($"[Hub] Dron {det.drone_id}: {det.detections.Length} persona(s), " +
                                  $"mejor {det.detections[0].confidence:0.00}");
                    DetectionsReceived?.Invoke(det);
                    break;

                case "mission":
                    LastMission = JsonUtility.FromJson<MissionMsg>(json).description;
                    Debug.Log($"[Hub] Misión: {LastMission}");
                    MissionReceived?.Invoke(LastMission);
                    break;

                case "error":
                    Debug.LogWarning($"[Hub] El hub rechazó un mensaje: {JsonUtility.FromJson<ErrorMsg>(json).reason}");
                    break;
            }
        }

        // ------------------------------------------------------------ red (tareas de fondo)

        async Task RunAsync(CancellationToken token)
        {
            bool warned = false;
            while (!token.IsCancellationRequested)
            {
                var ws = new ClientWebSocket();
                _ws = ws;
                try
                {
                    await ws.ConnectAsync(new Uri(url), token).ConfigureAwait(false);
                    var hello = JsonUtility.ToJson(new HelloMsg { name = clientName });
                    await ws.SendAsync(new ArraySegment<byte>(Encoding.UTF8.GetBytes(hello)),
                                       WebSocketMessageType.Text, true, token).ConfigureAwait(false);
                    Debug.Log($"[Hub] Conectado a {url}");
                    warned = false;

                    using (var linked = CancellationTokenSource.CreateLinkedTokenSource(token))
                    {
                        var receive = ReceiveLoop(ws, linked.Token);
                        var send = SendLoop(ws, linked.Token);
                        await Task.WhenAny(receive, send).ConfigureAwait(false);
                        linked.Cancel();        // si una de las dos termina, se cierra la otra
                        try { await Task.WhenAll(receive, send).ConfigureAwait(false); }
                        catch (OperationCanceledException) when (!token.IsCancellationRequested) { }
                    }
                }
                catch (OperationCanceledException) when (token.IsCancellationRequested)
                {
                    break;
                }
                catch (Exception e)
                {
                    if (!warned) Debug.LogWarning($"[Hub] Sin conexión con {url}: {e.Message}. Reintentando...");
                    warned = true;
                }
                finally
                {
                    _welcomed = false;
                    ClearOutgoing();
                    ws.Abort();
                    ws.Dispose();
                }

                try { await Task.Delay(TimeSpan.FromSeconds(reconnectSeconds), token).ConfigureAwait(false); }
                catch (OperationCanceledException) { break; }
            }
        }

        async Task ReceiveLoop(ClientWebSocket ws, CancellationToken token)
        {
            var buffer = new byte[64 * 1024];
            using (var message = new MemoryStream())
            {
                while (!token.IsCancellationRequested && ws.State == WebSocketState.Open)
                {
                    var result = await ws.ReceiveAsync(new ArraySegment<byte>(buffer), token).ConfigureAwait(false);
                    if (result.MessageType == WebSocketMessageType.Close)
                    {
                        Debug.LogWarning("[Hub] El hub cerró la conexión.");
                        return;
                    }
                    message.Write(buffer, 0, result.Count);
                    if (!result.EndOfMessage) continue;

                    if (result.MessageType == WebSocketMessageType.Text)
                    {
                        var json = Encoding.UTF8.GetString(message.GetBuffer(), 0, (int)message.Length);
                        if (!_welcomed && JsonUtility.FromJson<TypeOnly>(json).type == "welcome")
                            _welcomed = true;       // el hub aceptó el hello
                        else
                            _inbox.Enqueue(json);
                    }
                    message.SetLength(0);
                }
            }
        }

        async Task SendLoop(ClientWebSocket ws, CancellationToken token)
        {
            var frames = new List<byte[]>();
            while (!token.IsCancellationRequested && ws.State == WebSocketState.Open)
            {
                await _outSignal.WaitAsync(token).ConfigureAwait(false);

                while (_outJson.TryDequeue(out var json))
                    await ws.SendAsync(new ArraySegment<byte>(json), WebSocketMessageType.Text, true, token)
                            .ConfigureAwait(false);

                frames.Clear();
                lock (_outFrames)
                {
                    frames.AddRange(_outFrames.Values);
                    _outFrames.Clear();
                }
                foreach (var f in frames)
                    await ws.SendAsync(new ArraySegment<byte>(f), WebSocketMessageType.Binary, true, token)
                            .ConfigureAwait(false);
            }
        }

        void ClearOutgoing()
        {
            while (_outJson.TryDequeue(out _)) { }
            lock (_outFrames) _outFrames.Clear();
        }
    }
}
