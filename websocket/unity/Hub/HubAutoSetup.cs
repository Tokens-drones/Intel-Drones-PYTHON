// Conecta la escena al hub sin tocarla: al darle Play busca los drones y cámaras que ya
// existen y les agrega los componentes del hub. No hay que arrastrar nada en el Inspector.
//
//   - Drones: los del campo `drones` del DroneManager (dron 0, 1, 2... en ese orden).
//   - Cámaras: las del campo `cameras` del CameraSwitcher. A cada dron le toca la cámara
//     que es hija suya; si ninguna lo es, la del mismo índice.
//   - Si no hay HubClient en la escena, crea uno ("Hub (auto)") con HubCameraOverlay
//     (tecla H para ocultarlo).
//
// Si ya hay algún HubDrone puesto a mano, no hace nada con los drones: manda lo manual.
// La dirección del hub y la escala salen de Resources/HubConfig.json (en esta carpeta):
//   {"url": "ws://localhost:8766", "unitsPerMeter": 159}
// unitsPerMeter = unidades de la escena por metro (el protocolo va en metros). También se
// pueden cambiar sin tocar archivos: HUB_URL / -hubUrl y HUB_UNITS_PER_METER /
// -hubUnitsPerMeter. Con HUB_AUTO=0 no se conecta nada.
//
// DroneManager y CameraSwitcher se buscan por nombre (reflexión) para no depender de su
// código: si cambian de nombre, aquí solo sale una advertencia, no un error de compilación.
using System;
using System.Collections.Generic;
using System.Reflection;
using UnityEngine;
using UnityEngine.SceneManagement;
using Object = UnityEngine.Object;

namespace TokensDrones.Hub
{
    public static class HubAutoSetup
    {
        const string DroneManagerType = "DroneManager";
        const string DronesField = "drones";
        const string CameraSwitcherType = "CameraSwitcher";
        const string CamerasField = "cameras";

        [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.AfterSceneLoad)]
        static void OnFirstScene()
        {
            if (Environment.GetEnvironmentVariable("HUB_AUTO") == "0") return;
            SceneManager.sceneLoaded -= OnSceneLoaded;
            SceneManager.sceneLoaded += OnSceneLoaded;
            Setup();
        }

        static void OnSceneLoaded(Scene scene, LoadSceneMode mode) => Setup();

        public static void Setup()
        {
            var drones = FindArray<Transform>(DroneManagerType, DronesField);
            var cameras = FindArray<Camera>(CameraSwitcherType, CamerasField);

            if (HubDrone.All.Count == 0)
            {
                if (drones == null || drones.Length == 0)
                {
                    Debug.LogWarning($"[Hub] No encontré un {DroneManagerType} con drones ni HubDrone en la escena; " +
                                     "no hay drones que conectar al hub.");
                    return;
                }
                for (int i = 0; i < drones.Length; i++)
                {
                    if (drones[i] == null) continue;
                    // TryGetComponent y no ??: Unity no maneja bien ?? con componentes que no existen
                    if (!drones[i].TryGetComponent<HubDrone>(out var hd)) hd = drones[i].gameObject.AddComponent<HubDrone>();
                    hd.droneId = i;
                }
            }

            foreach (var hd in HubDrone.All)
            {
                var cam = CameraFor(hd.transform, hd.droneId, cameras);
                if (cam == null)
                {
                    Debug.LogWarning($"[Hub] Dron {hd.droneId} ({hd.name}) no tiene cámara: no manda frames a visión.");
                    continue;
                }
                if (!cam.TryGetComponent<HubCamera>(out var hc)) hc = cam.gameObject.AddComponent<HubCamera>();
                hc.drone = hd;
            }

            if (HubClient.Instance == null && Object.FindAnyObjectByType<HubClient>() == null)
            {
                var go = new GameObject("Hub (auto)");
                go.SetActive(false);                // que tome la url antes de conectarse (OnEnable)
                var hub = go.AddComponent<HubClient>();
                var cfg = LoadConfig();
                hub.url = Setting("-hubUrl", "HUB_URL", string.IsNullOrEmpty(cfg.url) ? hub.url : cfg.url);
                var units = Setting("-hubUnitsPerMeter", "HUB_UNITS_PER_METER", null);
                hub.unitsPerMeter = float.TryParse(units, System.Globalization.NumberStyles.Float,
                                                   System.Globalization.CultureInfo.InvariantCulture, out var u) && u > 0f
                    ? u : (cfg.unitsPerMeter > 0f ? cfg.unitsPerMeter : 1f);
                go.AddComponent<HubCameraOverlay>();
                go.SetActive(true);
            }

            Debug.Log($"[Hub] Listo: {HubDrone.All.Count} dron(es), {HubCamera.All.Count} cámara(s), " +
                      $"hub {HubClient.Instance?.url}, {HubClient.Units} unidades por metro");
        }

        static Camera CameraFor(Transform drone, int index, Camera[] cameras)
        {
            if (cameras != null)
            {
                foreach (var c in cameras)
                    if (c != null && c.transform.IsChildOf(drone)) return c;
                if (index >= 0 && index < cameras.Length && cameras[index] != null) return cameras[index];
            }
            return drone.GetComponentInChildren<Camera>(true);
        }

        [Serializable]
        class HubConfig
        {
            public string url;
            public float unitsPerMeter;
        }

        static HubConfig LoadConfig()
        {
            var text = Resources.Load<TextAsset>("HubConfig");
            if (text == null) return new HubConfig();
            try { return JsonUtility.FromJson<HubConfig>(text.text) ?? new HubConfig(); }
            catch (Exception e)
            {
                Debug.LogWarning($"[Hub] HubConfig.json no se pudo leer ({e.Message}); uso los valores por defecto.");
                return new HubConfig();
            }
        }

        // Argumento de línea de comandos > variable de entorno > valor de HubConfig.json
        static string Setting(string arg, string env, string fallback)
        {
            var args = Environment.GetCommandLineArgs();
            for (int i = 0; i < args.Length - 1; i++)
                if (args[i] == arg) return args[i + 1];
            var value = Environment.GetEnvironmentVariable(env);
            return string.IsNullOrEmpty(value) ? fallback : value;
        }

        // Busca un MonoBehaviour por nombre de clase y lee un campo público que sea un arreglo.
        static T[] FindArray<T>(string typeName, string fieldName) where T : Object
        {
            foreach (var mb in Object.FindObjectsByType<MonoBehaviour>(FindObjectsSortMode.None))
            {
                var type = mb.GetType();
                if (type.Name != typeName) continue;
                var field = type.GetField(fieldName, BindingFlags.Public | BindingFlags.Instance);
                if (field != null && field.GetValue(mb) is T[] arr) return arr;
                if (field?.GetValue(mb) is IList<T> list) return new List<T>(list).ToArray();
                Debug.LogWarning($"[Hub] {typeName} no tiene el campo público '{fieldName}' ({typeof(T).Name}[]).");
                return null;
            }
            return null;
        }
    }
}
