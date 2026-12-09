// Menú Tokens > Exportar polígono del terreno.
//
// Selecciona en el Hierarchy el objeto del parque (parque_virgilio_barco_bogota_colombia) y
// corre el menú. Toma todos los vértices de sus mallas, los pasa a metros (unitsPerMeter de
// Resources/HubConfig.json) y guarda la envolvente convexa vista desde arriba (x, z):
//
//   {"unitsPerMeter": 159, "polygon": [[x, z], ...]}
//
// El control lo lee con:  python3 control_node.py --polygon parque_poligono.json
// y recorta los carriles de búsqueda a ese polígono (en vez de un rectángulo).
// Solo corre en el Editor (la carpeta se llama Editor). Las mallas deben tener Read/Write
// activado; si no, el script avisa.
using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Text;
using UnityEditor;
using UnityEngine;

namespace TokensDrones.Hub.EditorTools
{
    public static class ExportarPoligonoParque
    {
        [Serializable] class Cfg { public float unitsPerMeter; }

        [MenuItem("Tokens/Exportar polígono del terreno")]
        static void Exportar()
        {
            if (Selection.gameObjects.Length == 0)
            {
                Debug.LogError("[Polígono] Selecciona primero el objeto del parque en el Hierarchy.");
                return;
            }

            float units = 159f;
            var cfgAsset = Resources.Load<TextAsset>("HubConfig");
            if (cfgAsset != null)
            {
                var c = JsonUtility.FromJson<Cfg>(cfgAsset.text);
                if (c != null && c.unitsPerMeter > 0f) units = c.unitsPerMeter;
            }

            var pts = new List<Vector2>();
            int meshes = 0, unreadable = 0;
            foreach (var go in Selection.gameObjects)
            {
                foreach (var mf in go.GetComponentsInChildren<MeshFilter>(false))
                {
                    var mesh = mf.sharedMesh;
                    if (mesh == null) continue;
                    if (!mesh.isReadable) { unreadable++; continue; }
                    meshes++;
                    var t = mf.transform;
                    foreach (var v in mesh.vertices)
                    {
                        var p = t.TransformPoint(v);
                        pts.Add(new Vector2(p.x / units, p.z / units));
                    }
                }
            }

            if (pts.Count < 3)
            {
                Debug.LogError($"[Polígono] No pude leer vértices ({unreadable} malla(s) sin Read/Write). " +
                               "Activa Read/Write en la importación del modelo del parque, o avísame.");
                return;
            }
            if (unreadable > 0)
                Debug.LogWarning($"[Polígono] {unreadable} malla(s) sin Read/Write se ignoraron.");

            var hull = ConvexHull(pts);
            var ci = CultureInfo.InvariantCulture;
            var sb = new StringBuilder();
            sb.Append("{\"unitsPerMeter\": ").Append(units.ToString(ci)).Append(", \"polygon\": [");
            for (int i = 0; i < hull.Count; i++)
            {
                if (i > 0) sb.Append(", ");
                sb.Append(string.Format(ci, "[{0:F2}, {1:F2}]", hull[i].x, hull[i].y));
            }
            sb.Append("]}\n");

            string path = EditorUtility.SaveFilePanel("Guardar polígono", "", "parque_poligono.json", "json");
            if (string.IsNullOrEmpty(path)) return;
            File.WriteAllText(path, sb.ToString());

            float x0 = float.MaxValue, x1 = float.MinValue, z0 = float.MaxValue, z1 = float.MinValue;
            foreach (var h in hull)
            {
                x0 = Mathf.Min(x0, h.x); x1 = Mathf.Max(x1, h.x);
                z0 = Mathf.Min(z0, h.y); z1 = Mathf.Max(z1, h.y);
            }
            Debug.Log(string.Format(ci,
                "[Polígono] {0} vértices de {1} malla(s) -> envolvente de {2} puntos; x {3:F1}..{4:F1} m, z {5:F1}..{6:F1} m. Guardado en: {7}",
                pts.Count, meshes, hull.Count, x0, x1, z0, z1, path));
        }

        // Andrew (monotone chain)
        static List<Vector2> ConvexHull(List<Vector2> pts)
        {
            pts.Sort((a, b) => a.x != b.x ? a.x.CompareTo(b.x) : a.y.CompareTo(b.y));
            var h = new List<Vector2>();
            for (int pass = 0; pass < 2; pass++)
            {
                int start = h.Count;
                for (int i = 0; i < pts.Count; i++)
                {
                    var p = pass == 0 ? pts[i] : pts[pts.Count - 1 - i];
                    while (h.Count >= start + 2 && Cross(h[h.Count - 2], h[h.Count - 1], p) <= 0f)
                        h.RemoveAt(h.Count - 1);
                    h.Add(p);
                }
                h.RemoveAt(h.Count - 1);
            }
            return h;
        }

        static float Cross(Vector2 o, Vector2 a, Vector2 b) =>
            (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
    }
}
