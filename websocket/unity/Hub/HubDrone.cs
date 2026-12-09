// Un dron que obedece al control central (Python) a través del hub.
//
// HubAutoSetup lo agrega solo a cada dron de DroneManager, así que normalmente no hay
// que ponerlo a mano. Cada dron necesita un droneId distinto (0, 1, 2...).
//   - En automático aplica la última velocidad que mandó control. Si deja de llegar
//     por más de commandTimeout (control caído), frena y se queda flotando.
//   - En manual no obedece a control. No lee el teclado: lo detecta solo. Si otro
//     script (el DroneManager de Valeria, con WASD y flechas) mueve o gira el dron,
//     pasa a manual y se queda así hasta manualHoldSeconds después del último movimiento.
//     También se puede forzar con forceManual.
//
// Velocidades, maxSpeed y acceleration van en metros (m/s, m/s²), como el protocolo; para
// mover el transform se multiplican por HubClient.unitsPerMeter.
// Mueve el transform directamente, igual que DroneManager. Si el dron tiene Rigidbody,
// márquenlo como Kinematic.
using System.Collections.Generic;
using UnityEngine;

namespace TokensDrones.Hub
{
    public class HubDrone : MonoBehaviour
    {
        static readonly List<HubDrone> _all = new List<HubDrone>();
        public static IReadOnlyList<HubDrone> All => _all;

        public static HubDrone Find(int id)
        {
            foreach (var d in _all)
                if (d.droneId == id) return d;
            return null;
        }

        [Tooltip("Id único del dron (0, 1, 2...). Es el que usan control y visión.")]
        public int droneId;
        [Tooltip("Siempre en manual: control no lo mueve")]
        public bool forceManual;
        [Tooltip("Segundos en manual después del último movimiento hecho por otro script")]
        public float manualHoldSeconds = 2f;
        [Tooltip("m/s, tope de velocidad aunque control pida más")]
        public float maxSpeed = 6f;
        [Tooltip("m/s², qué tan rápido cambia de velocidad (evita saltos)")]
        public float acceleration = 8f;
        [Tooltip("Segundos sin órdenes de control antes de frenar (el protocolo pide 0.5)")]
        public float commandTimeout = 0.5f;
        [Tooltip("Gira el dron hacia donde avanza (solo en el plano horizontal)")]
        public bool faceVelocity = false;

        /// <summary>En manual control no mueve el dron. Se reporta como mode "manual".</summary>
        public bool manual => forceManual || Time.time - _lastExternalMove < manualHoldSeconds;

        /// <summary>Velocidad real del dron en m/s, se mueva solo o con el teclado (la que va en "state").</summary>
        public Vector3 Velocity { get; private set; }

        Vector3 _commanded;
        Vector3 _ownVelocity;                       // la que aplica este script, m/s
        float _lastCommandTime = float.NegativeInfinity;
        float _lastExternalMove = float.NegativeInfinity;
        bool _wasManual;
        bool _hasPose;
        Vector3 _posAfterMine;                      // pose al terminar el último Update de este script
        Quaternion _rotAfterMine;
        Vector3 _posPrevFrame;

        void OnEnable()
        {
            _all.Add(this);
            _hasPose = false;
        }

        void OnDisable() => _all.Remove(this);

        /// <summary>Lo llama HubClient cuando llega un "command" para este dron.</summary>
        public void ApplyCommand(Vector3 velocity)
        {
            if (manual) return;                     // en manual manda la persona
            _commanded = velocity;
            _lastCommandTime = Time.time;
        }

        void Update()
        {
            var pos = transform.position;
            if (!_hasPose)
            {
                _posAfterMine = _posPrevFrame = pos;
                _rotAfterMine = transform.rotation;
                _hasPose = true;
            }

            // ¿Otro script movió o giró el dron desde el último Update de este?
            if ((pos - _posAfterMine).sqrMagnitude > 1e-8f ||
                Quaternion.Angle(transform.rotation, _rotAfterMine) > 0.01f)
                _lastExternalMove = Time.time;

            bool isManual = manual;
            if (isManual != _wasManual)
            {
                Debug.Log($"[Hub] Dron {droneId}: {(isManual ? "MANUAL" : "automático")}");
                _wasManual = isManual;
            }

            if (isManual)
            {
                _ownVelocity = Vector3.zero;        // no pelear con el teclado
                _commanded = Vector3.zero;
                _lastCommandTime = float.NegativeInfinity;
            }
            else
            {
                var target = Time.time - _lastCommandTime <= commandTimeout ? _commanded : Vector3.zero;
                target = Vector3.ClampMagnitude(target, maxSpeed);
                _ownVelocity = Vector3.MoveTowards(_ownVelocity, target, acceleration * Time.deltaTime);
                transform.position += _ownVelocity * (HubClient.Units * Time.deltaTime);

                var flat = new Vector3(_ownVelocity.x, 0f, _ownVelocity.z);
                if (faceVelocity && flat.sqrMagnitude > 0.04f)
                    transform.rotation = Quaternion.Slerp(transform.rotation, Quaternion.LookRotation(flat),
                                                          5f * Time.deltaTime);
            }

            _posAfterMine = transform.position;
            _rotAfterMine = transform.rotation;

            // Velocidad medida: incluye lo que movió este script y lo que movió el teclado
            if (Time.deltaTime > 0f)
            {
                var measured = (_posAfterMine - _posPrevFrame) / (HubClient.Units * Time.deltaTime);
                Velocity = Vector3.Lerp(Velocity, measured, 0.5f);
            }
            _posPrevFrame = _posAfterMine;
        }
    }
}
