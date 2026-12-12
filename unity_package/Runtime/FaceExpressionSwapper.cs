using System;
using System.Collections.Generic;
using UnityEngine;

namespace Forge3D.Mobile
{
    /// <summary>
    /// Zero-allocation runtime facial expression swapper for Unity 6 URP Mobile characters.
    /// Swaps the character's Base Map (_BaseMap / _MainTex) via MaterialPropertyBlock so all
    /// LOD renderers update together without instantiating extra materials or adding facial bones.
    /// </summary>
    [DisallowMultipleComponent]
    public class FaceExpressionSwapper : MonoBehaviour
    {
        public enum ExpressionType
        {
            Happy = 0,
            Skeptical = 1,
            Shocked = 2,
            Angry = 3,
            Laughing = 4,
            Thinking = 5
        }

        [Serializable]
        public struct ExpressionEntry
        {
            public string name;
            public Texture2D albedoTexture;
        }

        [Header("Target Renderers (Auto-detected from children/LODGroup if empty)")]
        [SerializeField] private Renderer[] targetRenderers;

        [Header("Material Slot & Shader Property")]
        [SerializeField] private int materialIndex = 0;
        [SerializeField] private string urpBaseMapProperty = "_BaseMap";
        [SerializeField] private string legacyMainTexProperty = "_MainTex";

        [Header("Swappable Expression Albedo Maps")]
        [SerializeField] private List<ExpressionEntry> expressions = new List<ExpressionEntry>();
        [SerializeField] private string defaultExpression = "happy";

        private MaterialPropertyBlock _propBlock;
        private Dictionary<string, Texture2D> _lookup;
        private int _baseMapId;
        private int _mainTexId;
        private string _currentExpression;

        public string CurrentExpression => _currentExpression;

        private void Awake()
        {
            Initialize();
            if (!string.IsNullOrEmpty(defaultExpression))
            {
                SetExpression(defaultExpression);
            }
        }

        private void OnValidate()
        {
            if (targetRenderers == null || targetRenderers.Length == 0)
            {
                targetRenderers = GetComponentsInChildren<Renderer>(true);
            }
        }

        public void Initialize()
        {
            if (_propBlock == null)
            {
                _propBlock = new MaterialPropertyBlock();
            }

            _baseMapId = Shader.PropertyToID(urpBaseMapProperty);
            _mainTexId = Shader.PropertyToID(legacyMainTexProperty);

            if (targetRenderers == null || targetRenderers.Length == 0)
            {
                targetRenderers = GetComponentsInChildren<Renderer>(true);
            }

            _lookup = new Dictionary<string, Texture2D>(StringComparer.OrdinalIgnoreCase);
            for (int i = 0; i < expressions.Count; i++)
            {
                ExpressionEntry entry = expressions[i];
                if (!string.IsNullOrEmpty(entry.name) && entry.albedoTexture != null)
                {
                    _lookup[entry.name.Trim()] = entry.albedoTexture;
                }
            }
        }

        public bool SetExpression(ExpressionType expression)
        {
            return SetExpression(expression.ToString().ToLowerInvariant());
        }

        public bool SetExpression(string expressionName)
        {
            if (string.IsNullOrEmpty(expressionName))
            {
                return false;
            }

            if (_lookup == null || _propBlock == null)
            {
                Initialize();
            }

            string key = expressionName.Trim();
            if (!_lookup.TryGetValue(key, out Texture2D tex) || tex == null)
            {
                Debug.LogWarning($"[FaceExpressionSwapper] Unknown or unassigned expression '{expressionName}' on '{name}'.", this);
                return false;
            }

            if (targetRenderers == null || targetRenderers.Length == 0)
            {
                return false;
            }

            for (int i = 0; i < targetRenderers.Length; i++)
            {
                Renderer r = targetRenderers[i];
                if (r == null) continue;

                r.GetPropertyBlock(_propBlock, materialIndex);
                _propBlock.SetTexture(_baseMapId, tex);
                _propBlock.SetTexture(_mainTexId, tex);
                r.SetPropertyBlock(_propBlock, materialIndex);
            }

            _currentExpression = key;
            return true;
        }

        public void RegisterExpression(string expressionName, Texture2D texture)
        {
            if (string.IsNullOrEmpty(expressionName) || texture == null) return;
            if (_lookup == null) Initialize();

            string key = expressionName.Trim();
            _lookup[key] = texture;

            for (int i = 0; i < expressions.Count; i++)
            {
                if (string.Equals(expressions[i].name, key, StringComparison.OrdinalIgnoreCase))
                {
                    expressions[i] = new ExpressionEntry { name = key, albedoTexture = texture };
                    return;
                }
            }
            expressions.Add(new ExpressionEntry { name = key, albedoTexture = texture });
        }
    }
}
