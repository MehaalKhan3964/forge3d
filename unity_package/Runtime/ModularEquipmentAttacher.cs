using System;
using System.Collections.Generic;
using UnityEngine;

/// <summary>
/// Forge3D Mobile 3D Pipeline — Runtime Modular Equipment & Clothes Attacher.
/// Attach this component to any Forge3D Humanoid character root to dynamically equip/unequip
/// modular `clothes` prefabs (hair, hands, tops, bottoms, shoes, accessories) and rigid bone props
/// at zero extra draw-call cost beyond each active slot's single mobile LODGroup.
/// </summary>
public class ModularEquipmentAttacher : MonoBehaviour
{
    /// <summary>Standard Forge3D modular equipment slots.</summary>
    public enum ModularSlot
    {
        Head = 0,
        Hair = 1,
        Hands = 2,
        Top = 3,
        Bottom = 4,
        Shoes = 5,
        Accessory = 6
    }

    [Serializable]
    public struct BaseRegionBinding
    {
        public ModularSlot slot;
        public GameObject[] objects;
        public Renderer[] renderers;
    }

    private static readonly Dictionary<string, string[]> SlotRegionKeywords =
        new Dictionary<string, string[]>(StringComparer.OrdinalIgnoreCase)
        {
            { "head", new[] { "head", "face" } },
            { "hair", new[] { "hair" } },
            { "hands", new[] { "hand", "hands", "glove" } },
            { "top", new[] { "top", "torso", "chest", "shirt", "tunic", "vest" } },
            { "bottom", new[] { "bottom", "legs", "pelvis", "pants", "trousers", "cargo" } },
            { "shoes", new[] { "shoes", "shoe", "foot", "feet", "sneaker", "boot" } },
            { "accessory", new[] { "accessory", "pack", "bag", "strap", "backpack" } },
        };

    [Tooltip("Root transform containing the character's animated bone hierarchy (defaults to this transform).")]
    [SerializeField] private Transform skeletonRoot = null;

    [Tooltip("Optional explicit base-body renderers/objects toggled by SetBaseRegionsVisible when modular slots are equipped.")]
    [SerializeField] private List<BaseRegionBinding> baseRegionBindings = new List<BaseRegionBinding>();

    private readonly Dictionary<string, Transform> _boneLookup = new Dictionary<string, Transform>();
    private readonly Dictionary<string, GameObject> _equipped = new Dictionary<string, GameObject>(StringComparer.OrdinalIgnoreCase);

    /// <summary>Number of currently equipped non-null modular or rigid-prop slots.</summary>
    public int EquippedSlotCount
    {
        get
        {
            int count = 0;
            foreach (var kv in _equipped)
            {
                if (kv.Value != null)
                    count++;
            }
            return count;
        }
    }

    private void Awake()
    {
        BuildBoneLookup();
    }

    /// <summary>Rebuilds the bone-name map from skeletonRoot (call if hierarchy changes at runtime).</summary>
    public void BuildBoneLookup()
    {
        _boneLookup.Clear();
        Transform root = skeletonRoot != null ? skeletonRoot : transform;
        Transform[] transforms = root.GetComponentsInChildren<Transform>(true);
        for (int i = 0; i < transforms.Length; i++)
        {
            Transform t = transforms[i];
            if (!_boneLookup.ContainsKey(t.name))
                _boneLookup.Add(t.name, t);
        }
    }

    private static string SlotToKey(ModularSlot slot)
    {
        return slot.ToString().ToLowerInvariant();
    }

    private static void DestroySafe(GameObject target)
    {
        if (target == null)
            return;
        if (Application.isPlaying)
            Destroy(target);
        else
            DestroyImmediate(target);
    }

    /// <summary>
    /// Instantiates a Forge3D modular clothing prefab under a typed ModularSlot (replacing any existing item in that slot)
    /// and rebinds every SkinnedMeshRenderer LOD0/1/2 bone array by bone name onto this character's skeleton.
    /// </summary>
    public GameObject Equip(GameObject prefab, ModularSlot slot)
    {
        return Equip(prefab, SlotToKey(slot));
    }

    /// <summary>
    /// Instantiates a Forge3D modular clothing prefab under a named slot (replacing any existing item in that slot)
    /// and rebinds every SkinnedMeshRenderer LOD0/1/2 bone array by bone name onto this character's skeleton.
    /// </summary>
    public GameObject Equip(GameObject clothingPrefab, string slot = "default")
    {
        if (clothingPrefab == null)
            return null;
        string slotKey = string.IsNullOrEmpty(slot) ? "default" : slot.Trim();
        if (_boneLookup.Count == 0)
            BuildBoneLookup();

        Unequip(slotKey);

        Transform root = skeletonRoot != null ? skeletonRoot : transform;
        GameObject instance = Instantiate(clothingPrefab, root, false);
        instance.name = $"{clothingPrefab.name}_{slotKey}";
        instance.transform.localPosition = Vector3.zero;
        instance.transform.localRotation = Quaternion.identity;
        instance.transform.localScale = Vector3.one;

        // Rebind every SkinnedMeshRenderer (LOD0, LOD1, LOD2) onto target bone hierarchy
        SkinnedMeshRenderer[] renderers = instance.GetComponentsInChildren<SkinnedMeshRenderer>(true);
        for (int r = 0; r < renderers.Length; r++)
        {
            SkinnedMeshRenderer smr = renderers[r];
            Transform[] srcBones = smr.bones;
            Transform[] mappedBones = new Transform[srcBones.Length];
            for (int b = 0; b < srcBones.Length; b++)
            {
                if (srcBones[b] != null && _boneLookup.TryGetValue(srcBones[b].name, out Transform targetBone))
                    mappedBones[b] = targetBone;
                else
                    mappedBones[b] = srcBones[b];
            }
            smr.bones = mappedBones;

            if (smr.rootBone != null && _boneLookup.TryGetValue(smr.rootBone.name, out Transform targetRoot))
                smr.rootBone = targetRoot;
        }

        // Remove duplicate Armature bone transforms inside the equipped child so only meshes & LODGroup stay
        for (int i = instance.transform.childCount - 1; i >= 0; i--)
        {
            Transform child = instance.transform.GetChild(i);
            if (child.name == "Armature" || child.name.ToLowerInvariant().Contains("armature"))
                DestroySafe(child.gameObject);
        }

        _equipped[slotKey] = instance;
        return instance;
    }

    /// <summary>
    /// Attaches a rigid prop prefab directly to a named bone transform (e.g., RightHand, LeftHand, Head)
    /// under `slot`, replacing any previous item in that slot.
    /// </summary>
    public GameObject AttachRigidToBone(
        GameObject propPrefab,
        string boneName,
        string slot,
        Vector3 localPos,
        Vector3 localEuler)
    {
        if (propPrefab == null)
            return null;
        string slotKey = string.IsNullOrEmpty(slot) ? "default" : slot.Trim();
        if (_boneLookup.Count == 0)
            BuildBoneLookup();

        Unequip(slotKey);

        Transform parentBone = skeletonRoot != null ? skeletonRoot : transform;
        if (!string.IsNullOrEmpty(boneName) && _boneLookup.TryGetValue(boneName, out Transform foundBone) && foundBone != null)
        {
            parentBone = foundBone;
        }
        else if (!string.IsNullOrEmpty(boneName))
        {
            Debug.LogWarning($"[ModularEquipmentAttacher] Bone '{boneName}' not found on '{name}'; attaching '{propPrefab.name}' to root.", this);
        }

        GameObject instance = Instantiate(propPrefab, parentBone, false);
        instance.name = $"{propPrefab.name}_{slotKey}";
        instance.transform.localPosition = localPos;
        instance.transform.localRotation = Quaternion.Euler(localEuler);
        instance.transform.localScale = Vector3.one;

        _equipped[slotKey] = instance;
        return instance;
    }

    /// <summary>Typed ModularSlot overload for AttachRigidToBone.</summary>
    public GameObject AttachRigidToBone(
        GameObject propPrefab,
        string boneName,
        ModularSlot slot,
        Vector3 localPos,
        Vector3 localEuler)
    {
        return AttachRigidToBone(propPrefab, boneName, SlotToKey(slot), localPos, localEuler);
    }

    /// <summary>Returns the currently equipped GameObject in `slot`, or null if empty.</summary>
    public GameObject GetEquipped(ModularSlot slot)
    {
        return GetEquipped(SlotToKey(slot));
    }

    /// <summary>Returns the currently equipped GameObject in `slot`, or null if empty.</summary>
    public GameObject GetEquipped(string slot)
    {
        if (string.IsNullOrEmpty(slot))
            return null;
        if (_equipped.TryGetValue(slot.Trim(), out GameObject existing) && existing != null)
            return existing;
        return null;
    }

    /// <summary>Shows or hides base-body sub-regions corresponding to a typed ModularSlot.</summary>
    public void SetBaseRegionsVisible(ModularSlot slot, bool visible)
    {
        bool matchedExplicit = false;
        for (int i = 0; i < baseRegionBindings.Count; i++)
        {
            BaseRegionBinding binding = baseRegionBindings[i];
            if (binding.slot != slot)
                continue;
            matchedExplicit = true;
            if (binding.objects != null)
            {
                for (int o = 0; o < binding.objects.Length; o++)
                {
                    if (binding.objects[o] != null)
                        binding.objects[o].SetActive(visible);
                }
            }
            if (binding.renderers != null)
            {
                for (int r = 0; r < binding.renderers.Length; r++)
                {
                    if (binding.renderers[r] != null)
                        binding.renderers[r].enabled = visible;
                }
            }
        }

        if (!matchedExplicit)
            SetBaseRegionsVisible(SlotToKey(slot), visible);
    }

    /// <summary>Shows or hides multiple base-body sub-regions for the provided slots.</summary>
    public void SetBaseRegionsVisible(bool visible, params ModularSlot[] slots)
    {
        if (slots == null)
            return;
        for (int i = 0; i < slots.Length; i++)
            SetBaseRegionsVisible(slots[i], visible);
    }

    /// <summary>Shows or hides base-body child renderers/objects whose name matches the given region or slot key.</summary>
    public void SetBaseRegionsVisible(string regionName, bool visible)
    {
        if (string.IsNullOrEmpty(regionName))
            return;
        string key = regionName.Trim();
        string[] keywords = SlotRegionKeywords.TryGetValue(key, out string[] mapped)
            ? mapped
            : new[] { key };

        var equippedRoots = new HashSet<Transform>();
        foreach (var kv in _equipped)
        {
            if (kv.Value != null)
                equippedRoots.Add(kv.Value.transform);
        }

        Transform root = skeletonRoot != null ? skeletonRoot : transform;
        Renderer[] renderers = root.GetComponentsInChildren<Renderer>(true);
        for (int i = 0; i < renderers.Length; i++)
        {
            Renderer r = renderers[i];
            if (r == null || IsDescendantOfAny(r.transform, equippedRoots))
                continue;

            string rName = r.gameObject.name;
            for (int k = 0; k < keywords.Length; k++)
            {
                if (rName.IndexOf(keywords[k], StringComparison.OrdinalIgnoreCase) >= 0)
                {
                    r.enabled = visible;
                    break;
                }
            }
        }
    }

    private static bool IsDescendantOfAny(Transform candidate, HashSet<Transform> roots)
    {
        Transform cur = candidate;
        while (cur != null)
        {
            if (roots.Contains(cur))
                return true;
            cur = cur.parent;
        }
        return false;
    }

    /// <summary>Unequips and destroys the modular garment currently occupying `slot`.</summary>
    public void Unequip(ModularSlot slot)
    {
        Unequip(SlotToKey(slot));
    }

    /// <summary>Unequips and destroys the modular garment currently occupying `slot`.</summary>
    public void Unequip(string slot = "default")
    {
        string slotKey = string.IsNullOrEmpty(slot) ? "default" : slot.Trim();
        if (_equipped.TryGetValue(slotKey, out GameObject existing) && existing != null)
            DestroySafe(existing);
        _equipped.Remove(slotKey);
    }

    /// <summary>Unequips all modular equipment slots.</summary>
    public void UnequipAll()
    {
        foreach (var kv in _equipped)
        {
            if (kv.Value != null)
                DestroySafe(kv.Value);
        }
        _equipped.Clear();
    }
}
