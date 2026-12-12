using System.Collections.Generic;
using UnityEngine;

/// <summary>
/// Forge3D Mobile 3D Pipeline — Runtime Modular Equipment & Clothes Attacher.
/// Attach this component to any Forge3D Humanoid character root to dynamically equip/unequip
/// modular `clothes` prefabs (jackets, vests, pants, backpacks, accessories) at zero extra draw-call cost
/// beyond each active slot's single mobile LODGroup.
/// </summary>
public class ModularEquipmentAttacher : MonoBehaviour
{
    [Tooltip("Root transform containing the character's animated bone hierarchy (defaults to this transform).")]
    [SerializeField] private Transform skeletonRoot = null;

    private readonly Dictionary<string, Transform> _boneLookup = new Dictionary<string, Transform>();
    private readonly Dictionary<string, GameObject> _equipped = new Dictionary<string, GameObject>();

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

    /// <summary>
    /// Instantiates a Forge3D modular clothing prefab under a named slot (replacing any existing item in that slot)
    /// and rebinds every SkinnedMeshRenderer LOD0/1/2 bone array by bone name onto this character's skeleton.
    /// </summary>
    public GameObject Equip(GameObject clothingPrefab, string slot = "default")
    {
        if (clothingPrefab == null)
            return null;
        if (_boneLookup.Count == 0)
            BuildBoneLookup();

        Unequip(slot);

        Transform root = skeletonRoot != null ? skeletonRoot : transform;
        GameObject instance = Instantiate(clothingPrefab, root, false);
        instance.name = $"{clothingPrefab.name}_{slot}";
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
        for (int i = 0; i < instance.transform.childCount; i++)
        {
            Transform child = instance.transform.GetChild(i);
            if (child.name == "Armature" || child.name.ToLowerInvariant().Contains("armature"))
                Destroy(child.gameObject);
        }

        _equipped[slot] = instance;
        return instance;
    }

    /// <summary>Unequips and destroys the modular garment currently occupying `slot`.</summary>
    public void Unequip(string slot = "default")
    {
        if (_equipped.TryGetValue(slot, out GameObject existing) && existing != null)
            Destroy(existing);
        _equipped.Remove(slot);
    }

    /// <summary>Unequips all modular equipment slots.</summary>
    public void UnequipAll()
    {
        foreach (var kv in _equipped)
        {
            if (kv.Value != null)
                Destroy(kv.Value);
        }
        _equipped.Clear();
    }
}
