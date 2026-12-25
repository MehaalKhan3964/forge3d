#if UNITY_EDITOR
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using UnityEditor;
using UnityEngine;

/// <summary>
/// Forge3D Mobile 3D Pipeline — Unity 6 (6000.6.5f1) Mobile URP AssetPostprocessor,
/// Prefab / LODGroup Builder, and Headless Batchmode Verifier.
///
/// Drop this script into any Unity 6 project's Assets/Editor/ folder.
/// Any Forge3D exported folder containing asset_manifest.json + <name>.fbx + textures/
/// will be automatically configured for Mobile URP (ASTC, 4-bone skinning, Humanoid/Generic
/// rig, Medium compression, Read/Write Off) and can be turned into a 1–4 LOD Mobile Prefab via:
///   Tools -> Forge3D -> Build Mobile Prefab
/// </summary>
public class Forge3DMobileImporter : AssetPostprocessor
{
    private const string ManifestFileName = "asset_manifest.json";

#pragma warning disable 0649
    [Serializable]
    private class ManifestRig
    {
        public string unity_animation_type;
        public string armature_name;
        public int bone_count;
        public string[] bones;
        public int max_skin_weights;
    }

    private struct HumanoidBoneEntry
    {
        public HumanBodyBones bodyBone;
        public string fbxBoneName;
        public bool isFinger;

        public HumanoidBoneEntry(HumanBodyBones bodyBone, string fbxBoneName, bool isFinger = false)
        {
            this.bodyBone = bodyBone;
            this.fbxBoneName = fbxBoneName;
            this.isFinger = isFinger;
        }
    }

    // 28-Bone Forge3D Humanoid Mecanim Map (22 core + 6 mobile thumb/index/middle proximal bones)
    private static readonly HumanoidBoneEntry[] Forge3DHumanoidBones = new[]
    {
        new HumanoidBoneEntry(HumanBodyBones.Hips, "Hips"),
        new HumanoidBoneEntry(HumanBodyBones.Spine, "Spine"),
        new HumanoidBoneEntry(HumanBodyBones.Chest, "Chest"),
        new HumanoidBoneEntry(HumanBodyBones.UpperChest, "UpperChest"),
        new HumanoidBoneEntry(HumanBodyBones.Neck, "Neck"),
        new HumanoidBoneEntry(HumanBodyBones.Head, "Head"),
        new HumanoidBoneEntry(HumanBodyBones.LeftShoulder, "LeftShoulder"),
        new HumanoidBoneEntry(HumanBodyBones.LeftUpperArm, "LeftUpperArm"),
        new HumanoidBoneEntry(HumanBodyBones.LeftLowerArm, "LeftLowerArm"),
        new HumanoidBoneEntry(HumanBodyBones.LeftHand, "LeftHand"),
        new HumanoidBoneEntry(HumanBodyBones.RightShoulder, "RightShoulder"),
        new HumanoidBoneEntry(HumanBodyBones.RightUpperArm, "RightUpperArm"),
        new HumanoidBoneEntry(HumanBodyBones.RightLowerArm, "RightLowerArm"),
        new HumanoidBoneEntry(HumanBodyBones.RightHand, "RightHand"),
        new HumanoidBoneEntry(HumanBodyBones.LeftUpperLeg, "LeftUpperLeg"),
        new HumanoidBoneEntry(HumanBodyBones.LeftLowerLeg, "LeftLowerLeg"),
        new HumanoidBoneEntry(HumanBodyBones.LeftFoot, "LeftFoot"),
        new HumanoidBoneEntry(HumanBodyBones.LeftToes, "LeftToes"),
        new HumanoidBoneEntry(HumanBodyBones.RightUpperLeg, "RightUpperLeg"),
        new HumanoidBoneEntry(HumanBodyBones.RightLowerLeg, "RightLowerLeg"),
        new HumanoidBoneEntry(HumanBodyBones.RightFoot, "RightFoot"),
        new HumanoidBoneEntry(HumanBodyBones.RightToes, "RightToes"),
        new HumanoidBoneEntry(HumanBodyBones.LeftThumbProximal, "LeftThumbProximal", true),
        new HumanoidBoneEntry(HumanBodyBones.LeftIndexProximal, "LeftIndexProximal", true),
        new HumanoidBoneEntry(HumanBodyBones.LeftMiddleProximal, "LeftMiddleProximal", true),
        new HumanoidBoneEntry(HumanBodyBones.RightThumbProximal, "RightThumbProximal", true),
        new HumanoidBoneEntry(HumanBodyBones.RightIndexProximal, "RightIndexProximal", true),
        new HumanoidBoneEntry(HumanBodyBones.RightMiddleProximal, "RightMiddleProximal", true),
    };

    private static readonly string[] MandatoryHumanoidBones = new[]
    {
        "Hips", "Spine", "Head",
        "LeftUpperArm", "LeftLowerArm", "LeftHand",
        "RightUpperArm", "RightLowerArm", "RightHand",
        "LeftUpperLeg", "LeftLowerLeg", "LeftFoot",
        "RightUpperLeg", "RightLowerLeg", "RightFoot",
    };

    [Serializable]
    private class ManifestLods
    {
        public string[] names;
        public float[] screen_relative_heights;
    }

    [Serializable]
    private class ManifestTextures
    {
        public string albedo;
        public string normal;
        public string mask_orm;
        public string ao;
        public string emission;
    }

    [Serializable]
    private class Forge3DManifest
    {
        public string schema_version;
        public string device;
        public string name;
        public string type;
        public string style;
        public float quad_ratio;
        public bool weighted_normals;
        public bool preserved_trim_uvs;
        public string fbx_file;
        public string material_name;
        public string urp_shader;
        public ManifestRig rig;
        public ManifestLods lods;
        public ManifestTextures textures;
    }
#pragma warning restore 0649

    // -----------------------------------------------------------------------
    // Manifest Discovery
    // -----------------------------------------------------------------------

    private static string FindManifestPathForAsset(string assetPath)
    {
        if (string.IsNullOrEmpty(assetPath))
            return null;

        string dir = Path.GetDirectoryName(assetPath);
        if (string.IsNullOrEmpty(dir))
            return null;

        // Check same directory (FBX)
        string sameDir = Path.Combine(dir, ManifestFileName);
        if (File.Exists(sameDir))
            return sameDir;

        // Check parent directory (textures/*.png)
        string parentDir = Path.GetDirectoryName(dir);
        if (!string.IsNullOrEmpty(parentDir))
        {
            string parentManifest = Path.Combine(parentDir, ManifestFileName);
            if (File.Exists(parentManifest))
                return parentManifest;
        }

        return null;
    }

    private static Forge3DManifest LoadManifest(string manifestPath)
    {
        try
        {
            string json = File.ReadAllText(manifestPath);
            return JsonUtility.FromJson<Forge3DManifest>(json);
        }
        catch (Exception ex)
        {
            Debug.LogWarning($"[Forge3D] Failed to parse {manifestPath}: {ex.Message}");
            return null;
        }
    }

    // -----------------------------------------------------------------------
    // Texture Postprocessing (Android ASTC 6x6 Albedo/Mask, ASTC 4x4 Normal)
    // -----------------------------------------------------------------------

    private void OnPreprocessTexture()
    {
        string manifestPath = FindManifestPathForAsset(assetPath);
        if (string.IsNullOrEmpty(manifestPath))
            return;

        TextureImporter importer = assetImporter as TextureImporter;
        if (importer == null)
            return;

        string fileName = Path.GetFileName(assetPath).ToLowerInvariant();
        // Skip the QA contact sheet PNG so it stays readable/full-res for Editor preview
        if (fileName.Contains("strict_judge"))
            return;

        bool isNormal = fileName.Contains("normal");
        bool isMask = fileName.Contains("mask") || fileName.Contains("orm") || fileName == "ao.png";
        bool isEmission = fileName.Contains("emiss");

        importer.isReadable = false;
        importer.mipmapEnabled = true;
        importer.streamingMipmaps = true;
        importer.maxTextureSize = 1024;
        importer.textureCompression = TextureImporterCompression.Compressed;

        if (isNormal)
        {
            importer.textureType = TextureImporterType.NormalMap;
            importer.sRGBTexture = false;
        }
        else if (isMask)
        {
            importer.textureType = TextureImporterType.Default;
            importer.sRGBTexture = false;
        }
        else
        {
            importer.textureType = TextureImporterType.Default;
            importer.sRGBTexture = true;
        }
        if (isEmission)
        {
            importer.sRGBTexture = true;
        }

        // Android Mobile ASTC settings
        TextureImporterPlatformSettings android = importer.GetPlatformTextureSettings("Android");
        android.name = "Android";
        android.overridden = true;
        android.maxTextureSize = 1024;
        android.format = isNormal ? TextureImporterFormat.ASTC_4x4 : TextureImporterFormat.ASTC_6x6;
        android.compressionQuality = 50;
        importer.SetPlatformTextureSettings(android);

        // iOS Mobile ASTC settings
        TextureImporterPlatformSettings ios = importer.GetPlatformTextureSettings("iPhone");
        ios.name = "iPhone";
        ios.overridden = true;
        ios.maxTextureSize = 1024;
        ios.format = isNormal ? TextureImporterFormat.ASTC_4x4 : TextureImporterFormat.ASTC_6x6;
        ios.compressionQuality = 50;
        importer.SetPlatformTextureSettings(ios);
    }

    // -----------------------------------------------------------------------
    // Model Postprocessing (Rig, 4-Bone Skinning, Medium Compression, RW Off)
    // -----------------------------------------------------------------------

    private void OnPreprocessModel()
    {
        string manifestPath = FindManifestPathForAsset(assetPath);
        if (string.IsNullOrEmpty(manifestPath))
            return;

        ModelImporter importer = assetImporter as ModelImporter;
        if (importer == null)
            return;

        Forge3DManifest manifest = LoadManifest(manifestPath);
        if (manifest == null)
            return;

        bool isFaceted = string.Equals(manifest.style, "faceted", StringComparison.OrdinalIgnoreCase);
        bool isStylizedQuad = string.Equals(manifest.style, "stylized_quad", StringComparison.OrdinalIgnoreCase);

        // Mesh & Geometry optimization for Mobile
        importer.isReadable = false;
        importer.meshCompression = ModelImporterMeshCompression.Medium;
        importer.optimizeMeshPolygons = true;
        importer.optimizeMeshVertices = true;
        importer.importCameras = false;
        importer.importLights = false;
        importer.importAnimation = false;
        importer.importVisibility = false;
        if (isStylizedQuad || manifest.weighted_normals)
        {
            importer.importNormals = ModelImporterNormals.Import;
        }
        else if (isFaceted)
        {
            importer.importNormals = ModelImporterNormals.Calculate;
            importer.normalSmoothingAngle = 0f;
        }
        else
        {
            importer.importNormals = ModelImporterNormals.Import;
        }
        importer.importTangents = ModelImporterTangents.CalculateMikk;

        // Skinning cap: strictly <= 4 influences/vertex
        importer.skinWeights = ModelImporterSkinWeights.Standard;
        importer.maxBonesPerVertex = 4;

        // Rig setup
        string assetType = (manifest.type ?? "humanoid").ToLowerInvariant();
        string animType = (manifest.rig != null ? manifest.rig.unity_animation_type : "") ?? "";
        if (assetType == "humanoid" || assetType == "hero" || assetType == "npc")
        {
            importer.animationType = ModelImporterAnimationType.Human;
            importer.avatarSetup = ModelImporterAvatarSetup.CreateFromThisModel;
            importer.optimizeGameObjects = false;
            ConfigureForge3DHumanDescription(importer, manifest);
        }
        else if (assetType == "clothes")
        {
            bool hasFullHumanoid = HasMandatoryHumanoidBones(manifest);
            bool useHuman = string.Equals(animType, "Humanoid", StringComparison.OrdinalIgnoreCase) && hasFullHumanoid;
            importer.animationType = useHuman ? ModelImporterAnimationType.Human : ModelImporterAnimationType.Generic;
            importer.avatarSetup = useHuman ? ModelImporterAvatarSetup.CreateFromThisModel : ModelImporterAvatarSetup.NoAvatar;
            importer.optimizeGameObjects = false;
            if (useHuman)
                ConfigureForge3DHumanDescription(importer, manifest);
        }
        else if (assetType == "creature")
        {
            importer.animationType = ModelImporterAnimationType.Generic;
            importer.avatarSetup = ModelImporterAvatarSetup.CreateFromThisModel;
        }
        else
        {
            bool hasBones = manifest.rig != null && manifest.rig.bone_count > 0;
            importer.animationType = hasBones ? ModelImporterAnimationType.Generic : ModelImporterAnimationType.None;
            if (hasBones)
                importer.avatarSetup = ModelImporterAvatarSetup.CreateFromThisModel;
        }
    }

    private static bool HasMandatoryHumanoidBones(Forge3DManifest manifest)
    {
        if (manifest == null || manifest.rig == null || manifest.rig.bones == null || manifest.rig.bones.Length == 0)
            return false;
        var boneSet = new HashSet<string>(manifest.rig.bones, StringComparer.OrdinalIgnoreCase);
        for (int i = 0; i < MandatoryHumanoidBones.Length; i++)
        {
            if (!boneSet.Contains(MandatoryHumanoidBones[i]))
                return false;
        }
        return true;
    }

    private static void ConfigureForge3DHumanDescription(ModelImporter importer, Forge3DManifest manifest)
    {
        HashSet<string> manifestBoneSet = null;
        if (manifest != null && manifest.rig != null && manifest.rig.bones != null && manifest.rig.bones.Length > 0)
            manifestBoneSet = new HashSet<string>(manifest.rig.bones, StringComparer.OrdinalIgnoreCase);

        bool includeFingersByCount = manifest != null && manifest.rig != null && manifest.rig.bone_count >= 28;
        string[] traitNames = HumanTrait.BoneName;

        var humanBones = new List<HumanBone>(Forge3DHumanoidBones.Length);
        for (int i = 0; i < Forge3DHumanoidBones.Length; i++)
        {
            HumanoidBoneEntry entry = Forge3DHumanoidBones[i];
            if (manifestBoneSet != null)
            {
                if (!manifestBoneSet.Contains(entry.fbxBoneName))
                    continue;
            }
            else if (entry.isFinger && !includeFingersByCount)
            {
                continue;
            }

            int traitIdx = (int)entry.bodyBone;
            string humanName = (traitNames != null && traitIdx >= 0 && traitIdx < traitNames.Length)
                ? traitNames[traitIdx]
                : entry.bodyBone.ToString();

            var hb = new HumanBone
            {
                humanName = humanName,
                boneName = entry.fbxBoneName,
            };
            hb.limit.useDefaultValues = true;
            humanBones.Add(hb);
        }

        HumanDescription desc = importer.humanDescription;
        desc.human = humanBones.ToArray();
        desc.upperArmTwist = 0.5f;
        desc.lowerArmTwist = 0.5f;
        desc.upperLegTwist = 0.5f;
        desc.lowerLegTwist = 0.5f;
        desc.armStretch = 0.05f;
        desc.legStretch = 0.05f;
        desc.feetSpacing = 0.0f;
        desc.hasTranslationDoF = false;
        importer.humanDescription = desc;
    }

    // -----------------------------------------------------------------------
    // Editor Menu: Tools -> Forge3D -> Build Mobile Prefab
    // -----------------------------------------------------------------------

    [MenuItem("Tools/Forge3D/Build Mobile Prefab")]
    public static void BuildMobilePrefabMenu()
    {
        UnityEngine.Object[] selection = Selection.objects;
        int built = 0;

        foreach (UnityEngine.Object obj in selection)
        {
            string path = AssetDatabase.GetAssetPath(obj);
            if (string.IsNullOrEmpty(path))
                continue;

            if (AssetDatabase.IsValidFolder(path))
            {
                string[] guids = AssetDatabase.FindAssets("t:Model", new[] { path });
                foreach (string g in guids)
                {
                    string fbxPath = AssetDatabase.GUIDToAssetPath(g);
                    if (BuildMobilePrefabForFbx(fbxPath) != null)
                        built++;
                }
            }
            else if (path.EndsWith(".fbx", StringComparison.OrdinalIgnoreCase))
            {
                if (BuildMobilePrefabForFbx(path) != null)
                    built++;
            }
        }

        if (built == 0)
        {
            // Fallback: build all Forge3D bundles found anywhere under Assets/
            built = BuildAllMobilePrefabsInProject();
        }

        Debug.Log($"[Forge3D] Built {built} Mobile URP Prefab(s).");
    }

    public static int BuildAllMobilePrefabsInProject()
    {
        int count = 0;
        string[] manifestFiles = Directory.GetFiles(Application.dataPath, ManifestFileName, SearchOption.AllDirectories);
        foreach (string fullManifest in manifestFiles)
        {
            string relDir = "Assets" + Path.GetDirectoryName(fullManifest).Substring(Application.dataPath.Length).Replace('\\', '/');
            Forge3DManifest m = LoadManifest(fullManifest);
            if (m == null || string.IsNullOrEmpty(m.fbx_file))
                continue;
            string fbxAssetPath = relDir + "/" + m.fbx_file;
            if (File.Exists(Path.Combine(Path.GetDirectoryName(fullManifest), m.fbx_file)))
            {
                if (BuildMobilePrefabForFbx(fbxAssetPath) != null)
                    count++;
            }
        }
        return count;
    }

    public static GameObject BuildMobilePrefabForFbx(string fbxAssetPath)
    {
        string manifestPath = FindManifestPathForAsset(fbxAssetPath);
        if (string.IsNullOrEmpty(manifestPath))
        {
            Debug.LogWarning($"[Forge3D] No {ManifestFileName} next to {fbxAssetPath}; skipping.");
            return null;
        }

        Forge3DManifest manifest = LoadManifest(manifestPath);
        if (manifest == null)
            return null;

        // The bundle also contains editing copies. Only build the manifest's runtime FBX.
        if (!string.Equals(Path.GetFileName(fbxAssetPath), manifest.fbx_file, StringComparison.OrdinalIgnoreCase))
            return null;
        GameObject fbxPrefab = AssetDatabase.LoadAssetAtPath<GameObject>(fbxAssetPath);
        if (fbxPrefab == null)
        {
            Debug.LogError($"[Forge3D] Could not load FBX asset at {fbxAssetPath}");
            return null;
        }

        string folderAssetPath = Path.GetDirectoryName(fbxAssetPath).Replace('\\', '/');
        string assetName = string.IsNullOrEmpty(manifest.name) ? Path.GetFileNameWithoutExtension(fbxAssetPath) : manifest.name;

        // 1. Create or update URP Lit / Simple Lit Material (with Standard fallback if URP not installed)
        Material mat = CreateOrUpdateMobileMaterial(folderAssetPath, assetName, manifest);

        // 2. Instantiate FBX into temporary scene hierarchy
        GameObject root = PrefabUtility.InstantiatePrefab(fbxPrefab) as GameObject;
        if (root == null)
            root = UnityEngine.Object.Instantiate(fbxPrefab);
        root.name = assetName + "_Mobile";

        try
        {
            string[] names = manifest.lods?.names;
            float[] heights = manifest.lods?.screen_relative_heights;
            if (names == null || names.Length < 1 || names.Length > 4 ||
                heights == null || heights.Length != names.Length)
            {
                Debug.LogError($"[Forge3D] Invalid LOD names or screen heights on {assetName}. Re-export the asset.");
                return null;
            }
            var groups = new Dictionary<string, List<Renderer>>(StringComparer.OrdinalIgnoreCase);
            for (int i = 0; i < names.Length; i++)
            {
                if (string.IsNullOrEmpty(names[i]) || groups.ContainsKey(names[i]) ||
                    !(heights[i] > 0f && heights[i] < (i == 0 ? 1f : heights[i - 1])))
                {
                    Debug.LogError($"[Forge3D] Invalid LOD{i} on {assetName}.");
                    return null;
                }
                groups.Add(names[i], new List<Renderer>());
            }

            Renderer[] allRenderers = root.GetComponentsInChildren<Renderer>(true);
            foreach (Renderer r in allRenderers)
            {
                string rName = r.gameObject.name.ToUpperInvariant();
                if (rName.EndsWith("_COL"))
                {
                    // Convert collider mesh to convex MeshCollider and hide visual renderer
                    Mesh colMesh = null;
                    MeshFilter mf = r.GetComponent<MeshFilter>();
                    if (mf != null)
                        colMesh = mf.sharedMesh;
                    else
                    {
                        SkinnedMeshRenderer smr = r as SkinnedMeshRenderer;
                        if (smr != null)
                            colMesh = smr.sharedMesh;
                    }

                    r.enabled = false;
                    if (colMesh != null)
                    {
                        MeshCollider mc = r.gameObject.GetComponent<MeshCollider>();
                        if (mc == null)
                            mc = r.gameObject.AddComponent<MeshCollider>();
                        mc.sharedMesh = colMesh;
                        mc.convex = true;
                    }
                    continue;
                }

                // Assign mobile URP material
                if (mat != null)
                {
                    Material[] mats = new Material[Mathf.Max(1, r.sharedMaterials.Length)];
                    for (int i = 0; i < mats.Length; i++)
                        mats[i] = mat;
                    r.sharedMaterials = mats;
                }

                if (!groups.TryGetValue(rName, out var group))
                {
                    Debug.LogError($"[Forge3D] Unexpected renderer {r.name} on {assetName}.");
                    return null;
                }
                group.Add(r);
            }

            var levels = new LOD[names.Length];
            for (int i = 0; i < names.Length; i++)
            {
                var renderers = groups[names[i]];
                if (renderers.Count == 0)
                {
                    Debug.LogError($"[Forge3D] Missing renderer {names[i]} on {assetName}.");
                    return null;
                }
                levels[i] = new LOD(heights[i], renderers.ToArray());
            }
            LODGroup lodGroup = root.GetComponent<LODGroup>();
            if (lodGroup == null)
                lodGroup = root.AddComponent<LODGroup>();
            lodGroup.SetLODs(levels);
            lodGroup.RecalculateBounds();

            // 4. Save Mobile Prefab
            string prefabAssetPath = $"{folderAssetPath}/{assetName}_Mobile.prefab";
            GameObject savedPrefab = PrefabUtility.SaveAsPrefabAsset(root, prefabAssetPath);
            AssetDatabase.SaveAssets();
            Debug.Log($"[Forge3D] Saved Mobile Prefab: {prefabAssetPath} (LODs={levels.Length}, Material={(mat != null ? mat.name : "None")})");
            return savedPrefab;
        }
        finally
        {
            UnityEngine.Object.DestroyImmediate(root);
        }
    }

    private static Material CreateOrUpdateMobileMaterial(string folderAssetPath, string assetName, Forge3DManifest manifest)
    {
        bool isFaceted = string.Equals(manifest.style, "faceted", StringComparison.OrdinalIgnoreCase);
        bool isStylizedQuad = string.Equals(manifest.style, "stylized_quad", StringComparison.OrdinalIgnoreCase);
        bool isProp = string.Equals(manifest.type, "prop", StringComparison.OrdinalIgnoreCase);

        Shader shader = null;
        if (!string.IsNullOrEmpty(manifest.urp_shader))
            shader = Shader.Find(manifest.urp_shader);
        if (shader == null)
            shader = Shader.Find("Universal Render Pipeline/Simple Lit");
        if (shader == null)
            shader = Shader.Find("Universal Render Pipeline/Lit");
        if (shader == null)
            shader = Shader.Find("Standard");

        string matPath = $"{folderAssetPath}/{assetName}_Mat.mat";
        Material mat = AssetDatabase.LoadAssetAtPath<Material>(matPath);
        if (mat == null)
        {
            mat = new Material(shader);
            AssetDatabase.CreateAsset(mat, matPath);
        }
        else if (shader != null && mat.shader != shader)
        {
            mat.shader = shader;
        }

        if (isProp)
            mat.enableInstancing = true;

        // Load textures from textures/ subfolder (or fallback to same folder)
        Texture2D albedoTex = LoadTextureRel(folderAssetPath, manifest.textures?.albedo, "textures/albedo.png", "textures/trim_albedo.png", "albedo.png");
        Texture2D normalTex = LoadTextureRel(folderAssetPath, manifest.textures?.normal, "textures/normal.png", "textures/trim_normal.png", "normal.png");
        Texture2D maskTex = LoadTextureRel(folderAssetPath, manifest.textures?.mask_orm, "textures/mask_orm.png", "mask_orm.png");
        Texture2D aoTex = LoadTextureRel(folderAssetPath, manifest.textures?.ao, "textures/ao.png", "ao.png");
        Texture2D emissionTex = LoadTextureRel(folderAssetPath, manifest.textures?.emission, "textures/emission.png", "textures/trim_emission.png", "emission.png");

        if (albedoTex != null)
        {
            if (mat.HasProperty("_BaseMap")) mat.SetTexture("_BaseMap", albedoTex);
            if (mat.HasProperty("_MainTex")) mat.SetTexture("_MainTex", albedoTex);
        }

        bool simple = manifest.device == "low" && (isFaceted || isStylizedQuad)
            && !manifest.preserved_trim_uvs && emissionTex == null && mat.shader.name == "Forge3D/StylizedMobile";
        if (simple)
            mat.EnableKeyword("_FORGE_SIMPLE");
        else
            mat.DisableKeyword("_FORGE_SIMPLE");

        // Rebuilds may change tiers. Clear previously assigned maps and keywords.
        foreach (string key in new[] { "_BumpMap", "_MetallicGlossMap", "_OcclusionMap", "_EmissionMap" })
            if (mat.HasProperty(key)) mat.SetTexture(key, null);
        foreach (string key in new[] { "_NORMALMAP", "_METALLICSPECGLOSSMAP", "_OCCLUSIONMAP", "_EMISSION" })
            mat.DisableKeyword(key);

        if (normalTex != null && !simple && (!isFaceted || manifest.preserved_trim_uvs))
        {
            if (mat.HasProperty("_BumpMap"))
            {
                mat.SetTexture("_BumpMap", normalTex);
                mat.EnableKeyword("_NORMALMAP");
            }
            if (mat.HasProperty("_BumpScale")) mat.SetFloat("_BumpScale", 1.0f);
        }

        if (emissionTex != null)
        {
            if (mat.HasProperty("_EmissionMap")) mat.SetTexture("_EmissionMap", emissionTex);
            if (mat.HasProperty("_EmissionColor")) mat.SetColor("_EmissionColor", Color.white);
            mat.EnableKeyword("_EMISSION");
        }

        if ((isFaceted || isStylizedQuad) && !manifest.preserved_trim_uvs)
        {
            if (mat.HasProperty("_Metallic")) mat.SetFloat("_Metallic", 0f);
            if (mat.HasProperty("_Smoothness")) mat.SetFloat("_Smoothness", isFaceted ? 0.2f : 0.35f);
            if (aoTex != null && mat.HasProperty("_OcclusionMap"))
            {
                mat.SetTexture("_OcclusionMap", aoTex);
                if (mat.HasProperty("_OcclusionStrength")) mat.SetFloat("_OcclusionStrength", 1.0f);
            }
        }
        else if (maskTex != null)
        {
            if (mat.HasProperty("_MetallicGlossMap"))
            {
                mat.SetTexture("_MetallicGlossMap", maskTex);
                mat.EnableKeyword("_METALLICSPECGLOSSMAP");
            }
            if (mat.HasProperty("_OcclusionMap"))
            {
                mat.SetTexture("_OcclusionMap", maskTex);
                mat.EnableKeyword("_OCCLUSIONMAP");
            }
            if (mat.HasProperty("_OcclusionStrength")) mat.SetFloat("_OcclusionStrength", 1.0f);
            // In URP/Lit with _MetallicGlossMap bound, _Smoothness multiplies the map's Alpha channel
            if (mat.HasProperty("_Smoothness")) mat.SetFloat("_Smoothness", 1.0f);
            if (mat.HasProperty("_Metallic")) mat.SetFloat("_Metallic", 1.0f);
        }
        else if (aoTex != null && mat.HasProperty("_OcclusionMap"))
        {
            mat.SetTexture("_OcclusionMap", aoTex);
            if (mat.HasProperty("_OcclusionStrength")) mat.SetFloat("_OcclusionStrength", 1.0f);
        }

        EditorUtility.SetDirty(mat);
        AssetDatabase.SaveAssets();
        return mat;
    }

    private static Texture2D LoadTextureRel(string folderAssetPath, params string[] relCandidates)
    {
        foreach (string rel in relCandidates)
        {
            if (string.IsNullOrEmpty(rel))
                continue;
            string p = $"{folderAssetPath}/{rel.Replace('\\', '/')}";
            Texture2D tex = AssetDatabase.LoadAssetAtPath<Texture2D>(p);
            if (tex != null)
                return tex;
        }
        return null;
    }

    // -----------------------------------------------------------------------
    // Headless Batchmode Verifier (-executeMethod Forge3DMobileImporter.VerifyImportBatchMode)
    // -----------------------------------------------------------------------

    public static void VerifyImportBatchMode()
    {
        Debug.Log("[Forge3D Verify] === Starting Unity 6 Headless Batchmode Verification ===");
        bool allOk = true;
        int checkedBundles = 0;

        try
        {
            AssetDatabase.Refresh(ImportAssetOptions.ForceUpdate);

            string[] manifestFiles = Directory.GetFiles(Application.dataPath, ManifestFileName, SearchOption.AllDirectories);
            if (manifestFiles.Length == 0)
            {
                Debug.LogError("[Forge3D Verify] FAIL: No asset_manifest.json found anywhere under Assets/!");
                EditorApplication.Exit(1);
                return;
            }

            foreach (string fullManifest in manifestFiles)
            {
                checkedBundles++;
                Forge3DManifest manifest = LoadManifest(fullManifest);
                string dirFull = Path.GetDirectoryName(fullManifest);
                string relDir = "Assets" + dirFull.Substring(Application.dataPath.Length).Replace('\\', '/');
                string fbxAssetPath = relDir + "/" + manifest.fbx_file;

                Debug.Log($"[Forge3D Verify] Checking bundle: {manifest.name} (type={manifest.type}, style={manifest.style}) at {fbxAssetPath}");

                // Force clean re-import of textures first, then FBX
                string texDirFull = Path.Combine(dirFull, "textures");
                if (Directory.Exists(texDirFull))
                {
                    foreach (string png in Directory.GetFiles(texDirFull, "*.png"))
                    {
                        string pngRel = "Assets" + png.Substring(Application.dataPath.Length).Replace('\\', '/');
                        AssetDatabase.ImportAsset(pngRel, ImportAssetOptions.ForceUpdate);
                    }
                }
                AssetDatabase.ImportAsset(fbxAssetPath, ImportAssetOptions.ForceUpdate);

                // Verify ModelImporter settings
                ModelImporter mi = AssetImporter.GetAtPath(fbxAssetPath) as ModelImporter;
                if (mi == null)
                {
                    Debug.LogError($"[Forge3D Verify] FAIL: ModelImporter not found for {fbxAssetPath}");
                    allOk = false;
                    continue;
                }

                if (mi.isReadable)
                {
                    Debug.LogError($"[Forge3D Verify] FAIL: {fbxAssetPath} has isReadable == True (expected False)");
                    allOk = false;
                }
                if (mi.meshCompression != ModelImporterMeshCompression.Medium)
                {
                    Debug.LogError($"[Forge3D Verify] FAIL: {fbxAssetPath} meshCompression={mi.meshCompression} (expected Medium)");
                    allOk = false;
                }
                if (mi.skinWeights != ModelImporterSkinWeights.Standard)
                {
                    Debug.LogError($"[Forge3D Verify] FAIL: {fbxAssetPath} skinWeights={mi.skinWeights} (expected Standard/4-bone)");
                    allOk = false;
                }
                if (manifest.rig != null && manifest.rig.bone_count == 0 && mi.animationType != ModelImporterAnimationType.None)
                {
                    Debug.LogError($"[Forge3D Verify] FAIL: Static 0-bone asset {fbxAssetPath} has animationType={mi.animationType} (expected None)");
                    allOk = false;
                }

                // Verify Humanoid Avatar if humanoid / hero / npc
                string verifyType = (manifest.type ?? "").ToLowerInvariant();
                if (verifyType == "humanoid" || verifyType == "hero" || verifyType == "npc")
                {
                    Avatar avatar = AssetDatabase.LoadAllAssetsAtPath(fbxAssetPath).OfType<Avatar>().FirstOrDefault();
                    bool isValid = avatar != null && avatar.isValid;
                    bool isHuman = avatar != null && avatar.isHuman;
                    int mappedCount = mi.humanDescription.human != null ? mi.humanDescription.human.Length : 0;
                    Debug.Log($"[Forge3D Verify] {manifest.name} Avatar.isValid == {isValid}, Avatar.isHuman == {isHuman}, HumanMapped={mappedCount}");

                    if (!isValid || !isHuman)
                    {
                        Debug.LogError($"[Forge3D Verify] FAIL: Humanoid Avatar invalid for {manifest.name} (avatar={(avatar != null ? avatar.name : "null")}, isValid={isValid}, isHuman={isHuman})");
                        allOk = false;
                    }
                }
                else if (verifyType == "clothes")
                {
                    if (mi.optimizeGameObjects)
                    {
                        Debug.LogError($"[Forge3D Verify] FAIL: Modular clothes {manifest.name} has optimizeGameObjects == True (must keep bone transforms for ModularEquipmentAttacher)");
                        allOk = false;
                    }
                    Debug.Log($"[Forge3D Verify] {manifest.name} Modular Clothes verified (animationType={mi.animationType}, optimizeGameObjects={mi.optimizeGameObjects})");
                }

                // Verify Android ASTC texture overrides
                string albedoRel = relDir + "/textures/albedo.png";
                TextureImporter albImp = AssetImporter.GetAtPath(albedoRel) as TextureImporter;
                if (albImp != null)
                {
                    var androidSet = albImp.GetPlatformTextureSettings("Android");
                    Debug.Log($"[Forge3D Verify] {manifest.name} Albedo Android={androidSet.format} (overridden={androidSet.overridden})");
                    if (!androidSet.overridden || androidSet.format != TextureImporterFormat.ASTC_6x6)
                    {
                        Debug.LogError($"[Forge3D Verify] FAIL: Albedo Android format is {androidSet.format}, expected ASTC_6x6");
                        allOk = false;
                    }
                }

                string normalRel = relDir + "/textures/normal.png";
                TextureImporter nrmImp = AssetImporter.GetAtPath(normalRel) as TextureImporter;
                if (nrmImp != null)
                {
                    var androidSet = nrmImp.GetPlatformTextureSettings("Android");
                    Debug.Log($"[Forge3D Verify] {manifest.name} Normal Android={androidSet.format} (type={nrmImp.textureType})");
                    if (!androidSet.overridden || androidSet.format != TextureImporterFormat.ASTC_4x4 || nrmImp.textureType != TextureImporterType.NormalMap)
                    {
                        Debug.LogError($"[Forge3D Verify] FAIL: Normal map settings invalid (format={androidSet.format}, type={nrmImp.textureType})");
                        allOk = false;
                    }
                }

                // Build Mobile Prefab and verify LODGroup
                GameObject prefab = BuildMobilePrefabForFbx(fbxAssetPath);
                if (prefab == null)
                {
                    Debug.LogError($"[Forge3D Verify] FAIL: Could not build Mobile Prefab for {manifest.name}");
                    allOk = false;
                    continue;
                }

                LODGroup lg = prefab.GetComponent<LODGroup>();
                if (lg == null)
                {
                    Debug.LogError($"[Forge3D Verify] FAIL: LODGroup missing on {prefab.name}");
                    allOk = false;
                    continue;
                }

                LOD[] lods = lg.GetLODs();
                Debug.Log($"[Forge3D Verify] {manifest.name} LODGroup lodCount == {lods.Length}");
                if (lods.Length != manifest.lods.names.Length)
                {
                    Debug.LogError($"[Forge3D Verify] FAIL: Expected {manifest.lods.names.Length} LODs on {prefab.name}, got {lods.Length}");
                    allOk = false;
                }
                else
                {
                    for (int i = 0; i < lods.Length; i++)
                    {
                        int rc = lods[i].renderers != null ? lods[i].renderers.Length : 0;
                        Debug.Log($"[Forge3D Verify] {manifest.name} LOD{i}: renderers={rc}, screenHeight={lods[i].screenRelativeTransitionHeight:F2}");
                        if (rc == 0 || !Mathf.Approximately(lods[i].screenRelativeTransitionHeight, manifest.lods.screen_relative_heights[i]) ||
                            lods[i].renderers.Any(r => r == null || !string.Equals(r.name, manifest.lods.names[i], StringComparison.OrdinalIgnoreCase)))
                        {
                            Debug.LogError($"[Forge3D Verify] FAIL: LOD{i} has incorrect renderers or threshold on {prefab.name}");
                            allOk = false;
                        }
                    }
                }
            }
        }
        catch (Exception ex)
        {
            Debug.LogError($"[Forge3D Verify] EXCEPTION: {ex}");
            allOk = false;
        }

        if (allOk && checkedBundles > 0)
        {
            Debug.Log($"[Forge3D Verify] === ALL {checkedBundles} BUNDLE(S) VERIFIED SUCCESSFULLY ===");
            EditorApplication.Exit(0);
        }
        else
        {
            Debug.LogError($"[Forge3D Verify] === VERIFICATION FAILED (checked={checkedBundles}) ===");
            EditorApplication.Exit(1);
        }
    }
}
#endif
