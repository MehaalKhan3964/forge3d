Shader "Forge3D/StylizedMobile"
{
    Properties
    {
        [MainTexture] _BaseMap ("Base Map (sRGB)", 2D) = "white" {}
        [MainColor] _BaseColor ("Base Color", Color) = (1.0, 1.0, 1.0, 1.0)

        [NoScaleOffset] _BumpMap ("Normal Map (OpenGL +Y)", 2D) = "bump" {}
        _BumpScale ("Normal Scale", Range(0.0, 2.0)) = 1.0

        [Header(Stylized Shading)]
        _ShadowTint ("Cool Shadow Tint", Color) = (0.34, 0.25, 0.44, 1.0)
        _ShadowThreshold ("Shadow Ramp Threshold", Range(-0.5, 0.5)) = 0.05
        _ShadowSoftness ("Shadow Ramp Softness", Range(0.01, 0.5)) = 0.14
        [NoScaleOffset] _MetallicGlossMap ("Mask Map (R=Met G=AO B=0 A=Sm)", 2D) = "white" {}
        _OcclusionStrength ("Mask AO Strength", Range(0.0, 1.0)) = 0.55
        _Smoothness ("Smoothness", Range(0.0, 1.0)) = 0.28
        _Metallic ("Metallic", Range(0.0, 1.0)) = 0.0

        [Header(Rim Lighting)]
        _RimColor ("Rim Color", Color) = (0.45, 0.88, 0.96, 1.0)
        _RimPower ("Rim Power", Range(0.5, 8.0)) = 3.2
        _RimStrength ("Rim Strength", Range(0.0, 2.0)) = 0.45

        [Header(Vertex Color Channels (Col_Forge3D))]
        _VertexAOStrength ("Vertex AO Strength (R)", Range(0.0, 1.0)) = 0.45
        _CurvatureStrength ("Curvature Lift Strength (G)", Range(0.0, 1.0)) = 0.22
        _GradientStrength ("Height Gradient Strength (B)", Range(0.0, 1.0)) = 0.16

        [Header(Emission and Wind)]
        [NoScaleOffset] _EmissionMap ("Emission Map", 2D) = "black" {}
        [HDR] _EmissionColor ("Emission Color", Color) = (0.0, 0.0, 0.0, 1.0)
        _WindStrength ("Wind Sway Strength (Vertex Alpha)", Range(0.0, 0.5)) = 0.0
        _WindSpeed ("Wind Speed", Range(0.1, 8.0)) = 2.4
    }

    SubShader
    {
        Tags
        {
            "RenderType" = "Opaque"
            "RenderPipeline" = "UniversalPipeline"
            "Queue" = "Geometry"
        }
        LOD 200

        HLSLINCLUDE
        #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Core.hlsl"

        TEXTURE2D(_BaseMap);
        SAMPLER(sampler_BaseMap);
        TEXTURE2D(_BumpMap);
        SAMPLER(sampler_BumpMap);
        TEXTURE2D(_MetallicGlossMap);
        SAMPLER(sampler_MetallicGlossMap);
        TEXTURE2D(_EmissionMap);
        SAMPLER(sampler_EmissionMap);

        CBUFFER_START(UnityPerMaterial)
            float4 _BaseMap_ST;
            half4 _BaseColor;
            half _BumpScale;
            half4 _ShadowTint;
            half _ShadowThreshold;
            half _ShadowSoftness;
            half _OcclusionStrength;
            half _Smoothness;
            half _Metallic;
            half4 _RimColor;
            half _RimPower;
            half _RimStrength;
            half _VertexAOStrength;
            half _CurvatureStrength;
            half _GradientStrength;
            half4 _EmissionColor;
            half _WindStrength;
            half _WindSpeed;
        CBUFFER_END

        float3 ApplyForge3DWind(float3 positionOS, half windMask)
        {
            if (_WindStrength <= 0.0001h || windMask <= 0.0001h)
                return positionOS;

            float3 worldApprox = TransformObjectToWorld(positionOS);
            float phase = _Time.y * _WindSpeed + worldApprox.x * 1.7 + worldApprox.z * 1.3;
            float swayX = sin(phase) * 0.7 + sin(phase * 2.3) * 0.3;
            float swayZ = cos(phase * 0.85) * 0.5;
            float amp = (float)_WindStrength * (float)windMask;
            positionOS.x += swayX * amp;
            positionOS.z += swayZ * amp;
            return positionOS;
        }
        ENDHLSL

        Pass
        {
            Name "ForwardLit"
            Tags { "LightMode" = "UniversalForward" }

            Cull Back
            ZWrite On
            ZTest LEqual

            HLSLPROGRAM
            #pragma vertex vert
            #pragma fragment frag

            #pragma multi_compile_instancing
            #pragma shader_feature_local _METALLICSPECGLOSSMAP
            #pragma shader_feature_local _FORGE_SIMPLE
            #pragma multi_compile _ _MAIN_LIGHT_SHADOWS _MAIN_LIGHT_SHADOWS_CASCADE _MAIN_LIGHT_SHADOWS_SCREEN
            #pragma multi_compile _ _ADDITIONAL_LIGHTS_VERTEX _ADDITIONAL_LIGHTS
            #pragma multi_compile_fragment _ _ADDITIONAL_LIGHT_SHADOWS
            #pragma multi_compile_fragment _ _SHADOWS_SOFT
            #pragma multi_compile_fog

            #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Lighting.hlsl"

            struct Attributes
            {
                float4 positionOS : POSITION;
                float3 normalOS   : NORMAL;
                float4 tangentOS  : TANGENT;
                float2 uv         : TEXCOORD0;
                half4  color      : COLOR;
                UNITY_VERTEX_INPUT_INSTANCE_ID
            };

            struct Varyings
            {
                float4 positionCS  : SV_POSITION;
                float2 uv          : TEXCOORD0;
                float3 positionWS  : TEXCOORD1;
                half3  normalWS    : TEXCOORD2;
                half4  tangentWS   : TEXCOORD3;
                half4  color       : COLOR;
                half   fogFactor   : TEXCOORD4;
                UNITY_VERTEX_INPUT_INSTANCE_ID
            };

            Varyings vert(Attributes input)
            {
                Varyings output;
                UNITY_SETUP_INSTANCE_ID(input);
                UNITY_TRANSFER_INSTANCE_ID(input, output);

                float3 displacedOS = ApplyForge3DWind(input.positionOS.xyz, input.color.a);
                VertexPositionInputs posInputs = GetVertexPositionInputs(displacedOS);
                VertexNormalInputs normInputs = GetVertexNormalInputs(input.normalOS, input.tangentOS);

                output.positionCS = posInputs.positionCS;
                output.positionWS = posInputs.positionWS;
                output.uv = TRANSFORM_TEX(input.uv, _BaseMap);
                output.normalWS = normInputs.normalWS;
                output.tangentWS = half4(normInputs.tangentWS, input.tangentOS.w);
                output.color = input.color;
                output.fogFactor = ComputeFogFactor(posInputs.positionCS.z);
                return output;
            }

            half4 frag(Varyings input) : SV_Target
            {
                UNITY_SETUP_INSTANCE_ID(input);

                half4 texSample = SAMPLE_TEXTURE2D(_BaseMap, sampler_BaseMap, input.uv);
                half3 albedo = texSample.rgb * _BaseColor.rgb;

                // Vertex color channels: R=AO, G=Curvature, B=HeightGradient, A=Wind/Glow
                half vAO = lerp(1.0h, saturate(input.color.r), _VertexAOStrength);
                half vCurv = (saturate(input.color.g) - 0.5h) * _CurvatureStrength;
                half vGrad = lerp(1.0h, lerp(0.88h, 1.08h, saturate(input.color.b)), _GradientStrength);

                // Unity URP RGBA MaskMap: R=Metallic, G=AO, B=0, A=Smoothness
                half metallic = _Metallic;
                half smoothness = _Smoothness;
                #ifdef _METALLICSPECGLOSSMAP
                half4 maskSample = SAMPLE_TEXTURE2D(_MetallicGlossMap, sampler_MetallicGlossMap, input.uv);
                metallic = maskSample.r * _Metallic;
                vAO *= lerp(1.0h, maskSample.g, _OcclusionStrength);
                smoothness = maskSample.a * _Smoothness;
                #endif

                albedo = saturate(albedo * vAO * vGrad + vCurv * albedo);

                // Tangent-space normal map perturbation
                half3 nWS = normalize(input.normalWS);
                #ifdef _FORGE_SIMPLE
                half3 N = nWS;
                #else
                half3 tWS = normalize(input.tangentWS.xyz);
                half3 bWS = cross(nWS, tWS) * input.tangentWS.w;
                half3 normalTS = UnpackNormalScale(SAMPLE_TEXTURE2D(_BumpMap, sampler_BumpMap, input.uv), _BumpScale);
                half3 N = normalize(tWS * normalTS.x + bWS * normalTS.y + nWS * normalTS.z);
                #endif

                // Main directional light with stylized ramp & cool-plum shadow tint
                float4 shadowCoord = TransformWorldToShadowCoord(input.positionWS);
                Light mainLight = GetMainLight(shadowCoord);
                half ndl = dot(N, mainLight.direction);
                half shadowMask = mainLight.shadowAttenuation * mainLight.distanceAttenuation;
                half ramp = smoothstep(_ShadowThreshold - _ShadowSoftness, _ShadowThreshold + _ShadowSoftness, ndl * shadowMask);

                half3 litColor = albedo * mainLight.color;
                half3 shadowColor = albedo * _ShadowTint.rgb * vAO;
                half3 diffuse = lerp(shadowColor, litColor, ramp);

                #ifdef _FORGE_SIMPLE
                // A single base texture and vertex shading for non-emissive background assets.
                half3 finalRGB = diffuse + SampleSH(N) * albedo * vAO * 0.65h;
                #else
                half3 V = normalize(GetWorldSpaceViewDir(input.positionWS));
                // Stylized specular highlight (energy-bounded Blinn-Phong)
                half3 H = normalize(mainLight.direction + V);
                half specPower = lerp(8.0h, 96.0h, smoothness);
                half specTerm = pow(saturate(dot(N, H)), specPower) * smoothness * ramp;
                half3 specColor = lerp(half3(0.04h, 0.04h, 0.04h), albedo, metallic);
                half3 specular = specColor * mainLight.color * specTerm * (1.0h + metallic * 1.5h);

                // Additional mobile point/spot lights (e.g. local point/spot lights)
                #ifdef _ADDITIONAL_LIGHTS
                uint lightCount = GetAdditionalLightsCount();
                for (uint li = 0u; li < lightCount; ++li)
                {
                    Light addLight = GetAdditionalLight(li, input.positionWS);
                    half addNdl = saturate(dot(N, addLight.direction));
                    half addAtten = addLight.distanceAttenuation * addLight.shadowAttenuation;
                    diffuse += albedo * addLight.color * (addNdl * addAtten);
                }
                #endif

                // Ambient SH + Stylized Rim
                half3 ambient = SampleSH(N) * albedo * vAO * 0.65h;
                half rim = pow(1.0h - saturate(dot(N, V)), _RimPower) * _RimStrength * saturate(ramp * 0.65h + 0.35h);
                half3 rimGlow = _RimColor.rgb * rim;

                // Emission
                half3 emission = SAMPLE_TEXTURE2D(_EmissionMap, sampler_EmissionMap, input.uv).rgb * _EmissionColor.rgb;

                half3 finalRGB = diffuse + specular + ambient + rimGlow + emission;
                #endif
                finalRGB = MixFog(finalRGB, input.fogFactor);
                return half4(finalRGB, 1.0h);
            }
            ENDHLSL
        }

        Pass
        {
            Name "ShadowCaster"
            Tags { "LightMode" = "ShadowCaster" }

            ZWrite On
            ZTest LEqual
            ColorMask 0
            Cull Back

            HLSLPROGRAM
            #pragma vertex ShadowPassVertex
            #pragma fragment ShadowPassFragment

            #pragma multi_compile_instancing
            #pragma multi_compile_vertex _ _CASTING_PUNCTUAL_LIGHT_SHADOW

            #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Shadows.hlsl"

            float3 _LightDirection;
            float3 _LightPosition;

            struct Attributes
            {
                float4 positionOS : POSITION;
                float3 normalOS   : NORMAL;
                half4  color      : COLOR;
                UNITY_VERTEX_INPUT_INSTANCE_ID
            };

            struct Varyings
            {
                float4 positionCS : SV_POSITION;
                UNITY_VERTEX_INPUT_INSTANCE_ID
            };

            Varyings ShadowPassVertex(Attributes input)
            {
                Varyings output;
                UNITY_SETUP_INSTANCE_ID(input);
                UNITY_TRANSFER_INSTANCE_ID(input, output);

                float3 displacedOS = ApplyForge3DWind(input.positionOS.xyz, input.color.a);
                float3 positionWS = TransformObjectToWorld(displacedOS);
                float3 normalWS = TransformObjectToWorldNormal(input.normalOS);

                #if _CASTING_PUNCTUAL_LIGHT_SHADOW
                float3 lightDirectionWS = normalize(_LightPosition - positionWS);
                #else
                float3 lightDirectionWS = _LightDirection;
                #endif

                float4 positionCS = TransformWorldToHClip(ApplyShadowBias(positionWS, normalWS, lightDirectionWS));
                #if UNITY_REVERSED_Z
                positionCS.z = min(positionCS.z, UNITY_RAW_FAR_CLIP_VALUE);
                #else
                positionCS.z = max(positionCS.z, UNITY_RAW_NEAR_CLIP_VALUE);
                #endif

                output.positionCS = positionCS;
                return output;
            }

            half4 ShadowPassFragment(Varyings input) : SV_Target
            {
                UNITY_SETUP_INSTANCE_ID(input);
                return 0;
            }
            ENDHLSL
        }

        Pass
        {
            Name "DepthOnly"
            Tags { "LightMode" = "DepthOnly" }

            ZWrite On
            ColorMask R
            Cull Back

            HLSLPROGRAM
            #pragma vertex DepthOnlyVertex
            #pragma fragment DepthOnlyFragment

            #pragma multi_compile_instancing

            struct Attributes
            {
                float4 positionOS : POSITION;
                half4  color      : COLOR;
                UNITY_VERTEX_INPUT_INSTANCE_ID
            };

            struct Varyings
            {
                float4 positionCS : SV_POSITION;
                UNITY_VERTEX_INPUT_INSTANCE_ID
            };

            Varyings DepthOnlyVertex(Attributes input)
            {
                Varyings output;
                UNITY_SETUP_INSTANCE_ID(input);
                UNITY_TRANSFER_INSTANCE_ID(input, output);

                float3 displacedOS = ApplyForge3DWind(input.positionOS.xyz, input.color.a);
                output.positionCS = TransformObjectToHClip(displacedOS);
                return output;
            }

            half DepthOnlyFragment(Varyings input) : SV_Target
            {
                UNITY_SETUP_INSTANCE_ID(input);
                return input.positionCS.z;
            }
            ENDHLSL
        }
    }

    FallBack "Universal Render Pipeline/Simple Lit"
}
