#version 460
#extension GL_EXT_nonuniform_qualifier : require

layout(set = 0, binding = 0) uniform CameraUBO {
    mat4 viewProj;
    vec4 cameraPosAndTime;
    vec4 lightDirAndAmbient;
    mat4 invViewProj;
    vec4 invViewportAndFlags;
    uvec4 bindlessSlots;        // [iblIrradianceSlot, linearSamplerSlot, matBufSlot, matCount]
    mat4 prevViewProj;
    vec4 hizParams;
    vec4 jitterAndPrevJitter;
    uvec4 extraSlots;           // [iblPrefilterSlot, iblBrdfLutSlot, pointLightBufSlot, pointLightCount]
    vec4 lightingParams;        // [iblEnabled, normalMapEnabled, softShadowConeRad, iblIntensity]
    vec4 reserved[4];
} uCam;

layout(set = 1, binding = 0) uniform texture2D tShadowAo;
layout(set = 1, binding = 1) uniform texture2D tFallbackAlbedo;
layout(set = 1, binding = 2) uniform sampler sLinear;

struct PbrMaterialGpu {
    uvec4 slotInfo;                 // [albedoSlot, mrSlot, samplerSlot, normalSlot]
    uvec4 extraSlots;               // [occlusionSlot, emissiveSlot, flags, alphaMode]
    vec4 baseTint;                  // rgba = baseColorFactor
    vec4 pbrParams;                 // [roughnessScale, metallicScale, legacyEmissiveScale, instTintMix]
    vec4 emissiveAndScales;         // rgb = emissiveFactor * emissiveStrength, w = normalScale
    vec4 occlusionAndAlpha;         // x = occlusionStrength, y = alphaCutoff, z = volumeThickness, w = anisotropyStrength
    vec4 clearcoatAndTransmission;  // x = clearcoatFactor, y = clearcoatRoughness, z = transmissionFactor, w = ior
    vec4 volumeAttenuation;         // rgb = attenuationColor, w = attenuationDistance
    vec4 sheenColorAndRough;        // rgb = sheenColorFactor, w = sheenRoughnessFactor
    vec4 iridescenceAndAniso;       // x = iridescenceFactor, y = iridescenceIor, z = iridescenceThicknessMax, w = anisotropyRotation
};

struct PointLightGpu {
    vec4 posAndRadius;       // xyz = world pos, w = range radius
    vec4 colorAndIntensity;  // rgb = linear color, w = intensity
};

struct ClusterLightGpu {
    vec4 posAndRadius;       // xyz = world pos, w = radius
    vec4 colorAndIntensity;  // rgb = linear color, w = intensity
    vec4 dirAndInnerCos;     // xyz = spot direction (normalized), w = cos(innerAngle)
    vec4 outerCosAndType;    // x = cos(outerAngle), y = type (0=Point, 1=Spot), z/w = reserved
};

layout(set = 2, binding = 0) uniform texture2D uBindlessTex[];
layout(set = 2, binding = 2) uniform sampler uBindlessSamplers[];
layout(std430, set = 2, binding = 3) readonly buffer MaterialTableBuf {
    PbrMaterialGpu materials[];
} uBindlessMatBuf[];
layout(std430, set = 2, binding = 3) readonly buffer PointLightTableBuf {
    PointLightGpu lights[];
} uBindlessLightBuf[];
layout(std430, set = 2, binding = 3) readonly buffer ClusterLightTableBuf {
    ClusterLightGpu lights[];
} uBindlessClusterLights[];
layout(std430, set = 2, binding = 3) readonly buffer ClusterGridTableBuf {
    uvec2 cells[];
} uBindlessClusterGrid[];
layout(std430, set = 2, binding = 3) readonly buffer ClusterIndexTableBuf {
    uint indices[];
} uBindlessClusterIndices[];

layout(location = 0) in vec3 inWorldPos;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec2 inUv;
layout(location = 3) in vec4 inColor;
layout(location = 4) flat in uint inMaterialId;
layout(location = 5) in vec4 inTangent;

layout(location = 0) out vec4 outHdrColor;
#ifdef ENABLE_SURFACE_MRT
layout(location = 1) out vec4 outSurface;  // rg = OctEncode(N), b = roughness, a = metallic
#endif

const float kPi = 3.14159265359;
const uint kMatFlagLegacyMrEmissive = 1u;
const uint kMatFlagDoubleSided = 2u;
const uint kMatFlagUnlit = 4u;

float DistributionGGX(vec3 N, vec3 H, float roughness) {
    float a = roughness * roughness;
    float a2 = a * a;
    float NdotH = max(dot(N, H), 0.0);
    float NdotH2 = NdotH * NdotH;
    float denom = (NdotH2 * (a2 - 1.0) + 1.0);
    return a2 / max(kPi * denom * denom, 1e-5);
}

float GeometrySchlickGGX(float NdotV, float roughness) {
    float r = roughness + 1.0;
    float k = (r * r) / 8.0;
    return NdotV / max(NdotV * (1.0 - k) + k, 1e-5);
}

float GeometrySmith(vec3 N, vec3 V, vec3 L, float roughness) {
    float NdotV = max(dot(N, V), 0.0);
    float NdotL = max(dot(N, L), 0.0);
    return GeometrySchlickGGX(NdotV, roughness) * GeometrySchlickGGX(NdotL, roughness);
}

vec3 FresnelSchlick(float cosTheta, vec3 F0) {
    return F0 + (1.0 - F0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
}

vec3 FresnelSchlickRoughness(float cosTheta, vec3 F0, float roughness) {
    return F0 + (max(vec3(1.0 - roughness), F0) - F0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
}

vec2 DirToEquirectUv(vec3 d) {
    float phi = atan(d.z, d.x);
    float theta = acos(clamp(d.y, -1.0, 1.0));
    return vec2(phi / (2.0 * kPi) + 0.5, theta / kPi);
}

// M19 KHR_materials_anisotropy: Anisotropic GGX NDF & Smith Correlated Visibility
float DistributionGGXAniso(vec3 N, vec3 T, vec3 B, vec3 H, float at, float ab) {
    float TdotH = dot(T, H);
    float BdotH = dot(B, H);
    float NdotH = max(dot(N, H), 0.0);
    float a2 = at * ab;
    vec3 v = vec3(ab * TdotH, at * BdotH, a2 * NdotH);
    float v2 = dot(v, v);
    float w2 = a2 / max(v2, 1e-6);
    return a2 * w2 * w2 / kPi;
}

float VisibilityGGXAniso(float NdotL, float NdotV, float TdotL, float BdotL,
                         float TdotV, float BdotV, float at, float ab) {
    float lambdaV = NdotL * length(vec3(at * TdotV, ab * BdotV, NdotV));
    float lambdaL = NdotV * length(vec3(at * TdotL, ab * BdotL, NdotL));
    return 0.5 / max(lambdaV + lambdaL, 1e-5);
}

// M19 KHR_materials_sheen: Charlie microflake distribution & Ashikhmin visibility
float DistributionCharlie(float sheenRoughness, float NdotH) {
    float r = clamp(sheenRoughness, 0.07, 1.0);
    float invR = 1.0 / (r * r);
    float sin2H = max(1.0 - NdotH * NdotH, 0.0001);
    return (2.0 + invR) * pow(sin2H, invR * 0.5) / (2.0 * kPi);
}

float VisibilityAshikhmin(float NdotL, float NdotV) {
    return 1.0 / max(4.0 * (NdotL + NdotV - NdotL * NdotV), 1e-4);
}

// M19 KHR_materials_iridescence: Airy thin-film interference (Belcour & Barla 2017 / glTF spec)
vec3 EvalSensitivity(float opd, vec3 shift) {
    float phase = 2.0 * kPi * opd * 1e-9;
    const vec3 val = vec3(5.4856e-13, 4.4201e-13, 5.2481e-13);
    const vec3 pos = vec3(1.6810e+06, 1.7953e+06, 2.2084e+06);
    const vec3 var = vec3(4.3278e+09, 9.3046e+09, 6.6121e+09);

    vec3 xyz = val * sqrt(2.0 * kPi * var) * cos(pos * phase + shift) *
               exp(-phase * phase * var);
    xyz.x += 9.7470e-14 * sqrt(2.0 * kPi * 4.5282e+09) *
             cos(2.2399e+06 * phase + shift.x) * exp(-4.5282e+09 * phase * phase);
    xyz /= 1.0685e-7;

    const mat3 kXyzToSrgb = mat3(
         3.2404542, -0.9692660,  0.0556434,
        -1.5371385,  1.8760108, -0.2040259,
        -0.4985314,  0.0415560,  1.0572252
    );
    return kXyzToSrgb * xyz;
}

vec3 EvalIridescence(float outsideIor, float eta2, float cosTheta1, float thinFilmThickness,
                     vec3 baseF0) {
    float iridIor = mix(outsideIor, eta2, smoothstep(0.0, 0.03, thinFilmThickness));
    float sinTheta2Sq = (outsideIor / iridIor) * (outsideIor / iridIor) *
                        max(1.0 - cosTheta1 * cosTheta1, 0.0);
    float cosTheta2Sq = 1.0 - sinTheta2Sq;
    if (cosTheta2Sq < 0.0) {
        return vec3(1.0);
    }
    float cosTheta2 = sqrt(cosTheta2Sq);

    float r0 = (iridIor - outsideIor) / (iridIor + outsideIor);
    r0 *= r0;
    float R12 = r0 + (1.0 - r0) * pow(clamp(1.0 - cosTheta1, 0.0, 1.0), 5.0);
    float T121 = 1.0 - R12;
    float phi12 = (iridIor < outsideIor) ? kPi : 0.0;
    float phi21 = kPi - phi12;

    vec3 baseIor = (vec3(1.0) + sqrt(clamp(baseF0, vec3(0.0), vec3(0.9999)))) /
                   max(vec3(1.0) - sqrt(clamp(baseF0, vec3(0.0), vec3(0.9999))), vec3(1e-4));
    vec3 R1 = (baseIor - vec3(iridIor)) / (baseIor + vec3(iridIor));
    R1 = clamp(R1 * R1, vec3(0.0), vec3(0.9999));
    vec3 R23 = R1 + (vec3(1.0) - R1) * pow(clamp(1.0 - cosTheta2, 0.0, 1.0), 5.0);
    vec3 phi23 = mix(vec3(0.0), vec3(kPi), lessThan(baseIor, vec3(iridIor)));

    float opd = 2.0 * iridIor * thinFilmThickness * cosTheta2;
    vec3 phi = vec3(phi21) + phi23;

    vec3 R123 = clamp(R12 * R23, vec3(1e-5), vec3(0.9999));
    vec3 r123 = sqrt(R123);
    vec3 Rs = (T121 * T121) * R23 / (vec3(1.0) - R123);

    vec3 C0 = vec3(R12) + Rs;
    vec3 I = C0;
    vec3 Cm = Rs - vec3(T121);
    for (int m = 1; m <= 2; ++m) {
        Cm *= r123;
        vec3 Sm = 2.0 * EvalSensitivity(float(m) * opd, float(m) * phi);
        I += Cm * Sm;
    }
    return clamp(I, vec3(0.0), vec3(1.0));
}

vec3 EvaluatePbrLight(vec3 N, vec3 Ta, vec3 Ba, vec3 V, vec3 L, vec3 radiance, vec3 baseColor,
                      float roughness, float metallic, vec3 F0, float anisoStrength,
                      float iridFactor, float iridIor, float iridThick,
                      vec3 sheenColor, float sheenRough) {
    float NdotL = max(dot(N, L), 0.0);
    if (NdotL <= 0.0) return vec3(0.0);
    float NdotV = max(dot(N, V), 0.001);
    vec3 H = normalize(V + L);
    float VdotH = max(dot(H, V), 0.0);

    vec3 F = FresnelSchlick(VdotH, F0);
    if (iridFactor > 0.001) {
        vec3 F_irid = EvalIridescence(1.0, iridIor, VdotH, iridThick, F0);
        F = mix(F, F_irid, iridFactor);
    }

    vec3 spec;
    if (anisoStrength > 0.001) {
        float a = roughness * roughness;
        float at = clamp(mix(a, 1.0, anisoStrength * anisoStrength), 0.004, 1.0);
        float ab = clamp(a, 0.004, 1.0);
        float D = DistributionGGXAniso(N, Ta, Ba, H, at, ab);
        float Vis = VisibilityGGXAniso(NdotL, NdotV, dot(Ta, L), dot(Ba, L),
                                       dot(Ta, V), dot(Ba, V), at, ab);
        spec = D * Vis * F;
    } else {
        float NDF = DistributionGGX(N, H, roughness);
        float G = GeometrySmith(N, V, L, roughness);
        spec = (NDF * G * F) / max(4.0 * NdotV * NdotL, 0.001);
    }

    vec3 kD = (vec3(1.0) - F) * (1.0 - metallic);
    vec3 brdf = kD * baseColor / kPi + spec;

    float maxSheen = max(sheenColor.r, max(sheenColor.g, sheenColor.b));
    if (maxSheen > 0.001) {
        float NdotH = max(dot(N, H), 0.0);
        float D_sh = DistributionCharlie(sheenRough, NdotH);
        float V_sh = VisibilityAshikhmin(NdotL, NdotV);
        vec3 sheenTerm = sheenColor * D_sh * V_sh;
        float sheenScale = clamp(1.0 - maxSheen * 0.35 * (1.0 - sheenRough * 0.4), 0.25, 1.0);
        brdf = brdf * sheenScale + sheenTerm;
    }

    return brdf * radiance * NdotL;
}

vec3 HashClusterColor(uint id) {
    uint h = id * 747796405u + 2891336453u;
    h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
    h = (h >> 22u) ^ h;
    float hue = float(h & 0xFFFu) / 4096.0;
    vec3 k = vec3(1.0, 2.0 / 3.0, 1.0 / 3.0);
    vec3 p = abs(fract(vec3(hue) + k) * 6.0 - 3.0);
    return mix(vec3(1.0), clamp(p - 1.0, 0.0, 1.0), 0.78) * 0.92;
}

float ComputeLinearDepthVis(float fragDepth, float nearP, float farP) {
    float linD = (nearP * farP) / max(farP - fragDepth * (farP - nearP), 1e-5);
    return 1.0 - clamp(log2(1.0 + max(linD - nearP, 0.0)) / log2(1.0 + max(farP - nearP, 1.0)),
                       0.0, 1.0);
}

vec2 OctEncode(vec3 n) {
    n /= max(abs(n.x) + abs(n.y) + abs(n.z), 1e-5);
    if (n.z < 0.0) {
        vec2 signNotZero = vec2(n.x >= 0.0 ? 1.0 : -1.0, n.y >= 0.0 ? 1.0 : -1.0);
        n.xy = (1.0 - abs(n.yx)) * signNotZero;
    }
    return n.xy;
}

vec3 ClusterHeatmapColor(float t) {
    t = clamp(t, 0.0, 1.0);
    if (t < 0.25) return mix(vec3(0.05, 0.08, 0.22), vec3(0.08, 0.58, 0.88), t * 4.0);
    if (t < 0.50) return mix(vec3(0.08, 0.58, 0.88), vec3(0.18, 0.85, 0.36), (t - 0.25) * 4.0);
    if (t < 0.75) return mix(vec3(0.18, 0.85, 0.36), vec3(0.98, 0.82, 0.16), (t - 0.50) * 4.0);
    return mix(vec3(0.98, 0.82, 0.16), vec3(0.96, 0.18, 0.14), (t - 0.75) * 4.0);
}

void WriteSurfaceMrt(vec3 N, float roughness, float metallic) {
#ifdef ENABLE_SURFACE_MRT
    outSurface = vec4(OctEncode(N), roughness, metallic);
#endif
}

void main() {
    uint matBufSlot = uCam.bindlessSlots.z;
    uint matCount = max(1u, uCam.bindlessSlots.w);
    uint matIdx = min(inMaterialId & 0xFFFFu, matCount - 1u);
    uint clusterId = inMaterialId >> 16u;
    uint debugMode = uint(uCam.reserved[0].x + 0.5);

    PbrMaterialGpu mat = uBindlessMatBuf[nonuniformEXT(matBufSlot)].materials[matIdx];
    uint albSlot = mat.slotInfo.x;
    uint mrSlot = mat.slotInfo.y;
    uint sampSlot = mat.slotInfo.z;
    uint normalSlot = mat.slotInfo.w;
    uint occSlot = mat.extraSlots.x;
    uint emissiveSlot = mat.extraSlots.y;
    uint matFlags = mat.extraSlots.z;
    uint alphaMode = mat.extraSlots.w;

    vec4 albSample = texture(
        sampler2D(uBindlessTex[nonuniformEXT(albSlot)],
                  uBindlessSamplers[nonuniformEXT(sampSlot)]),
        inUv);

    float alpha = clamp(albSample.a * mat.baseTint.a, 0.0, 1.0);
    if (alphaMode == 1u && alpha < mat.occlusionAndAlpha.y) {
        discard;
    }
    float outAlpha = (alphaMode == 2u) ? alpha : 1.0;

    vec3 baseColor = albSample.rgb * mat.baseTint.rgb;
    baseColor = mix(baseColor, baseColor * inColor.rgb, clamp(mat.pbrParams.w, 0.0, 1.0));

    // KHR_materials_unlit: direct albedo output without lighting (in Final, Albedo, or SSR source)
    if ((matFlags & kMatFlagUnlit) != 0u &&
        (debugMode == 0u || debugMode == 3u || debugMode == 8u)) {
        outHdrColor = vec4(baseColor, outAlpha);
        WriteSurfaceMrt(normalize(inNormal), 1.0, 0.0);
        return;
    }

    vec4 mrSample = texture(
        sampler2D(uBindlessTex[nonuniformEXT(mrSlot)],
                  uBindlessSamplers[nonuniformEXT(sampSlot)]),
        inUv);

    float roughness = clamp(mrSample.g * mat.pbrParams.x, 0.08, 1.0);
    float metallic = clamp(mrSample.b * mat.pbrParams.y, 0.0, 1.0);

    vec2 screenUv = gl_FragCoord.xy * uCam.invViewportAndFlags.xy;
    vec2 shadowAo = texture(sampler2D(tShadowAo, sLinear), screenUv).rg;
    float sunVis = (uCam.invViewportAndFlags.w > 0.5) ? shadowAo.r : 1.0;
    float ao = (uCam.invViewportAndFlags.w > 0.5) ? shadowAo.g : 1.0;

    // glTF 2.0 occlusionTexture (R channel) modulated by occlusionStrength
    if (occSlot != 0u) {
        float occR = texture(
            sampler2D(uBindlessTex[nonuniformEXT(occSlot)],
                      uBindlessSamplers[nonuniformEXT(sampSlot)]),
            inUv).r;
        float occFactor = mix(1.0, occR, clamp(mat.occlusionAndAlpha.x, 0.0, 1.0));
        ao *= occFactor;
    }

    vec3 N = normalize(inNormal);
    // Tangent-space normal mapping (TBN perturbation) with glTF normalTexture.scale
    if (uCam.lightingParams.y > 0.5 && normalSlot != 0u) {
        vec3 mapN = texture(
            sampler2D(uBindlessTex[nonuniformEXT(normalSlot)],
                      uBindlessSamplers[nonuniformEXT(sampSlot)]),
            inUv).xyz * 2.0 - vec3(1.0);
        mapN.xy *= mat.emissiveAndScales.w;
        vec3 T = inTangent.xyz - N * dot(N, inTangent.xyz);
        float tLen = length(T);
        if (tLen > 1e-5) {
            T /= tLen;
            vec3 B = cross(N, T) * ((inTangent.w < 0.0) ? -1.0 : 1.0);
            N = normalize(T * mapN.x + B * mapN.y + N * mapN.z);
        }
    }
    // glTF 2.0 doubleSided: negate perturbed shading normal on back-facing fragments
    if ((matFlags & kMatFlagDoubleSided) != 0u && !gl_FrontFacing) {
        N = -N;
    }

    // Note: debugMode == 8u (SSR) runs normal PBR + Surface MRT so SsrTrace/SsrComposite can isolate reflections
    if (debugMode != 0u && debugMode != 8u) {
        vec3 Ldbg = normalize(uCam.lightDirAndAmbient.xyz);
        WriteSurfaceMrt(N, roughness, metallic);
        if (debugMode == 1u) {
            float dVis = ComputeLinearDepthVis(gl_FragCoord.z, max(uCam.reserved[0].y, 1e-3),
                                               max(uCam.reserved[0].z, 1.0));
            outHdrColor = vec4(vec3(dVis), outAlpha);
            return;
        } else if (debugMode == 2u) {
            outHdrColor = vec4(N * 0.5 + vec3(0.5), outAlpha);
            return;
        } else if (debugMode == 3u) {
            outHdrColor = vec4(baseColor, outAlpha);
            return;
        } else if (debugMode == 4u) {
            outHdrColor = vec4(metallic, roughness, ao, outAlpha);
            return;
        } else if (debugMode == 5u) {
            outHdrColor = vec4(vec3(sunVis), outAlpha);
            return;
        } else if (debugMode == 6u) {
            outHdrColor = vec4(vec3(ao), outAlpha);
            return;
        } else if (debugMode == 7u) {
            float shade = 0.50 + 0.50 * max(dot(N, Ldbg), 0.0);
            outHdrColor = vec4(HashClusterColor(max(clusterId, 1u)) * shade, outAlpha);
            return;
        } else if (debugMode == 9u) {
            uint cGridSlot = uint(uCam.reserved[1].y + 0.5);
            uint clusterHits = 0u;
            if (cGridSlot != 0u) {
                uint gx = max(uint(uCam.reserved[2].z + 0.5), 1u);
                uint gy = max(uint(uCam.reserved[2].w + 0.5), 1u);
                uint gz = max(uint(uCam.reserved[3].w + 0.5), 1u);
                uint cx = min(uint(screenUv.x * float(gx)), gx - 1u);
                uint cy = min(uint(screenUv.y * float(gy)), gy - 1u);
                float nearP = max(uCam.reserved[0].y, 1e-3);
                float farP = max(uCam.reserved[0].z, 1.0);
                float linZ = (nearP * farP) / max(farP - gl_FragCoord.z * (farP - nearP), 1e-5);
                int sliceI = int(log2(max(linZ, nearP)) * uCam.reserved[2].x + uCam.reserved[2].y);
                uint cz = uint(clamp(sliceI, 0, int(gz) - 1));
                uint cellIdx = cx + cy * gx + cz * (gx * gy);
                clusterHits = uBindlessClusterGrid[nonuniformEXT(cGridSlot)].cells[cellIdx].y;
            }
            float shade = 0.55 + 0.45 * max(dot(N, Ldbg), 0.0);
            vec3 heat = ClusterHeatmapColor(float(clusterHits) / 12.0);
            outHdrColor = vec4(heat * shade, outAlpha);
            return;
        }
    }

    vec3 V = normalize(uCam.cameraPosAndTime.xyz - inWorldPos);
    vec3 L = normalize(uCam.lightDirAndAmbient.xyz);
    vec3 F0 = mix(vec3(0.04), baseColor, metallic);

    // M19: Extract extended PBR material parameters (Anisotropy / Iridescence / Sheen / Volume)
    float anisoStrength = clamp(mat.occlusionAndAlpha.w, 0.0, 1.0);
    float anisoRot = mat.iridescenceAndAniso.w;
    float iridFactor = clamp(mat.iridescenceAndAniso.x, 0.0, 1.0);
    float iridIor = clamp(mat.iridescenceAndAniso.y, 1.01, 2.5);
    float iridThick = clamp(mat.iridescenceAndAniso.z, 50.0, 1200.0);
    vec3 sheenColor = max(mat.sheenColorAndRough.rgb, vec3(0.0));
    float sheenRough = clamp(mat.sheenColorAndRough.w, 0.07, 1.0);

    // Construct orthonormal anisotropic tangent basis (Ta, Ba) around perturbed shading normal N
    vec3 baseT = inTangent.xyz - N * dot(N, inTangent.xyz);
    if (dot(baseT, baseT) < 1e-5) {
        vec3 upRef = (abs(N.y) < 0.99) ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
        baseT = normalize(cross(upRef, N));
    } else {
        baseT = normalize(baseT);
    }
    vec3 baseB = normalize(cross(N, baseT)) * ((inTangent.w < 0.0) ? -1.0 : 1.0);
    float cRot = cos(anisoRot);
    float sRot = sin(anisoRot);
    vec3 Ta = normalize(baseT * cRot + baseB * sRot);
    vec3 Ba = normalize(-baseT * sRot + baseB * cRot);

    // 1. Directional sun GGX / Extended PBR direct lighting
    vec3 sunRadiance = vec3(2.85, 2.75, 2.55);
    vec3 direct = EvaluatePbrLight(N, Ta, Ba, V, L, sunRadiance, baseColor, roughness, metallic, F0,
                                   anisoStrength, iridFactor, iridIor, iridThick, sheenColor,
                                   sheenRough) * sunVis;

    // 2. Dynamic multi-light GGX direct lighting:
    //    - M12 Clustered Forward+ (up to 256 Point + Spot lights via 16x9x24 3D frustum clusters)
    //    - Fallback to M8 flat 16-point-light SSBO when Clustered Forward+ is disabled
    uint clusterLightSlot = uint(uCam.reserved[1].x + 0.5);
    uint clusterGridSlot = uint(uCam.reserved[1].y + 0.5);
    uint clusterIndexSlot = uint(uCam.reserved[1].z + 0.5);
    uint localShadowSlot = uint(uCam.reserved[0].w + 0.5);
    vec4 localShadowMask = (localShadowSlot != 0u)
                               ? texture(sampler2D(uBindlessTex[nonuniformEXT(localShadowSlot)], sLinear), screenUv)
                               : vec4(1.0);
    if (clusterLightSlot != 0u && clusterGridSlot != 0u && clusterIndexSlot != 0u) {
        uint gx = max(uint(uCam.reserved[2].z + 0.5), 1u);
        uint gy = max(uint(uCam.reserved[2].w + 0.5), 1u);
        uint gz = max(uint(uCam.reserved[3].w + 0.5), 1u);
        uint cx = min(uint(screenUv.x * float(gx)), gx - 1u);
        uint cy = min(uint(screenUv.y * float(gy)), gy - 1u);
        float nearP = max(uCam.reserved[0].y, 1e-3);
        float farP = max(uCam.reserved[0].z, 1.0);
        float linZ = (nearP * farP) / max(farP - gl_FragCoord.z * (farP - nearP), 1e-5);
        int sliceI = int(log2(max(linZ, nearP)) * uCam.reserved[2].x + uCam.reserved[2].y);
        uint cz = uint(clamp(sliceI, 0, int(gz) - 1));
        uint cellIdx = cx + cy * gx + cz * (gx * gy);
        uvec2 cell = uBindlessClusterGrid[nonuniformEXT(clusterGridSlot)].cells[cellIdx];
        uint offset = cell.x;
        uint cCount = min(cell.y, 64u);
        for (uint k = 0u; k < cCount; ++k) {
            uint li = uBindlessClusterIndices[nonuniformEXT(clusterIndexSlot)].indices[offset + k];
            ClusterLightGpu cl = uBindlessClusterLights[nonuniformEXT(clusterLightSlot)].lights[li];
            vec3 toLight = cl.posAndRadius.xyz - inWorldPos;
            float distSq = dot(toLight, toLight);
            float radius = max(cl.posAndRadius.w, 0.01);
            if (distSq < radius * radius) {
                float dist = sqrt(max(distSq, 1e-4));
                vec3 pL = toLight / dist;
                float ratio = dist / radius;
                float r2 = ratio * ratio;
                float smoothWin = clamp(1.0 - r2 * r2, 0.0, 1.0);
                float atten = (smoothWin * smoothWin) / (distSq + 0.25);
                if (cl.outerCosAndType.y > 0.5) {
                    // SpotLight angular cone attenuation
                    float cosTheta = dot(-pL, normalize(cl.dirAndInnerCos.xyz));
                    float outerC = cl.outerCosAndType.x;
                    float innerC = max(cl.dirAndInnerCos.w, outerC + 0.005);
                    float spotFade = clamp((cosTheta - outerC) / (innerC - outerC), 0.0, 1.0);
                    atten *= spotFade * spotFade;
                }
                if (localShadowSlot != 0u && cl.outerCosAndType.z > -0.5) {
                    uint shIdx = uint(cl.outerCosAndType.z + 0.5);
                    float lVis = (shIdx == 0u) ? localShadowMask.r
                                 : ((shIdx == 1u) ? localShadowMask.g
                                    : ((shIdx == 2u) ? localShadowMask.b
                                       : ((shIdx == 3u) ? localShadowMask.a : 1.0)));
                    atten *= lVis;
                }
                if (atten > 1e-5) {
                    vec3 pRad = cl.colorAndIntensity.rgb * cl.colorAndIntensity.w * atten;
                    direct += EvaluatePbrLight(N, Ta, Ba, V, pL, pRad, baseColor, roughness,
                                               metallic, F0, anisoStrength, iridFactor, iridIor,
                                               iridThick, sheenColor, sheenRough);
                }
            }
        }
    } else {
        uint lightBufSlot = uCam.extraSlots.z;
        uint lightCount = min(uCam.extraSlots.w, 16u);
        if (lightBufSlot != 0u && lightCount > 0u) {
            for (uint li = 0u; li < lightCount; ++li) {
                PointLightGpu pl = uBindlessLightBuf[nonuniformEXT(lightBufSlot)].lights[li];
                vec3 toLight = pl.posAndRadius.xyz - inWorldPos;
                float distSq = dot(toLight, toLight);
                float radius = max(pl.posAndRadius.w, 0.01);
                if (distSq < radius * radius) {
                    float dist = sqrt(max(distSq, 1e-4));
                    vec3 pL = toLight / dist;
                    float ratio = dist / radius;
                    float r2 = ratio * ratio;
                    float smoothWin = clamp(1.0 - r2 * r2, 0.0, 1.0);
                    float atten = (smoothWin * smoothWin) / (distSq + 0.25);
                    vec3 pRad = pl.colorAndIntensity.rgb * pl.colorAndIntensity.w * atten;
                    direct += EvaluatePbrLight(N, Ta, Ba, V, pL, pRad, baseColor, roughness,
                                               metallic, F0, anisoStrength, iridFactor, iridIor,
                                               iridThick, sheenColor, sheenRough);
                }
            }
        }
    }

    // 3. Ambient / Split-Sum Compute IBL (with Anisotropic Bent Normal + Iridescence + Sheen IBL)
    vec3 ambient = vec3(0.0);
    vec3 envSpec = vec3(0.0);
    vec3 iblN = N;
    if (anisoStrength > 0.001) {
        vec3 anisoDir = Ba;
        vec3 anisoTan = cross(anisoDir, V);
        if (dot(anisoTan, anisoTan) > 1e-5) {
            vec3 anisoBentN = normalize(cross(normalize(anisoTan), anisoDir));
            float bendFactor = anisoStrength * clamp(1.25 - roughness, 0.0, 1.0) * 0.65;
            iblN = normalize(mix(N, anisoBentN, bendFactor));
        }
    }
    vec3 R = reflect(-V, iblN);
    float NdotV = max(dot(N, V), 0.001);

    vec3 F_ibl_base = FresnelSchlickRoughness(NdotV, F0, roughness);
    if (iridFactor > 0.001) {
        vec3 F_irid_ibl = EvalIridescence(1.0, iridIor, NdotV, iridThick, F0);
        F_ibl_base = mix(F_ibl_base, F_irid_ibl, iridFactor);
    }

    if (uCam.lightingParams.x > 0.5 && uCam.bindlessSlots.x != 0u &&
        uCam.extraSlots.x != 0u && uCam.extraSlots.y != 0u) {
        uint irrSlot = uCam.bindlessSlots.x;
        uint preSlot = uCam.extraSlots.x;
        uint brdfSlot = uCam.extraSlots.y;
        float iblGain = max(uCam.lightingParams.w, 0.1);

        vec3 kD_ibl = (vec3(1.0) - F_ibl_base) * (1.0 - metallic);
        vec3 irradiance = texture(
            sampler2D(uBindlessTex[nonuniformEXT(irrSlot)], sLinear),
            DirToEquirectUv(N)).rgb;
        ambient = kD_ibl * baseColor * irradiance * iblGain * ao;

        float mipLevel = roughness * 4.0;
        vec3 prefiltered = textureLod(
            sampler2D(uBindlessTex[nonuniformEXT(preSlot)], sLinear),
            DirToEquirectUv(R), mipLevel).rgb;
        vec2 brdf = texture(
            sampler2D(uBindlessTex[nonuniformEXT(brdfSlot)], sLinear),
            vec2(clamp(NdotV, 0.01, 0.99), clamp(roughness, 0.02, 0.99))).rg;
        envSpec = prefiltered * (F_ibl_base * brdf.x + vec3(brdf.y)) * iblGain * ao;

        // Grazing velvet sheen environment lobe
        float maxSheen = max(sheenColor.r, max(sheenColor.g, sheenColor.b));
        if (maxSheen > 0.001) {
            float sheenGrazing = pow(clamp(1.0 - NdotV, 0.0, 1.0), mix(1.6, 3.8, 1.0 - sheenRough));
            vec3 sheenPref = textureLod(
                sampler2D(uBindlessTex[nonuniformEXT(preSlot)], sLinear),
                DirToEquirectUv(reflect(-V, N)), clamp(sheenRough * 4.0, 0.5, 4.0)).rgb;
            envSpec += sheenColor * sheenPref * (0.25 + 1.15 * sheenGrazing) * iblGain * ao;
        }
    } else {
        vec3 skyColor = vec3(0.32, 0.44, 0.65);
        vec3 groundColor = vec3(0.14, 0.12, 0.10);
        vec3 hemi = mix(groundColor, skyColor, N.y * 0.5 + 0.5);
        ambient = baseColor * hemi * (uCam.lightDirAndAmbient.w * 1.65) * ao;
        envSpec = mix(groundColor, skyColor * 1.4, R.y * 0.5 + 0.5) * F_ibl_base * (1.0 - roughness * 0.7) * ao;
        float maxSheen = max(sheenColor.r, max(sheenColor.g, sheenColor.b));
        if (maxSheen > 0.001) {
            float sheenGrazing = pow(clamp(1.0 - NdotV, 0.0, 1.0), 2.2);
            envSpec += sheenColor * hemi * (0.35 + 1.1 * sheenGrazing) * ao;
        }
    }

    // 4. Emissive (glTF 2.0 emissiveTexture * emissiveFactor * strength, or legacy procedural mr.r mask)
    vec3 emissive = vec3(0.0);
    if ((matFlags & kMatFlagLegacyMrEmissive) != 0u) {
        emissive = baseColor * (mrSample.r * mat.pbrParams.z) * 1.8;
    } else if (emissiveSlot != 0u) {
        vec3 emSample = texture(
            sampler2D(uBindlessTex[nonuniformEXT(emissiveSlot)],
                      uBindlessSamplers[nonuniformEXT(sampSlot)]),
            inUv).rgb;
        emissive = emSample * mat.emissiveAndScales.rgb;
    } else {
        emissive = mat.emissiveAndScales.rgb;
    }

    vec3 baseLit = direct + ambient + envSpec;

    // 5. M15 KHR_materials_clearcoat: physical dual-lobe dielectric top coat (F0 = 0.04)
    float clearcoatFactor = clamp(mat.clearcoatAndTransmission.x, 0.0, 1.0);
    vec3 clearcoatContrib = vec3(0.0);
    if (clearcoatFactor > 0.001) {
        float ccRough = clamp(mat.clearcoatAndTransmission.y, 0.04, 1.0);
        vec3 F_cc_view = FresnelSchlickRoughness(NdotV, vec3(0.04), ccRough);
        float NdotL_sun = max(dot(N, L), 0.0);
        vec3 ccDirect = vec3(0.0);
        if (NdotL_sun > 0.0) {
            vec3 H_cc = normalize(V + L);
            float D_cc = DistributionGGX(N, H_cc, ccRough);
            float G_cc = GeometrySmith(N, V, L, ccRough);
            vec3 F_cc_l = FresnelSchlick(max(dot(H_cc, V), 0.0), vec3(0.04));
            ccDirect = (D_cc * G_cc * F_cc_l) / max(4.0 * NdotV * NdotL_sun, 1e-4) *
                       (sunRadiance * sunVis) * NdotL_sun;
        }
        vec3 ccEnv = vec3(0.0);
        if (uCam.lightingParams.x > 0.5 && uCam.extraSlots.x != 0u && uCam.extraSlots.y != 0u) {
            vec3 ccPre = textureLod(
                sampler2D(uBindlessTex[nonuniformEXT(uCam.extraSlots.x)], sLinear),
                DirToEquirectUv(R), ccRough * 4.0).rgb;
            vec2 ccBrdf = texture(
                sampler2D(uBindlessTex[nonuniformEXT(uCam.extraSlots.y)], sLinear),
                vec2(clamp(NdotV, 0.01, 0.99), clamp(ccRough, 0.02, 0.99))).rg;
            ccEnv = ccPre * (F_cc_view * ccBrdf.x + vec3(ccBrdf.y)) *
                    max(uCam.lightingParams.w, 0.1) * ao;
        } else {
            vec3 skyC = vec3(0.32, 0.44, 0.65);
            vec3 gndC = vec3(0.14, 0.12, 0.10);
            ccEnv = mix(gndC, skyC * 1.5, R.y * 0.5 + 0.5) * F_cc_view * (1.0 - ccRough * 0.6) * ao;
        }
        clearcoatContrib = clearcoatFactor * (ccDirect + ccEnv);
        baseLit = baseLit * (1.0 - clearcoatFactor * F_cc_view.r) + clearcoatContrib;
    }

    vec3 finalColor = baseLit + emissive;
    float finalAlpha = outAlpha;

    // 6. M15 KHR_materials_transmission: Snell's law screen-space refraction + chromatic dispersion
    float transmissionFactor = clamp(mat.clearcoatAndTransmission.z, 0.0, 1.0);
    if (transmissionFactor > 0.01) {
        float ior = clamp(mat.clearcoatAndTransmission.w, 1.01, 2.5);
        float f0Ior = (ior - 1.0) / (ior + 1.0);
        f0Ior = f0Ior * f0Ior;
        vec3 F_tr = FresnelSchlickRoughness(NdotV, vec3(f0Ior), roughness);

        // Refract ray through dielectric volume and project into background HDR copy (tFallbackAlbedo)
        vec3 refrDir = refract(-V, N, 1.0 / ior);
        if (dot(refrDir, refrDir) < 1e-4) {
            refrDir = -V;
        }
        vec4 refrClip = uCam.viewProj * vec4(inWorldPos + refrDir * 0.85, 1.0);
        vec2 refrNdc = refrClip.xy / max(abs(refrClip.w), 1e-5);
        vec2 refrUv = vec2(refrNdc.x * 0.5 + 0.5, 0.5 - refrNdc.y * 0.5);
        vec2 uvDelta = clamp(refrUv - screenUv, vec2(-0.18), vec2(0.18));
        vec2 baseUv = clamp(screenUv + uvDelta, vec2(0.002), vec2(0.998));

        // Subtle physical RGB dispersion for crystal clarity
        vec2 disp = uvDelta * 0.10;
        float bgR = texture(sampler2D(tFallbackAlbedo, sLinear),
                            clamp(baseUv + disp, vec2(0.002), vec2(0.998))).r;
        float bgG = texture(sampler2D(tFallbackAlbedo, sLinear), baseUv).g;
        float bgB = texture(sampler2D(tFallbackAlbedo, sLinear),
                            clamp(baseUv - disp, vec2(0.002), vec2(0.998))).b;
        vec3 refractedBg = vec3(bgR, bgG, bgB) * baseColor;

        // M19 KHR_materials_volume: Beer-Lambert physical internal absorption through colored glass
        float volThickness = max(mat.occlusionAndAlpha.z, 0.0);
        if (volThickness > 0.001) {
            float attenDist = max(mat.volumeAttenuation.w, 0.001);
            vec3 attenCol = clamp(mat.volumeAttenuation.rgb, vec3(0.002), vec3(1.0));
            vec3 sigmaA = -log(attenCol) / attenDist;
            float opticalPath = volThickness * mix(1.0, 1.85, 1.0 - clamp(NdotV, 0.0, 1.0));
            vec3 volTransmittance = exp(-sigmaA * opticalPath);
            refractedBg *= volTransmittance;
        }

        // Combine physically attenuated refracted volume with pure dielectric specular (no diffuse washout)
        vec3 sunGlassSpec = vec3(0.0);
        float NdotL_glass = max(dot(N, L), 0.0);
        if (NdotL_glass > 0.0) {
            vec3 H_g = normalize(V + L);
            float D_g = DistributionGGX(N, H_g, roughness);
            float G_g = GeometrySmith(N, V, L, roughness);
            vec3 F_g = FresnelSchlick(max(dot(H_g, V), 0.0), vec3(f0Ior));
            sunGlassSpec = (D_g * G_g * F_g) / max(4.0 * NdotV * NdotL_glass, 1e-4) *
                           (sunRadiance * sunVis) * NdotL_glass;
        }
        vec3 transResult = refractedBg * (vec3(1.0) - F_tr) + sunGlassSpec + envSpec +
                           clearcoatContrib + emissive;
        finalColor = mix(finalColor, transResult, transmissionFactor);
        finalAlpha = mix(finalAlpha, 1.0, transmissionFactor);
    }

    outHdrColor = vec4(finalColor, finalAlpha);
    WriteSurfaceMrt(N, roughness, metallic);
}
