#version 460
#extension GL_EXT_nonuniform_qualifier : require

layout(set = 0, binding = 0) uniform CameraUBO {
    mat4 viewProj;
    vec4 cameraPosAndTime;
    vec4 lightDirAndAmbient;
    mat4 invViewProj;
    vec4 invViewportAndFlags;
    uvec4 bindlessSlots;        // [iblIrradianceSlot, linearSamplerSlot, matBufSlot, matCount]
} uCam;

struct PbrMaterialGpu {
    uvec4 slotInfo;                 // [albedoSlot, mrSlot, samplerSlot, normalSlot]
    uvec4 extraSlots;               // [occlusionSlot, emissiveSlot, flags, alphaMode]
    vec4 baseTint;                  // rgba = baseColorFactor
    vec4 pbrParams;                 // [roughnessScale, metallicScale, legacyEmissiveScale, instTintMix]
    vec4 emissiveAndScales;         // rgb = emissiveFactor * strength, w = normalScale
    vec4 occlusionAndAlpha;         // x = occlusionStrength, y = alphaCutoff, z = volumeThickness, w = anisotropyStrength
    vec4 clearcoatAndTransmission;  // x = clearcoatFactor, y = clearcoatRoughness, z = transmissionFactor, w = ior
    vec4 volumeAttenuation;         // rgb = attenuationColor, w = attenuationDistance
    vec4 sheenColorAndRough;        // rgb = sheenColorFactor, w = sheenRoughnessFactor
    vec4 iridescenceAndAniso;       // x = iridescenceFactor, y = iridescenceIor, z = iridescenceThicknessMax, w = anisotropyRotation
};

layout(set = 1, binding = 0) uniform texture2D uBindlessTex[];
layout(set = 1, binding = 2) uniform sampler uBindlessSamplers[];
layout(std430, set = 1, binding = 3) readonly buffer MaterialTableBuf {
    PbrMaterialGpu materials[];
} uBindlessMatBuf[];

layout(location = 2) in vec2 inUv;
layout(location = 4) flat in uint inMaterialId;

void main() {
    uint matBufSlot = uCam.bindlessSlots.z;
    uint matCount = max(1u, uCam.bindlessSlots.w);
    uint matIdx = min(inMaterialId, matCount - 1u);

    PbrMaterialGpu mat = uBindlessMatBuf[nonuniformEXT(matBufSlot)].materials[matIdx];
    uint albSlot = mat.slotInfo.x;
    uint sampSlot = mat.slotInfo.z;
    uint alphaMode = mat.extraSlots.w;

    if (alphaMode == 1u) {
        float texAlpha = texture(
            sampler2D(uBindlessTex[nonuniformEXT(albSlot)],
                      uBindlessSamplers[nonuniformEXT(sampSlot)]),
            inUv).a;
        float alpha = texAlpha * mat.baseTint.a;
        if (alpha < mat.occlusionAndAlpha.y) {
            discard;
        }
    }
}
