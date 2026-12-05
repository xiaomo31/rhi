#pragma once

#include <array>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "renderer/assets/meshlet_builder.h"
#include "rhi/core/types.h"

namespace renderer::assets {

struct LoadedTexture {
    uint32_t width = 0;
    uint32_t height = 0;
    std::vector<uint8_t> rgba8;
};

enum class AlphaMode : uint32_t {
    Opaque = 0,
    Mask = 1,
    Blend = 2,
};

struct LoadedMaterial {
    std::string name;
    float baseColorFactor[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    float metallicFactor = 0.0f;
    float roughnessFactor = 0.6f;
    float emissiveFactor[3] = {0.0f, 0.0f, 0.0f};
    float emissiveStrength = 1.0f;
    float normalScale = 1.0f;
    float occlusionStrength = 1.0f;
    float alphaCutoff = 0.5f;
    // M15：KHR_materials_clearcoat / KHR_materials_transmission / KHR_materials_ior
    float clearcoatFactor = 0.0f;
    float clearcoatRoughness = 0.0f;
    float transmissionFactor = 0.0f;
    float ior = 1.5f;
    // M19：KHR_materials_volume / KHR_materials_sheen / KHR_materials_anisotropy / KHR_materials_iridescence
    float volumeThickness = 0.0f;
    float volumeAttenuationDistance = 1e6f;
    float volumeAttenuationColor[3] = {1.0f, 1.0f, 1.0f};
    float sheenColorFactor[3] = {0.0f, 0.0f, 0.0f};
    float sheenRoughnessFactor = 0.0f;
    float anisotropyStrength = 0.0f;
    float anisotropyRotation = 0.0f;
    float iridescenceFactor = 0.0f;
    float iridescenceIor = 1.3f;
    float iridescenceThicknessMin = 100.0f;
    float iridescenceThicknessMax = 400.0f;
    AlphaMode alphaMode = AlphaMode::Opaque;
    bool doubleSided = false;
    bool unlit = false;
    int32_t baseColorTextureIndex = -1;
    int32_t metallicRoughnessTextureIndex = -1;
    int32_t normalTextureIndex = -1;
    int32_t occlusionTextureIndex = -1;
    int32_t emissiveTextureIndex = -1;
};

struct SkinVertexInput {
    uint32_t joints[4] = {0u, 0u, 0u, 0u};
    float weights[4] = {1.0f, 0.0f, 0.0f, 0.0f};
};
static_assert(sizeof(SkinVertexInput) == 32, "SkinVertexInput must match std430 layout");

struct LoadedNode {
    std::string name;
    int32_t parentIndex = -1;
    std::vector<uint32_t> children;
    float translation[3] = {0.0f, 0.0f, 0.0f};
    float rotation[4] = {0.0f, 0.0f, 0.0f, 1.0f};  // xyzw 四元数
    float scale[3] = {1.0f, 1.0f, 1.0f};
    bool hasMatrix = false;
    float matrix[16] = {
        1.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 1.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 1.0f, 0.0f,
        0.0f, 0.0f, 0.0f, 1.0f,
    };
    int32_t meshIndex = -1;
    int32_t skinIndex = -1;
};

struct LoadedSkin {
    std::string name;
    std::vector<uint32_t> jointNodeIndices;
    std::vector<std::array<float, 16>> inverseBindMatrices;  // 列主序 4x4 逆绑定矩阵
};

enum class AnimationInterpolation : uint8_t {
    Linear = 0,
    Step = 1,
    CubicSpline = 2,
};

enum class AnimationPath : uint8_t {
    Translation = 0,
    Rotation = 1,
    Scale = 2,
};

struct AnimationSampler {
    AnimationInterpolation interpolation = AnimationInterpolation::Linear;
    std::vector<float> timestamps;
    std::vector<float> values;
};

struct AnimationChannel {
    uint32_t samplerIndex = 0;
    uint32_t targetNode = 0;
    AnimationPath path = AnimationPath::Translation;
};

struct LoadedAnimationClip {
    std::string name;
    float duration = 0.0f;
    std::vector<AnimationSampler> samplers;
    std::vector<AnimationChannel> channels;
};

struct LoadedPrimitiveInstance {
    std::string name;
    uint32_t firstVertex = 0;
    uint32_t vertexCount = 0;
    uint32_t firstIndex = 0;
    uint32_t indexCount = 0;
    uint32_t firstMeshlet = 0;
    uint32_t meshletCount = 0;
    uint32_t materialIndex = 0;
    int32_t nodeIndex = -1;
    int32_t skinIndex = -1;
    bool isSkinned = false;
    bool isAnimated = false;
    BoundingSphere worldBound{};
};

struct LoadedSceneAsset {
    std::string sourcePath;
    std::vector<SceneVertex> vertices;
    std::vector<uint32_t> indices;
    MeshletBuildOutput meshlets;
    std::vector<LoadedMaterial> materials;
    std::vector<LoadedTexture> textures;
    std::vector<LoadedPrimitiveInstance> primitives;
    BoundingSphere sceneBound{};

    // M13：完整场景图层级、骨骼皮肤、关键帧动画与蒙皮绑定姿态数据（无动画/骨骼时为空）
    std::vector<LoadedNode> nodes;
    std::vector<uint32_t> rootNodes;
    std::vector<LoadedSkin> skins;
    std::vector<LoadedAnimationClip> animations;
    std::vector<SceneVertex> bindPoseVertices;   // 与 vertices 1:1 对应的局部/绑定姿态顶点
    std::vector<SkinVertexInput> skinInputs;     // 与 vertices 1:1 对应的骨骼索引与权重
    uint32_t totalBonePaletteCount = 0;          // 蒙皮关节 + 刚体节点总矩阵槽数

    bool HasAnimationsOrSkins() const noexcept { return !animations.empty() || !skins.empty(); }
};

// 解码内置支持的图像格式（PNG 含 RFC1951 Inflate 与全滤波、24/32-bit BMP、TGA、PPM P6）为 RGBA8
[[nodiscard]] rhi::Result DecodeImageBytes(std::span<const uint8_t> bytes,
                                           LoadedTexture& outTexture);

// 从内存加载 .glb（二进制 glTF 2.0）或 .gltf（JSON，支持 Base64 data URI 与外部 .bin/贴图）
[[nodiscard]] rhi::Result LoadGltfFromMemory(std::span<const uint8_t> bytes,
                                             const std::string& baseDir,
                                             LoadedSceneAsset& outAsset);

// 从磁盘路径加载 .gltf / .glb 模型，自动遍历节点层级、补齐法线/UV 并切分 Meshlet
[[nodiscard]] rhi::Result LoadGltfFromFile(const std::string& filePath,
                                           LoadedSceneAsset& outAsset);

}  // namespace renderer::assets
