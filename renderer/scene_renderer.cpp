#include "renderer/scene_renderer.h"
#include "renderer/assets/gltf_loader.h"
#include "renderer/assets/hdr_loader.h"
#include "renderer/assets/meshlet_builder.h"
#include "renderer/generated/compiled_shaders.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <thread>

namespace renderer {
namespace {


using SceneVertex = assets::SceneVertex;

struct alignas(16) CameraUniformBlock {
    scene::Mat4 viewProj{};
    float cameraPosAndTime[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float lightDirAndAmbient[4] = {0.42f, 0.80f, 0.42f, 0.28f};
    scene::Mat4 invViewProj{};
    float invViewportAndFlags[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t bindlessSlots[4] = {0u, 0u, 0u, 0u};
    scene::Mat4 prevViewProj{};
    float hizParams[4] = {1.0f, 1.0f, 1.0f, 0.0f};
    float jitterAndPrevJitter[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t extraSlots[4] = {0u, 0u, 0u, 0u};
    float lightingParams[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float reserved[16] = {};
};
static_assert(sizeof(CameraUniformBlock) == 384, "CameraUniformBlock fits in 384B UBO");

void ComputeSunDirection(float azimuthDeg, float elevationDeg, float outDir[3]) noexcept {
    constexpr float kDegToRad = 3.14159265358979323846f / 180.0f;
    const float az = azimuthDeg * kDegToRad;
    const float el = std::clamp(elevationDeg, 5.0f, 85.0f) * kDegToRad;
    const float cosEl = std::cos(el);
    outDir[0] = cosEl * std::sin(az);
    outDir[1] = std::sin(el);
    outDir[2] = cosEl * std::cos(az);
}

constexpr uint32_t kMatFlagLegacyMrEmissive = 1u;
constexpr uint32_t kMatFlagDoubleSided = 2u;
constexpr uint32_t kMatFlagUnlit = 4u;

struct alignas(16) PbrMaterialGpuEntry {
    uint32_t slotInfo[4] = {0u, 0u, 0u, 0u};              // [albedoSlot, mrSlot, samplerSlot, normalSlot]
    uint32_t extraSlots[4] = {0u, 0u, 0u, 0u};            // [occlusionSlot, emissiveSlot, flags, alphaMode]
    float baseTint[4] = {1.0f, 1.0f, 1.0f, 1.0f};         // rgba = baseColorFactor
    float pbrParams[4] = {0.3f, 0.1f, 0.0f, 0.2f};        // [roughness, metallic, legacyEmissive, instTintMix]
    float emissiveAndScales[4] = {0.0f, 0.0f, 0.0f, 1.0f};// rgb = emissiveFactor * strength, w = normalScale
    float occlusionAndAlpha[4] = {1.0f, 0.5f, 0.0f, 0.0f};// x=occlusionStrength, y=alphaCutoff, z=volumeThickness, w=anisotropyStrength
    float clearcoatAndTransmission[4] = {0.0f, 0.0f, 0.0f, 1.5f};  // x=clearcoat, y=ccRough, z=transmission, w=ior
    float volumeAttenuation[4] = {1.0f, 1.0f, 1.0f, 1e6f};         // rgb=attenuationColor, w=attenuationDistance
    float sheenColorAndRough[4] = {0.0f, 0.0f, 0.0f, 0.0f};        // rgb=sheenColor, w=sheenRoughness
    float iridescenceAndAniso[4] = {0.0f, 1.3f, 400.0f, 0.0f};     // x=iridFactor, y=iridIor, z=iridThickMax, w=anisoRot
};
static_assert(sizeof(PbrMaterialGpuEntry) == 160, "PbrMaterialGpuEntry must match std430 layout");

constexpr uint32_t kCubeIndexCount = 36;

void BuildUnitSphereInscribedCube(std::array<SceneVertex, 24>& outVerts,
                                  std::array<uint32_t, kCubeIndexCount>& outIndices) {
    // 1 / sqrt(3) 保证立方体 8 个顶点恰好内接于单位球，使 centerAndRadius.w 精确等于外接包围球半径
    constexpr float h = 0.57735027f;
    outVerts = {{
        // +Z 前面
        {-h, -h,  h,  0.0f,  0.0f,  1.0f, 0.0f, 1.0f},
        { h, -h,  h,  0.0f,  0.0f,  1.0f, 1.0f, 1.0f},
        { h,  h,  h,  0.0f,  0.0f,  1.0f, 1.0f, 0.0f},
        {-h,  h,  h,  0.0f,  0.0f,  1.0f, 0.0f, 0.0f},
        // -Z 后面
        { h, -h, -h,  0.0f,  0.0f, -1.0f, 0.0f, 1.0f},
        {-h, -h, -h,  0.0f,  0.0f, -1.0f, 1.0f, 1.0f},
        {-h,  h, -h,  0.0f,  0.0f, -1.0f, 1.0f, 0.0f},
        { h,  h, -h,  0.0f,  0.0f, -1.0f, 0.0f, 0.0f},
        // +X 右面
        { h, -h,  h,  1.0f,  0.0f,  0.0f, 0.0f, 1.0f},
        { h, -h, -h,  1.0f,  0.0f,  0.0f, 1.0f, 1.0f},
        { h,  h, -h,  1.0f,  0.0f,  0.0f, 1.0f, 0.0f},
        { h,  h,  h,  1.0f,  0.0f,  0.0f, 0.0f, 0.0f},
        // -X 左面
        {-h, -h, -h, -1.0f,  0.0f,  0.0f, 0.0f, 1.0f},
        {-h, -h,  h, -1.0f,  0.0f,  0.0f, 1.0f, 1.0f},
        {-h,  h,  h, -1.0f,  0.0f,  0.0f, 1.0f, 0.0f},
        {-h,  h, -h, -1.0f,  0.0f,  0.0f, 0.0f, 0.0f},
        // +Y 顶面
        {-h,  h,  h,  0.0f,  1.0f,  0.0f, 0.0f, 1.0f},
        { h,  h,  h,  0.0f,  1.0f,  0.0f, 1.0f, 1.0f},
        { h,  h, -h,  0.0f,  1.0f,  0.0f, 1.0f, 0.0f},
        {-h,  h, -h,  0.0f,  1.0f,  0.0f, 0.0f, 0.0f},
        // -Y 底面
        {-h, -h, -h,  0.0f, -1.0f,  0.0f, 0.0f, 1.0f},
        { h, -h, -h,  0.0f, -1.0f,  0.0f, 1.0f, 1.0f},
        { h, -h,  h,  0.0f, -1.0f,  0.0f, 1.0f, 0.0f},
        {-h, -h,  h,  0.0f, -1.0f,  0.0f, 0.0f, 0.0f},
    }};
    for (uint32_t face = 0; face < 6; ++face) {
        const uint32_t base = face * 4;
        const uint32_t idx = face * 6;
        outIndices[idx + 0] = base + 0;
        outIndices[idx + 1] = base + 1;
        outIndices[idx + 2] = base + 2;
        outIndices[idx + 3] = base + 0;
        outIndices[idx + 4] = base + 2;
        outIndices[idx + 5] = base + 3;
    }
    assets::ComputeVertexTangents(outVerts, outIndices);
}

void BuildProceduralSceneInstances(uint32_t count, bool highEndLayout,
                                   std::vector<gpu_driven::GpuInstanceInput>& out) {
    out.clear();
    out.resize(std::max<uint32_t>(1u, count));
    constexpr float kTwoPi = 6.283185307179586f;

    for (uint32_t i = 0; i < static_cast<uint32_t>(out.size()); ++i) {
        auto& inst = out[i];
        inst.indexCount = kCubeIndexCount;
        inst.firstIndex = 0;
        inst.vertexOffset = 0;
        inst.firstInstance = i;

        if (i == 0) {
            // 中心主雕像立方体（默认相机正视中心）
            inst.centerAndRadius[0] = 0.0f;
            inst.centerAndRadius[1] = 0.8f;
            inst.centerAndRadius[2] = 0.0f;
            inst.centerAndRadius[3] = 1.65f;
            inst.color[0] = 0.95f;
            inst.color[1] = 0.52f;
            inst.color[2] = 0.22f;
            inst.color[3] = 1.0f;
            continue;
        }

        if (highEndLayout) {
            if (i == 1) {
                // 右上悬浮太阳遮挡卫星（材质 1：拉丝赤金），在中心主雕像右半侧投下清晰光线追踪硬阴影
                inst.centerAndRadius[0] = 1.05f;
                inst.centerAndRadius[1] = 3.05f;
                inst.centerAndRadius[2] = 1.65f;
                inst.centerAndRadius[3] = 0.95f;
                inst.color[0] = 1.0f;
                inst.color[1] = 0.84f;
                inst.color[2] = 0.38f;
                inst.color[3] = 1.0f;
                continue;
            }
            if (i == 2) {
                // 宽幅石材广场基座（材质 2：钴蓝釉面方砖，顶面 y = -0.147），承接全场光追阴影与接触 AO
                inst.centerAndRadius[0] = 0.0f;
                inst.centerAndRadius[1] = -14.35f;
                inst.centerAndRadius[2] = 0.0f;
                inst.centerAndRadius[3] = 24.60f;
                inst.color[0] = 0.80f;
                inst.color[1] = 0.88f;
                inst.color[2] = 0.98f;
                inst.color[3] = 1.0f;
                continue;
            }
            if (i == 3) {
                // 前景左侧翡翠科技方碑（材质 3：翡翠发光纹理），使默认视角同屏展示全部 4 套 Bindless PBR 材质
                inst.centerAndRadius[0] = -2.45f;
                inst.centerAndRadius[1] = 0.65f;
                inst.centerAndRadius[2] = 1.85f;
                inst.centerAndRadius[3] = 0.92f;
                inst.color[0] = 0.35f;
                inst.color[1] = 0.96f;
                inst.color[2] = 0.68f;
                inst.color[3] = 1.0f;
                continue;
            }
        }

        const uint32_t idxBase = highEndLayout ? (i - 4u) : (i - 1u);
        const uint32_t ring = idxBase / 16u;
        const uint32_t slot = idxBase % 16u;
        const float angle = (static_cast<float>(slot) / 16.0f) * kTwoPi;
        const float ringRadius = 4.2f + static_cast<float>(ring) * 5.5f;
        const float height = ((slot % 2u == 0u) ? 0.4f : 1.6f) + static_cast<float>(ring) * 0.35f;

        inst.centerAndRadius[0] = std::cos(angle) * ringRadius;
        inst.centerAndRadius[1] = height;
        inst.centerAndRadius[2] = std::sin(angle) * ringRadius;
        inst.centerAndRadius[3] = 0.85f + 0.15f * static_cast<float>(slot % 3u);

        inst.color[0] = 0.30f + 0.65f * (0.5f + 0.5f * std::cos(angle));
        inst.color[1] = 0.30f + 0.65f * (0.5f + 0.5f * std::sin(angle + 1.1f));
        inst.color[2] = 0.35f + 0.60f * (0.5f + 0.5f * std::cos(angle * 2.0f));
        inst.color[3] = 1.0f;
    }
}

void BuildProceduralPbrMaterialTextures(uint32_t matIdx, uint32_t dim,
                                        std::vector<uint8_t>& outAlbedo,
                                        std::vector<uint8_t>& outMrEmissive) {
    outAlbedo.resize(static_cast<size_t>(dim) * dim * 4u);
    outMrEmissive.resize(static_cast<size_t>(dim) * dim * 4u);

    for (uint32_t y = 0; y < dim; ++y) {
        for (uint32_t x = 0; x < dim; ++x) {
            const size_t off = (static_cast<size_t>(y) * dim + x) * 4u;
            const bool tile = (((x / 8u) + (y / 8u)) & 1u) != 0u;
            const bool grout = (x % 8u == 0u) || (y % 8u == 0u);

            if (matIdx == 0u) {
                // 材质 0：抛光暖白象牙大理石（低金属度、光滑高光）
                const uint8_t vein = static_cast<uint8_t>(((x * 5u + y * 3u) & 15u) * 2u);
                const uint8_t base = grout ? 175u : (tile ? 242u : 218u);
                outAlbedo[off + 0] = static_cast<uint8_t>(std::min<uint32_t>(255u, base + 8u));
                outAlbedo[off + 1] = static_cast<uint8_t>( base > vein / 2u ? base - vein / 2u : base );
                outAlbedo[off + 2] = static_cast<uint8_t>( base > vein ? base - vein : base );
                outAlbedo[off + 3] = 255u;

                outMrEmissive[off + 0] = 0u;                         // Emissive
                outMrEmissive[off + 1] = grout ? 210u : 72u;         // Roughness
                outMrEmissive[off + 2] = 16u;                        // Metallic
                outMrEmissive[off + 3] = 255u;
            } else if (matIdx == 1u) {
                // 材质 1：拉丝太阳赤金（高金属度、丝状粗糙度调制）
                const uint8_t streak = static_cast<uint8_t>(((y * 13u + x * 2u) & 15u) * 3u);
                outAlbedo[off + 0] = static_cast<uint8_t>(250u - streak / 3u);
                outAlbedo[off + 1] = static_cast<uint8_t>(196u - streak / 2u);
                outAlbedo[off + 2] = static_cast<uint8_t>(72u + streak / 3u);
                outAlbedo[off + 3] = 255u;

                outMrEmissive[off + 0] = 0u;
                outMrEmissive[off + 1] = static_cast<uint8_t>(52u + streak);
                outMrEmissive[off + 2] = 242u;
                outMrEmissive[off + 3] = 255u;
            } else if (matIdx == 2u) {
                // 材质 2：钴蓝釉面广场方砖（深海蓝釉面 + 浅灰砖缝）
                if (grout) {
                    outAlbedo[off + 0] = 148u;
                    outAlbedo[off + 1] = 160u;
                    outAlbedo[off + 2] = 178u;
                } else {
                    outAlbedo[off + 0] = tile ? 48u : 36u;
                    outAlbedo[off + 1] = tile ? 112u : 92u;
                    outAlbedo[off + 2] = tile ? 228u : 198u;
                }
                outAlbedo[off + 3] = 255u;

                outMrEmissive[off + 0] = 0u;
                outMrEmissive[off + 1] = grout ? 220u : 58u;
                outMrEmissive[off + 2] = grout ? 12u : 45u;
                outMrEmissive[off + 3] = 255u;
            } else {
                // 材质 3：翡翠电路装甲板（半金属绿宝石 + 发光能量纹路）
                const bool circuit = ((x % 16u == 7u) && (y % 16u < 12u)) ||
                                     ((y % 16u == 7u) && (x % 16u < 12u));
                outAlbedo[off + 0] = circuit ? 90u : 28u;
                outAlbedo[off + 1] = circuit ? 255u : (tile ? 196u : 158u);
                outAlbedo[off + 2] = circuit ? 185u : 112u;
                outAlbedo[off + 3] = 255u;

                outMrEmissive[off + 0] = circuit ? 255u : 18u;
                outMrEmissive[off + 1] = circuit ? 40u : 88u;
                outMrEmissive[off + 2] = circuit ? 220u : 165u;
                outMrEmissive[off + 3] = 255u;
            }
        }
    }
}

// 生成程序化斜角浮雕法线贴图（切线空间编码 [0,255]，用于验证 TBN 法线扰动）
void BuildProceduralNormalMap(uint32_t matIdx, uint32_t dim, std::vector<uint8_t>& outRgba) {
    outRgba.resize(static_cast<size_t>(dim) * dim * 4u);
    const float freq = (matIdx == 0u) ? 4.0f : (matIdx == 1u ? 6.0f : 3.0f);
    const float amp = (matIdx == 2u) ? 0.55f : 0.72f;
    for (uint32_t y = 0; y < dim; ++y) {
        const float v = (static_cast<float>(y) + 0.5f) / static_cast<float>(dim);
        for (uint32_t x = 0; x < dim; ++x) {
            const float u = (static_cast<float>(x) + 0.5f) / static_cast<float>(dim);
            const float gx = std::cos(u * freq * 6.2831853f) * amp;
            const float gy = std::cos(v * freq * 6.2831853f) * amp;
            float nx = -gx;
            float ny = -gy;
            float nz = 1.0f;
            const float invL = 1.0f / std::sqrt(nx * nx + ny * ny + nz * nz);
            nx *= invL;
            ny *= invL;
            nz *= invL;
            const size_t o = (static_cast<size_t>(y) * dim + x) * 4u;
            outRgba[o + 0] = static_cast<uint8_t>(std::clamp((nx * 0.5f + 0.5f) * 255.0f, 0.0f, 255.0f));
            outRgba[o + 1] = static_cast<uint8_t>(std::clamp((ny * 0.5f + 0.5f) * 255.0f, 0.0f, 255.0f));
            outRgba[o + 2] = static_cast<uint8_t>(std::clamp((nz * 0.5f + 0.5f) * 255.0f, 0.0f, 255.0f));
            outRgba[o + 3] = 255u;
        }
    }
}

void FillTlasInstancesFromScene(const std::vector<gpu_driven::GpuInstanceInput>& sceneInstances,
                                const std::vector<uint64_t>& blasAddrs,
                                const std::vector<uint32_t>& instanceBlasIndices,
                                const std::vector<uint8_t>& instanceIsTransparent,
                                std::vector<rhi::AccelerationStructureInstance>& outTlasInstances) {
    outTlasInstances.assign(sceneInstances.size(), rhi::AccelerationStructureInstance{});
    const uint32_t flags = static_cast<uint32_t>(
        rhi::AccelerationStructureInstanceFlags::TriangleFrontCounterClockwise |
        rhi::AccelerationStructureInstanceFlags::ForceOpaque);

    for (size_t i = 0; i < sceneInstances.size(); ++i) {
        const auto& src = sceneInstances[i];
        auto& dst = outTlasInstances[i];
        const float s = src.centerAndRadius[3];
        dst.transform[0][0] = s;
        dst.transform[0][3] = src.centerAndRadius[0];
        dst.transform[1][1] = s;
        dst.transform[1][3] = src.centerAndRadius[1];
        dst.transform[2][2] = s;
        dst.transform[2][3] = src.centerAndRadius[2];
        // BLEND 透明图元置 mask=0x00 避免在 RayQuery 阴影通道中投射纯黑不透明阴影，同时保持 TLAS 实例数不变以支持 Update
        const uint32_t mask =
            (i < instanceIsTransparent.size() && instanceIsTransparent[i] != 0u) ? 0x00u : 0xFFu;
        dst.instanceCustomIndexAndMask =
            (static_cast<uint32_t>(i) & 0x00FFFFFFu) | (mask << 24u);
        dst.sbtRecordOffsetAndFlags = (flags << 24u);
        const uint32_t blasIdx = (i < instanceBlasIndices.size()) ? instanceBlasIndices[i] : 0u;
        dst.accelerationStructureAddress =
            (blasIdx < blasAddrs.size()) ? blasAddrs[blasIdx] : blasAddrs.front();
    }
}

}  // namespace

SceneRenderer::SceneRenderer(rhi::Device& device, rhi::Handle<rhi::SwapChain> swapChain,
                             const SceneRendererConfig& config)
    : device_(device), swapChain_(swapChain), config_(config) {}

SceneRenderer::~SceneRenderer() { ShutdownResources(); }

rhi::Result SceneRenderer::Initialize(rhi::Format offscreenTargetFormat) {
    ShutdownResources();

    const rhi::Caps& caps = device_.GetCaps();
    config_.instanceCount =
        std::clamp<uint32_t>(config_.instanceCount, 1u,
                             std::max<uint32_t>(1u, caps.maxDrawIndirectCount));
    config_.workerContextCount = std::clamp<uint32_t>(config_.workerContextCount, 1u, 8u);

    const bool wantBindless = config_.enableBindlessMaterials || config_.enableIbl ||
                              config_.enableNormalMapping || config_.enablePointLights ||
                              config_.enableClusteredLighting || config_.enableSsr;
    anyHighEndRequested_ = wantBindless || config_.enableRayTracedShadows ||
                           config_.enableMeshletPipeline || config_.enableGtao ||
                           config_.enableCsmShadows ||
                           (config_.debugView != DebugViewMode::Final);
    currentDebugView_ = config_.debugView;
    showProfilerHud_ = config_.showProfilerHud;

    // 按后端 Caps 自动协商高阶特性，任一不支持均自动降级而不报错
    bindlessActive_ = wantBindless && caps.bindless &&
                      (caps.maxBindingSets == rhi::kUnlimited || caps.maxBindingSets >= 3u);

    const auto rgba8Sup = device_.QueryFormatSupport(rhi::Format::RGBA8Unorm);
    const auto srgbSup = device_.QueryFormatSupport(rhi::Format::RGBA8UnormSrgb);
    const auto depthSup = device_.QueryFormatSupport(depthFormat_);
    const bool depthSampledOk =
        rhi::Has(depthSup, rhi::FormatSupport::DepthStencil | rhi::FormatSupport::Sampled);
    rayTracedShadowsActive_ =
        config_.enableRayTracedShadows && caps.rayQuery && caps.computeShader &&
        rhi::Has(rgba8Sup, rhi::FormatSupport::Storage | rhi::FormatSupport::Sampled) &&
        depthSampledOk;

    const bool canActivateMeshlet =
        config_.enableMeshletPipeline && !config_.forceCpuCullingFallback && caps.meshShader &&
        caps.taskShader && caps.maxMeshOutputVertices >= assets::kMaxMeshletVertices &&
        caps.maxMeshOutputPrimitives >= assets::kMaxMeshletTriangles &&
        caps.maxMeshWorkgroupSize[0] >= assets::kMaxMeshletVertices;

    const bool canActivateGtao =
        config_.enableGtao && caps.computeShader && depthSampledOk &&
        rhi::Has(rgba8Sup, rhi::FormatSupport::Storage | rhi::FormatSupport::Sampled);

    const bool canActivateCsm =
        config_.enableCsmShadows && caps.computeShader && depthSampledOk &&
        rhi::Has(rgba8Sup, rhi::FormatSupport::Storage | rhi::FormatSupport::Sampled);

    useHighEndShading_ = bindlessActive_ || rayTracedShadowsActive_ || canActivateMeshlet ||
                         canActivateGtao || canActivateCsm;

    // 选择 HDR 中间缓冲格式（优先 RGBA16Float，回退 RGBA8Unorm）
    const auto hdrSup = device_.QueryFormatSupport(rhi::Format::RGBA16Float);
    if (rhi::Has(hdrSup, rhi::FormatSupport::ColorAttachment | rhi::FormatSupport::Sampled)) {
        hdrFormat_ = rhi::Format::RGBA16Float;
    } else {
        hdrFormat_ = rhi::Format::RGBA8Unorm;
    }

    rhi::Format initialOutFmt = offscreenTargetFormat;
    uint32_t slots = std::max<uint32_t>(2u, caps.maxFramesInFlight);
    if (swapChain_.IsValid()) {
        if (rhi::SwapChain* sc = device_.GetSwapChain(swapChain_)) {
            initialOutFmt = sc->GetFormat();
            slots = std::max<uint32_t>(
                1u, std::min<uint32_t>(sc->GetImageCount(), caps.maxFramesInFlight));
        }
    }

    // 1. 初始化核心池化与缓存组件
    rhi::Result r = rhi::CreateDescriptorCache(device_, descriptorCache_);
    if (!r.ok()) return r;

    r = rhi::CreateResourcePool(device_, resourcePool_);
    if (!r.ok()) return r;

    r = culler_.Initialize(device_, hdrFormat_, config_.forceCpuCullingFallback);
    if (!r.ok()) return r;

    r = hizPass_.Initialize(device_);
    if (!r.ok()) return r;

    r = gtaoPass_.Initialize(device_);
    if (!r.ok()) return r;

    if (canActivateCsm) {
        r = csmPass_.Initialize(device_, config_.csmMapSize);
        if (!r.ok()) return r;
    }

    r = localShadowPass_.Initialize(device_, depthFormat_);
    if (!r.ok()) return r;

    if (config_.enableClusteredLighting && bindlessActive_) {
        r = clusteredLightPass_.Initialize(device_);
        if (!r.ok()) return r;
    }

    if (config_.enableSsr && bindlessActive_) {
        r = ssrPass_.Initialize(device_);
        if (!r.ok()) return r;
    }

    r = postPass_.Initialize(device_);
    if (!r.ok()) return r;

    r = cinematicPass_.Initialize(device_);
    if (!r.ok()) return r;

    assets::LoadedHdrImage extHdr{};
    bool hasExtHdr = false;
    if (!config_.hdrEnvironmentPath.empty()) {
        r = assets::LoadRadianceHdrFromFile(config_.hdrEnvironmentPath, extHdr);
        if (!r.ok()) return r;
        hasExtHdr = true;
    }

    if ((config_.enableIbl && bindlessActive_) || config_.enableSkybox || hasExtHdr) {
        r = iblBaker_.Initialize(device_, hasExtHdr ? &extHdr : nullptr);
        if (!r.ok()) return r;
    }

    if (config_.enableSkybox) {
        r = skyboxPass_.Initialize(device_, hdrFormat_, depthFormat_);
        if (!r.ok()) return r;
    }

    r = velocityPass_.Initialize(device_, depthFormat_);
    if (!r.ok()) return r;

    if (config_.enableVolumetricFog) {
        r = volumetricFogPass_.Initialize(device_);
        if (!r.ok()) return r;
    }

    if (config_.enableGi && bindlessActive_) {
        r = giPass_.Initialize(device_);
        if (!r.ok()) return r;
    }

    const auto r32Sup = device_.QueryFormatSupport(rhi::Format::R32Float);
    const bool hizFormatsOk =
        rhi::Has(r32Sup, rhi::FormatSupport::Storage | rhi::FormatSupport::Sampled) &&
        depthSampledOk;
    hizOcclusionActive_ =
        config_.enableHiZOcclusionCulling && !config_.forceCpuCullingFallback &&
        hizPass_.IsSupported() && hizFormatsOk && (culler_.IsGpuDrivenActive() || canActivateMeshlet);
    twoPhaseHiZActive_ = hizOcclusionActive_ && config_.enableTwoPhaseHiZ;
    gpuStatsReadbackActive_ =
        config_.enableGpuStatsReadback && (culler_.IsGpuDrivenActive() || canActivateMeshlet);

    iblActive_ = config_.enableIbl && bindlessActive_ && iblBaker_.IsSupported();
    skyboxActive_ = config_.enableSkybox && skyboxPass_.IsInitialized();
    normalMappingActive_ = config_.enableNormalMapping && bindlessActive_;
    pointLightsActive_ = config_.enablePointLights && bindlessActive_;
    softShadowsActive_ =
        rayTracedShadowsActive_ && config_.enableSoftShadows && postPass_.IsShadowDenoiseSupported();
    bloomActive_ = config_.enableBloom && postPass_.IsBloomSupported();
    taaActive_ = config_.enableTaa && postPass_.IsTaaSupported() && depthSampledOk;
    srgbTexturesActive_ =
        config_.enableSrgbTextures && rhi::Has(srgbSup, rhi::FormatSupport::Sampled);
    mipmapsActive_ = config_.enableMipmaps;
    gtaoActive_ = canActivateGtao && gtaoPass_.IsSupported();
    autoExposureActive_ = config_.enableAutoExposure && postPass_.IsAutoExposureSupported();
    externalHdrEnvActive_ = hasExtHdr && iblBaker_.UsesExternalHdr();
    csmShadowsActive_ = canActivateCsm && csmPass_.IsSupported();
    clusteredLightingActive_ =
        config_.enableClusteredLighting && bindlessActive_ && clusteredLightPass_.IsSupported();
    ssrActive_ = config_.enableSsr && bindlessActive_ && ssrPass_.IsSupported();
    rtReflectionsActive_ = config_.enableRtReflections && ssrActive_ &&
                           ssrPass_.IsRtReflectionSupported() && rayTracedShadowsActive_;
    localLightShadowsActive_ = config_.enableLocalLightShadows && clusteredLightingActive_ &&
                               bindlessActive_ && localShadowPass_.IsSupported() && depthSampledOk;
    giActive_ = config_.enableGi && bindlessActive_ && giPass_.IsSupported() && depthSampledOk;
    svgfActive_ = config_.enableSvgf;
    useSurfaceMrt_ = ssrActive_ || giActive_;
    motionBlurActive_ =
        config_.enableMotionBlur && cinematicPass_.IsMotionBlurSupported() && depthSampledOk;
    dofActive_ = config_.enableDof && cinematicPass_.IsDofSupported() && depthSampledOk;
    currentRenderScale_ = std::clamp(config_.renderScale, 0.5f, 1.0f);
    dofFocusDistance_ = std::max(0.25f, config_.dofFocusDistance);
    dofFocusRange_ = std::max(0.15f, config_.dofFocusRange);
    toneMapOperator_ = config_.toneMapOperator;
    colorGradingPreset_ = config_.colorGradingPreset;
    motionVectorsActive_ = config_.enableMotionVectors && velocityPass_.IsSupported() &&
                           (taaActive_ || motionBlurActive_);
    volumetricFogActive_ =
        config_.enableVolumetricFog && volumetricFogPass_.IsSupported() && depthSampledOk;
    autoExposureResetPending_ = true;

    if (config_.enableHudOverlay) {
        r = hudPass_.Initialize(device_, initialOutFmt);
        if (!r.ok()) return r;
    }

    r = gpuProfiler_.Initialize(device_);
    if (!r.ok()) return r;
    gpuProfiler_.SetEnabled(config_.enableGpuProfiler);
    renderGraph_.SetGpuProfiler(gpuProfiler_.IsSupported() ? &gpuProfiler_ : nullptr);

    // 2. 初始化每帧槽多线程 CommandContext、次级录制上下文与异步 GPU 统计回读缓冲
    frameSlots_.resize(slots);
    for (uint32_t s = 0; s < slots; ++s) {
        frameSlots_[s].workerContexts.resize(config_.workerContextCount);
        for (uint32_t w = 0; w < config_.workerContextCount; ++w) {
            rhi::CommandPoolDesc cpd{};
            cpd.queueType = rhi::QueueType::Graphics;
            cpd.level = rhi::CommandListLevel::Primary;
            cpd.automaticBarriers = rhi::AutomaticBarrierMode::Disabled;
            cpd.initialCapacity = 2;
            cpd.debugName = "ScenePrimaryWorkerCtx";
            r = rhi::CreateCommandContext(device_, cpd, frameSlots_[s].workerContexts[w]);
            if (!r.ok()) return r;
        }
        if (config_.useSecondaryInOpaquePass) {
            frameSlots_[s].secondaryContexts.resize(2);
            for (uint32_t w = 0; w < 2; ++w) {
                rhi::CommandPoolDesc scpd{};
                scpd.queueType = rhi::QueueType::Graphics;
                scpd.level = rhi::CommandListLevel::Secondary;
                scpd.automaticBarriers = rhi::AutomaticBarrierMode::Disabled;
                scpd.initialCapacity = 0;
                scpd.debugName = "SceneSecondaryWorkerCtx";
                r = rhi::CreateCommandContext(device_, scpd, frameSlots_[s].secondaryContexts[w]);
                if (!r.ok()) return r;
            }
        }
        if (gpuStatsReadbackActive_) {
            rhi::BufferDesc rbDesc{};
            rbDesc.size = sizeof(gpu_driven::GpuCullStats);
            rbDesc.usage = rhi::BufferUsage::CopyDst;
            rbDesc.memory = rhi::MemoryType::Readback;
            rbDesc.debugName = "FrameSlotGpuStatsReadback";
            r = device_.CreateBuffer(rbDesc, frameSlots_[s].statsReadbackBuf);
            if (!r.ok()) return r;
        }
        if (autoExposureActive_) {
            rhi::BufferDesc erbDesc{};
            erbDesc.size = 16;
            erbDesc.usage = rhi::BufferUsage::CopyDst;
            erbDesc.memory = rhi::MemoryType::Readback;
            erbDesc.debugName = "FrameSlotExposureReadback";
            r = device_.CreateBuffer(erbDesc, frameSlots_[s].exposureReadbackBuf);
            if (!r.ok()) return r;
        }
    }

    // 3. 加载外部 glTF 2.0 / GLB 资产或生成内置程序化场景，并同步切分/打包 Meshlet 簇数据
    std::vector<SceneVertex> sceneVerts;
    std::vector<uint32_t> sceneIndices;
    std::vector<SceneVertex> bindPoseVerts;
    std::vector<assets::SkinVertexInput> skinInputs;
    assets::MeshletBuildOutput meshletData;
    std::vector<assets::MeshletClusterItem> clusterItems;
    assets::LoadedSceneAsset gltfAsset;
    blasRanges_.clear();

    if (!config_.gltfModelPath.empty()) {
        r = assets::LoadGltfFromFile(config_.gltfModelPath, gltfAsset);
        if (!r.ok()) return r;
        if (gltfAsset.primitives.empty() || gltfAsset.vertices.empty() ||
            gltfAsset.indices.empty()) {
            return rhi::Result::Failure(rhi::ErrorCode::InvalidArgument,
                                        "glTF asset has no valid geometry");
        }
        gltfLoaded_ = true;
        if (config_.enableAnimation && gltfAsset.HasAnimationsOrSkins()) {
            animator_.InitializeFromAsset(gltfAsset);
            animator_.SetPlaybackSpeed(config_.animationSpeed);
            animator_.SetPaused(config_.animationPaused);
            animationActive_ =
                animator_.IsActive() || animator_.GetBoneCount() > 0u;
            bindPoseVerts = std::move(gltfAsset.bindPoseVertices);
            skinInputs = std::move(gltfAsset.skinInputs);
        }
        sceneVerts = std::move(gltfAsset.vertices);
        sceneIndices = std::move(gltfAsset.indices);
        meshletData = std::move(gltfAsset.meshlets);
        materialCount_ = std::max<uint32_t>(1u, static_cast<uint32_t>(gltfAsset.materials.size()));

        const uint32_t primCount = static_cast<uint32_t>(gltfAsset.primitives.size());
        // 按材质渲染桶分区重排图元：单面 OPAQUE 连续排在 [0, standardOpaqueCount_) 供 GPU-Driven / Hi-Z / Meshlet 满速处理，
        // 随后依次排入 DoubleSided OPAQUE、AlphaMask 与 BLEND 透明图元
        std::vector<uint32_t> orderStandardOpaque;
        std::vector<uint32_t> orderDoubleOpaque;
        std::vector<uint32_t> orderMaskSingle;
        std::vector<uint32_t> orderMaskDouble;
        std::vector<uint32_t> orderBlend;
        bool anyGltfNormalMap = false;
        clearcoatMaterialCount_ = 0u;
        transmissiveInstanceCount_ = 0u;
        advancedPbrMaterialCount_ = 0u;
        hasTransmissiveMaterials_ = false;
        for (const auto& gm : gltfAsset.materials) {
            if (gm.normalTextureIndex >= 0) anyGltfNormalMap = true;
            if (gm.clearcoatFactor > 0.01f) ++clearcoatMaterialCount_;
            if (gm.transmissionFactor > 0.01f) hasTransmissiveMaterials_ = true;
            const bool hasSheen =
                (gm.sheenColorFactor[0] > 0.01f || gm.sheenColorFactor[1] > 0.01f ||
                 gm.sheenColorFactor[2] > 0.01f);
            if (gm.volumeThickness > 0.001f || hasSheen || gm.anisotropyStrength > 0.01f ||
                gm.iridescenceFactor > 0.01f) {
                ++advancedPbrMaterialCount_;
            }
        }
        if (anyGltfNormalMap && bindlessActive_) {
            normalMappingActive_ = true;
        }

        for (uint32_t origP = 0; origP < primCount; ++origP) {
            const auto& prim = gltfAsset.primitives[origP];
            const auto& mat = (prim.materialIndex < gltfAsset.materials.size())
                                  ? gltfAsset.materials[prim.materialIndex]
                                  : assets::LoadedMaterial{};
            if (mat.alphaMode == assets::AlphaMode::Blend || mat.transmissionFactor > 0.01f) {
                orderBlend.push_back(origP);
                if (mat.transmissionFactor > 0.01f) ++transmissiveInstanceCount_;
            } else if (mat.alphaMode == assets::AlphaMode::Mask) {
                if (mat.doubleSided) {
                    orderMaskDouble.push_back(origP);
                } else {
                    orderMaskSingle.push_back(origP);
                }
            } else if (mat.doubleSided) {
                orderDoubleOpaque.push_back(origP);
            } else {
                orderStandardOpaque.push_back(origP);
            }
        }

        std::vector<uint32_t> orderedPrims;
        orderedPrims.reserve(primCount);
        orderedPrims.insert(orderedPrims.end(), orderStandardOpaque.begin(),
                            orderStandardOpaque.end());
        orderedPrims.insert(orderedPrims.end(), orderDoubleOpaque.begin(), orderDoubleOpaque.end());
        orderedPrims.insert(orderedPrims.end(), orderMaskSingle.begin(), orderMaskSingle.end());
        orderedPrims.insert(orderedPrims.end(), orderMaskDouble.begin(), orderMaskDouble.end());
        orderedPrims.insert(orderedPrims.end(), orderBlend.begin(), orderBlend.end());

        standardOpaqueCount_ = static_cast<uint32_t>(orderStandardOpaque.size());
        hasSpecialMaterials_ = !orderDoubleOpaque.empty() || !orderMaskSingle.empty() ||
                               !orderMaskDouble.empty() || !orderBlend.empty();

        cpuInstances_.resize(primCount);
        instanceMeshletCounts_.resize(primCount, 0u);
        instanceBlasIndices_.resize(primCount);
        instanceIsTransparent_.assign(primCount, 0u);
        blasRanges_.resize(primCount);
        for (uint32_t p = 0; p < primCount; ++p) {
            const auto& prim = gltfAsset.primitives[orderedPrims[p]];
            auto& inst = cpuInstances_[p];
            inst.centerAndRadius[0] = prim.worldBound.cx;
            inst.centerAndRadius[1] = prim.worldBound.cy;
            inst.centerAndRadius[2] = prim.worldBound.cz;
            inst.centerAndRadius[3] = std::max(prim.worldBound.radius, 1e-4f);
            const auto& mat = (prim.materialIndex < gltfAsset.materials.size())
                                  ? gltfAsset.materials[prim.materialIndex]
                                  : assets::LoadedMaterial{};
            inst.color[0] = mat.baseColorFactor[0];
            inst.color[1] = mat.baseColorFactor[1];
            inst.color[2] = mat.baseColorFactor[2];
            inst.color[3] = static_cast<float>(prim.materialIndex) + 2.0f;  // 显式编码 glTF 材质索引
            inst.indexCount = prim.indexCount;
            inst.firstIndex = prim.firstIndex;
            inst.vertexOffset = static_cast<int32_t>(prim.firstVertex);
            inst.firstInstance = p;

            instanceBlasIndices_[p] = p;
            blasRanges_[p] = {prim.firstVertex, prim.vertexCount, prim.firstIndex, prim.indexCount,
                              prim.isAnimated};

            if (p < standardOpaqueCount_) {
                instanceMeshletCounts_[p] = prim.meshletCount;
                for (uint32_t m = 0; m < prim.meshletCount; ++m) {
                    clusterItems.push_back({p, prim.firstMeshlet + m});
                }
            } else if (mat.alphaMode == assets::AlphaMode::Blend ||
                       mat.transmissionFactor > 0.01f) {
                instanceIsTransparent_[p] = 1u;
                transparentInstances_.push_back({p, mat.doubleSided});
            } else if (mat.alphaMode == assets::AlphaMode::Mask) {
                if (mat.doubleSided) {
                    alphaMaskDoubleIndices_.push_back(p);
                } else {
                    alphaMaskSingleIndices_.push_back(p);
                }
            } else {
                doubleSidedOpaqueIndices_.push_back(p);
            }
        }
    } else {
        gltfLoaded_ = false;
        hasSpecialMaterials_ = false;
        materialCount_ = kPbrMaterialCount;
        std::array<SceneVertex, 24> cubeVerts{};
        std::array<uint32_t, kCubeIndexCount> cubeIndices{};
        BuildUnitSphereInscribedCube(cubeVerts, cubeIndices);
        sceneVerts.assign(cubeVerts.begin(), cubeVerts.end());
        sceneIndices.assign(cubeIndices.begin(), cubeIndices.end());
        meshletData = assets::BuildMeshlets(sceneVerts, sceneIndices, 0u);
        if (!config_.customProceduralInstances.empty()) {
            cpuInstances_ = config_.customProceduralInstances;
            for (uint32_t i = 0; i < cpuInstances_.size(); ++i) {
                cpuInstances_[i].indexCount = kCubeIndexCount;
                cpuInstances_[i].firstIndex = 0;
                cpuInstances_[i].vertexOffset = 0;
                cpuInstances_[i].firstInstance = i;
            }
        } else {
            BuildProceduralSceneInstances(config_.instanceCount, anyHighEndRequested_,
                                          cpuInstances_);
        }

        const uint32_t instCount = static_cast<uint32_t>(cpuInstances_.size());
        standardOpaqueCount_ = instCount;
        const uint32_t cubeMeshletCount = static_cast<uint32_t>(meshletData.meshlets.size());
        instanceMeshletCounts_.assign(instCount, cubeMeshletCount);
        instanceBlasIndices_.assign(instCount, 0u);
        instanceIsTransparent_.assign(instCount, 0u);
        blasRanges_.push_back({0u, static_cast<uint32_t>(sceneVerts.size()), 0u,
                               static_cast<uint32_t>(sceneIndices.size()), false});
        clusterItems.reserve(static_cast<size_t>(instCount) * cubeMeshletCount);
        for (uint32_t i = 0; i < instCount; ++i) {
            for (uint32_t m = 0; m < cubeMeshletCount; ++m) {
                clusterItems.push_back({i, m});
            }
        }
    }
    totalClusterCount_ = static_cast<uint32_t>(clusterItems.size());
    totalSceneVertexCount_ = static_cast<uint32_t>(sceneVerts.size());

    // M13：若 glTF 资产含动画或蒙皮，初始化 GPU Compute SkinningPass 及绑定姿态输入缓冲
    if (animationActive_ && bindPoseVerts.size() == sceneVerts.size() &&
        skinInputs.size() == sceneVerts.size() && !sceneVerts.empty()) {
        r = skinningPass_.Initialize(device_);
        if (!r.ok()) return r;
        if (skinningPass_.IsSupported()) {
            gpuSkinningActive_ = true;

            std::vector<float> normParams(sceneVerts.size() * 4u, 0.0f);
            for (size_t i = 0; i < sceneVerts.size(); ++i) {
                normParams[i * 4 + 3] = 1.0f;
            }
            for (const auto& inst : cpuInstances_) {
                const uint32_t firstV = static_cast<uint32_t>(std::max<int32_t>(0, inst.vertexOffset));
                const float invR = 1.0f / std::max(inst.centerAndRadius[3], 1e-4f);
                // 按图元对应顶点范围写入归一化中心与逆半径
                (void)firstV;
                (void)invR;
            }
            for (size_t p = 0; p < blasRanges_.size() && p < cpuInstances_.size(); ++p) {
                const auto& rng = blasRanges_[p];
                const auto& inst = cpuInstances_[p];
                const float cx = inst.centerAndRadius[0];
                const float cy = inst.centerAndRadius[1];
                const float cz = inst.centerAndRadius[2];
                const float invR = 1.0f / std::max(inst.centerAndRadius[3], 1e-4f);
                for (uint32_t v = 0; v < rng.vertexCount; ++v) {
                    const uint32_t vid = rng.firstVertex + v;
                    if (vid < sceneVerts.size()) {
                        normParams[static_cast<size_t>(vid) * 4u + 0u] = cx;
                        normParams[static_cast<size_t>(vid) * 4u + 1u] = cy;
                        normParams[static_cast<size_t>(vid) * 4u + 2u] = cz;
                        normParams[static_cast<size_t>(vid) * 4u + 3u] = invR;
                    }
                }
            }

            rhi::BufferDesc rvbDesc{};
            rvbDesc.size = bindPoseVerts.size() * sizeof(SceneVertex);
            rvbDesc.usage = rhi::BufferUsage::Storage | rhi::BufferUsage::CopyDst;
            rvbDesc.memory = rhi::MemoryType::GpuOnly;
            rvbDesc.debugName = "SkinningRestVB";
            r = device_.CreateBuffer(rvbDesc, restVertexBuffer_);
            if (!r.ok()) return r;

            rhi::BufferDesc sibDesc{};
            sibDesc.size = skinInputs.size() * sizeof(assets::SkinVertexInput);
            sibDesc.usage = rhi::BufferUsage::Storage | rhi::BufferUsage::CopyDst;
            sibDesc.memory = rhi::MemoryType::GpuOnly;
            sibDesc.debugName = "SkinningJointWeightSSBO";
            r = device_.CreateBuffer(sibDesc, skinInputBuffer_);
            if (!r.ok()) return r;

            rhi::BufferDesc npbDesc{};
            npbDesc.size = normParams.size() * sizeof(float);
            npbDesc.usage = rhi::BufferUsage::Storage | rhi::BufferUsage::CopyDst;
            npbDesc.memory = rhi::MemoryType::GpuOnly;
            npbDesc.debugName = "SkinningVertexNormParamsSSBO";
            r = device_.CreateBuffer(npbDesc, vertexNormParamBuffer_);
            if (!r.ok()) return r;

            r = device_.GetUploadManager()->UploadBuffer(
                {restVertexBuffer_, 0, rvbDesc.size}, std::as_bytes(std::span(bindPoseVerts)));
            if (!r.ok()) return r;
            r = device_.GetUploadManager()->UploadBuffer(
                {skinInputBuffer_, 0, sibDesc.size}, std::as_bytes(std::span(skinInputs)));
            if (!r.ok()) return r;
            r = device_.GetUploadManager()->UploadBuffer(
                {vertexNormParamBuffer_, 0, npbDesc.size}, std::as_bytes(std::span(normParams)));
            if (!r.ok()) return r;
        }
    }

    rhi::BufferDesc vbDesc{};
    vbDesc.size = sceneVerts.size() * sizeof(SceneVertex);
    vbDesc.usage = rhi::BufferUsage::Vertex | rhi::BufferUsage::Storage | rhi::BufferUsage::CopyDst;
    if (gpuSkinningActive_) {
        vbDesc.usage = vbDesc.usage | rhi::BufferUsage::CopySrc;
    }
    vbDesc.memory = rhi::MemoryType::GpuOnly;
    vbDesc.debugName = gltfLoaded_ ? "GltfSceneVB" : "SceneCubeVB";
    r = device_.CreateBuffer(vbDesc, sceneVertexBuffer_);
    if (!r.ok()) return r;

    if (gpuSkinningActive_) {
        rhi::BufferDesc pvbDesc{};
        pvbDesc.size = sceneVerts.size() * sizeof(SceneVertex);
        pvbDesc.usage = rhi::BufferUsage::Vertex | rhi::BufferUsage::CopyDst;
        pvbDesc.memory = rhi::MemoryType::GpuOnly;
        pvbDesc.debugName = "GltfScenePrevVB";
        r = device_.CreateBuffer(pvbDesc, prevSceneVertexBuffer_);
        if (!r.ok()) return r;
        r = device_.GetUploadManager()->UploadBuffer(
            {prevSceneVertexBuffer_, 0, pvbDesc.size}, std::as_bytes(std::span(sceneVerts)));
        if (!r.ok()) return r;
    }

    rhi::BufferDesc ibDesc{};
    ibDesc.size = sceneIndices.size() * sizeof(uint32_t);
    ibDesc.usage = rhi::BufferUsage::Index | rhi::BufferUsage::Storage | rhi::BufferUsage::CopyDst;
    ibDesc.memory = rhi::MemoryType::GpuOnly;
    ibDesc.debugName = gltfLoaded_ ? "GltfSceneIB" : "SceneCubeIB";
    r = device_.CreateBuffer(ibDesc, sceneIndexBuffer_);
    if (!r.ok()) return r;

    rhi::BufferDesc instDesc{};
    instDesc.size = cpuInstances_.size() * sizeof(gpu_driven::GpuInstanceInput);
    instDesc.usage = rhi::BufferUsage::Storage | rhi::BufferUsage::CopyDst;
    instDesc.memory = rhi::MemoryType::GpuOnly;
    instDesc.debugName = "SceneInstancesSSBO";
    r = device_.CreateBuffer(instDesc, instanceBuffer_);
    if (!r.ok()) return r;

    {
        rhi::BufferDesc gsDesc{};
        gsDesc.size = sizeof(gpu_driven::GpuCullStats);
        gsDesc.usage =
            rhi::BufferUsage::Storage | rhi::BufferUsage::CopyDst | rhi::BufferUsage::CopySrc;
        gsDesc.memory = rhi::MemoryType::GpuOnly;
        gsDesc.debugName = "SceneGpuCullStatsSSBO";
        r = device_.CreateBuffer(gsDesc, gpuStatsBuffer_);
        if (!r.ok()) return r;

        rhi::BufferDesc visDesc{};
        visDesc.size = std::max<size_t>(1, totalClusterCount_) * sizeof(uint32_t);
        visDesc.usage = rhi::BufferUsage::Storage | rhi::BufferUsage::CopyDst;
        visDesc.memory = rhi::MemoryType::GpuOnly;
        visDesc.debugName = "SceneMeshletVisSSBO";
        r = device_.CreateBuffer(visDesc, meshletVisBuffer_);
        if (!r.ok()) return r;
    }

    if (canActivateMeshlet && !meshletData.meshlets.empty() && !clusterItems.empty()) {
        rhi::BufferDesc mDescBd{};
        mDescBd.size = meshletData.meshlets.size() * sizeof(assets::MeshletGpuDesc);
        mDescBd.usage = rhi::BufferUsage::Storage | rhi::BufferUsage::CopyDst;
        mDescBd.memory = rhi::MemoryType::GpuOnly;
        mDescBd.debugName = "SceneMeshletDescsSSBO";
        r = device_.CreateBuffer(mDescBd, meshletDescBuffer_);
        if (!r.ok()) return r;

        rhi::BufferDesc mViBd{};
        mViBd.size = std::max<size_t>(1, meshletData.vertexIndices.size()) * sizeof(uint32_t);
        mViBd.usage = rhi::BufferUsage::Storage | rhi::BufferUsage::CopyDst;
        mViBd.memory = rhi::MemoryType::GpuOnly;
        mViBd.debugName = "SceneMeshletVertIndicesSSBO";
        r = device_.CreateBuffer(mViBd, meshletVertIndexBuffer_);
        if (!r.ok()) return r;

        rhi::BufferDesc mTriBd{};
        mTriBd.size = std::max<size_t>(1, meshletData.packedTriangles.size()) * sizeof(uint32_t);
        mTriBd.usage = rhi::BufferUsage::Storage | rhi::BufferUsage::CopyDst;
        mTriBd.memory = rhi::MemoryType::GpuOnly;
        mTriBd.debugName = "SceneMeshletTrianglesSSBO";
        r = device_.CreateBuffer(mTriBd, meshletTriBuffer_);
        if (!r.ok()) return r;

        rhi::BufferDesc mClsBd{};
        mClsBd.size = clusterItems.size() * sizeof(assets::MeshletClusterItem);
        mClsBd.usage = rhi::BufferUsage::Storage | rhi::BufferUsage::CopyDst;
        mClsBd.memory = rhi::MemoryType::GpuOnly;
        mClsBd.debugName = "SceneMeshletClustersSSBO";
        r = device_.CreateBuffer(mClsBd, meshletClusterBuffer_);
        if (!r.ok()) return r;
    }

    constexpr uint32_t kTexDim = 64;
    std::vector<uint8_t> checkerPixels(kTexDim * kTexDim * 4);
    for (uint32_t y = 0; y < kTexDim; ++y) {
        for (uint32_t x = 0; x < kTexDim; ++x) {
            const bool cell = (((x / 8u) + (y / 8u)) & 1u) != 0u;
            const bool border = (x % 8u == 0u) || (y % 8u == 0u);
            const uint8_t base = border ? 175u : (cell ? 245u : 205u);
            size_t off = (static_cast<size_t>(y) * kTexDim + x) * 4;
            checkerPixels[off + 0] = base;
            checkerPixels[off + 1] = base;
            checkerPixels[off + 2] = border ? 195u : base;
            checkerPixels[off + 3] = 255u;
        }
    }

    rhi::TextureDesc td{};
    td.type = rhi::TextureType::Texture2D;
    td.format = rhi::Format::RGBA8Unorm;
    td.extent = {kTexDim, kTexDim, 1};
    td.usage = rhi::TextureUsage::Sampled | rhi::TextureUsage::CopyDst;
    td.debugName = "SceneCheckerAlbedo";
    r = device_.CreateTexture(td, albedoTexture_);
    if (!r.ok()) return r;

    r = device_.CreateTextureView(
        {albedoTexture_, rhi::TextureViewType::Texture2D, rhi::Format::RGBA8Unorm}, albedoView_);
    if (!r.ok()) return r;

    rhi::SamplerDesc sd{};
    sd.minFilter = rhi::Filter::Linear;
    sd.magFilter = rhi::Filter::Linear;
    sd.mipFilter = mipmapsActive_ ? rhi::Filter::Linear : rhi::Filter::Nearest;
    sd.addressU = rhi::AddressMode::Repeat;
    sd.addressV = rhi::AddressMode::Repeat;
    if (mipmapsActive_) {
        sd.maxAnisotropy =
            std::clamp<uint32_t>(config_.maxAnisotropy, 1u, std::max<uint32_t>(1u, caps.maxSamplerAnisotropy));
        sd.maxLod = 16.0f;
    }
    sd.debugName = "SceneLinearSampler";
    r = device_.CreateSampler(sd, linearSampler_);
    if (!r.ok()) return r;

    rhi::SamplerDesc clampSd{};
    clampSd.minFilter = rhi::Filter::Nearest;
    clampSd.magFilter = rhi::Filter::Nearest;
    clampSd.mipFilter = rhi::Filter::Nearest;
    clampSd.addressU = rhi::AddressMode::ClampToEdge;
    clampSd.addressV = rhi::AddressMode::ClampToEdge;
    clampSd.debugName = "SceneClampSampler";
    r = device_.CreateSampler(clampSd, clampSampler_);
    if (!r.ok()) return r;

    r = device_.GetUploadManager()->UploadBuffer(
        {sceneVertexBuffer_, 0, sceneVerts.size() * sizeof(SceneVertex)},
        std::as_bytes(std::span(sceneVerts)));
    if (!r.ok()) return r;
    r = device_.GetUploadManager()->UploadBuffer(
        {sceneIndexBuffer_, 0, sceneIndices.size() * sizeof(uint32_t)},
        std::as_bytes(std::span(sceneIndices)));
    if (!r.ok()) return r;
    r = device_.GetUploadManager()->UploadBuffer(
        {instanceBuffer_, 0, cpuInstances_.size() * sizeof(gpu_driven::GpuInstanceInput)},
        std::as_bytes(std::span(cpuInstances_)));
    if (!r.ok()) return r;

    if (meshletDescBuffer_.IsValid()) {
        r = device_.GetUploadManager()->UploadBuffer(
            {meshletDescBuffer_, 0, meshletData.meshlets.size() * sizeof(assets::MeshletGpuDesc)},
            std::as_bytes(std::span(meshletData.meshlets)));
        if (!r.ok()) return r;
        r = device_.GetUploadManager()->UploadBuffer(
            {meshletVertIndexBuffer_, 0, meshletData.vertexIndices.size() * sizeof(uint32_t)},
            std::as_bytes(std::span(meshletData.vertexIndices)));
        if (!r.ok()) return r;
        r = device_.GetUploadManager()->UploadBuffer(
            {meshletTriBuffer_, 0, meshletData.packedTriangles.size() * sizeof(uint32_t)},
            std::as_bytes(std::span(meshletData.packedTriangles)));
        if (!r.ok()) return r;
        r = device_.GetUploadManager()->UploadBuffer(
            {meshletClusterBuffer_, 0, clusterItems.size() * sizeof(assets::MeshletClusterItem)},
            std::as_bytes(std::span(clusterItems)));
        if (!r.ok()) return r;
    }

    rhi::UploadTextureDesc upTex{};
    upTex.texture = albedoTexture_;
    upTex.extent = {kTexDim, kTexDim, 1};
    upTex.data = checkerPixels.data();
    upTex.dataSize = checkerPixels.size();
    r = device_.GetUploadManager()->UploadTexture(upTex);
    if (!r.ok()) return r;

    // 4. 创建基础阶段拆分 BindingLayout 与经典多通道着色器/PSO（源自 shaders/ 构建期编译产物）
    const auto lang = caps.shaderLanguage;
    r = device_.CreateShader(
        {rhi::ShaderStage::Vertex, lang,
         compiled_shaders::SpvBytes(compiled_shaders::kSceneDepthPrepassVertSpv), "main",
         "DepthPrepassVS"},
        depthVs_);
    if (!r.ok()) return r;

    r = device_.CreateShader(
        {rhi::ShaderStage::Vertex, lang,
         compiled_shaders::SpvBytes(compiled_shaders::kSceneLitVertSpv), "main", "SceneLitVS"},
        sceneVs_);
    if (!r.ok()) return r;

    r = device_.CreateShader(
        {rhi::ShaderStage::Fragment, lang,
         compiled_shaders::SpvBytes(compiled_shaders::kSceneLitFragSpv), "main", "SceneLitFS"},
        sceneFs_);
    if (!r.ok()) return r;

    r = device_.CreateShader(
        {rhi::ShaderStage::Vertex, lang,
         compiled_shaders::SpvBytes(compiled_shaders::kPostTonemapVertSpv), "main",
         "PostTonemapVS"},
        postVs_);
    if (!r.ok()) return r;

    r = device_.CreateShader(
        {rhi::ShaderStage::Fragment, lang,
         compiled_shaders::SpvBytes(compiled_shaders::kPostTonemapFragSpv), "main",
         "PostTonemapFS"},
        postFs_);
    if (!r.ok()) return r;

    std::array<rhi::BindingLayoutItem, 2> vsLayoutItems{{
        {0, rhi::BindingType::UniformBuffer, 1, rhi::ShaderStageFlags::Vertex, false, {}},
        {1, rhi::BindingType::ReadOnlyStorageBuffer, 1, rhi::ShaderStageFlags::Vertex, false, {}},
    }};
    r = device_.CreateBindingLayout({vsLayoutItems, "SceneVertexStageBL"}, sceneVertexBL_);
    if (!r.ok()) return r;

    std::array<rhi::BindingLayoutItem, 2> fsLayoutItems{{
        {0, rhi::BindingType::SampledTexture, 1, rhi::ShaderStageFlags::Fragment, false, {}},
        {1, rhi::BindingType::Sampler, 1, rhi::ShaderStageFlags::Fragment, false, {}},
    }};
    r = device_.CreateBindingLayout({fsLayoutItems, "SceneFragmentStageBL"}, sceneFragmentBL_);
    if (!r.ok()) return r;

    std::array<rhi::Handle<rhi::BindingLayout>, 1> depthLayouts{sceneVertexBL_};
    r = device_.CreatePipelineLayout({depthLayouts, 0, "DepthPrepassPL"}, depthPrepassPL_);
    if (!r.ok()) return r;

    std::array<rhi::Handle<rhi::BindingLayout>, 2> opaqueLayouts{sceneVertexBL_, sceneFragmentBL_};
    r = device_.CreatePipelineLayout({opaqueLayouts, 0, "OpaqueScenePL"}, opaqueScenePL_);
    if (!r.ok()) return r;

    std::array<rhi::VertexBinding, 1> sceneVbs{{{0, sizeof(SceneVertex), false, 1}}};
    std::array<rhi::VertexAttribute, 3> sceneVas{{
        {0, 0, rhi::Format::RGB32Float, 0},
        {1, 0, rhi::Format::RGB32Float, 12},
        {2, 0, rhi::Format::RG32Float, 24},
    }};

    rhi::PipelineDesc depthPso{};
    depthPso.type = rhi::PipelineType::Graphics;
    depthPso.vertexShader = depthVs_;
    depthPso.layout = depthPrepassPL_;
    depthPso.vertexInput = {sceneVbs, sceneVas};
    depthPso.rasterizer.cullMode = rhi::CullMode::Back;
    depthPso.rasterizer.frontFace = rhi::FrontFace::CounterClockwise;
    depthPso.depthStencil.depthTest = true;
    depthPso.depthStencil.depthWrite = true;
    depthPso.depthStencil.depthCompare = rhi::CompareOp::Less;
    depthPso.depthFormat = depthFormat_;
    depthPso.debugName = "SceneDepthPrepassPSO";
    r = device_.CreatePipeline(depthPso, depthPrepassPipeline_);
    if (!r.ok()) return r;

    std::array<rhi::Format, 1> hdrFormats{hdrFormat_};
    rhi::PipelineDesc opaquePso{};
    opaquePso.type = rhi::PipelineType::Graphics;
    opaquePso.vertexShader = sceneVs_;
    opaquePso.fragmentShader = sceneFs_;
    opaquePso.layout = opaqueScenePL_;
    opaquePso.vertexInput = {sceneVbs, sceneVas};
    opaquePso.rasterizer.cullMode = rhi::CullMode::Back;
    opaquePso.rasterizer.frontFace = rhi::FrontFace::CounterClockwise;
    opaquePso.depthStencil.depthTest = true;
    opaquePso.depthStencil.depthWrite = false;
    opaquePso.depthStencil.depthCompare = rhi::CompareOp::LessEqual;
    opaquePso.renderTargetFormats = hdrFormats;
    opaquePso.depthFormat = depthFormat_;
    opaquePso.debugName = "SceneOpaqueHdrPSO";
    r = device_.CreatePipeline(opaquePso, opaqueScenePipeline_);
    if (!r.ok()) return r;

    // 5. 按需构建高阶渲染管线资源：Bindless 多材质 PBR + 动态 BLAS/TLAS RayQuery 阴影/AO + R-03 MeshletPass
    if (useHighEndShading_) {
        // 5.1 创建 1x1 白色默认阴影/AO 回退纹理（当光追未启用时绑定至 Set 1）
        rhi::TextureDesc defSd{};
        defSd.type = rhi::TextureType::Texture2D;
        defSd.format = rhi::Format::RGBA8Unorm;
        defSd.extent = {1, 1, 1};
        defSd.usage = rhi::TextureUsage::Sampled | rhi::TextureUsage::CopyDst;
        defSd.debugName = "DefaultWhiteShadowAo";
        r = device_.CreateTexture(defSd, defaultShadowAoTex_);
        if (!r.ok()) return r;

        r = device_.CreateTextureView(
            {defaultShadowAoTex_, rhi::TextureViewType::Texture2D, rhi::Format::RGBA8Unorm},
            defaultShadowAoView_);
        if (!r.ok()) return r;

        const uint8_t whitePx[4] = {255u, 255u, 0u, 255u};
        rhi::UploadTextureDesc upDef{};
        upDef.texture = defaultShadowAoTex_;
        upDef.extent = {1, 1, 1};
        upDef.data = whitePx;
        upDef.dataSize = sizeof(whitePx);
        r = device_.GetUploadManager()->UploadTexture(upDef);
        if (!r.ok()) return r;

        // 5.2 初始化 BindlessHeap 与 PBR 材质贴图（含法线贴图、Compute IBL 与多点光源 SSBO）
        if (bindlessActive_) {
            const uint32_t reqSampled =
                gltfLoaded_ ? std::max<uint32_t>(48u, static_cast<uint32_t>(gltfAsset.textures.size()) + 16u)
                            : 48u;
            rhi::BindlessHeapDesc bhd{};
            bhd.sampledTextures = std::min<uint32_t>(reqSampled, caps.maxBindlessSampledTextures);
            bhd.storageTextures = std::min<uint32_t>(8u, caps.maxBindlessStorageTextures);
            bhd.samplers = std::min<uint32_t>(8u, caps.maxBindlessSamplers);
            bhd.buffers = std::min<uint32_t>(16u, caps.maxBindlessBuffers);
            bhd.debugName = "ScenePbrBindlessHeap";
            r = device_.CreateBindlessHeap(bhd, bindlessHeap_);
            if (!r.ok()) return r;
            rhi::BindlessHeap* heap = device_.GetBindlessHeap(bindlessHeap_);

            rhi::BindlessIndex sampIdx{};
            r = heap->Allocate(rhi::BindlessType::Sampler, &sampIdx);
            if (!r.ok()) return r;
            allocatedBindlessIndices_.push_back(sampIdx);
            r = heap->WriteSampler(sampIdx, linearSampler_);
            if (!r.ok()) return r;
            bindlessSamplerSlot_ = sampIdx.slot;

            auto srgbToLin = [](uint8_t c) -> float {
                const float s = static_cast<float>(c) / 255.0f;
                return (s <= 0.04045f) ? (s / 12.92f) : std::pow((s + 0.055f) / 1.055f, 2.4f);
            };
            auto linToSrgb = [](float v) -> uint8_t {
                v = std::clamp(v, 0.0f, 1.0f);
                const float s = (v <= 0.0031308f) ? (v * 12.92f)
                                                  : (1.055f * std::pow(v, 1.0f / 2.4f) - 0.055f);
                return static_cast<uint8_t>(std::clamp(std::lround(s * 255.0f), 0l, 255l));
            };

            auto uploadBindlessTex = [&](uint32_t w, uint32_t h, const uint8_t* rgba,
                                         bool isColorSrgb, bool allowMipmaps, const char* dbgName,
                                         uint32_t& outSlot) -> rhi::Result {
                const bool useSrgbFmt = isColorSrgb && srgbTexturesActive_;
                const rhi::Format texFmt =
                    useSrgbFmt ? rhi::Format::RGBA8UnormSrgb : rhi::Format::RGBA8Unorm;
                uint32_t mipLevels = 1u;
                if (allowMipmaps && mipmapsActive_ && (w > 1u || h > 1u)) {
                    uint32_t dim = std::max(w, h);
                    while (dim > 1u) {
                        dim >>= 1u;
                        ++mipLevels;
                    }
                }

                rhi::Handle<rhi::Texture> tex{};
                rhi::Handle<rhi::TextureView> view{};
                rhi::TextureDesc ptd{};
                ptd.type = rhi::TextureType::Texture2D;
                ptd.format = texFmt;
                ptd.extent = {w, h, 1};
                ptd.mipLevels = mipLevels;
                ptd.usage = rhi::TextureUsage::Sampled | rhi::TextureUsage::CopyDst;
                ptd.debugName = dbgName;
                rhi::Result ur = device_.CreateTexture(ptd, tex);
                if (!ur.ok()) return ur;
                pbrTextures_.push_back(tex);
                pbrTextureMipCounts_.push_back(mipLevels);

                rhi::TextureViewDesc tvd{};
                tvd.texture = tex;
                tvd.viewType = rhi::TextureViewType::Texture2D;
                tvd.format = texFmt;
                tvd.baseMip = 0;
                tvd.mipCount = mipLevels;
                ur = device_.CreateTextureView(tvd, view);
                if (!ur.ok()) return ur;
                pbrTextureViews_.push_back(view);

                std::vector<uint8_t> currData(rgba, rgba + static_cast<size_t>(w) * h * 4u);
                uint32_t mw = w;
                uint32_t mh = h;
                for (uint32_t mip = 0; mip < mipLevels; ++mip) {
                    rhi::UploadTextureDesc utd{};
                    utd.texture = tex;
                    utd.mip = mip;
                    utd.extent = {mw, mh, 1};
                    utd.data = currData.data();
                    utd.dataSize = currData.size();
                    ur = device_.GetUploadManager()->UploadTexture(utd);
                    if (!ur.ok()) return ur;

                    if (mip + 1u < mipLevels) {
                        const uint32_t nw = std::max<uint32_t>(1u, mw >> 1u);
                        const uint32_t nh = std::max<uint32_t>(1u, mh >> 1u);
                        std::vector<uint8_t> nextData(static_cast<size_t>(nw) * nh * 4u);
                        for (uint32_t y = 0; y < nh; ++y) {
                            const uint32_t sy0 = std::min(y * 2u, mh - 1u);
                            const uint32_t sy1 = std::min(y * 2u + 1u, mh - 1u);
                            for (uint32_t x = 0; x < nw; ++x) {
                                const uint32_t sx0 = std::min(x * 2u, mw - 1u);
                                const uint32_t sx1 = std::min(x * 2u + 1u, mw - 1u);
                                const size_t o00 = (static_cast<size_t>(sy0) * mw + sx0) * 4u;
                                const size_t o10 = (static_cast<size_t>(sy0) * mw + sx1) * 4u;
                                const size_t o01 = (static_cast<size_t>(sy1) * mw + sx0) * 4u;
                                const size_t o11 = (static_cast<size_t>(sy1) * mw + sx1) * 4u;
                                const size_t dst = (static_cast<size_t>(y) * nw + x) * 4u;
                                if (useSrgbFmt) {
                                    for (size_t c = 0; c < 3u; ++c) {
                                        const float avgLin =
                                            0.25f * (srgbToLin(currData[o00 + c]) +
                                                     srgbToLin(currData[o10 + c]) +
                                                     srgbToLin(currData[o01 + c]) +
                                                     srgbToLin(currData[o11 + c]));
                                        nextData[dst + c] = linToSrgb(avgLin);
                                    }
                                } else {
                                    for (size_t c = 0; c < 3u; ++c) {
                                        nextData[dst + c] = static_cast<uint8_t>(
                                            (uint32_t(currData[o00 + c]) + currData[o10 + c] +
                                             currData[o01 + c] + currData[o11 + c] + 2u) >>
                                            2u);
                                    }
                                }
                                nextData[dst + 3u] = static_cast<uint8_t>(
                                    (uint32_t(currData[o00 + 3u]) + currData[o10 + 3u] +
                                     currData[o01 + 3u] + currData[o11 + 3u] + 2u) >>
                                    2u);
                            }
                        }
                        currData = std::move(nextData);
                        mw = nw;
                        mh = nh;
                    }
                }

                rhi::BindlessIndex idx{};
                ur = heap->Allocate(rhi::BindlessType::SampledTexture, &idx);
                if (!ur.ok()) return ur;
                allocatedBindlessIndices_.push_back(idx);
                ur = heap->WriteTexture(idx, view);
                if (!ur.ok()) return ur;
                outSlot = idx.slot;
                return rhi::Result::Success();
            };

            const uint8_t flatNormalRgba[4] = {128u, 128u, 255u, 255u};
            uint32_t defaultFlatNormalSlot = 0;
            r = uploadBindlessTex(1, 1, flatNormalRgba, false, false, "DefaultFlatNormal",
                                  defaultFlatNormalSlot);
            if (!r.ok()) return r;

            std::vector<PbrMaterialGpuEntry> matEntries;
            if (gltfLoaded_) {
                const uint8_t whiteRgba[4] = {255u, 255u, 255u, 255u};
                uint32_t defaultWhiteSlot = 0;
                uint32_t defaultMrSlot = 0;
                r = uploadBindlessTex(1, 1, whiteRgba, true, false, "GltfDefaultWhiteAlbedo",
                                      defaultWhiteSlot);
                if (!r.ok()) return r;
                r = uploadBindlessTex(1, 1, whiteRgba, false, false, "GltfDefaultMrEmissive",
                                      defaultMrSlot);
                if (!r.ok()) return r;

                // 按 glTF 2.0 规范区分色彩贴图（baseColor/emissive -> sRGB）与数据贴图（MR/Normal/Occlusion -> Linear）
                std::vector<bool> texIsColorSrgb(gltfAsset.textures.size(), false);
                for (const auto& gm : gltfAsset.materials) {
                    if (gm.baseColorTextureIndex >= 0 &&
                        static_cast<size_t>(gm.baseColorTextureIndex) < texIsColorSrgb.size()) {
                        texIsColorSrgb[static_cast<size_t>(gm.baseColorTextureIndex)] = true;
                    }
                    if (gm.emissiveTextureIndex >= 0 &&
                        static_cast<size_t>(gm.emissiveTextureIndex) < texIsColorSrgb.size()) {
                        texIsColorSrgb[static_cast<size_t>(gm.emissiveTextureIndex)] = true;
                    }
                }

                std::vector<uint32_t> gltfTexSlots(gltfAsset.textures.size(), defaultWhiteSlot);
                for (size_t t = 0; t < gltfAsset.textures.size(); ++t) {
                    const auto& img = gltfAsset.textures[t];
                    if (img.width == 0 || img.height == 0 || img.rgba8.empty()) continue;
                    r = uploadBindlessTex(img.width, img.height, img.rgba8.data(),
                                          texIsColorSrgb[t], true, "GltfPbrTexture",
                                          gltfTexSlots[t]);
                    if (!r.ok()) return r;
                }

                matEntries.resize(materialCount_);
                for (uint32_t m = 0; m < materialCount_; ++m) {
                    const assets::LoadedMaterial& gm = (m < gltfAsset.materials.size())
                                                           ? gltfAsset.materials[m]
                                                           : assets::LoadedMaterial{};
                    const uint32_t albSlot =
                        (gm.baseColorTextureIndex >= 0 &&
                         static_cast<size_t>(gm.baseColorTextureIndex) < gltfTexSlots.size())
                            ? gltfTexSlots[static_cast<size_t>(gm.baseColorTextureIndex)]
                            : defaultWhiteSlot;
                    const uint32_t mrSlot =
                        (gm.metallicRoughnessTextureIndex >= 0 &&
                         static_cast<size_t>(gm.metallicRoughnessTextureIndex) <
                             gltfTexSlots.size())
                            ? gltfTexSlots[static_cast<size_t>(gm.metallicRoughnessTextureIndex)]
                            : defaultMrSlot;
                    const uint32_t normSlot =
                        (gm.normalTextureIndex >= 0 &&
                         static_cast<size_t>(gm.normalTextureIndex) < gltfTexSlots.size())
                            ? gltfTexSlots[static_cast<size_t>(gm.normalTextureIndex)]
                            : defaultFlatNormalSlot;
                    const uint32_t occSlot =
                        (gm.occlusionTextureIndex >= 0 &&
                         static_cast<size_t>(gm.occlusionTextureIndex) < gltfTexSlots.size())
                            ? gltfTexSlots[static_cast<size_t>(gm.occlusionTextureIndex)]
                            : 0u;
                    const uint32_t emSlot =
                        (gm.emissiveTextureIndex >= 0 &&
                         static_cast<size_t>(gm.emissiveTextureIndex) < gltfTexSlots.size())
                            ? gltfTexSlots[static_cast<size_t>(gm.emissiveTextureIndex)]
                            : 0u;
                    uint32_t matFlags = 0u;
                    if (gm.doubleSided) matFlags |= kMatFlagDoubleSided;
                    if (gm.unlit) matFlags |= kMatFlagUnlit;

                    matEntries[m].slotInfo[0] = albSlot;
                    matEntries[m].slotInfo[1] = mrSlot;
                    matEntries[m].slotInfo[2] = bindlessSamplerSlot_;
                    matEntries[m].slotInfo[3] = normSlot;
                    matEntries[m].extraSlots[0] = occSlot;
                    matEntries[m].extraSlots[1] = emSlot;
                    matEntries[m].extraSlots[2] = matFlags;
                    matEntries[m].extraSlots[3] = static_cast<uint32_t>(gm.alphaMode);
                    for (int c = 0; c < 4; ++c) {
                        matEntries[m].baseTint[c] = gm.baseColorFactor[c];
                    }
                    matEntries[m].pbrParams[0] = gm.roughnessFactor;
                    matEntries[m].pbrParams[1] = gm.metallicFactor;
                    matEntries[m].pbrParams[2] = 0.0f;
                    matEntries[m].pbrParams[3] = 0.0f;
                    matEntries[m].emissiveAndScales[0] = gm.emissiveFactor[0] * gm.emissiveStrength;
                    matEntries[m].emissiveAndScales[1] = gm.emissiveFactor[1] * gm.emissiveStrength;
                    matEntries[m].emissiveAndScales[2] = gm.emissiveFactor[2] * gm.emissiveStrength;
                    matEntries[m].emissiveAndScales[3] = gm.normalScale;
                    matEntries[m].occlusionAndAlpha[0] = gm.occlusionStrength;
                    matEntries[m].occlusionAndAlpha[1] = gm.alphaCutoff;
                    matEntries[m].occlusionAndAlpha[2] = gm.volumeThickness;
                    matEntries[m].occlusionAndAlpha[3] = gm.anisotropyStrength;
                    matEntries[m].clearcoatAndTransmission[0] = gm.clearcoatFactor;
                    matEntries[m].clearcoatAndTransmission[1] = gm.clearcoatRoughness;
                    matEntries[m].clearcoatAndTransmission[2] = gm.transmissionFactor;
                    matEntries[m].clearcoatAndTransmission[3] = gm.ior;
                    matEntries[m].volumeAttenuation[0] = gm.volumeAttenuationColor[0];
                    matEntries[m].volumeAttenuation[1] = gm.volumeAttenuationColor[1];
                    matEntries[m].volumeAttenuation[2] = gm.volumeAttenuationColor[2];
                    matEntries[m].volumeAttenuation[3] = gm.volumeAttenuationDistance;
                    matEntries[m].sheenColorAndRough[0] = gm.sheenColorFactor[0];
                    matEntries[m].sheenColorAndRough[1] = gm.sheenColorFactor[1];
                    matEntries[m].sheenColorAndRough[2] = gm.sheenColorFactor[2];
                    matEntries[m].sheenColorAndRough[3] = gm.sheenRoughnessFactor;
                    matEntries[m].iridescenceAndAniso[0] = gm.iridescenceFactor;
                    matEntries[m].iridescenceAndAniso[1] = gm.iridescenceIor;
                    matEntries[m].iridescenceAndAniso[2] = gm.iridescenceThicknessMax;
                    matEntries[m].iridescenceAndAniso[3] = gm.anisotropyRotation;
                }
            } else {
                matEntries.resize(kPbrMaterialCount);
                const float matParamsTable[kPbrMaterialCount][8] = {
                    // baseTint(4), roughnessScale, metallicScale, emissiveStrength, instTintMix
                    {1.00f, 0.98f, 0.94f, 1.0f, 0.85f, 0.15f, 0.00f, 0.28f},  // 0: 抛光暖白象牙石材
                    {1.00f, 0.88f, 0.52f, 1.0f, 0.65f, 0.95f, 0.00f, 0.20f},  // 1: 拉丝太阳赤金
                    {0.92f, 0.96f, 1.00f, 1.0f, 0.72f, 0.25f, 0.00f, 0.18f},  // 2: 钴蓝釉面广场砖
                    {0.85f, 1.00f, 0.92f, 1.0f, 0.75f, 0.80f, 0.65f, 0.22f},  // 3: 翡翠发光电路装甲
                };

                std::vector<uint8_t> albBytes;
                std::vector<uint8_t> mrBytes;
                std::vector<uint8_t> normBytes;
                for (uint32_t m = 0; m < kPbrMaterialCount; ++m) {
                    BuildProceduralPbrMaterialTextures(m, kTexDim, albBytes, mrBytes);
                    uint32_t albSlot = 0;
                    uint32_t mrSlot = 0;
                    uint32_t normSlot = defaultFlatNormalSlot;
                    r = uploadBindlessTex(kTexDim, kTexDim, albBytes.data(), true, true,
                                          "BindlessPbrAlbedo", albSlot);
                    if (!r.ok()) return r;
                    r = uploadBindlessTex(kTexDim, kTexDim, mrBytes.data(), false, true,
                                          "BindlessPbrMrEmissive", mrSlot);
                    if (!r.ok()) return r;
                    if (normalMappingActive_) {
                        BuildProceduralNormalMap(m, kTexDim, normBytes);
                        r = uploadBindlessTex(kTexDim, kTexDim, normBytes.data(), false, true,
                                              "BindlessPbrNormalMap", normSlot);
                        if (!r.ok()) return r;
                    }

                    matEntries[m].slotInfo[0] = albSlot;
                    matEntries[m].slotInfo[1] = mrSlot;
                    matEntries[m].slotInfo[2] = bindlessSamplerSlot_;
                    matEntries[m].slotInfo[3] = normSlot;
                    matEntries[m].extraSlots[0] = 0u;
                    matEntries[m].extraSlots[1] = 0u;
                    matEntries[m].extraSlots[2] = kMatFlagLegacyMrEmissive;
                    matEntries[m].extraSlots[3] = 0u;
                    for (int c = 0; c < 4; ++c) {
                        matEntries[m].baseTint[c] = matParamsTable[m][c];
                        matEntries[m].pbrParams[c] = matParamsTable[m][4 + c];
                    }
                    matEntries[m].emissiveAndScales[0] = 0.0f;
                    matEntries[m].emissiveAndScales[1] = 0.0f;
                    matEntries[m].emissiveAndScales[2] = 0.0f;
                    matEntries[m].emissiveAndScales[3] = 1.0f;
                    matEntries[m].occlusionAndAlpha[0] = 1.0f;
                    matEntries[m].occlusionAndAlpha[1] = 0.5f;
                    matEntries[m].occlusionAndAlpha[2] = 0.0f;
                    matEntries[m].occlusionAndAlpha[3] = 0.0f;
                }
            }

            const uint64_t matTableBytes = matEntries.size() * sizeof(PbrMaterialGpuEntry);
            rhi::BufferDesc mbd{};
            mbd.size = matTableBytes;
            mbd.usage = rhi::BufferUsage::Storage | rhi::BufferUsage::CopyDst;
            mbd.memory = rhi::MemoryType::GpuOnly;
            mbd.debugName = "BindlessPbrMaterialTableSSBO";
            r = device_.CreateBuffer(mbd, pbrMaterialBuffer_);
            if (!r.ok()) return r;

            r = device_.GetUploadManager()->UploadBuffer(
                {pbrMaterialBuffer_, 0, matTableBytes}, std::as_bytes(std::span(matEntries)));
            if (!r.ok()) return r;

            rhi::BindlessIndex matBufIdx{};
            r = heap->Allocate(rhi::BindlessType::Buffer, &matBufIdx);
            if (!r.ok()) return r;
            allocatedBindlessIndices_.push_back(matBufIdx);
            r = heap->WriteBuffer(matBufIdx, pbrMaterialBuffer_, 0, matTableBytes);
            if (!r.ok()) return r;
            bindlessMaterialBufSlot_ = matBufIdx.slot;

            // 注册 Compute IBL 3 张预计算纹理至 BindlessHeap
            if (iblActive_) {
                auto registerView = [&](rhi::Handle<rhi::TextureView> v,
                                        uint32_t& outSlot) -> rhi::Result {
                    rhi::BindlessIndex bi{};
                    rhi::Result ar = heap->Allocate(rhi::BindlessType::SampledTexture, &bi);
                    if (!ar.ok()) return ar;
                    allocatedBindlessIndices_.push_back(bi);
                    ar = heap->WriteTexture(bi, v);
                    if (!ar.ok()) return ar;
                    outSlot = bi.slot;
                    return rhi::Result::Success();
                };
                r = registerView(iblBaker_.GetIrradianceView(), bindlessIblIrrSlot_);
                if (!r.ok()) return r;
                r = registerView(iblBaker_.GetPrefilterView(), bindlessIblPrefilterSlot_);
                if (!r.ok()) return r;
                r = registerView(iblBaker_.GetBrdfLutView(), bindlessIblBrdfSlot_);
                if (!r.ok()) return r;
            }

            // 创建并注册多点光源动态 SSBO（最多 kMaxPointLights 盏）
            if (pointLightsActive_) {
                if (!config_.initialPointLights.empty()) {
                    const size_t n =
                        std::min<size_t>(config_.initialPointLights.size(), kMaxPointLights);
                    cpuPointLights_.assign(config_.initialPointLights.begin(),
                                           config_.initialPointLights.begin() +
                                               static_cast<std::ptrdiff_t>(n));
                } else {
                    cpuPointLights_ = {
                        {{-3.2f, 2.2f, 2.5f, 12.0f}, {1.0f, 0.45f, 0.15f, 9.0f}},
                        {{ 3.2f, 2.4f, 2.2f, 12.0f}, {0.20f, 0.65f, 1.0f, 9.0f}},
                        {{ 0.0f, 1.8f, -3.5f, 12.0f}, {0.35f, 1.0f, 0.55f, 8.0f}},
                    };
                }

                std::array<PointLightGpu, kMaxPointLights> initLights{};
                for (size_t i = 0; i < cpuPointLights_.size(); ++i) {
                    initLights[i] = cpuPointLights_[i];
                }
                const uint64_t plBytes = sizeof(initLights);
                rhi::BufferDesc plbd{};
                plbd.size = plBytes;
                plbd.usage = rhi::BufferUsage::Storage | rhi::BufferUsage::CopyDst;
                plbd.memory = rhi::MemoryType::GpuOnly;
                plbd.debugName = "BindlessPointLightsSSBO";
                r = device_.CreateBuffer(plbd, pointLightBuffer_);
                if (!r.ok()) return r;

                r = device_.GetUploadManager()->UploadBuffer(
                    {pointLightBuffer_, 0, plBytes}, std::as_bytes(std::span(initLights)));
                if (!r.ok()) return r;

                rhi::BindlessIndex plIdx{};
                r = heap->Allocate(rhi::BindlessType::Buffer, &plIdx);
                if (!r.ok()) return r;
                allocatedBindlessIndices_.push_back(plIdx);
                r = heap->WriteBuffer(plIdx, pointLightBuffer_, 0, plBytes);
                if (!r.ok()) return r;
                bindlessPointLightBufSlot_ = plIdx.slot;
            }

            // M12：创建并注册 Clustered Forward+ 256 光源表 / 簇网格 / 簇索引 SSBO 至 BindlessHeap
            if (clusteredLightingActive_) {
                if (!config_.initialClusterLights.empty()) {
                    const size_t n = std::min<size_t>(config_.initialClusterLights.size(),
                                                      passes::ClusteredLightPass::kMaxLights);
                    cpuClusterLights_.assign(
                        config_.initialClusterLights.begin(),
                        config_.initialClusterLights.begin() + static_cast<std::ptrdiff_t>(n));
                } else {
                    // 默认生成 24 盏展示光源（4 盏彩色聚光灯 + 20 盏环形点光源）
                    cpuClusterLights_.clear();
                    cpuClusterLights_.reserve(24);
                    cpuClusterLights_.push_back(passes::ClusterLightGpu::MakeSpot(
                        -2.8f, 5.2f, 2.8f, 16.0f, 0.45f, -0.85f, -0.35f, 16.0f, 30.0f,
                        1.0f, 0.72f, 0.35f, 24.0f));
                    cpuClusterLights_.push_back(passes::ClusterLightGpu::MakeSpot(
                        2.8f, 5.2f, 2.4f, 16.0f, -0.45f, -0.85f, -0.30f, 16.0f, 30.0f,
                        0.32f, 0.78f, 1.0f, 24.0f));
                    cpuClusterLights_.push_back(passes::ClusterLightGpu::MakeSpot(
                        0.0f, 5.6f, -3.2f, 16.0f, 0.0f, -0.88f, 0.48f, 18.0f, 34.0f,
                        0.85f, 0.42f, 1.0f, 20.0f));
                    cpuClusterLights_.push_back(passes::ClusterLightGpu::MakeSpot(
                        0.0f, 4.8f, 4.2f, 14.0f, 0.0f, -0.78f, -0.62f, 15.0f, 28.0f,
                        0.45f, 1.0f, 0.65f, 18.0f));
                    for (uint32_t i = 0; i < 20u; ++i) {
                        const float ang =
                            static_cast<float>(i) * (2.0f * 3.14159265f / 20.0f);
                        const float rad = (i % 2u == 0u) ? 4.4f : 6.4f;
                        const float px = std::cos(ang) * rad;
                        const float pz = std::sin(ang) * rad;
                        const float py = 1.4f + 0.9f * std::sin(ang * 3.0f);
                        const float cr = 0.55f + 0.45f * std::sin(ang);
                        const float cg = 0.55f + 0.45f * std::sin(ang + 2.094f);
                        const float cb = 0.55f + 0.45f * std::sin(ang + 4.188f);
                        cpuClusterLights_.push_back(passes::ClusterLightGpu::MakePoint(
                            px, py, pz, 5.2f, cr, cg, cb, 5.5f));
                    }
                }

                std::vector<passes::ClusterLightGpu> initCL(
                    passes::ClusteredLightPass::kMaxLights);
                for (size_t i = 0; i < cpuClusterLights_.size(); ++i) {
                    initCL[i] = cpuClusterLights_[i];
                }
                const uint64_t clBytes =
                    static_cast<uint64_t>(initCL.size()) * sizeof(passes::ClusterLightGpu);
                r = device_.GetUploadManager()->UploadBuffer(
                    {clusteredLightPass_.GetLightBuffer(), 0, clBytes},
                    std::as_bytes(std::span(initCL)));
                if (!r.ok()) return r;

                auto registerBuf = [&](rhi::Handle<rhi::Buffer> buf, uint64_t bytes,
                                       uint32_t& outSlot) -> rhi::Result {
                    rhi::BindlessIndex bi{};
                    rhi::Result ar = heap->Allocate(rhi::BindlessType::Buffer, &bi);
                    if (!ar.ok()) return ar;
                    allocatedBindlessIndices_.push_back(bi);
                    ar = heap->WriteBuffer(bi, buf, 0, bytes);
                    if (!ar.ok()) return ar;
                    outSlot = bi.slot;
                    return rhi::Result::Success();
                };
                r = registerBuf(clusteredLightPass_.GetLightBuffer(), clBytes,
                                bindlessClusterLightSlot_);
                if (!r.ok()) return r;
                r = registerBuf(clusteredLightPass_.GetClusterGridBuffer(),
                                static_cast<uint64_t>(passes::ClusteredLightPass::kTotalClusters) *
                                    sizeof(uint32_t) * 2ull,
                                bindlessClusterGridSlot_);
                if (!r.ok()) return r;
                r = registerBuf(clusteredLightPass_.GetClusterIndexBuffer(),
                                static_cast<uint64_t>(passes::ClusteredLightPass::kTotalClusters) *
                                    passes::ClusteredLightPass::kMaxLightsPerCluster *
                                    sizeof(uint32_t),
                                bindlessClusterIndexSlot_);
                if (!r.ok()) return r;
            }

            if (localShadowPass_.IsSupported()) {
                r = heap->Allocate(rhi::BindlessType::SampledTexture, &localShadowBindlessIdx_);
                if (!r.ok()) return r;
                allocatedBindlessIndices_.push_back(localShadowBindlessIdx_);
                r = heap->WriteTexture(localShadowBindlessIdx_, albedoView_);
                if (!r.ok()) return r;
            }

            std::array<rhi::BindingLayoutItem, 1> blTableItem{{
                {0, rhi::BindingType::BindlessTable, 0, rhi::ShaderStageFlags::Fragment, false, {}},
            }};
            r = device_.CreateBindingLayout({blTableItem, "SceneBindlessTableBL"},
                                            bindlessTableBL_);
            if (!r.ok()) return r;
        }

        // 5.3 初始化逐图元 BLAS、动态场景 TLAS 与 RayQuery 阴影/AO 计算管线
        if (rayTracedShadowsActive_) {
            std::vector<float> blasPositions(sceneVerts.size() * 3u);
            for (size_t v = 0; v < sceneVerts.size(); ++v) {
                blasPositions[v * 3 + 0] = sceneVerts[v].px;
                blasPositions[v * 3 + 1] = sceneVerts[v].py;
                blasPositions[v * 3 + 2] = sceneVerts[v].pz;
            }

            rhi::BufferDesc bvb{};
            bvb.size = blasPositions.size() * sizeof(float);
            bvb.usage = rhi::BufferUsage::AccelerationStructureInput | rhi::BufferUsage::CopyDst;
            if (gpuSkinningActive_) {
                bvb.usage = bvb.usage | rhi::BufferUsage::Storage;
            }
            bvb.memory = rhi::MemoryType::GpuOnly;
            bvb.debugName = "SceneBlasPositions";
            r = device_.CreateBuffer(bvb, blasPositionBuffer_);
            if (!r.ok()) return r;

            rhi::BufferDesc bib{};
            bib.size = sceneIndices.size() * sizeof(uint32_t);
            bib.usage = rhi::BufferUsage::AccelerationStructureInput | rhi::BufferUsage::CopyDst;
            bib.memory = rhi::MemoryType::GpuOnly;
            bib.debugName = "SceneBlasIndices";
            r = device_.CreateBuffer(bib, blasIndexBuffer_);
            if (!r.ok()) return r;

            r = device_.GetUploadManager()->UploadBuffer(
                {blasPositionBuffer_, 0, blasPositions.size() * sizeof(float)},
                std::as_bytes(std::span(blasPositions)));
            if (!r.ok()) return r;
            r = device_.GetUploadManager()->UploadBuffer(
                {blasIndexBuffer_, 0, sceneIndices.size() * sizeof(uint32_t)},
                std::as_bytes(std::span(sceneIndices)));
            if (!r.ok()) return r;

            primitiveBlases_.resize(blasRanges_.size());
            for (size_t b = 0; b < blasRanges_.size(); ++b) {
                const auto& rng = blasRanges_[b];
                rhi::GeometryDesc geom{};
                geom.kind = rhi::GeometryDesc::Kind::Triangles;
                geom.triangles.vertexBuffer = blasPositionBuffer_;
                geom.triangles.vertexOffset = static_cast<uint64_t>(rng.firstVertex) * 12ull;
                geom.triangles.vertexCount = rng.vertexCount;
                geom.triangles.vertexStride = 12;
                geom.triangles.indexBuffer = blasIndexBuffer_;
                geom.triangles.indexOffset = static_cast<uint64_t>(rng.firstIndex) * 4ull;
                geom.triangles.indexCount = rng.indexCount;
                geom.triangles.indexFormat = rhi::IndexFormat::UInt32;
                geom.triangles.opaque = true;
                std::array<rhi::GeometryDesc, 1> geoms{geom};

                rhi::AccelerationStructureDesc blasDesc{};
                blasDesc.type = rhi::AccelerationStructureType::BottomLevel;
                blasDesc.geometries = geoms;
                blasDesc.allowUpdate = rng.isAnimated && caps.rayTracingUpdate;
                blasDesc.debugName = gltfLoaded_ ? "GltfPrimitiveBLAS" : "SceneUnitCubeBLAS";
                r = device_.CreateAccelerationStructure(blasDesc, primitiveBlases_[b]);
                if (!r.ok()) return r;
            }

            rhi::AccelerationStructureDesc tlasDesc{};
            tlasDesc.type = rhi::AccelerationStructureType::TopLevel;
            tlasDesc.maxInstanceCount = static_cast<uint32_t>(cpuInstances_.size());
            tlasDesc.allowUpdate = caps.rayTracingUpdate;
            tlasDesc.debugName = "SceneDynamicTLAS";
            r = device_.CreateAccelerationStructure(tlasDesc, sceneTlas_);
            if (!r.ok()) return r;

            r = device_.CreateShader(
                {rhi::ShaderStage::Compute, lang,
                 compiled_shaders::SpvBytes(compiled_shaders::kRayQueryShadowCompSpv), "main",
                 "RayQueryShadowAoCS"},
                rtShadowCs_);
            if (!r.ok()) return r;

            std::array<rhi::BindingLayoutItem, 5> rtItems{{
                {0, rhi::BindingType::UniformBuffer, 1, rhi::ShaderStageFlags::Compute, false, {}},
                {1, rhi::BindingType::SampledTexture, 1, rhi::ShaderStageFlags::Compute, false, {}},
                {2, rhi::BindingType::Sampler, 1, rhi::ShaderStageFlags::Compute, false, {}},
                {3, rhi::BindingType::AccelerationStructure, 1, rhi::ShaderStageFlags::Compute,
                 false, {}},
                {4, rhi::BindingType::StorageTexture, 1, rhi::ShaderStageFlags::Compute, false, {}},
            }};
            r = device_.CreateBindingLayout({rtItems, "RayQueryShadowAoBL"}, rtShadowBL_);
            if (!r.ok()) return r;

            std::array<rhi::Handle<rhi::BindingLayout>, 1> rtLayouts{rtShadowBL_};
            r = device_.CreatePipelineLayout({rtLayouts, 0, "RayQueryShadowAoPL"}, rtShadowPL_);
            if (!r.ok()) return r;

            rhi::PipelineDesc rtPso{};
            rtPso.type = rhi::PipelineType::Compute;
            rtPso.computeShader = rtShadowCs_;
            rtPso.layout = rtShadowPL_;
            rtPso.debugName = "RayQueryShadowAoPSO";
            r = device_.CreatePipeline(rtPso, rtShadowPipeline_);
            if (!r.ok()) return r;
        }

        // 5.4 创建高阶 PBR 顶点/片元着色器、共用 Set0/Set1 布局及 R-03 数据驱动 MeshletPass
        r = device_.CreateShader(
            {rhi::ShaderStage::Vertex, lang,
             compiled_shaders::SpvBytes(compiled_shaders::kHighEndLitVertSpv), "main",
             "HighEndLitVS"},
            highEndLitVs_);
        if (!r.ok()) return r;

        const auto fsSpv =
            bindlessActive_
                ? compiled_shaders::SpvBytes(compiled_shaders::kHighEndBindlessPbrFragSpv)
                : compiled_shaders::SpvBytes(compiled_shaders::kHighEndFallbackPbrFragSpv);
        r = device_.CreateShader(
            {rhi::ShaderStage::Fragment, lang, fsSpv, "main", "HighEndPbrFS"}, highEndPbrFs_);
        if (!r.ok()) return r;

        if (useSurfaceMrt_) {
            r = device_.CreateShader(
                {rhi::ShaderStage::Fragment, lang,
                 compiled_shaders::SpvBytes(compiled_shaders::kHighEndBindlessPbrMrtFragSpv),
                 "main", "HighEndPbrMrtFS"},
                highEndPbrMrtFs_);
            if (!r.ok()) return r;
        }

        rhi::ShaderStageFlags frameStages =
            rhi::ShaderStageFlags::Vertex | rhi::ShaderStageFlags::Fragment;
        if (meshletDescBuffer_.IsValid()) {
            frameStages =
                frameStages | rhi::ShaderStageFlags::Task | rhi::ShaderStageFlags::Mesh;
        }
        std::vector<rhi::BindingLayoutItem> heFrameItems{
            {0, rhi::BindingType::UniformBuffer, 1, frameStages, false, {}},
            {1, rhi::BindingType::ReadOnlyStorageBuffer, 1, frameStages, false, {}},
        };
        if (meshletDescBuffer_.IsValid()) {
            heFrameItems.push_back(
                {2, rhi::BindingType::ReadOnlyStorageBuffer, 1, rhi::ShaderStageFlags::Mesh, false,
                 {}});
            heFrameItems.push_back({3, rhi::BindingType::ReadOnlyStorageBuffer, 1,
                                    rhi::ShaderStageFlags::Task | rhi::ShaderStageFlags::Mesh,
                                    false, {}});
            heFrameItems.push_back(
                {4, rhi::BindingType::ReadOnlyStorageBuffer, 1, rhi::ShaderStageFlags::Mesh, false,
                 {}});
            heFrameItems.push_back(
                {5, rhi::BindingType::ReadOnlyStorageBuffer, 1, rhi::ShaderStageFlags::Mesh, false,
                 {}});
            heFrameItems.push_back(
                {6, rhi::BindingType::ReadOnlyStorageBuffer, 1, rhi::ShaderStageFlags::Task, false,
                 {}});
            heFrameItems.push_back(
                {7, rhi::BindingType::SampledTexture, 1, rhi::ShaderStageFlags::Task, false, {}});
            heFrameItems.push_back(
                {8, rhi::BindingType::Sampler, 1, rhi::ShaderStageFlags::Task, false, {}});
            heFrameItems.push_back(
                {9, rhi::BindingType::StorageBuffer, 1, rhi::ShaderStageFlags::Task, false, {}});
            heFrameItems.push_back(
                {10, rhi::BindingType::StorageBuffer, 1, rhi::ShaderStageFlags::Task, false, {}});
        }
        r = device_.CreateBindingLayout({heFrameItems, "HighEndFrameSet0BL"}, highEndFrameBL_);
        if (!r.ok()) return r;

        std::array<rhi::BindingLayoutItem, 3> heShadeItems{{
            {0, rhi::BindingType::SampledTexture, 1, rhi::ShaderStageFlags::Fragment, false, {}},
            {1, rhi::BindingType::SampledTexture, 1, rhi::ShaderStageFlags::Fragment, false, {}},
            {2, rhi::BindingType::Sampler, 1, rhi::ShaderStageFlags::Fragment, false, {}},
        }};
        r = device_.CreateBindingLayout({heShadeItems, "HighEndShadingSet1BL"}, highEndShadingBL_);
        if (!r.ok()) return r;

        std::array<rhi::Handle<rhi::BindingLayout>, 1> heDepthLayouts{highEndFrameBL_};
        r = device_.CreatePipelineLayout({heDepthLayouts, 0, "HighEndDepthPL"}, highEndDepthPL_);
        if (!r.ok()) return r;

        rhi::PipelineDesc heDepthPso = depthPso;
        heDepthPso.layout = highEndDepthPL_;
        heDepthPso.debugName = "HighEndDepthPrepassPSO";
        r = device_.CreatePipeline(heDepthPso, highEndDepthPipeline_);
        if (!r.ok()) return r;

        rhi::PipelineDesc heDepthDsPso = heDepthPso;
        heDepthDsPso.rasterizer.cullMode = rhi::CullMode::None;
        heDepthDsPso.debugName = "HighEndDepthPrepassDoubleSidedPSO";
        r = device_.CreatePipeline(heDepthDsPso, highEndDepthDoubleSidedPipeline_);
        if (!r.ok()) return r;

        std::array<rhi::VertexAttribute, 4> heSceneVas{{
            {0, 0, rhi::Format::RGB32Float, 0},
            {1, 0, rhi::Format::RGB32Float, 12},
            {2, 0, rhi::Format::RG32Float, 24},
            {3, 0, rhi::Format::RGBA32Float, 32},
        }};

        if (bindlessActive_) {
            r = device_.CreateShader(
                {rhi::ShaderStage::Fragment, lang,
                 compiled_shaders::SpvBytes(compiled_shaders::kHighEndAlphaMaskDepthFragSpv),
                 "main", "HighEndAlphaMaskDepthFS"},
                highEndAlphaMaskDepthFs_);
            if (!r.ok()) return r;

            std::array<rhi::Handle<rhi::BindingLayout>, 2> heAlphaDepthLayouts{highEndFrameBL_,
                                                                               bindlessTableBL_};
            r = device_.CreatePipelineLayout({heAlphaDepthLayouts, 0, "HighEndAlphaDepthPL"},
                                             highEndAlphaDepthPL_);
            if (!r.ok()) return r;

            rhi::PipelineDesc heAlphaDepthPso = heDepthPso;
            heAlphaDepthPso.vertexShader = highEndLitVs_;
            heAlphaDepthPso.fragmentShader = highEndAlphaMaskDepthFs_;
            heAlphaDepthPso.layout = highEndAlphaDepthPL_;
            heAlphaDepthPso.vertexInput = {sceneVbs, heSceneVas};
            heAlphaDepthPso.debugName = "HighEndAlphaMaskDepthPSO";
            r = device_.CreatePipeline(heAlphaDepthPso, highEndAlphaMaskDepthPipeline_);
            if (!r.ok()) return r;

            rhi::PipelineDesc heAlphaDepthDsPso = heAlphaDepthPso;
            heAlphaDepthDsPso.rasterizer.cullMode = rhi::CullMode::None;
            heAlphaDepthDsPso.debugName = "HighEndAlphaMaskDepthDoubleSidedPSO";
            r = device_.CreatePipeline(heAlphaDepthDsPso,
                                       highEndAlphaMaskDepthDoubleSidedPipeline_);
            if (!r.ok()) return r;
        }

        std::vector<rhi::Handle<rhi::BindingLayout>> heOpaqueLayouts{highEndFrameBL_,
                                                                     highEndShadingBL_};
        if (bindlessActive_) {
            heOpaqueLayouts.push_back(bindlessTableBL_);
        }
        r = device_.CreatePipelineLayout({heOpaqueLayouts, 0, "HighEndOpaquePL"}, highEndOpaquePL_);
        if (!r.ok()) return r;

        std::vector<rhi::Format> opaqueColorFmts{hdrFormat_};
        if (useSurfaceMrt_) {
            opaqueColorFmts.push_back(rhi::Format::RGBA16Float);
        }
        rhi::PipelineDesc heOpaquePso = opaquePso;
        heOpaquePso.vertexShader = highEndLitVs_;
        heOpaquePso.fragmentShader = useSurfaceMrt_ ? highEndPbrMrtFs_ : highEndPbrFs_;
        heOpaquePso.layout = highEndOpaquePL_;
        heOpaquePso.vertexInput = {sceneVbs, heSceneVas};
        heOpaquePso.renderTargetFormats = opaqueColorFmts;
        heOpaquePso.debugName = "HighEndVertexPbrPSO";
        r = device_.CreatePipeline(heOpaquePso, highEndOpaquePipeline_);
        if (!r.ok()) return r;

        rhi::PipelineDesc heOpaqueDsPso = heOpaquePso;
        heOpaqueDsPso.rasterizer.cullMode = rhi::CullMode::None;
        heOpaqueDsPso.debugName = "HighEndVertexPbrDoubleSidedPSO";
        r = device_.CreatePipeline(heOpaqueDsPso, highEndOpaqueDoubleSidedPipeline_);
        if (!r.ok()) return r;

        rhi::BlendTargetState alphaBlendTarget{};
        alphaBlendTarget.blendEnable = true;
        alphaBlendTarget.srcColor = rhi::BlendFactor::SrcAlpha;
        alphaBlendTarget.dstColor = rhi::BlendFactor::OneMinusSrcAlpha;
        alphaBlendTarget.colorOp = rhi::BlendOp::Add;
        alphaBlendTarget.srcAlpha = rhi::BlendFactor::One;
        alphaBlendTarget.dstAlpha = rhi::BlendFactor::OneMinusSrcAlpha;
        alphaBlendTarget.alphaOp = rhi::BlendOp::Add;
        alphaBlendTarget.writeMask = 0x0Fu;
        std::array<rhi::BlendTargetState, 1> alphaBlendTargets{alphaBlendTarget};
        std::array<rhi::Format, 1> transColorFmts{hdrFormat_};

        rhi::PipelineDesc heTransPso = heOpaquePso;
        heTransPso.fragmentShader = highEndPbrFs_;
        heTransPso.renderTargetFormats = transColorFmts;
        heTransPso.blend.targets = alphaBlendTargets;
        heTransPso.depthStencil.depthTest = true;
        heTransPso.depthStencil.depthWrite = false;
        heTransPso.depthStencil.depthCompare = rhi::CompareOp::LessEqual;
        heTransPso.debugName = "HighEndTransparentPbrPSO";
        r = device_.CreatePipeline(heTransPso, highEndTransparentPipeline_);
        if (!r.ok()) return r;

        rhi::PipelineDesc heTransDsPso = heTransPso;
        heTransDsPso.rasterizer.cullMode = rhi::CullMode::None;
        heTransDsPso.debugName = "HighEndTransparentPbrDoubleSidedPSO";
        r = device_.CreatePipeline(heTransDsPso, highEndTransparentDoubleSidedPipeline_);
        if (!r.ok()) return r;

        r = meshletPass_.Initialize(
            device_, hdrFormat_, depthFormat_, highEndFrameBL_, highEndShadingBL_, bindlessTableBL_,
            useSurfaceMrt_ ? highEndPbrMrtFs_ : highEndPbrFs_, !meshletDescBuffer_.IsValid(),
            useSurfaceMrt_ ? rhi::Format::RGBA16Float : rhi::Format::Undefined);
        if (!r.ok()) return r;
    }

    // PostProcess ToneMap 布局与管线（binding 0=HDR, 1=Sampler, 2=Bloom, 3=ExposureBuf, 4=ColorLUT3D, 5=GradingUBO）
    std::array<rhi::BindingLayoutItem, 6> postLayoutItems{{
        {0, rhi::BindingType::SampledTexture, 1, rhi::ShaderStageFlags::Fragment, false, {}},
        {1, rhi::BindingType::Sampler, 1, rhi::ShaderStageFlags::Fragment, false, {}},
        {2, rhi::BindingType::SampledTexture, 1, rhi::ShaderStageFlags::Fragment, false, {}},
        {3, rhi::BindingType::ReadOnlyStorageBuffer, 1, rhi::ShaderStageFlags::Fragment, false, {}},
        {4, rhi::BindingType::SampledTexture, 1, rhi::ShaderStageFlags::Fragment, false, {}},
        {5, rhi::BindingType::UniformBuffer, 1, rhi::ShaderStageFlags::Fragment, false, {}},
    }};
    r = device_.CreateBindingLayout({postLayoutItems, "PostProcessBL"}, postProcessBL_);
    if (!r.ok()) return r;
    std::array<rhi::Handle<rhi::BindingLayout>, 1> postLayouts{postProcessBL_};
    r = device_.CreatePipelineLayout({postLayouts, 16, "PostProcessPL"}, postProcessPL_);
    if (!r.ok()) return r;

    r = EnsureOutputPipelines(initialOutFmt);
    if (!r.ok()) return r;

    // 6. 初始化期一次性提交静态资产上传、转换屏障、Compute IBL 预烘焙与逐图元 BLAS 构建
    {
        auto& bootCtx = *frameSlots_[0].workerContexts[0];
        r = bootCtx.BeginFrame(0);
        if (!r.ok()) return r;

        rhi::CommandListDesc upClDesc{};
        upClDesc.queueType = rhi::QueueType::Graphics;
        upClDesc.automaticBarriers = rhi::AutomaticBarrierMode::Disabled;
        upClDesc.debugName = "SceneStaticUploadInit";
        rhi::Handle<rhi::CommandList> upClH{};
        r = bootCtx.AcquireCommandList(upClDesc, upClH);
        if (!r.ok()) return r;

        rhi::CommandList* upCl = device_.GetCommandList(upClH);
        r = upCl->Begin();
        if (!r.ok()) return r;

        std::vector<rhi::BarrierDesc> preUploadBarriers;
        auto addPreTexUpload = [&](rhi::Handle<rhi::Texture> tex) {
            if (!tex.IsValid()) return;
            rhi::BarrierDesc b{};
            b.texture = tex;
            b.range = {0, 1, 0, 1};
            b.before = rhi::ResourceState::Undefined;
            b.after = rhi::ResourceState::CopyDst;
            preUploadBarriers.push_back(b);
        };
        addPreTexUpload(albedoTexture_);
        addPreTexUpload(hizPass_.GetFallbackTexture());
        addPreTexUpload(postPass_.GetFallbackBlackTexture());
        if (cinematicPass_.IsLutSupported()) {
            for (uint32_t li = 0; li < passes::CinematicPostPass::kLutCount; ++li) {
                addPreTexUpload(
                    cinematicPass_.GetLutTexture(static_cast<passes::ColorGradingPreset>(li)));
            }
        }
        if (volumetricFogActive_) {
            addPreTexUpload(volumetricFogPass_.GetFallbackDepth2D());
        }
        if (config_.enableHudOverlay) {
            addPreTexUpload(hudPass_.GetFontAtlasTexture());
        }
        addPreTexUpload(defaultShadowAoTex_);
        if (bindlessActive_) {
            for (const auto& pt : pbrTextures_) {
                addPreTexUpload(pt);
            }
        }
        if (!preUploadBarriers.empty()) {
            upCl->ResourceBarriers(preUploadBarriers);
        }

        r = device_.GetUploadManager()->Flush(*upCl);
        if (!r.ok()) return r;

        if (gpuStatsBuffer_.IsValid()) {
            upCl->ClearBuffer(gpuStatsBuffer_, 0, sizeof(gpu_driven::GpuCullStats), 0u);
        }
        if (meshletVisBuffer_.IsValid()) {
            upCl->ClearBuffer(meshletVisBuffer_, 0,
                              std::max<uint64_t>(1, totalClusterCount_) * sizeof(uint32_t), 0u);
        }

        std::vector<rhi::BarrierDesc> initBarriers(4);
        initBarriers[0].buffer = sceneVertexBuffer_;
        initBarriers[0].before = rhi::ResourceState::CopyDst;
        // 若启用 GPU 蒙皮，或 Meshlet 与特殊材质顶点路径并存，转至 Common 供 RenderGraph 精确管理
        initBarriers[0].after =
            (gpuSkinningActive_ || ssrPass_.IsRtReflectionSupported() ||
             (meshletPass_.IsMeshletActive() && hasSpecialMaterials_))
                ? rhi::ResourceState::Common
                : (meshletPass_.IsMeshletActive() ? rhi::ResourceState::StorageRead
                                                  : rhi::ResourceState::VertexBuffer);
        initBarriers[1].buffer = sceneIndexBuffer_;
        initBarriers[1].before = rhi::ResourceState::CopyDst;
        initBarriers[1].after = ssrPass_.IsRtReflectionSupported()
                                    ? rhi::ResourceState::Common
                                    : rhi::ResourceState::IndexBuffer;
        initBarriers[2].buffer = instanceBuffer_;
        initBarriers[2].before = rhi::ResourceState::CopyDst;
        initBarriers[2].after = rhi::ResourceState::StorageRead;
        initBarriers[3].texture = albedoTexture_;
        initBarriers[3].range = {0, 1, 0, 1};
        initBarriers[3].before = rhi::ResourceState::CopyDst;
        initBarriers[3].after = rhi::ResourceState::ShaderRead;

        auto addPostTexRead = [&](rhi::Handle<rhi::Texture> tex, uint32_t mipCount = 1u) {
            if (!tex.IsValid()) return;
            rhi::BarrierDesc b{};
            b.texture = tex;
            b.range = {0, mipCount, 0, 1};
            b.before = rhi::ResourceState::CopyDst;
            b.after = rhi::ResourceState::ShaderRead;
            initBarriers.push_back(b);
        };
        addPostTexRead(hizPass_.GetFallbackTexture());
        addPostTexRead(postPass_.GetFallbackBlackTexture());
        if (cinematicPass_.IsLutSupported()) {
            for (uint32_t li = 0; li < passes::CinematicPostPass::kLutCount; ++li) {
                addPostTexRead(
                    cinematicPass_.GetLutTexture(static_cast<passes::ColorGradingPreset>(li)));
            }
        }
        if (volumetricFogActive_) {
            addPostTexRead(volumetricFogPass_.GetFallbackDepth2D());
            for (uint32_t s = 0; s < 2u; ++s) {
                rhi::BarrierDesc vb{};
                vb.texture = volumetricFogPass_.GetScatterVolume(s);
                vb.range = {0, 1, 0, 1};
                vb.before = rhi::ResourceState::Undefined;
                vb.after = rhi::ResourceState::ShaderRead;
                initBarriers.push_back(vb);
            }
            {
                rhi::BarrierDesc fbUbo{};
                fbUbo.buffer = volumetricFogPass_.GetFallbackCsmUbo();
                fbUbo.before = rhi::ResourceState::CopyDst;
                fbUbo.after = rhi::ResourceState::Common;
                initBarriers.push_back(fbUbo);

                rhi::BarrierDesc fbLight{};
                fbLight.buffer = volumetricFogPass_.GetFallbackLightBuffer();
                fbLight.before = rhi::ResourceState::CopyDst;
                fbLight.after = rhi::ResourceState::StorageRead;
                initBarriers.push_back(fbLight);
            }
        }

        auto addStorageBufBarrier = [&](rhi::Handle<rhi::Buffer> buf,
                                        rhi::ResourceState dstState =
                                            rhi::ResourceState::StorageRead) {
            if (!buf.IsValid()) return;
            rhi::BarrierDesc b{};
            b.buffer = buf;
            b.before = rhi::ResourceState::CopyDst;
            b.after = dstState;
            initBarriers.push_back(b);
        };
        addStorageBufBarrier(postPass_.GetFallbackExposureBuffer(),
                             rhi::ResourceState::StorageRead);
        addStorageBufBarrier(postPass_.GetExposureBuffer(), rhi::ResourceState::StorageReadWrite);
        addStorageBufBarrier(postPass_.GetHistogramBuffer(), rhi::ResourceState::StorageReadWrite);
        addStorageBufBarrier(meshletDescBuffer_);
        addStorageBufBarrier(meshletVertIndexBuffer_);
        addStorageBufBarrier(meshletTriBuffer_);
        addStorageBufBarrier(meshletClusterBuffer_);
        addStorageBufBarrier(meshletVisBuffer_, rhi::ResourceState::StorageReadWrite);
        addStorageBufBarrier(gpuStatsBuffer_, rhi::ResourceState::StorageReadWrite);
        if (gpuSkinningActive_) {
            addStorageBufBarrier(restVertexBuffer_);
            addStorageBufBarrier(skinInputBuffer_);
            addStorageBufBarrier(vertexNormParamBuffer_);
            if (prevSceneVertexBuffer_.IsValid()) {
                rhi::BarrierDesc pvb{};
                pvb.buffer = prevSceneVertexBuffer_;
                pvb.before = rhi::ResourceState::CopyDst;
                pvb.after = rhi::ResourceState::VertexBuffer;
                initBarriers.push_back(pvb);
            }
        }

        if (config_.enableHudOverlay && hudPass_.GetFontAtlasTexture().IsValid()) {
            addPostTexRead(hudPass_.GetFontAtlasTexture());
            hudPass_.MarkAtlasUploaded();
        }
        addPostTexRead(defaultShadowAoTex_);
        if (bindlessActive_) {
            for (size_t i = 0; i < pbrTextures_.size(); ++i) {
                const uint32_t mips =
                    (i < pbrTextureMipCounts_.size()) ? pbrTextureMipCounts_[i] : 1u;
                addPostTexRead(pbrTextures_[i], mips);
            }
            addStorageBufBarrier(pbrMaterialBuffer_);
            addStorageBufBarrier(pointLightBuffer_);
            if (clusteredLightingActive_) {
                addStorageBufBarrier(clusteredLightPass_.GetLightBuffer());
            }
        }
        if (rayTracedShadowsActive_) {
            rhi::BarrierDesc bvb{};
            bvb.buffer = blasPositionBuffer_;
            bvb.before = rhi::ResourceState::CopyDst;
            bvb.after = rhi::ResourceState::Common;
            initBarriers.push_back(bvb);

            rhi::BarrierDesc bib{};
            bib.buffer = blasIndexBuffer_;
            bib.before = rhi::ResourceState::CopyDst;
            bib.after = rhi::ResourceState::Common;
            initBarriers.push_back(bib);
        }

        upCl->ResourceBarriers(initBarriers);

        if ((iblActive_ || skyboxActive_) && iblBaker_.IsSupported()) {
            float sunDir[3] = {0.42f, 0.80f, 0.42f};
            ComputeSunDirection(config_.sunAzimuthDeg, config_.sunElevationDeg, sunDir);
            r = iblBaker_.RecordBake(*upCl, *descriptorCache_, sunDir, 2.6f);
            if (!r.ok()) return r;
        }

        if (rayTracedShadowsActive_ && !primitiveBlases_.empty()) {
            std::vector<rhi::BarrierDesc> blasBarriers;
            blasBarriers.reserve(primitiveBlases_.size());
            for (size_t b = 0; b < primitiveBlases_.size(); ++b) {
                if (!primitiveBlases_[b].IsValid()) continue;
                const auto& rng = blasRanges_[b];
                rhi::GeometryDesc geom{};
                geom.kind = rhi::GeometryDesc::Kind::Triangles;
                geom.triangles.vertexBuffer = blasPositionBuffer_;
                geom.triangles.vertexOffset = static_cast<uint64_t>(rng.firstVertex) * 12ull;
                geom.triangles.vertexCount = rng.vertexCount;
                geom.triangles.vertexStride = 12;
                geom.triangles.indexBuffer = blasIndexBuffer_;
                geom.triangles.indexOffset = static_cast<uint64_t>(rng.firstIndex) * 4ull;
                geom.triangles.indexCount = rng.indexCount;
                geom.triangles.indexFormat = rhi::IndexFormat::UInt32;
                geom.triangles.opaque = true;
                std::array<rhi::GeometryDesc, 1> geoms{geom};

                rhi::AccelerationStructureBuildDesc blasBuild{};
                blasBuild.dst = primitiveBlases_[b];
                blasBuild.mode = rhi::AccelerationStructureBuildMode::Build;
                blasBuild.flags = rng.isAnimated
                                      ? rhi::AccelerationStructureBuildFlags::PreferFastBuild
                                      : rhi::AccelerationStructureBuildFlags::PreferFastTrace;
                blasBuild.geometries = geoms;
                upCl->BuildAccelerationStructure(blasBuild);

                rhi::BarrierDesc blasReady{};
                blasReady.accelerationStructure = primitiveBlases_[b];
                blasReady.before = rhi::ResourceState::AccelerationStructureWrite;
                blasReady.after = rhi::ResourceState::AccelerationStructureRead;
                blasBarriers.push_back(blasReady);
            }
            if (!blasBarriers.empty()) {
                upCl->ResourceBarriers(blasBarriers);
            }
        }

        r = upCl->End();
        if (!r.ok()) return r;

        rhi::SubmissionToken initTok{};
        std::array<rhi::CommandList*, 1> sub{upCl};
        r = device_.GetQueue(rhi::QueueType::Graphics)
                ->Submit({sub, {}, "SceneStaticUploadInit"}, &initTok);
        (void)bootCtx.FinalizeAndTrack(upClH, initTok);
        if (!r.ok()) return r;

        r = device_.WaitForToken(initTok, 5000000000ull);
        if (!r.ok()) return r;
        device_.CollectGarbage();
    }

    camera_.SetPosition(0.0f, 3.2f, 10.5f);
    camera_.SetAngles(0.0f, -0.24f);
    initialized_ = true;
    return rhi::Result::Success();
}

rhi::Result SceneRenderer::EnsureOutputPipelines(rhi::Format outputFormat) {
    if (outputFormat == rhi::Format::Undefined) {
        return rhi::Result::Failure(rhi::ErrorCode::InvalidArgument, "Invalid outputFormat");
    }
    if (outputFormat != currentOutputFormat_ || !postProcessPipeline_.IsValid()) {
        if (postProcessPipeline_.IsValid()) {
            (void)device_.Destroy(postProcessPipeline_);
            postProcessPipeline_ = {};
        }
        std::array<rhi::Format, 1> outFmts{outputFormat};
        rhi::PipelineDesc pp{};
        pp.type = rhi::PipelineType::Graphics;
        pp.vertexShader = postVs_;
        pp.fragmentShader = postFs_;
        pp.layout = postProcessPL_;
        pp.rasterizer.cullMode = rhi::CullMode::None;
        pp.renderTargetFormats = outFmts;
        pp.debugName = "PostProcessTonemapPSO";
        rhi::Result r = device_.CreatePipeline(pp, postProcessPipeline_);
        if (!r.ok()) return r;
        currentOutputFormat_ = outputFormat;
    }
    if (config_.enableHudOverlay) {
        return hudPass_.EnsureTargetFormat(outputFormat);
    }
    return rhi::Result::Success();
}

rhi::Handle<rhi::TextureView> SceneRenderer::GetOrCreatePooledView(
    std::unordered_map<uint32_t, CachedViewEntry>& cache, rhi::Handle<rhi::Texture> tex,
    rhi::Format format, const char* debugName) {
    auto it = cache.find(tex.index);
    if (it != cache.end()) {
        if (it->second.generation == tex.generation && it->second.view.IsValid()) {
            return it->second.view;
        }
        if (it->second.view.IsValid()) {
            (void)device_.Destroy(it->second.view);
        }
    }
    rhi::Handle<rhi::TextureView> view{};
    rhi::TextureViewDesc tvd{};
    tvd.texture = tex;
    tvd.viewType = rhi::TextureViewType::Texture2D;
    tvd.format = format;
    tvd.debugName = debugName;
    if (device_.CreateTextureView(tvd, view).ok()) {
        cache[tex.index] = {tex.generation, view};
    }
    return view;
}

void SceneRenderer::UpdateCamera(const scene::CameraInputState& input,
                                 float dtSeconds) noexcept {
    camera_.Update(input, dtSeconds);
}

void SceneRenderer::SetTextOverlayState(const SceneFrameTextState& textState) {
    textState_ = textState;
}

void SceneRenderer::UpdateInstanceBound(uint32_t instanceIdx, float cx, float cy, float cz,
                                        float radius) noexcept {
    if (instanceIdx >= cpuInstances_.size()) return;
    cpuInstances_[instanceIdx].centerAndRadius[0] = cx;
    cpuInstances_[instanceIdx].centerAndRadius[1] = cy;
    cpuInstances_[instanceIdx].centerAndRadius[2] = cz;
    cpuInstances_[instanceIdx].centerAndRadius[3] = radius;
    instancesDirty_ = true;
}

void SceneRenderer::SetPointLights(std::span<const PointLightGpu> lights) {
    const size_t n = std::min<size_t>(lights.size(), kMaxPointLights);
    cpuPointLights_.assign(lights.begin(), lights.begin() + static_cast<std::ptrdiff_t>(n));
    pointLightsDirty_ = true;
}

void SceneRenderer::SetClusterLights(std::span<const passes::ClusterLightGpu> lights) {
    const size_t n = std::min<size_t>(lights.size(), passes::ClusteredLightPass::kMaxLights);
    cpuClusterLights_.assign(lights.begin(), lights.begin() + static_cast<std::ptrdiff_t>(n));
    clusterLightsDirty_ = true;
}

void SceneRenderer::SetDebugViewMode(DebugViewMode mode) noexcept {
    const uint32_t idx =
        static_cast<uint32_t>(mode) % static_cast<uint32_t>(DebugViewMode::Count);
    const DebugViewMode next = static_cast<DebugViewMode>(idx);
    if (next != currentDebugView_) {
        currentDebugView_ = next;
        taaHistoryValid_ = false;
        autoExposureResetPending_ = true;
    }
}

void SceneRenderer::CycleDebugViewMode() noexcept {
    const uint32_t nextIdx = (static_cast<uint32_t>(currentDebugView_) + 1u) %
                             static_cast<uint32_t>(DebugViewMode::Count);
    SetDebugViewMode(static_cast<DebugViewMode>(nextIdx));
}

void SceneRenderer::SetAnimationPaused(bool paused) noexcept { animator_.SetPaused(paused); }

void SceneRenderer::SetAnimationSpeed(float speed) noexcept { animator_.SetPlaybackSpeed(speed); }

void SceneRenderer::SetAnimationTime(float seconds) noexcept {
    animator_.SetTime(seconds);
    manualAnimTimePending_ = true;
    taaHistoryValid_ = false;
}

bool SceneRenderer::SetGiEnabled(bool enabled) noexcept {
    if (!initialized_) return false;
    if (enabled == giActive_) return true;
    if (enabled && (!giPass_.IsSupported() || !bindlessActive_ || !useSurfaceMrt_)) {
        return false;
    }
    giActive_ = enabled;
    config_.enableGi = enabled;
    giHistoryValid_ = false;
    taaHistoryValid_ = false;
    return true;
}

bool SceneRenderer::SetSsrEnabled(bool enabled) noexcept {
    if (!initialized_) return false;
    if (enabled == ssrActive_) return true;
    if (enabled && (!ssrPass_.IsSupported() || !useSurfaceMrt_)) {
        return false;
    }
    ssrActive_ = enabled;
    config_.enableSsr = enabled;
    taaHistoryValid_ = false;
    return true;
}

bool SceneRenderer::SetVolumetricFogEnabled(bool enabled) noexcept {
    if (!initialized_) return false;
    if (enabled == volumetricFogActive_) return true;
    if (enabled && !volumetricFogPass_.IsSupported()) {
        return false;
    }
    volumetricFogActive_ = enabled;
    config_.enableVolumetricFog = enabled;
    volFogHistoryValid_ = false;
    taaHistoryValid_ = false;
    return true;
}

bool SceneRenderer::SetMotionBlurEnabled(bool enabled) noexcept {
    if (!initialized_) return false;
    if (enabled == motionBlurActive_) return true;
    if (enabled && !cinematicPass_.IsMotionBlurSupported()) {
        return false;
    }
    motionBlurActive_ = enabled;
    config_.enableMotionBlur = enabled;
    motionVectorsActive_ = config_.enableMotionVectors && velocityPass_.IsSupported() &&
                           (taaActive_ || motionBlurActive_);
    return true;
}

bool SceneRenderer::SetDofEnabled(bool enabled) noexcept {
    if (!initialized_) return false;
    if (enabled == dofActive_) return true;
    if (enabled && !cinematicPass_.IsDofSupported()) {
        return false;
    }
    dofActive_ = enabled;
    config_.enableDof = enabled;
    return true;
}

void SceneRenderer::SetDofFocus(float focusDistance, float focusRange) noexcept {
    dofFocusDistance_ = std::max(0.25f, focusDistance);
    dofFocusRange_ = std::max(0.15f, focusRange);
    config_.dofFocusDistance = dofFocusDistance_;
    config_.dofFocusRange = dofFocusRange_;
}

void SceneRenderer::SetRenderScale(float scale) noexcept {
    currentRenderScale_ = std::clamp(scale, 0.5f, 1.0f);
    config_.renderScale = currentRenderScale_;
    prevHiZValid_ = false;
}

void SceneRenderer::SetToneMapOperator(passes::ToneMapOperator op) noexcept {
    toneMapOperator_ = op;
    config_.toneMapOperator = op;
}

void SceneRenderer::CycleToneMapOperator() noexcept {
    const uint32_t next = (static_cast<uint32_t>(toneMapOperator_) + 1u) %
                          static_cast<uint32_t>(passes::ToneMapOperator::Count);
    SetToneMapOperator(static_cast<passes::ToneMapOperator>(next));
}

void SceneRenderer::SetColorGradingPreset(passes::ColorGradingPreset preset) noexcept {
    colorGradingPreset_ = preset;
    config_.colorGradingPreset = preset;
}

void SceneRenderer::CycleColorGradingPreset() noexcept {
    const uint32_t next = (static_cast<uint32_t>(colorGradingPreset_) + 1u) %
                          static_cast<uint32_t>(passes::ColorGradingPreset::Count);
    SetColorGradingPreset(static_cast<passes::ColorGradingPreset>(next));
}

bool SceneRenderer::SetRtReflectionsEnabled(bool enabled) noexcept {
    if (!initialized_) return false;
    if (enabled == rtReflectionsActive_) return true;
    if (enabled && (!ssrActive_ || !ssrPass_.IsRtReflectionSupported() ||
                    !rayTracedShadowsActive_ || !bindlessActive_)) {
        return false;
    }
    rtReflectionsActive_ = enabled;
    config_.enableRtReflections = enabled;
    taaHistoryValid_ = false;
    return true;
}

bool SceneRenderer::SetLocalLightShadowsEnabled(bool enabled) noexcept {
    if (!initialized_) return false;
    if (enabled == localLightShadowsActive_) return true;
    if (enabled && (!clusteredLightingActive_ || !bindlessActive_ ||
                    !localShadowPass_.IsSupported() || localShadowBindlessIdx_.slot == 0u)) {
        return false;
    }
    localLightShadowsActive_ = enabled;
    config_.enableLocalLightShadows = enabled;
    volFogHistoryValid_ = false;
    taaHistoryValid_ = false;
    return true;
}

void SceneRenderer::SetSvgfEnabled(bool enabled) noexcept {
    if (svgfActive_ == enabled) return;
    svgfActive_ = enabled;
    config_.enableSvgf = enabled;
    giHistoryValid_ = false;
    ssrSvgfHistoryValid_ = false;
}

void SceneRenderer::SetSunAngles(float azimuthDeg, float elevationDeg) noexcept {
    float az = std::fmod(azimuthDeg, 360.0f);
    if (az < 0.0f) az += 360.0f;
    config_.sunAzimuthDeg = az;
    config_.sunElevationDeg = std::clamp(elevationDeg, 5.0f, 85.0f);
    volFogHistoryValid_ = false;
}

void SceneRenderer::SetIblIntensity(float intensity) noexcept {
    config_.iblIntensity = std::clamp(intensity, 0.0f, 4.0f);
}

void SceneRenderer::SetGtaoStrength(float strength) noexcept {
    config_.gtaoStrength = std::clamp(strength, 0.0f, 1.0f);
}

void SceneRenderer::SetGiIntensity(float intensity) noexcept {
    config_.giIntensity = std::clamp(intensity, 0.0f, 4.0f);
}

void SceneRenderer::SetSsrIntensity(float intensity) noexcept {
    config_.ssrIntensity = std::clamp(intensity, 0.0f, 2.5f);
}

void SceneRenderer::SetVolumetricFogParams(float density, float anisotropy,
                                           float strength) noexcept {
    config_.volumetricFogDensity = std::clamp(density, 0.0f, 0.25f);
    config_.volumetricFogAnisotropy = std::clamp(anisotropy, -0.85f, 0.85f);
    config_.volumetricFogStrength = std::clamp(strength, 0.0f, 3.0f);
}

void SceneRenderer::SetMotionBlurParams(float shutter, float maxPixels) noexcept {
    config_.motionBlurShutter = std::clamp(shutter, 0.0f, 2.0f);
    config_.motionBlurMaxPixels = std::clamp(maxPixels, 4.0f, 64.0f);
}

void SceneRenderer::SetDofParams(float focusDistance, float focusRange, float maxBokehRadius,
                                 float strength) noexcept {
    dofFocusDistance_ = std::max(0.25f, focusDistance);
    dofFocusRange_ = std::max(0.15f, focusRange);
    config_.dofFocusDistance = dofFocusDistance_;
    config_.dofFocusRange = dofFocusRange_;
    config_.dofMaxBokehRadius = std::clamp(maxBokehRadius, 1.0f, 24.0f);
    config_.dofStrength = std::clamp(strength, 0.0f, 1.0f);
}

void SceneRenderer::SetBloomParams(float threshold, float intensity) noexcept {
    config_.bloomThreshold = std::clamp(threshold, 0.1f, 8.0f);
    config_.bloomIntensity = std::clamp(intensity, 0.0f, 2.0f);
}

void SceneRenderer::SetAutoExposureKey(float keyValue) noexcept {
    config_.autoExposureKeyValue = std::clamp(keyValue, 0.04f, 1.0f);
}

void SceneRenderer::SetDynamicResolutionEnabled(bool enabled) noexcept {
    config_.enableDynamicResolution = enabled;
}

void SceneRenderer::SetColorGradingParams(float lutStrength, float temperature, float tint,
                                          float saturation, float contrast) noexcept {
    config_.colorLutStrength = std::clamp(lutStrength, 0.0f, 1.0f);
    config_.colorTemperature = std::clamp(temperature, -1.0f, 1.0f);
    config_.colorTint = std::clamp(tint, -1.0f, 1.0f);
    config_.colorSaturation = std::clamp(saturation, 0.0f, 2.0f);
    config_.colorContrast = std::clamp(contrast, 0.5f, 2.0f);
}

void SceneRenderer::SetLensEffects(float chromaticAberration, float filmGrain) noexcept {
    config_.chromaticAberration = std::clamp(chromaticAberration, 0.0f, 2.0f);
    config_.filmGrainStrength = std::clamp(filmGrain, 0.0f, 0.25f);
}

void SceneRenderer::ApplyLivePresetConfig(const SceneRendererConfig& preset) noexcept {
    SetSunAngles(preset.sunAzimuthDeg, preset.sunElevationDeg);
    SetIblIntensity(preset.iblIntensity);
    SetGtaoStrength(preset.gtaoStrength);
    SetAutoExposureKey(preset.autoExposureKeyValue);
    SetBloomParams(preset.bloomThreshold, preset.bloomIntensity);
    (void)SetSsrEnabled(preset.enableSsr);
    SetSsrIntensity(preset.ssrIntensity);
    (void)SetRtReflectionsEnabled(preset.enableRtReflections);
    (void)SetLocalLightShadowsEnabled(preset.enableLocalLightShadows);
    (void)SetGiEnabled(preset.enableGi);
    SetGiIntensity(preset.giIntensity);
    SetSvgfEnabled(preset.enableSvgf);
    (void)SetVolumetricFogEnabled(preset.enableVolumetricFog);
    SetVolumetricFogParams(preset.volumetricFogDensity, preset.volumetricFogAnisotropy,
                           preset.volumetricFogStrength);
    (void)SetMotionBlurEnabled(preset.enableMotionBlur);
    SetMotionBlurParams(preset.motionBlurShutter, preset.motionBlurMaxPixels);
    (void)SetDofEnabled(preset.enableDof);
    SetDofParams(preset.dofFocusDistance, preset.dofFocusRange, preset.dofMaxBokehRadius,
                 preset.dofStrength);
    SetRenderScale(preset.renderScale);
    SetDynamicResolutionEnabled(preset.enableDynamicResolution);
    SetToneMapOperator(preset.toneMapOperator);
    SetColorGradingPreset(preset.colorGradingPreset);
    SetColorGradingParams(preset.colorLutStrength, preset.colorTemperature, preset.colorTint,
                          preset.colorSaturation, preset.colorContrast);
    SetLensEffects(preset.chromaticAberration, preset.filmGrainStrength);
    SetAnimationPaused(preset.animationPaused);
    SetAnimationSpeed(preset.animationSpeed);
    SetDebugViewMode(preset.debugView);
    SetShowProfilerHud(preset.showProfilerHud);
}

void SceneRenderer::SetCustomOverlayVertices(std::span<const passes::HudVertex> verts) {
    customOverlayVertices_.assign(verts.begin(), verts.end());
}

void SceneRenderer::OnResize(uint32_t /*width*/, uint32_t /*height*/) {
    prevHiZValid_ = false;
    taaHistoryValid_ = false;
    volFogHistoryValid_ = false;
    giHistoryValid_ = false;
    ssrSvgfHistoryValid_ = false;
    if (resourcePool_) {
        resourcePool_->TrimUnused(0);
    }
}

rhi::Result SceneRenderer::RenderFrame(uint64_t frameIndex, float dtSeconds) {
    if (!initialized_) {
        return rhi::Result::Failure(rhi::ErrorCode::InvalidState, "SceneRenderer not initialized");
    }
    rhi::SwapChain* sc = device_.GetSwapChain(swapChain_);
    rhi::Queue* gfxQueue = device_.GetQueue(rhi::QueueType::Graphics);
    if (!sc || !gfxQueue) {
        return rhi::Result::Failure(rhi::ErrorCode::InvalidState, "Invalid SwapChain or Queue");
    }

    const rhi::Extent2D ext = sc->GetExtent();
    if (ext.width == 0 || ext.height == 0) {
        return rhi::Result::Failure(rhi::ErrorCode::SwapChainOutOfDate, "SwapChain minimized");
    }

    FrameSlot& slot = frameSlots_[frameIndex % frameSlots_.size()];
    for (const auto& tok : slot.inFlightTokens) {
        if (tok.IsValid()) {
            rhi::Result wr = device_.WaitForToken(tok, 2000000000ull);
            if (!wr.ok()) return wr;
        }
    }
    slot.inFlightTokens.clear();

    if (slot.statsReadbackPending) {
        std::array<std::byte, sizeof(gpu_driven::GpuCullStats)> raw{};
        rhi::Result rr =
            device_.GetReadbackManager()->WaitFor(slot.statsReadbackTicket, raw, 2000000000ull);
        if (rr.ok()) {
            std::memcpy(&lastGpuCullStats_, raw.data(), sizeof(gpu_driven::GpuCullStats));
            gpuStatsValid_ = true;
        }
        slot.statsReadbackPending = false;
    }
    if (slot.exposureReadbackPending) {
        std::array<std::byte, 16> raw{};
        rhi::Result rr =
            device_.GetReadbackManager()->WaitFor(slot.exposureReadbackTicket, raw, 2000000000ull);
        if (rr.ok()) {
            float expState[4]{};
            std::memcpy(expState, raw.data(), sizeof(expState));
            if (expState[3] > 0.5f && expState[0] > 0.0f) {
                lastAdaptedExposure_ = expState[0];
                lastAvgLuminance_ = expState[1];
                exposureReadbackValid_ = true;
            }
        }
        slot.exposureReadbackPending = false;
    }

    rhi::AcquireResult acq{};
    rhi::Result r = sc->AcquireNextImage(acq, 1000000000ull);
    if (!r.ok()) return r;

    rhi::SubmissionToken presentReadyToken{};
    r = ExecuteFrameGraph(frameIndex, dtSeconds, ext.width, ext.height, sc->GetFormat(), true,
                          acq.imageIndex, acq.imageReady, sc->GetImage(acq.imageIndex),
                          rhi::ResourceState::Present, &presentReadyToken);
    if (!r.ok()) return r;

    r = sc->Present(*gfxQueue, acq.imageIndex, presentReadyToken);
    device_.CollectGarbage();
    return r;
}

rhi::Result SceneRenderer::RenderToTexture(uint64_t frameIndex, float dtSeconds,
                                           rhi::Handle<rhi::Texture> targetTexture,
                                           rhi::ResourceState targetFinalState,
                                           rhi::SubmissionToken* outToken) {
    if (outToken) *outToken = {};
    if (!initialized_) {
        return rhi::Result::Failure(rhi::ErrorCode::InvalidState, "SceneRenderer not initialized");
    }
    rhi::TextureInfo ti = device_.GetTextureInfo(targetTexture);
    if (ti.format == rhi::Format::Undefined || ti.extent.width == 0 || ti.extent.height == 0) {
        return rhi::Result::Failure(rhi::ErrorCode::InvalidArgument, "Invalid targetTexture");
    }

    FrameSlot& slot = frameSlots_[frameIndex % frameSlots_.size()];
    for (const auto& tok : slot.inFlightTokens) {
        if (tok.IsValid()) {
            rhi::Result wr = device_.WaitForToken(tok, 2000000000ull);
            if (!wr.ok()) return wr;
        }
    }
    slot.inFlightTokens.clear();

    if (slot.statsReadbackPending) {
        std::array<std::byte, sizeof(gpu_driven::GpuCullStats)> raw{};
        rhi::Result rr =
            device_.GetReadbackManager()->WaitFor(slot.statsReadbackTicket, raw, 2000000000ull);
        if (rr.ok()) {
            std::memcpy(&lastGpuCullStats_, raw.data(), sizeof(gpu_driven::GpuCullStats));
            gpuStatsValid_ = true;
        }
        slot.statsReadbackPending = false;
    }
    if (slot.exposureReadbackPending) {
        std::array<std::byte, 16> raw{};
        rhi::Result rr =
            device_.GetReadbackManager()->WaitFor(slot.exposureReadbackTicket, raw, 2000000000ull);
        if (rr.ok()) {
            float expState[4]{};
            std::memcpy(expState, raw.data(), sizeof(expState));
            if (expState[3] > 0.5f && expState[0] > 0.0f) {
                lastAdaptedExposure_ = expState[0];
                lastAvgLuminance_ = expState[1];
                exposureReadbackValid_ = true;
            }
        }
        slot.exposureReadbackPending = false;
    }

    rhi::SubmissionToken finalTok{};
    rhi::Result r =
        ExecuteFrameGraph(frameIndex, dtSeconds, ti.extent.width, ti.extent.height, ti.format,
                          false, 0, {}, targetTexture, targetFinalState, &finalTok);
    if (r.ok() && outToken) *outToken = finalTok;
    device_.CollectGarbage();
    return r;
}

rhi::Result SceneRenderer::ExecuteFrameGraph(
    uint64_t frameIndex, float dtSeconds, uint32_t displayWidth, uint32_t displayHeight,
    rhi::Format outputFormat, bool isSwapChainTarget, uint32_t swapImageIndex,
    const rhi::SubmissionToken& swapImageReady, rhi::Handle<rhi::Texture> targetTex,
    rhi::ResourceState targetFinalState, rhi::SubmissionToken* outFinalToken) {
    if (outFinalToken) *outFinalToken = {};

    rhi::Result r = EnsureOutputPipelines(outputFormat);
    if (!r.ok()) return r;

    FrameSlot& slot = frameSlots_[frameIndex % frameSlots_.size()];
    for (auto& wctx : slot.workerContexts) {
        r = wctx->BeginFrame(frameIndex);
        if (!r.ok()) return r;
    }
    for (auto& sctx : slot.secondaryContexts) {
        r = sctx->BeginFrame(frameIndex);
        if (!r.ok()) return r;
    }

    gpuProfiler_.BeginFrame(frameIndex, static_cast<double>(dtSeconds) * 1000.0);

    descriptorCache_->BeginFrame(frameIndex);
    if (frameIndex > frameSlots_.size()) {
        descriptorCache_->CollectExpiredSets(frameIndex - frameSlots_.size());
    }
    resourcePool_->AdvanceFrame();
    resourcePool_->TrimUnused(16);

    const uint32_t totalInst = static_cast<uint32_t>(cpuInstances_.size());
    const uint32_t opaqueCount = standardOpaqueCount_;
    const bool meshletActive = meshletPass_.IsMeshletActive() && totalClusterCount_ > 0u;
    const bool meshletIndirectActive = meshletActive && meshletPass_.IsIndirectMeshActive();

    // 1. M16 动态分辨率缩放 (DRS) 与 TAAU 内部渲染分辨率协商
    const bool taauAllowed = taaActive_ && (currentDebugView_ == DebugViewMode::Final);
    if (config_.enableDynamicResolution && taauAllowed && gpuProfiler_.IsEnabled()) {
        const auto& snap = gpuProfiler_.GetLastSnapshot();
        if (snap.valid && snap.smoothedTotalGpuMs > 0.0) {
            const float targetMs = std::max(4.0f, config_.drsTargetFrameMs);
            const float minScale = std::clamp(config_.drsMinScale, 0.5f, 1.0f);
            const float gpuMs = static_cast<float>(snap.smoothedTotalGpuMs);
            if (gpuMs > targetMs * 1.08f) {
                currentRenderScale_ = std::max(minScale, currentRenderScale_ - 0.04f);
            } else if (gpuMs < targetMs * 0.82f) {
                currentRenderScale_ = std::min(1.0f, currentRenderScale_ + 0.02f);
            }
        }
    }
    const float activeScale = taauAllowed ? std::clamp(currentRenderScale_, 0.5f, 1.0f) : 1.0f;
    const uint32_t width =
        (activeScale < 0.999f)
            ? std::max(32u, static_cast<uint32_t>(std::lround(displayWidth * activeScale)) & ~1u)
            : displayWidth;
    const uint32_t height =
        (activeScale < 0.999f)
            ? std::max(32u, static_cast<uint32_t>(std::lround(displayHeight * activeScale)) & ~1u)
            : displayHeight;
    const bool taauUpscalingThisFrame = (width < displayWidth) || (height < displayHeight);

    // 计算相机矩阵、TAA/TAAU Halton 抖动与视锥裁剪面，并从 ResourcePool 借出本帧动态缓冲与附件
    if (hizOcclusionActive_) {
        bool hizResized = false;
        r = hizPass_.EnsurePyramids(width, height, hizResized);
        if (!r.ok()) return r;
        if (hizResized) {
            prevHiZValid_ = false;
        }
    }
    const bool wantVelocityDebug = (currentDebugView_ == DebugViewMode::Velocity);
    const bool wantVolumetricDebug = (currentDebugView_ == DebugViewMode::Volumetric);
    const bool wantGiDebug = (currentDebugView_ == DebugViewMode::GlobalIllumination);
    const bool wantDofDebug = (currentDebugView_ == DebugViewMode::DepthOfField);
    const bool wantRtReflDebug = (currentDebugView_ == DebugViewMode::RtReflections);
    const bool wantVarianceDebug = (currentDebugView_ == DebugViewMode::SvgfVariance);
    const bool runMotionBlurThisFrame =
        motionBlurActive_ && (currentDebugView_ == DebugViewMode::Final);
    const bool runDofThisFrame = (dofActive_ && currentDebugView_ == DebugViewMode::Final) ||
                                 (wantDofDebug && cinematicPass_.IsDofSupported());
    const bool runVelocityThisFrame =
        velocityPass_.IsSupported() &&
        (((taaActive_ || runMotionBlurThisFrame) && config_.enableMotionVectors) ||
         wantVelocityDebug);
    const bool runTaaOrVelDebug = taaActive_ || (wantVelocityDebug && postPass_.IsTaaSupported());
    if (bloomActive_ || runTaaOrVelDebug) {
        bool postResized = false;
        r = postPass_.EnsureTargets(displayWidth, displayHeight, bloomActive_, runTaaOrVelDebug,
                                    postResized);
        if (!r.ok()) return r;
        if (postResized) {
            taaHistoryValid_ = false;
        }
    }
    if (runMotionBlurThisFrame || runDofThisFrame) {
        r = cinematicPass_.EnsureTargets(displayWidth, displayHeight, runMotionBlurThisFrame,
                                         runDofThisFrame);
        if (!r.ok()) return r;
    }
    if (giActive_) {
        bool giResized = false;
        r = giPass_.EnsureTargets(width, height, giResized);
        if (!r.ok()) return r;
        if (giResized) {
            giHistoryValid_ = false;
        }
    }
    if (ssrActive_ && svgfActive_ && ssrPass_.IsSvgfSupported()) {
        bool ssrSvgfResized = false;
        r = ssrPass_.EnsureSvgfTargets(width, height, ssrSvgfResized);
        if (!r.ok()) return r;
        if (ssrSvgfResized) {
            ssrSvgfHistoryValid_ = false;
        }
    }

    const uint32_t currHiZIdx = currHiZSlot_ & 1u;
    const uint32_t prevHiZIdx = currHiZIdx ^ 1u;
    const bool usePrevHiZ =
        hizOcclusionActive_ && prevHiZValid_ && hizPass_.IsPyramidInitialized(prevHiZIdx);
    const bool vertexHiZMode =
        hizOcclusionActive_ && !meshletActive && culler_.IsGpuDrivenActive() && opaqueCount > 0u;
    const bool useIndirectCount = vertexHiZMode && culler_.IsMultiDrawIndirectCountActive();
    const bool runTwoPhase =
        usePrevHiZ && twoPhaseHiZActive_ && (meshletActive || useIndirectCount);
    const bool useVertexHiZCuller =
        vertexHiZMode ||
        (!meshletActive && gpuStatsReadbackActive_ && culler_.IsGpuDrivenActive() &&
         opaqueCount > 0u);
    const bool useGpuStats =
        gpuStatsBuffer_.IsValid() && (gpuStatsReadbackActive_ || useVertexHiZCuller);
    const bool hasInstanceUpload = instancesDirty_ && !cpuInstances_.empty();
    const bool hasPointLightUpload =
        pointLightsActive_ && pointLightsDirty_ && pointLightBuffer_.IsValid();
    const bool useCsmShadowSource =
        csmShadowsActive_ && (!rayTracedShadowsActive_ || config_.preferCsmOverRayQuery);
    const bool useRtShadowSource = rayTracedShadowsActive_ && !useCsmShadowSource;
    const bool hasDynamicShadows = useRtShadowSource || useCsmShadowSource;
    const bool runLocalShadowsThisFrame =
        localLightShadowsActive_ && clusteredLightingActive_ && !cpuClusterLights_.empty() &&
        localShadowPass_.IsSupported() && bindlessActive_ && localShadowBindlessIdx_.slot != 0u;
    const bool useLocalShadowRt = runLocalShadowsThisFrame &&
                                  localShadowPass_.IsRayQuerySupported() && useRtShadowSource &&
                                  !config_.preferLocalShadowAtlas;
    passes::LocalShadowUniformBlock localShadowUbo{};
    uint32_t activeLocalShadowCount = 0u;
    if (runLocalShadowsThisFrame) {
        bool localMaskResized = false;
        r = localShadowPass_.EnsureMaskTarget(width, height, localMaskResized);
        if (!r.ok()) return r;
        if (localMaskResized && bindlessHeap_.IsValid()) {
            if (rhi::BindlessHeap* heap = device_.GetBindlessHeap(bindlessHeap_)) {
                r = heap->WriteTexture(localShadowBindlessIdx_, localShadowPass_.GetMaskView());
                if (!r.ok()) return r;
            }
        }
        std::vector<float> prevSlots;
        prevSlots.reserve(cpuClusterLights_.size());
        for (const auto& cl : cpuClusterLights_) prevSlots.push_back(cl.outerCosAndType[2]);
        activeLocalShadowCount = passes::LocalShadowPass::SelectShadowLights(
            cpuClusterLights_, useLocalShadowRt, localShadowUbo);
        bool slotChanged = (localShadowModeWasRt_ != useLocalShadowRt);
        for (size_t i = 0; i < prevSlots.size() && !slotChanged; ++i) {
            if (prevSlots[i] != cpuClusterLights_[i].outerCosAndType[2]) slotChanged = true;
        }
        if (slotChanged) {
            clusterLightsDirty_ = true;
            localShadowModeWasRt_ = useLocalShadowRt;
        }
    }
    const bool hasClusterLightUpload = clusteredLightingActive_ && clusterLightsDirty_;
    const bool runSsrThisFrame =
        ssrActive_ && (currentDebugView_ == DebugViewMode::Final ||
                       currentDebugView_ == DebugViewMode::Ssr || wantRtReflDebug);
    const bool useRtReflThisFrame = runSsrThisFrame && rtReflectionsActive_ &&
                                    ssrPass_.IsRtReflectionSupported() && useRtShadowSource &&
                                    bindlessActive_;
    const bool runSsrSvgfThisFrame =
        runSsrThisFrame && svgfActive_ && ssrPass_.IsSvgfSupported() && !wantRtReflDebug &&
        ssrPass_.GetSvgfHistoryTexture(0).IsValid();
    const uint32_t currSsrSvgfIdx = currSsrSvgfSlot_ & 1u;
    const uint32_t prevSsrSvgfIdx = currSsrSvgfIdx ^ 1u;
    const bool usePrevSsrSvgf = runSsrSvgfThisFrame && ssrSvgfHistoryValid_ &&
                                ssrPass_.IsSvgfSlotInitialized(prevSsrSvgfIdx);
    const bool runGiThisFrame =
        giActive_ &&
        (currentDebugView_ == DebugViewMode::Final || wantGiDebug || wantVarianceDebug);
    const bool runGiSvgfAtrous = runGiThisFrame && svgfActive_;
    const bool useGiRayQuery =
        runGiThisFrame && giPass_.IsRayQueryGiSupported() && useRtShadowSource;
    const uint32_t currGiIdx = currGiSlot_ & 1u;
    const uint32_t prevGiIdx = currGiIdx ^ 1u;
    const bool usePrevGi = runGiThisFrame && giHistoryValid_ &&
                           giPass_.IsHistorySlotInitialized(prevGiIdx);
    const bool runTransmissionCopy =
        hasTransmissiveMaterials_ && !transparentInstances_.empty() && useHighEndShading_ &&
        currentDebugView_ != DebugViewMode::Ssr && !wantRtReflDebug && !wantGiDebug &&
        !wantVarianceDebug;
    const bool runVolFogThisFrame =
        volumetricFogActive_ &&
        (currentDebugView_ == DebugViewMode::Final || wantVolumetricDebug);
    const bool useVolumetricRayQuery =
        runVolFogThisFrame && volumetricFogPass_.IsRayQueryInjectSupported() && useRtShadowSource;
    const uint32_t currVolIdx = currVolFogSlot_ & 1u;
    const uint32_t prevVolIdx = currVolIdx ^ 1u;
    const bool usePrevVolFog = runVolFogThisFrame && volFogHistoryValid_ &&
                               volumetricFogPass_.IsScatterSlotInitialized(prevVolIdx);
    const uint32_t hizMips = hizOcclusionActive_ ? hizPass_.GetMipCount() : 1u;
    const uint32_t currTaaIdx = currTaaSlot_ & 1u;
    const uint32_t prevTaaIdx = currTaaIdx ^ 1u;
    const bool usePrevTaa = taaActive_ && taaHistoryValid_ &&
                            (currentDebugView_ == DebugViewMode::Final) &&
                            postPass_.IsTaaHistoryInitialized(prevTaaIdx);
    const uint32_t bloomMips = bloomActive_ ? postPass_.GetBloomMipCount() : 1u;

    const float aspect = static_cast<float>(width) / static_cast<float>(std::max(1u, height));
    const gpu_driven::FrustumPlanes frustum = camera_.ExtractFrustumPlanes(aspect);
    const scene::Mat4 unjitteredViewProj = camera_.GetViewProjMatrix(aspect);
    float currJitterX = 0.0f;
    float currJitterY = 0.0f;
    if (taaActive_ && currentDebugView_ == DebugViewMode::Final) {
        scene::FpsCamera::ComputeHaltonJitterNdc(frameIndex, width, height, currJitterX,
                                                 currJitterY);
    }
    const scene::Mat4 currViewProj =
        taaActive_ ? camera_.GetJitteredViewProjMatrix(aspect, currJitterX, currJitterY)
                   : unjitteredViewProj;
    const scene::Mat4 prevVp = hasPrevViewProj_ ? prevViewProj_ : unjitteredViewProj;
    const scene::Vec3 camPos = camera_.GetPosition();
    const scene::Vec3 camFwd = camera_.GetForwardDir();

    uint32_t cpuVisibleEstimate = 0;
    for (const auto& inst : cpuInstances_) {
        if (gpu_driven::IndirectDrawDispatcher::TestSphereFrustumCpu(inst, frustum)) {
            ++cpuVisibleEstimate;
        }
    }

    rhi::Handle<rhi::Buffer> pooledCameraUbo{};
    rhi::Handle<rhi::Buffer> pooledCameraUboPhase2{};
    rhi::Handle<rhi::Buffer> pooledHiZCullUbo1{};
    rhi::Handle<rhi::Buffer> pooledHiZCullUbo2{};
    rhi::Handle<rhi::Buffer> pooledInstanceUploadBuf{};
    rhi::Handle<rhi::Buffer> pooledPointLightUploadBuf{};
    rhi::Handle<rhi::Buffer> pooledClusterLightUploadBuf{};
    rhi::Handle<rhi::Buffer> pooledClusterCullUbo{};
    rhi::Handle<rhi::Buffer> pooledCsmUbo{};
    rhi::Handle<rhi::Buffer> pooledLocalShadowUbo{};
    rhi::Handle<rhi::Buffer> pooledFrustumUbo{};
    rhi::Handle<rhi::Buffer> pooledMeshIndirectArgs{};
    rhi::Handle<rhi::Buffer> pooledTlasInstBuf{};
    rhi::Handle<rhi::Buffer> pooledBonePaletteBuf{};
    rhi::Handle<rhi::Buffer> pooledVelocityUbo{};
    rhi::Handle<rhi::Buffer> pooledVolFogUbo{};
    rhi::Handle<rhi::Buffer> pooledPostGradingUbo{};
    rhi::Handle<rhi::Texture> pooledHdrTex{};
    rhi::Handle<rhi::Texture> pooledSurfaceTex{};
    rhi::Handle<rhi::Texture> pooledSsrRawTex{};
    rhi::Handle<rhi::Texture> pooledHdrSsrTex{};
    rhi::Handle<rhi::Texture> pooledHdrGiTex{};
    rhi::Handle<rhi::Texture> pooledOpaqueBgTex{};
    rhi::Handle<rhi::Texture> pooledVelocityTex{};
    rhi::Handle<rhi::Texture> pooledHdrVolTex{};
    rhi::Handle<rhi::Texture> pooledHdrMotionBlurTex{};
    rhi::Handle<rhi::Texture> pooledHdrDofTex{};
    rhi::Handle<rhi::Texture> pooledDepthTex{};
    rhi::Handle<rhi::Texture> pooledShadowAoTex{};
    rhi::Handle<rhi::Texture> pooledDenoisedShadowTex{};
    rhi::Handle<rhi::Texture> pooledRawGtaoTex{};
    rhi::Handle<rhi::Texture> pooledCombinedShadowTex{};
    rhi::Handle<rhi::Buffer> pooledHudVb{};

    auto releaseFramePooled = [&](std::span<const rhi::SubmissionToken> toks) {
        if (pooledHudVb.IsValid()) resourcePool_->ReleaseBuffer(pooledHudVb, toks);
        if (pooledCombinedShadowTex.IsValid()) {
            resourcePool_->ReleaseTexture(pooledCombinedShadowTex, toks);
        }
        if (pooledRawGtaoTex.IsValid()) {
            resourcePool_->ReleaseTexture(pooledRawGtaoTex, toks);
        }
        if (pooledDenoisedShadowTex.IsValid()) {
            resourcePool_->ReleaseTexture(pooledDenoisedShadowTex, toks);
        }
        if (pooledShadowAoTex.IsValid()) resourcePool_->ReleaseTexture(pooledShadowAoTex, toks);
        if (pooledDepthTex.IsValid()) resourcePool_->ReleaseTexture(pooledDepthTex, toks);
        if (pooledHdrSsrTex.IsValid()) resourcePool_->ReleaseTexture(pooledHdrSsrTex, toks);
        if (pooledHdrGiTex.IsValid()) resourcePool_->ReleaseTexture(pooledHdrGiTex, toks);
        if (pooledOpaqueBgTex.IsValid()) resourcePool_->ReleaseTexture(pooledOpaqueBgTex, toks);
        if (pooledHdrDofTex.IsValid()) {
            resourcePool_->ReleaseTexture(pooledHdrDofTex, toks);
        }
        if (pooledHdrMotionBlurTex.IsValid()) {
            resourcePool_->ReleaseTexture(pooledHdrMotionBlurTex, toks);
        }
        if (pooledHdrVolTex.IsValid()) resourcePool_->ReleaseTexture(pooledHdrVolTex, toks);
        if (pooledVelocityTex.IsValid()) resourcePool_->ReleaseTexture(pooledVelocityTex, toks);
        if (pooledSsrRawTex.IsValid()) resourcePool_->ReleaseTexture(pooledSsrRawTex, toks);
        if (pooledSurfaceTex.IsValid()) resourcePool_->ReleaseTexture(pooledSurfaceTex, toks);
        if (pooledHdrTex.IsValid()) resourcePool_->ReleaseTexture(pooledHdrTex, toks);
        if (pooledPostGradingUbo.IsValid()) {
            resourcePool_->ReleaseBuffer(pooledPostGradingUbo, toks);
        }
        if (pooledVolFogUbo.IsValid()) resourcePool_->ReleaseBuffer(pooledVolFogUbo, toks);
        if (pooledVelocityUbo.IsValid()) resourcePool_->ReleaseBuffer(pooledVelocityUbo, toks);
        if (pooledBonePaletteBuf.IsValid()) {
            resourcePool_->ReleaseBuffer(pooledBonePaletteBuf, toks);
        }
        if (pooledTlasInstBuf.IsValid()) resourcePool_->ReleaseBuffer(pooledTlasInstBuf, toks);
        if (pooledMeshIndirectArgs.IsValid()) {
            resourcePool_->ReleaseBuffer(pooledMeshIndirectArgs, toks);
        }
        if (pooledFrustumUbo.IsValid()) resourcePool_->ReleaseBuffer(pooledFrustumUbo, toks);
        if (pooledLocalShadowUbo.IsValid()) {
            resourcePool_->ReleaseBuffer(pooledLocalShadowUbo, toks);
        }
        if (pooledCsmUbo.IsValid()) resourcePool_->ReleaseBuffer(pooledCsmUbo, toks);
        if (pooledClusterCullUbo.IsValid()) {
            resourcePool_->ReleaseBuffer(pooledClusterCullUbo, toks);
        }
        if (pooledClusterLightUploadBuf.IsValid()) {
            resourcePool_->ReleaseBuffer(pooledClusterLightUploadBuf, toks);
        }
        if (pooledPointLightUploadBuf.IsValid()) {
            resourcePool_->ReleaseBuffer(pooledPointLightUploadBuf, toks);
        }
        if (pooledInstanceUploadBuf.IsValid()) {
            resourcePool_->ReleaseBuffer(pooledInstanceUploadBuf, toks);
        }
        if (pooledHiZCullUbo2.IsValid()) resourcePool_->ReleaseBuffer(pooledHiZCullUbo2, toks);
        if (pooledHiZCullUbo1.IsValid()) resourcePool_->ReleaseBuffer(pooledHiZCullUbo1, toks);
        if (pooledCameraUboPhase2.IsValid()) {
            resourcePool_->ReleaseBuffer(pooledCameraUboPhase2, toks);
        }
        if (pooledCameraUbo.IsValid()) resourcePool_->ReleaseBuffer(pooledCameraUbo, toks);
    };

    rhi::BufferDesc camUboDesc{};
    camUboDesc.size = sizeof(CameraUniformBlock);
    camUboDesc.usage = rhi::BufferUsage::Uniform;
    camUboDesc.memory = rhi::MemoryType::Upload;
    camUboDesc.debugName = "PooledSceneCameraUBO";
    r = resourcePool_->AcquireBuffer(camUboDesc, pooledCameraUbo);
    if (!r.ok()) return r;

    CameraUniformBlock camUbo{};
    {
        camUbo.viewProj = currViewProj;
        camUbo.invViewProj = scene::Mat4::Invert(unjitteredViewProj);
        camUbo.cameraPosAndTime[0] = camPos.x;
        camUbo.cameraPosAndTime[1] = camPos.y;
        camUbo.cameraPosAndTime[2] = camPos.z;
        camUbo.cameraPosAndTime[3] = static_cast<float>(frameIndex) * dtSeconds;
        float sunDir[3] = {0.42f, 0.80f, 0.42f};
        ComputeSunDirection(config_.sunAzimuthDeg, config_.sunElevationDeg, sunDir);
        camUbo.lightDirAndAmbient[0] = sunDir[0];
        camUbo.lightDirAndAmbient[1] = sunDir[1];
        camUbo.lightDirAndAmbient[2] = sunDir[2];
        camUbo.lightDirAndAmbient[3] = 0.28f;
        camUbo.invViewportAndFlags[0] = 1.0f / static_cast<float>(std::max(1u, width));
        camUbo.invViewportAndFlags[1] = 1.0f / static_cast<float>(std::max(1u, height));
        camUbo.invViewportAndFlags[2] = bindlessActive_ ? 1.0f : 0.0f;
        camUbo.invViewportAndFlags[3] = (hasDynamicShadows || gtaoActive_) ? 1.0f : 0.0f;
        camUbo.bindlessSlots[0] = iblActive_ ? bindlessIblIrrSlot_ : 0u;
        camUbo.bindlessSlots[1] = bindlessSamplerSlot_;
        camUbo.bindlessSlots[2] = bindlessMaterialBufSlot_;
        camUbo.bindlessSlots[3] = materialCount_;
        camUbo.prevViewProj = prevVp;
        camUbo.hizParams[0] = static_cast<float>(std::max<uint32_t>(1u, hizPass_.GetWidth()));
        camUbo.hizParams[1] = static_cast<float>(std::max<uint32_t>(1u, hizPass_.GetHeight()));
        camUbo.hizParams[2] = static_cast<float>(hizMips);
        camUbo.hizParams[3] = usePrevHiZ ? 1.0f : 0.0f;
        camUbo.jitterAndPrevJitter[0] = currJitterX;
        camUbo.jitterAndPrevJitter[1] = currJitterY;
        camUbo.jitterAndPrevJitter[2] = prevJitterX_;
        camUbo.jitterAndPrevJitter[3] = prevJitterY_;
        camUbo.extraSlots[0] = iblActive_ ? bindlessIblPrefilterSlot_ : 0u;
        camUbo.extraSlots[1] = iblActive_ ? bindlessIblBrdfSlot_ : 0u;
        camUbo.extraSlots[2] = pointLightsActive_ ? bindlessPointLightBufSlot_ : 0u;
        camUbo.extraSlots[3] =
            pointLightsActive_ ? static_cast<uint32_t>(cpuPointLights_.size()) : 0u;
        camUbo.lightingParams[0] = iblActive_ ? 1.0f : 0.0f;
        camUbo.lightingParams[1] = normalMappingActive_ ? 1.0f : 0.0f;
        camUbo.lightingParams[2] =
            (useRtShadowSource && softShadowsActive_) ? config_.softShadowConeAngle : 0.0f;
        camUbo.lightingParams[3] = config_.iblIntensity;
        camUbo.reserved[0] = static_cast<float>(static_cast<uint32_t>(currentDebugView_));
        camUbo.reserved[1] = camera_.GetNearZ();
        camUbo.reserved[2] = camera_.GetFarZ();
        camUbo.reserved[3] = (runLocalShadowsThisFrame && activeLocalShadowCount > 0u)
                                 ? static_cast<float>(localShadowBindlessIdx_.slot)
                                 : 0.0f;
        if (clusteredLightingActive_) {
            float logZScale = 1.0f;
            float logZBias = 0.0f;
            passes::ClusteredLightPass::ComputeLogZSliceParams(camera_.GetNearZ(),
                                                               camera_.GetFarZ(), logZScale,
                                                               logZBias);
            camUbo.reserved[4] = static_cast<float>(bindlessClusterLightSlot_);
            camUbo.reserved[5] = static_cast<float>(bindlessClusterGridSlot_);
            camUbo.reserved[6] = static_cast<float>(bindlessClusterIndexSlot_);
            camUbo.reserved[7] = static_cast<float>(cpuClusterLights_.size());
            camUbo.reserved[8] = logZScale;
            camUbo.reserved[9] = logZBias;
            camUbo.reserved[10] = static_cast<float>(passes::ClusteredLightPass::kGridX);
            camUbo.reserved[11] = static_cast<float>(passes::ClusteredLightPass::kGridY);
        }
        camUbo.reserved[12] = runSsrThisFrame ? 1.0f : 0.0f;
        camUbo.reserved[13] = useCsmShadowSource ? 1.0f : 0.0f;
        camUbo.reserved[14] = config_.ssrIntensity;
        camUbo.reserved[15] = static_cast<float>(passes::ClusteredLightPass::kGridZ);

        void* mapped = nullptr;
        r = device_.MapBuffer(pooledCameraUbo, &mapped);
        if (!r.ok()) {
            releaseFramePooled({});
            return r;
        }
        std::memcpy(mapped, &camUbo, sizeof(camUbo));
        device_.UnmapBuffer(pooledCameraUbo);
    }

    if (runTwoPhase && meshletActive) {
        camUboDesc.debugName = "PooledSceneCameraUBOPhase2";
        r = resourcePool_->AcquireBuffer(camUboDesc, pooledCameraUboPhase2);
        if (!r.ok()) {
            releaseFramePooled({});
            return r;
        }
        CameraUniformBlock camUbo2 = camUbo;
        camUbo2.hizParams[3] = 1.0f;
        void* mapped = nullptr;
        r = device_.MapBuffer(pooledCameraUboPhase2, &mapped);
        if (!r.ok()) {
            releaseFramePooled({});
            return r;
        }
        std::memcpy(mapped, &camUbo2, sizeof(camUbo2));
        device_.UnmapBuffer(pooledCameraUboPhase2);
    }

    if (useVertexHiZCuller) {
        rhi::BufferDesc hcUboDesc{};
        hcUboDesc.size = sizeof(gpu_driven::HiZCullUniformBlock);
        hcUboDesc.usage = rhi::BufferUsage::Uniform;
        hcUboDesc.memory = rhi::MemoryType::Upload;
        hcUboDesc.debugName = "PooledHiZCullUBOPhase1";
        r = resourcePool_->AcquireBuffer(hcUboDesc, pooledHiZCullUbo1);
        if (!r.ok()) {
            releaseFramePooled({});
            return r;
        }

        gpu_driven::HiZCullUniformBlock hc1{};
        std::memcpy(hc1.planes, frustum.planes, sizeof(hc1.planes));
        std::memcpy(hc1.viewProj, unjitteredViewProj.m, sizeof(hc1.viewProj));
        std::memcpy(hc1.prevViewProj, prevVp.m, sizeof(hc1.prevViewProj));
        hc1.cameraPosAndNear[0] = camPos.x;
        hc1.cameraPosAndNear[1] = camPos.y;
        hc1.cameraPosAndNear[2] = camPos.z;
        hc1.cameraPosAndNear[3] = 0.1f;
        hc1.hizParams[0] = static_cast<float>(std::max<uint32_t>(1u, hizPass_.GetWidth()));
        hc1.hizParams[1] = static_cast<float>(std::max<uint32_t>(1u, hizPass_.GetHeight()));
        hc1.hizParams[2] = static_cast<float>(hizMips);
        hc1.hizParams[3] = (vertexHiZMode && usePrevHiZ) ? 1.0f : 0.0f;
        hc1.countsAndFlags[0] = opaqueCount;
        hc1.countsAndFlags[1] = 0u;  // Phase 1
        hc1.countsAndFlags[2] = useIndirectCount ? 1u : 0u;
        hc1.countsAndFlags[3] = runTwoPhase ? 1u : 0u;

        void* mapped = nullptr;
        r = device_.MapBuffer(pooledHiZCullUbo1, &mapped);
        if (!r.ok()) {
            releaseFramePooled({});
            return r;
        }
        std::memcpy(mapped, &hc1, sizeof(hc1));
        device_.UnmapBuffer(pooledHiZCullUbo1);

        if (runTwoPhase) {
            hcUboDesc.debugName = "PooledHiZCullUBOPhase2";
            r = resourcePool_->AcquireBuffer(hcUboDesc, pooledHiZCullUbo2);
            if (!r.ok()) {
                releaseFramePooled({});
                return r;
            }
            gpu_driven::HiZCullUniformBlock hc2 = hc1;
            hc2.hizParams[3] = 1.0f;
            hc2.countsAndFlags[1] = 1u;  // Phase 2
            hc2.countsAndFlags[2] = 1u;
            hc2.countsAndFlags[3] = 1u;

            mapped = nullptr;
            r = device_.MapBuffer(pooledHiZCullUbo2, &mapped);
            if (!r.ok()) {
                releaseFramePooled({});
                return r;
            }
            std::memcpy(mapped, &hc2, sizeof(hc2));
            device_.UnmapBuffer(pooledHiZCullUbo2);
        }
    }

    if (hasInstanceUpload) {
        rhi::BufferDesc iuDesc{};
        iuDesc.size = cpuInstances_.size() * sizeof(gpu_driven::GpuInstanceInput);
        iuDesc.usage = rhi::BufferUsage::CopySrc;
        iuDesc.memory = rhi::MemoryType::Upload;
        iuDesc.debugName = "PooledInstanceUploadBuf";
        r = resourcePool_->AcquireBuffer(iuDesc, pooledInstanceUploadBuf);
        if (!r.ok()) {
            releaseFramePooled({});
            return r;
        }
        void* mapped = nullptr;
        r = device_.MapBuffer(pooledInstanceUploadBuf, &mapped);
        if (!r.ok()) {
            releaseFramePooled({});
            return r;
        }
        std::memcpy(mapped, cpuInstances_.data(), iuDesc.size);
        device_.UnmapBuffer(pooledInstanceUploadBuf);
    }

    if (hasPointLightUpload) {
        std::array<PointLightGpu, kMaxPointLights> packedLights{};
        for (size_t i = 0; i < cpuPointLights_.size() && i < kMaxPointLights; ++i) {
            packedLights[i] = cpuPointLights_[i];
        }
        rhi::BufferDesc pluDesc{};
        pluDesc.size = sizeof(packedLights);
        pluDesc.usage = rhi::BufferUsage::CopySrc;
        pluDesc.memory = rhi::MemoryType::Upload;
        pluDesc.debugName = "PooledPointLightUploadBuf";
        r = resourcePool_->AcquireBuffer(pluDesc, pooledPointLightUploadBuf);
        if (!r.ok()) {
            releaseFramePooled({});
            return r;
        }
        void* mapped = nullptr;
        r = device_.MapBuffer(pooledPointLightUploadBuf, &mapped);
        if (!r.ok()) {
            releaseFramePooled({});
            return r;
        }
        std::memcpy(mapped, packedLights.data(), sizeof(packedLights));
        device_.UnmapBuffer(pooledPointLightUploadBuf);
    }

    if (clusteredLightingActive_) {
        rhi::BufferDesc ccDesc{};
        ccDesc.size = sizeof(passes::ClusterCullUniformBlock);
        ccDesc.usage = rhi::BufferUsage::Uniform;
        ccDesc.memory = rhi::MemoryType::Upload;
        ccDesc.debugName = "PooledClusterCullUBO";
        r = resourcePool_->AcquireBuffer(ccDesc, pooledClusterCullUbo);
        if (!r.ok()) {
            releaseFramePooled({});
            return r;
        }
        passes::ClusterCullUniformBlock ccUbo{};
        ccUbo.viewMatrix = camera_.GetViewMatrix();
        ccUbo.invProjMatrix = scene::Mat4::Invert(camera_.GetProjMatrix(aspect));
        ccUbo.gridDimsAndLightCount[0] = passes::ClusteredLightPass::kGridX;
        ccUbo.gridDimsAndLightCount[1] = passes::ClusteredLightPass::kGridY;
        ccUbo.gridDimsAndLightCount[2] = passes::ClusteredLightPass::kGridZ;
        ccUbo.gridDimsAndLightCount[3] = static_cast<uint32_t>(cpuClusterLights_.size());
        ccUbo.depthParams[0] = camera_.GetNearZ();
        ccUbo.depthParams[1] = camera_.GetFarZ();
        ccUbo.depthParams[2] = static_cast<float>(passes::ClusteredLightPass::kMaxLightsPerCluster);
        ccUbo.depthParams[3] = 0.0f;

        void* mapped = nullptr;
        r = device_.MapBuffer(pooledClusterCullUbo, &mapped);
        if (!r.ok()) {
            releaseFramePooled({});
            return r;
        }
        std::memcpy(mapped, &ccUbo, sizeof(ccUbo));
        device_.UnmapBuffer(pooledClusterCullUbo);

        if (hasClusterLightUpload) {
            std::vector<passes::ClusterLightGpu> packedCL(passes::ClusteredLightPass::kMaxLights);
            for (size_t i = 0; i < cpuClusterLights_.size(); ++i) {
                packedCL[i] = cpuClusterLights_[i];
            }
            const uint64_t clBytes =
                static_cast<uint64_t>(packedCL.size()) * sizeof(passes::ClusterLightGpu);
            rhi::BufferDesc cluDesc{};
            cluDesc.size = clBytes;
            cluDesc.usage = rhi::BufferUsage::CopySrc;
            cluDesc.memory = rhi::MemoryType::Upload;
            cluDesc.debugName = "PooledClusterLightUploadBuf";
            r = resourcePool_->AcquireBuffer(cluDesc, pooledClusterLightUploadBuf);
            if (!r.ok()) {
                releaseFramePooled({});
                return r;
            }
            void* cMapped = nullptr;
            r = device_.MapBuffer(pooledClusterLightUploadBuf, &cMapped);
            if (!r.ok()) {
                releaseFramePooled({});
                return r;
            }
            std::memcpy(cMapped, packedCL.data(), clBytes);
            device_.UnmapBuffer(pooledClusterLightUploadBuf);
        }
    }

    if (useCsmShadowSource) {
        rhi::BufferDesc csmUboDesc{};
        csmUboDesc.size = sizeof(passes::CsmUniformBlock);
        csmUboDesc.usage = rhi::BufferUsage::Uniform;
        csmUboDesc.memory = rhi::MemoryType::Upload;
        csmUboDesc.debugName = "PooledCsmUBO";
        r = resourcePool_->AcquireBuffer(csmUboDesc, pooledCsmUbo);
        if (!r.ok()) {
            releaseFramePooled({});
            return r;
        }
        float sunDir[3] = {0.42f, 0.80f, 0.42f};
        ComputeSunDirection(config_.sunAzimuthDeg, config_.sunElevationDeg, sunDir);
        const passes::CsmUniformBlock csmUbo = csmPass_.ComputeUniforms(
            camera_, aspect, sunDir, config_.csmMaxDistance, config_.csmPcfRadius);
        void* mapped = nullptr;
        r = device_.MapBuffer(pooledCsmUbo, &mapped);
        if (!r.ok()) {
            releaseFramePooled({});
            return r;
        }
        std::memcpy(mapped, &csmUbo, sizeof(csmUbo));
        device_.UnmapBuffer(pooledCsmUbo);
    }

    if (runLocalShadowsThisFrame) {
        rhi::BufferDesc lsUboDesc{};
        lsUboDesc.size = sizeof(passes::LocalShadowUniformBlock);
        lsUboDesc.usage = rhi::BufferUsage::Uniform;
        lsUboDesc.memory = rhi::MemoryType::Upload;
        lsUboDesc.debugName = "PooledLocalShadowUBO";
        r = resourcePool_->AcquireBuffer(lsUboDesc, pooledLocalShadowUbo);
        if (!r.ok()) {
            releaseFramePooled({});
            return r;
        }
        void* mapped = nullptr;
        r = device_.MapBuffer(pooledLocalShadowUbo, &mapped);
        if (!r.ok()) {
            releaseFramePooled({});
            return r;
        }
        std::memcpy(mapped, &localShadowUbo, sizeof(localShadowUbo));
        device_.UnmapBuffer(pooledLocalShadowUbo);
    }

    if (meshletActive && meshletIndirectActive) {
        rhi::BufferDesc fUboDesc{};
        fUboDesc.size = 256;
        fUboDesc.usage = rhi::BufferUsage::Uniform;
        fUboDesc.memory = rhi::MemoryType::Upload;
        fUboDesc.debugName = "PooledMeshletFrustumUBO";
        r = resourcePool_->AcquireBuffer(fUboDesc, pooledFrustumUbo);
        if (!r.ok()) {
            releaseFramePooled({});
            return r;
        }
        void* mapped = nullptr;
        r = device_.MapBuffer(pooledFrustumUbo, &mapped);
        if (!r.ok()) {
            releaseFramePooled({});
            return r;
        }
        std::memcpy(mapped, &frustum, sizeof(frustum));
        device_.UnmapBuffer(pooledFrustumUbo);

        rhi::BufferDesc miaDesc{};
        miaDesc.size = passes::MeshletPass::kIndirectArgsBufferBytes;
        miaDesc.usage = rhi::BufferUsage::Storage | rhi::BufferUsage::Indirect;
        miaDesc.memory = rhi::MemoryType::GpuOnly;
        miaDesc.debugName = "PooledMeshletIndirectArgs";
        r = resourcePool_->AcquireBuffer(miaDesc, pooledMeshIndirectArgs);
        if (!r.ok()) {
            releaseFramePooled({});
            return r;
        }
    }

    // M13：推进 glTF 关键帧动画并上传本帧骨骼/节点矩阵调色板（池化 Upload 缓冲，零 WaitIdle）
    uint32_t animBoneCount = 0u;
    if (gpuSkinningActive_) {
        if (manualAnimTimePending_) {
            manualAnimTimePending_ = false;
        } else {
            animator_.Advance(dtSeconds);
        }
        const auto& palette = animator_.GetBonePalette();
        animBoneCount = static_cast<uint32_t>(palette.size());
        rhi::BufferDesc bpDesc{};
        bpDesc.size = std::max<size_t>(1u, palette.size()) * sizeof(scene::Mat4);
        bpDesc.usage = rhi::BufferUsage::Storage;
        bpDesc.memory = rhi::MemoryType::Upload;
        bpDesc.debugName = "PooledBonePaletteSSBO";
        r = resourcePool_->AcquireBuffer(bpDesc, pooledBonePaletteBuf);
        if (!r.ok()) {
            releaseFramePooled({});
            return r;
        }
        void* mapped = nullptr;
        r = device_.MapBuffer(pooledBonePaletteBuf, &mapped);
        if (!r.ok()) {
            releaseFramePooled({});
            return r;
        }
        if (!palette.empty()) {
            std::memcpy(mapped, palette.data(), palette.size() * sizeof(scene::Mat4));
        } else {
            scene::Mat4 ident = scene::Mat4::Identity();
            std::memcpy(mapped, &ident, sizeof(ident));
        }
        device_.UnmapBuffer(pooledBonePaletteBuf);
    }

    // M14：动态运动矢量 UBO（未抖动当前/上帧投影 + 抖动裁剪投影）
    if (runVelocityThisFrame) {
        rhi::BufferDesc vuDesc{};
        vuDesc.size = sizeof(passes::VelocityUniformBlock);
        vuDesc.usage = rhi::BufferUsage::Uniform;
        vuDesc.memory = rhi::MemoryType::Upload;
        vuDesc.debugName = "PooledVelocityUBO";
        r = resourcePool_->AcquireBuffer(vuDesc, pooledVelocityUbo);
        if (!r.ok()) {
            releaseFramePooled({});
            return r;
        }
        passes::VelocityUniformBlock vu{};
        vu.currJitteredVP = currViewProj;
        vu.currUnjitteredVP = unjitteredViewProj;
        vu.prevUnjitteredVP = prevVp;
        vu.params[0] = (gpuSkinningActive_ && prevVertexValid_) ? 1.0f : 0.0f;
        void* mapped = nullptr;
        r = device_.MapBuffer(pooledVelocityUbo, &mapped);
        if (!r.ok()) {
            releaseFramePooled({});
            return r;
        }
        std::memcpy(mapped, &vu, sizeof(vu));
        device_.UnmapBuffer(pooledVelocityUbo);
    }

    // M14：Froxel 3D 体积雾 UBO（指数深度切片、相位、太阳/环境散射、Clustered 光源与时域重投影）
    if (runVolFogThisFrame) {
        rhi::BufferDesc vfDesc{};
        vfDesc.size = sizeof(passes::VolumetricFogUniformBlock);
        vfDesc.usage = rhi::BufferUsage::Uniform;
        vfDesc.memory = rhi::MemoryType::Upload;
        vfDesc.debugName = "PooledVolumetricFogUBO";
        r = resourcePool_->AcquireBuffer(vfDesc, pooledVolFogUbo);
        if (!r.ok()) {
            releaseFramePooled({});
            return r;
        }
        const float fogNear = std::max(0.15f, config_.volumetricFogNear);
        const float fogFar = std::max(fogNear + 2.0f, config_.volumetricFogFar);
        passes::VolumetricFogUniformBlock vfu{};
        vfu.gridDimsAndFlags[0] = passes::VolumetricFogPass::kGridX;
        vfu.gridDimsAndFlags[1] = passes::VolumetricFogPass::kGridY;
        vfu.gridDimsAndFlags[2] = passes::VolumetricFogPass::kGridZ;
        uint32_t vfFlags = 0u;
        if (usePrevVolFog) vfFlags |= 1u;
        if (useCsmShadowSource) vfFlags |= 2u;
        if (clusteredLightingActive_ && !cpuClusterLights_.empty()) vfFlags |= 4u;
        if (runLocalShadowsThisFrame && activeLocalShadowCount > 0u) vfFlags |= 8u;
        vfu.gridDimsAndFlags[3] = vfFlags;
        vfu.depthParams[0] = fogNear;
        vfu.depthParams[1] = fogFar;
        vfu.depthParams[2] = std::log(fogFar / fogNear);
        vfu.depthParams[3] = static_cast<float>(frameIndex);
        vfu.fogParams[0] = std::max(0.0f, config_.volumetricFogDensity);
        vfu.fogParams[1] = std::max(0.01f, config_.volumetricFogHeightFalloff);
        vfu.fogParams[2] = 0.0f;
        vfu.fogParams[3] = std::clamp(config_.volumetricFogAnisotropy, -0.85f, 0.85f);
        vfu.sunColorAndIntensity[0] = 1.0f;
        vfu.sunColorAndIntensity[1] = 0.84f;
        vfu.sunColorAndIntensity[2] = 0.62f;
        vfu.sunColorAndIntensity[3] = 1.85f;
        vfu.ambientColorAndStrength[0] = 0.42f;
        vfu.ambientColorAndStrength[1] = 0.56f;
        vfu.ambientColorAndStrength[2] = 0.78f;
        vfu.ambientColorAndStrength[3] = 0.22f;
        vfu.camForwardAndLightCount[0] = camFwd.x;
        vfu.camForwardAndLightCount[1] = camFwd.y;
        vfu.camForwardAndLightCount[2] = camFwd.z;
        vfu.camForwardAndLightCount[3] =
            clusteredLightingActive_ ? static_cast<float>(cpuClusterLights_.size()) : 0.0f;
        vfu.prevCamPosAndBlend[0] = hasPrevViewProj_ ? prevCamPos_[0] : camPos.x;
        vfu.prevCamPosAndBlend[1] = hasPrevViewProj_ ? prevCamPos_[1] : camPos.y;
        vfu.prevCamPosAndBlend[2] = hasPrevViewProj_ ? prevCamPos_[2] : camPos.z;
        vfu.prevCamPosAndBlend[3] = 0.78f;
        vfu.prevCamForwardAndPad[0] = hasPrevViewProj_ ? prevCamForward_[0] : camFwd.x;
        vfu.prevCamForwardAndPad[1] = hasPrevViewProj_ ? prevCamForward_[1] : camFwd.y;
        vfu.prevCamForwardAndPad[2] = hasPrevViewProj_ ? prevCamForward_[2] : camFwd.z;
        vfu.prevCamForwardAndPad[3] = 0.0f;

        void* mapped = nullptr;
        r = device_.MapBuffer(pooledVolFogUbo, &mapped);
        if (!r.ok()) {
            releaseFramePooled({});
            return r;
        }
        std::memcpy(mapped, &vfu, sizeof(vfu));
        device_.UnmapBuffer(pooledVolFogUbo);
    }

    if (useRtShadowSource) {
        rhi::BufferDesc tibDesc{};
        tibDesc.size = std::max<size_t>(1, cpuInstances_.size()) *
                       sizeof(rhi::AccelerationStructureInstance);
        tibDesc.usage = rhi::BufferUsage::AccelerationStructureInput;
        tibDesc.memory = rhi::MemoryType::Upload;
        tibDesc.debugName = "PooledTlasInstancesUpload";
        r = resourcePool_->AcquireBuffer(tibDesc, pooledTlasInstBuf);
        if (!r.ok()) {
            releaseFramePooled({});
            return r;
        }

        std::vector<uint64_t> blasAddrs;
        blasAddrs.reserve(primitiveBlases_.size());
        for (const auto& bh : primitiveBlases_) {
            blasAddrs.push_back(device_.GetAccelerationStructure(bh)->GetDeviceAddress());
        }
        std::vector<rhi::AccelerationStructureInstance> tlasInstances;
        FillTlasInstancesFromScene(cpuInstances_, blasAddrs, instanceBlasIndices_,
                                   instanceIsTransparent_, tlasInstances);

        void* mapped = nullptr;
        r = device_.MapBuffer(pooledTlasInstBuf, &mapped);
        if (!r.ok()) {
            releaseFramePooled({});
            return r;
        }
        std::memcpy(mapped, tlasInstances.data(),
                    tlasInstances.size() * sizeof(rhi::AccelerationStructureInstance));
        device_.UnmapBuffer(pooledTlasInstBuf);
    }

    rhi::TextureDesc hdrDesc{};
    hdrDesc.type = rhi::TextureType::Texture2D;
    hdrDesc.format = hdrFormat_;
    hdrDesc.extent = {width, height, 1};
    hdrDesc.usage = rhi::TextureUsage::ColorAttachment | rhi::TextureUsage::Sampled |
                    (runTransmissionCopy ? rhi::TextureUsage::CopySrc : rhi::TextureUsage::None);
    hdrDesc.memory = rhi::MemoryType::GpuOnly;
    hdrDesc.debugName = "PooledSceneHdrColor";
    r = resourcePool_->AcquireTexture(hdrDesc, pooledHdrTex);
    if (!r.ok()) {
        releaseFramePooled({});
        return r;
    }
    rhi::Handle<rhi::TextureView> pooledHdrView =
        GetOrCreatePooledView(pooledHdrViews_, pooledHdrTex, hdrFormat_, "PooledSceneHdrView");
    if (!pooledHdrView.IsValid()) {
        releaseFramePooled({});
        return rhi::Result::Failure(rhi::ErrorCode::InternalError, "Failed to create HDR view");
    }

    rhi::Handle<rhi::TextureView> pooledSurfaceView{};
    rhi::Handle<rhi::TextureView> pooledSsrRawView{};
    rhi::Handle<rhi::TextureView> pooledHdrSsrView{};
    rhi::Handle<rhi::TextureView> pooledHdrGiView{};
    rhi::Handle<rhi::TextureView> pooledOpaqueBgView{};
    if (useSurfaceMrt_) {
        rhi::TextureDesc surfDesc{};
        surfDesc.type = rhi::TextureType::Texture2D;
        surfDesc.format = rhi::Format::RGBA16Float;
        surfDesc.extent = {width, height, 1};
        surfDesc.usage = rhi::TextureUsage::ColorAttachment | rhi::TextureUsage::Sampled;
        surfDesc.memory = rhi::MemoryType::GpuOnly;
        surfDesc.debugName = "PooledSsrSurfaceMrt";
        r = resourcePool_->AcquireTexture(surfDesc, pooledSurfaceTex);
        if (!r.ok()) {
            releaseFramePooled({});
            return r;
        }
        pooledSurfaceView = GetOrCreatePooledView(
            pooledSurfaceViews_, pooledSurfaceTex, rhi::Format::RGBA16Float, "PooledSsrSurfaceView");
        if (!pooledSurfaceView.IsValid()) {
            releaseFramePooled({});
            return rhi::Result::Failure(rhi::ErrorCode::InternalError,
                                        "Failed to create SSR surface view");
        }
    }
    if (runSsrThisFrame) {
        rhi::TextureDesc ssrRawDesc{};
        ssrRawDesc.type = rhi::TextureType::Texture2D;
        ssrRawDesc.format = rhi::Format::RGBA16Float;
        ssrRawDesc.extent = {width, height, 1};
        ssrRawDesc.usage = rhi::TextureUsage::Storage | rhi::TextureUsage::Sampled;
        ssrRawDesc.memory = rhi::MemoryType::GpuOnly;
        ssrRawDesc.debugName = "PooledSsrRawTex";
        r = resourcePool_->AcquireTexture(ssrRawDesc, pooledSsrRawTex);
        if (!r.ok()) {
            releaseFramePooled({});
            return r;
        }
        pooledSsrRawView = GetOrCreatePooledView(
            pooledSsrRawViews_, pooledSsrRawTex, rhi::Format::RGBA16Float, "PooledSsrRawView");
        if (!pooledSsrRawView.IsValid()) {
            releaseFramePooled({});
            return rhi::Result::Failure(rhi::ErrorCode::InternalError,
                                        "Failed to create SSR raw view");
        }

        rhi::TextureDesc hdrSsrDesc{};
        hdrSsrDesc.type = rhi::TextureType::Texture2D;
        hdrSsrDesc.format = hdrFormat_;
        hdrSsrDesc.extent = {width, height, 1};
        hdrSsrDesc.usage =
            rhi::TextureUsage::Storage | rhi::TextureUsage::Sampled |
            rhi::TextureUsage::ColorAttachment |
            (runTransmissionCopy ? rhi::TextureUsage::CopySrc : rhi::TextureUsage::None);
        hdrSsrDesc.memory = rhi::MemoryType::GpuOnly;
        hdrSsrDesc.debugName = "PooledSceneHdrSsr";
        r = resourcePool_->AcquireTexture(hdrSsrDesc, pooledHdrSsrTex);
        if (!r.ok()) {
            releaseFramePooled({});
            return r;
        }
        pooledHdrSsrView = GetOrCreatePooledView(
            pooledHdrSsrViews_, pooledHdrSsrTex, hdrFormat_, "PooledSceneHdrSsrView");
        if (!pooledHdrSsrView.IsValid()) {
            releaseFramePooled({});
            return rhi::Result::Failure(rhi::ErrorCode::InternalError,
                                        "Failed to create HDR SSR view");
        }
    }
    if (runGiThisFrame) {
        rhi::TextureDesc hdrGiDesc{};
        hdrGiDesc.type = rhi::TextureType::Texture2D;
        hdrGiDesc.format = hdrFormat_;
        hdrGiDesc.extent = {width, height, 1};
        hdrGiDesc.usage =
            rhi::TextureUsage::Storage | rhi::TextureUsage::Sampled |
            rhi::TextureUsage::ColorAttachment |
            (runTransmissionCopy ? rhi::TextureUsage::CopySrc : rhi::TextureUsage::None);
        hdrGiDesc.memory = rhi::MemoryType::GpuOnly;
        hdrGiDesc.debugName = "PooledSceneHdrGi";
        r = resourcePool_->AcquireTexture(hdrGiDesc, pooledHdrGiTex);
        if (!r.ok()) {
            releaseFramePooled({});
            return r;
        }
        pooledHdrGiView = GetOrCreatePooledView(
            pooledHdrGiViews_, pooledHdrGiTex, hdrFormat_, "PooledSceneHdrGiView");
        if (!pooledHdrGiView.IsValid()) {
            releaseFramePooled({});
            return rhi::Result::Failure(rhi::ErrorCode::InternalError,
                                        "Failed to create HDR GI view");
        }
    }
    if (runTransmissionCopy) {
        rhi::TextureDesc bgDesc{};
        bgDesc.type = rhi::TextureType::Texture2D;
        bgDesc.format = hdrFormat_;
        bgDesc.extent = {width, height, 1};
        bgDesc.usage = rhi::TextureUsage::CopyDst | rhi::TextureUsage::Sampled;
        bgDesc.memory = rhi::MemoryType::GpuOnly;
        bgDesc.debugName = "PooledOpaqueBackgroundHdr";
        r = resourcePool_->AcquireTexture(bgDesc, pooledOpaqueBgTex);
        if (!r.ok()) {
            releaseFramePooled({});
            return r;
        }
        pooledOpaqueBgView = GetOrCreatePooledView(
            pooledOpaqueBgViews_, pooledOpaqueBgTex, hdrFormat_, "PooledOpaqueBackgroundView");
        if (!pooledOpaqueBgView.IsValid()) {
            releaseFramePooled({});
            return rhi::Result::Failure(rhi::ErrorCode::InternalError,
                                        "Failed to create opaque background view");
        }
    }

    rhi::Handle<rhi::TextureView> pooledVelocityView{};
    if (runVelocityThisFrame) {
        rhi::TextureDesc velDesc{};
        velDesc.type = rhi::TextureType::Texture2D;
        velDesc.format = rhi::Format::RG16Float;
        velDesc.extent = {width, height, 1};
        velDesc.usage = rhi::TextureUsage::ColorAttachment | rhi::TextureUsage::Sampled;
        velDesc.memory = rhi::MemoryType::GpuOnly;
        velDesc.debugName = "PooledVelocityRG16F";
        r = resourcePool_->AcquireTexture(velDesc, pooledVelocityTex);
        if (!r.ok()) {
            releaseFramePooled({});
            return r;
        }
        pooledVelocityView = GetOrCreatePooledView(
            pooledVelocityViews_, pooledVelocityTex, rhi::Format::RG16Float, "PooledVelocityView");
        if (!pooledVelocityView.IsValid()) {
            releaseFramePooled({});
            return rhi::Result::Failure(rhi::ErrorCode::InternalError,
                                        "Failed to create velocity view");
        }
    }

    rhi::Handle<rhi::TextureView> pooledHdrVolView{};
    if (runVolFogThisFrame) {
        rhi::TextureDesc hvDesc{};
        hvDesc.type = rhi::TextureType::Texture2D;
        hvDesc.format = hdrFormat_;
        hvDesc.extent = {width, height, 1};
        hvDesc.usage = rhi::TextureUsage::Storage | rhi::TextureUsage::Sampled |
                       rhi::TextureUsage::ColorAttachment;
        hvDesc.memory = rhi::MemoryType::GpuOnly;
        hvDesc.debugName = "PooledSceneHdrVolumetric";
        r = resourcePool_->AcquireTexture(hvDesc, pooledHdrVolTex);
        if (!r.ok()) {
            releaseFramePooled({});
            return r;
        }
        pooledHdrVolView = GetOrCreatePooledView(
            pooledHdrVolViews_, pooledHdrVolTex, hdrFormat_, "PooledSceneHdrVolView");
        if (!pooledHdrVolView.IsValid()) {
            releaseFramePooled({});
            return rhi::Result::Failure(rhi::ErrorCode::InternalError,
                                        "Failed to create HDR volumetric view");
        }
    }

    // M16：PostGrading UBO（AgX/ACES 色调映射、3D LUT 权重、白平衡、饱和度/对比度、镜头色散与胶片颗粒）
    {
        rhi::BufferDesc pgDesc{};
        pgDesc.size = sizeof(passes::PostGradingUboData);
        pgDesc.usage = rhi::BufferUsage::Uniform;
        pgDesc.memory = rhi::MemoryType::Upload;
        pgDesc.debugName = "PooledPostGradingUBO";
        r = resourcePool_->AcquireBuffer(pgDesc, pooledPostGradingUbo);
        if (!r.ok()) {
            releaseFramePooled({});
            return r;
        }
        passes::PostGradingUboData pg{};
        pg.toneAndLut[0] = static_cast<float>(static_cast<uint32_t>(toneMapOperator_));
        const bool useLut =
            cinematicPass_.IsLutSupported() &&
            (colorGradingPreset_ != passes::ColorGradingPreset::Neutral);
        pg.toneAndLut[1] = useLut ? std::clamp(config_.colorLutStrength, 0.0f, 1.0f) : 0.0f;
        pg.toneAndLut[2] = static_cast<float>(passes::CinematicPostPass::kLutDim);
        pg.toneAndLut[3] = static_cast<float>(frameIndex) * dtSeconds;
        pg.colorBalance[0] = std::clamp(config_.colorTemperature, -1.0f, 1.0f);
        pg.colorBalance[1] = std::clamp(config_.colorTint, -1.0f, 1.0f);
        pg.colorBalance[2] = std::clamp(config_.colorSaturation, 0.0f, 2.0f);
        pg.colorBalance[3] = std::clamp(config_.colorContrast, 0.5f, 2.0f);
        pg.lensEffects[0] = std::max(0.0f, config_.chromaticAberration);
        pg.lensEffects[1] = std::clamp(config_.filmGrainStrength, 0.0f, 0.25f);

        void* mapped = nullptr;
        r = device_.MapBuffer(pooledPostGradingUbo, &mapped);
        if (!r.ok()) {
            releaseFramePooled({});
            return r;
        }
        std::memcpy(mapped, &pg, sizeof(pg));
        device_.UnmapBuffer(pooledPostGradingUbo);
    }

    rhi::Handle<rhi::TextureView> pooledHdrMotionBlurView{};
    if (runMotionBlurThisFrame) {
        rhi::TextureDesc mbDesc{};
        mbDesc.type = rhi::TextureType::Texture2D;
        mbDesc.format = hdrFormat_;
        mbDesc.extent = {displayWidth, displayHeight, 1};
        mbDesc.usage = rhi::TextureUsage::Storage | rhi::TextureUsage::Sampled;
        mbDesc.memory = rhi::MemoryType::GpuOnly;
        mbDesc.debugName = "PooledSceneHdrMotionBlur";
        r = resourcePool_->AcquireTexture(mbDesc, pooledHdrMotionBlurTex);
        if (!r.ok()) {
            releaseFramePooled({});
            return r;
        }
        pooledHdrMotionBlurView = GetOrCreatePooledView(
            pooledHdrMotionBlurViews_, pooledHdrMotionBlurTex, hdrFormat_,
            "PooledSceneHdrMotionBlurView");
        if (!pooledHdrMotionBlurView.IsValid()) {
            releaseFramePooled({});
            return rhi::Result::Failure(rhi::ErrorCode::InternalError,
                                        "Failed to create HDR MotionBlur view");
        }
    }

    rhi::Handle<rhi::TextureView> pooledHdrDofView{};
    if (runDofThisFrame) {
        rhi::TextureDesc dofDesc{};
        dofDesc.type = rhi::TextureType::Texture2D;
        dofDesc.format = hdrFormat_;
        dofDesc.extent = {displayWidth, displayHeight, 1};
        dofDesc.usage = rhi::TextureUsage::Storage | rhi::TextureUsage::Sampled;
        dofDesc.memory = rhi::MemoryType::GpuOnly;
        dofDesc.debugName = "PooledSceneHdrDof";
        r = resourcePool_->AcquireTexture(dofDesc, pooledHdrDofTex);
        if (!r.ok()) {
            releaseFramePooled({});
            return r;
        }
        pooledHdrDofView = GetOrCreatePooledView(pooledHdrDofViews_, pooledHdrDofTex, hdrFormat_,
                                                 "PooledSceneHdrDofView");
        if (!pooledHdrDofView.IsValid()) {
            releaseFramePooled({});
            return rhi::Result::Failure(rhi::ErrorCode::InternalError,
                                        "Failed to create HDR DOF view");
        }
    }

    rhi::Handle<rhi::TextureView> pooledDepthView{};
    rhi::Handle<rhi::TextureView> pooledShadowAoView{};
    rhi::Handle<rhi::TextureView> pooledDenoisedShadowView{};
    rhi::Handle<rhi::TextureView> pooledRawGtaoView{};
    rhi::Handle<rhi::TextureView> pooledCombinedShadowView{};
    const bool needSampledDepth = hasDynamicShadows || hizOcclusionActive_ || taaActive_ ||
                                  gtaoActive_ || ssrActive_ || giActive_ || runVelocityThisFrame ||
                                  runVolFogThisFrame || runMotionBlurThisFrame || runDofThisFrame ||
                                  runLocalShadowsThisFrame;
    if (needSampledDepth) {
        rhi::TextureDesc dDesc{};
        dDesc.type = rhi::TextureType::Texture2D;
        dDesc.format = depthFormat_;
        dDesc.extent = {width, height, 1};
        dDesc.usage = rhi::TextureUsage::DepthStencil | rhi::TextureUsage::Sampled;
        dDesc.memory = rhi::MemoryType::GpuOnly;
        dDesc.debugName = "PooledSceneSampledDepth";
        r = resourcePool_->AcquireTexture(dDesc, pooledDepthTex);
        if (!r.ok()) {
            releaseFramePooled({});
            return r;
        }
        pooledDepthView = GetOrCreatePooledView(pooledDepthViews_, pooledDepthTex, depthFormat_,
                                                "PooledSceneDepthView");
        if (!pooledDepthView.IsValid()) {
            releaseFramePooled({});
            return rhi::Result::Failure(rhi::ErrorCode::InternalError,
                                        "Failed to create sampled depth view");
        }
    }
    if (hasDynamicShadows) {
        rhi::TextureDesc sDesc{};
        sDesc.type = rhi::TextureType::Texture2D;
        sDesc.format = rhi::Format::RGBA8Unorm;
        sDesc.extent = {width, height, 1};
        sDesc.usage = rhi::TextureUsage::Storage | rhi::TextureUsage::Sampled;
        sDesc.memory = rhi::MemoryType::GpuOnly;
        sDesc.debugName = "PooledShadowAoMask";
        r = resourcePool_->AcquireTexture(sDesc, pooledShadowAoTex);
        if (!r.ok()) {
            releaseFramePooled({});
            return r;
        }
        pooledShadowAoView = GetOrCreatePooledView(
            pooledShadowAoViews_, pooledShadowAoTex, rhi::Format::RGBA8Unorm,
            "PooledShadowAoView");
        if (!pooledShadowAoView.IsValid()) {
            releaseFramePooled({});
            return rhi::Result::Failure(rhi::ErrorCode::InternalError,
                                        "Failed to create dynamic shadow view");
        }

        if (useRtShadowSource && softShadowsActive_) {
            sDesc.debugName = "PooledDenoisedShadowAoMask";
            r = resourcePool_->AcquireTexture(sDesc, pooledDenoisedShadowTex);
            if (!r.ok()) {
                releaseFramePooled({});
                return r;
            }
            pooledDenoisedShadowView = GetOrCreatePooledView(
                pooledDenoisedShadowViews_, pooledDenoisedShadowTex, rhi::Format::RGBA8Unorm,
                "PooledDenoisedShadowAoView");
            if (!pooledDenoisedShadowView.IsValid()) {
                releaseFramePooled({});
                return rhi::Result::Failure(rhi::ErrorCode::InternalError,
                                            "Failed to create denoised shadow view");
            }
        }
    }
    if (gtaoActive_) {
        rhi::TextureDesc gDesc{};
        gDesc.type = rhi::TextureType::Texture2D;
        gDesc.format = rhi::Format::RGBA8Unorm;
        gDesc.extent = {width, height, 1};
        gDesc.usage = rhi::TextureUsage::Storage | rhi::TextureUsage::Sampled;
        gDesc.memory = rhi::MemoryType::GpuOnly;
        gDesc.debugName = "PooledRawGtaoTex";
        r = resourcePool_->AcquireTexture(gDesc, pooledRawGtaoTex);
        if (!r.ok()) {
            releaseFramePooled({});
            return r;
        }
        pooledRawGtaoView = GetOrCreatePooledView(pooledRawGtaoViews_, pooledRawGtaoTex,
                                                  rhi::Format::RGBA8Unorm, "PooledRawGtaoView");
        if (!pooledRawGtaoView.IsValid()) {
            releaseFramePooled({});
            return rhi::Result::Failure(rhi::ErrorCode::InternalError,
                                        "Failed to create raw GTAO view");
        }

        gDesc.debugName = "PooledCombinedShadowGtaoTex";
        r = resourcePool_->AcquireTexture(gDesc, pooledCombinedShadowTex);
        if (!r.ok()) {
            releaseFramePooled({});
            return r;
        }
        pooledCombinedShadowView =
            GetOrCreatePooledView(pooledCombinedShadowViews_, pooledCombinedShadowTex,
                                  rhi::Format::RGBA8Unorm, "PooledCombinedShadowGtaoView");
        if (!pooledCombinedShadowView.IsValid()) {
            releaseFramePooled({});
            return rhi::Result::Failure(rhi::ErrorCode::InternalError,
                                        "Failed to create combined Shadow+GTAO view");
        }
    }

    if (config_.enableHudOverlay) {
        passes::HudOverlayData hud{};
        hud.frameIndex = frameIndex;
        hud.deltaTimeMs = dtSeconds * 1000.0f;
        hud.cameraPos[0] = camPos.x;
        hud.cameraPos[1] = camPos.y;
        hud.cameraPos[2] = camPos.z;
        hud.cameraYawDeg = camera_.GetYawDeg();
        hud.cameraPitchDeg = camera_.GetPitchDeg();
        hud.totalInstances = totalInst;
        hud.visibleInstances =
            gpuStatsValid_ ? (meshletActive ? lastGpuCullStats_.visibleMeshlets
                                            : lastGpuCullStats_.visibleInstances)
                           : cpuVisibleEstimate;
        hud.livePasses = lastStats_.graph.livePasses;
        hud.culledPasses = lastStats_.graph.culledPasses;
        hud.submissionBatches = lastStats_.graph.submissionBatches;
        hud.asyncOverlapPasses = lastStats_.graph.asyncOverlapPasses;
        hud.cmdPoolHits = lastStats_.cmdContextHits;
        hud.descCacheHits = lastStats_.descriptorCacheHits;
        hud.resPoolHits = lastStats_.resourcePoolBufferHits + lastStats_.resourcePoolTextureHits;
        hud.gpuDrivenActive = meshletActive || culler_.IsGpuDrivenActive();
        hud.parallelRecording = (config_.workerContextCount > 1);
        hud.bindlessActive = bindlessActive_;
        hud.rayTracedShadowsActive = useRtShadowSource;
        hud.csmActive = useCsmShadowSource;
        hud.ssrActive = runSsrThisFrame;
        hud.clusteredLightsActive = clusteredLightingActive_;
        hud.activeClusterLights =
            clusteredLightingActive_ ? static_cast<uint32_t>(cpuClusterLights_.size()) : 0u;
        hud.animationActive = animationActive_;
        hud.animationPaused = animator_.IsPaused();
        hud.animationBoneCount = animator_.GetBoneCount();
        hud.volumetricFogActive = volumetricFogActive_;
        hud.motionVectorsActive = runVelocityThisFrame;
        hud.giActive = giActive_;
        hud.motionBlurActive = runMotionBlurThisFrame;
        hud.dofActive = dofActive_;
        hud.renderScale = activeScale;
        hud.toneMapLabel = passes::ToneMapOperatorName(toneMapOperator_);
        hud.lutLabel = passes::ColorGradingPresetName(colorGradingPreset_);
        hud.rtReflectionsActive = useRtReflThisFrame;
        hud.localLightShadowsActive = runLocalShadowsThisFrame && activeLocalShadowCount > 0u;
        hud.activeLocalShadowLights = activeLocalShadowCount;
        hud.meshletActive = meshletActive;
        hud.gtaoActive = gtaoActive_;
        hud.autoExposureActive = autoExposureActive_;
        hud.adaptedExposure = exposureReadbackValid_ ? lastAdaptedExposure_ : 1.0f;
        hud.debugViewLabel = DebugViewModeName(currentDebugView_);
        hud.showGpuProfiler = showProfilerHud_ && gpuProfiler_.IsEnabled();
        {
            const auto& profSnap = gpuProfiler_.GetLastSnapshot();
            hud.gpuProfilerValid = profSnap.valid;
            hud.totalGpuMs = static_cast<float>(profSnap.smoothedTotalGpuMs);
            hud.spanGpuMs = static_cast<float>(profSnap.spanGpuMs);
            if (hud.showGpuProfiler) {
                hud.gpuPasses.reserve(profSnap.passes.size());
                for (const auto& gp : profSnap.passes) {
                    if (!gp.valid) continue;
                    passes::HudGpuPassEntry entry{};
                    entry.name = gp.name;
                    entry.durationMs =
                        static_cast<float>(gp.smoothedMs > 0.0 ? gp.smoothedMs : gp.durationMs);
                    entry.isAsyncCompute = (gp.queue == rhi::QueueType::Compute);
                    hud.gpuPasses.push_back(std::move(entry));
                }
                hud.cpuFrameHistoryMs = gpuProfiler_.GetCpuHistoryMs();
                hud.gpuFrameHistoryMs = gpuProfiler_.GetGpuHistoryMs();
            }
        }
        hud.imeActive = textState_.imeActive;
        hud.imePreedit = textState_.imePreedit;
        hud.imeCursorOffset = textState_.imeCursorOffset;
        hud.imeSelectionLength = textState_.imeSelectionLength;
        hud.committedText = textState_.committedText;
        hud.droppedFileCount = textState_.droppedFileCount;

        r = hudPass_.PrepareFrameVertices(*resourcePool_, displayWidth, displayHeight, hud,
                                          pooledHudVb, customOverlayVertices_);
        if (!r.ok()) {
            releaseFramePooled({});
            return r;
        }
    }

    // 2. 预取阶段拆分描述符集（所有句柄均源自常驻资源或池化资源，稳态 100% 缓存命中）
    rhi::Handle<rhi::BindingSet> frameSet0{};
    rhi::Handle<rhi::BindingSet> frameSet0Phase2{};
    rhi::Handle<rhi::BindingSet> shadingSet1{};
    rhi::Handle<rhi::BindingSet> transparentShadingSet1{};
    rhi::Handle<rhi::BindingSet> rtShadowSet{};
    rhi::Handle<rhi::BindingSet> postSet{};

    if (useHighEndShading_) {
        auto buildHighEndFrameSet0 = [&](rhi::Handle<rhi::Buffer> camBuf,
                                         rhi::Handle<rhi::TextureView> hizView,
                                         const char* debugName,
                                         rhi::Handle<rhi::BindingSet>& outSet) -> rhi::Result {
            std::vector<rhi::BindingItem> f0Items;
            f0Items.reserve(meshletDescBuffer_.IsValid() ? 11 : 2);
            {
                rhi::BindingItem bi{};
                bi.binding = 0;
                bi.buffer = camBuf;
                f0Items.push_back(bi);
            }
            {
                rhi::BindingItem bi{};
                bi.binding = 1;
                bi.buffer = instanceBuffer_;
                f0Items.push_back(bi);
            }
            if (meshletDescBuffer_.IsValid()) {
                const std::array<std::pair<uint32_t, rhi::Handle<rhi::Buffer>>, 5> meshletBindings{{
                    {2u, sceneVertexBuffer_},
                    {3u, meshletDescBuffer_},
                    {4u, meshletVertIndexBuffer_},
                    {5u, meshletTriBuffer_},
                    {6u, meshletClusterBuffer_},
                }};
                for (const auto& [slotIdx, buf] : meshletBindings) {
                    rhi::BindingItem bi{};
                    bi.binding = slotIdx;
                    bi.buffer = buf;
                    f0Items.push_back(bi);
                }
                {
                    rhi::BindingItem bi{};
                    bi.binding = 7;
                    bi.textureView = hizView;
                    f0Items.push_back(bi);
                }
                {
                    rhi::BindingItem bi{};
                    bi.binding = 8;
                    bi.sampler = hizPass_.GetClampSampler();
                    f0Items.push_back(bi);
                }
                {
                    rhi::BindingItem bi{};
                    bi.binding = 9;
                    bi.buffer = meshletVisBuffer_;
                    f0Items.push_back(bi);
                }
                {
                    rhi::BindingItem bi{};
                    bi.binding = 10;
                    bi.buffer = gpuStatsBuffer_;
                    f0Items.push_back(bi);
                }
            }
            return descriptorCache_->AcquireStageSplitSet(
                {highEndFrameBL_, f0Items, debugName},
                {rhi::ShaderStageFlags::AllGraphics, 0, true}, outSet);
        };

        const rhi::Handle<rhi::TextureView> phase1HiZView =
            usePrevHiZ ? hizPass_.GetPyramidSampledView(prevHiZIdx) : hizPass_.GetFallbackView();
        r = buildHighEndFrameSet0(pooledCameraUbo, phase1HiZView, "HighEndFrameSet0", frameSet0);
        if (!r.ok()) {
            releaseFramePooled({});
            return r;
        }
        if (runTwoPhase && meshletActive) {
            r = buildHighEndFrameSet0(pooledCameraUboPhase2,
                                      hizPass_.GetPyramidSampledView(currHiZIdx),
                                      "HighEndFrameSet0Phase2", frameSet0Phase2);
            if (!r.ok()) {
                releaseFramePooled({});
                return r;
            }
        }

        const rhi::Handle<rhi::TextureView> baseShadowView =
            hasDynamicShadows
                ? ((useRtShadowSource && softShadowsActive_) ? pooledDenoisedShadowView
                                                             : pooledShadowAoView)
                : defaultShadowAoView_;
        const rhi::Handle<rhi::TextureView> activeShadowView =
            gtaoActive_ ? pooledCombinedShadowView : baseShadowView;
        std::array<rhi::BindingItem, 3> s1Items{};
        s1Items[0].binding = 0;
        s1Items[0].textureView = activeShadowView;
        s1Items[1].binding = 1;
        s1Items[1].textureView = albedoView_;
        s1Items[2].binding = 2;
        s1Items[2].sampler = linearSampler_;
        r = descriptorCache_->AcquireStageSplitSet(
            {highEndShadingBL_, s1Items, "HighEndShadingSet1"},
            {rhi::ShaderStageFlags::Fragment, 1, true}, shadingSet1);
        if (!r.ok()) {
            releaseFramePooled({});
            return r;
        }

        if (runTransmissionCopy && pooledOpaqueBgView.IsValid()) {
            std::array<rhi::BindingItem, 3> trItems = s1Items;
            trItems[1].textureView = pooledOpaqueBgView;
            r = descriptorCache_->AcquireStageSplitSet(
                {highEndShadingBL_, trItems, "HighEndTransmissionShadingSet1"},
                {rhi::ShaderStageFlags::Fragment, 1, true}, transparentShadingSet1);
            if (!r.ok()) {
                releaseFramePooled({});
                return r;
            }
        }

        if (useRtShadowSource) {
            std::array<rhi::BindingItem, 5> rtItems{};
            rtItems[0].binding = 0;
            rtItems[0].buffer = pooledCameraUbo;
            rtItems[1].binding = 1;
            rtItems[1].textureView = pooledDepthView;
            rtItems[2].binding = 2;
            rtItems[2].sampler = clampSampler_;
            rtItems[3].binding = 3;
            rtItems[3].accelerationStructure = sceneTlas_;
            rtItems[4].binding = 4;
            rtItems[4].textureView = pooledShadowAoView;
            r = descriptorCache_->AcquireStageSplitSet(
                {rtShadowBL_, rtItems, "RayQueryShadowSet0"},
                {rhi::ShaderStageFlags::Compute, 0, true}, rtShadowSet);
            if (!r.ok()) {
                releaseFramePooled({});
                return r;
            }
        }
    } else {
        std::array<rhi::BindingItem, 2> vsItems{};
        vsItems[0].binding = 0;
        vsItems[0].buffer = pooledCameraUbo;
        vsItems[1].binding = 1;
        vsItems[1].buffer = instanceBuffer_;
        r = descriptorCache_->AcquireStageSplitSet(
            {sceneVertexBL_, vsItems, "SceneVertexSet0"},
            {rhi::ShaderStageFlags::Vertex, 0, true}, frameSet0);
        if (!r.ok()) {
            releaseFramePooled({});
            return r;
        }

        std::array<rhi::BindingItem, 2> fsItems{};
        fsItems[0].binding = 0;
        fsItems[0].textureView = albedoView_;
        fsItems[1].binding = 1;
        fsItems[1].sampler = linearSampler_;
        r = descriptorCache_->AcquireStageSplitSet(
            {sceneFragmentBL_, fsItems, "SceneFragmentSet1"},
            {rhi::ShaderStageFlags::Fragment, 1, true}, shadingSet1);
        if (!r.ok()) {
            releaseFramePooled({});
            return r;
        }
    }

    const rhi::Handle<rhi::TextureView> preGiHdrView =
        runSsrThisFrame ? pooledHdrSsrView : pooledHdrView;
    const rhi::Handle<rhi::TextureView> litHdrView =
        runGiThisFrame ? pooledHdrGiView : preGiHdrView;
    const rhi::Handle<rhi::TextureView> postVolHdrView =
        runVolFogThisFrame ? pooledHdrVolView : litHdrView;
    const rhi::Handle<rhi::TextureView> postTaaHdrView =
        runTaaOrVelDebug ? postPass_.GetTaaHistoryView(currTaaIdx) : postVolHdrView;
    const rhi::Handle<rhi::TextureView> postMbHdrView =
        runMotionBlurThisFrame ? pooledHdrMotionBlurView : postTaaHdrView;
    const bool disabledFeatureDebugView =
        ((wantGiDebug || wantVarianceDebug) && !runGiThisFrame) ||
        (currentDebugView_ == DebugViewMode::Ssr && !runSsrThisFrame) ||
        (wantRtReflDebug && !runSsrThisFrame) ||
        (wantVolumetricDebug && !runVolFogThisFrame) ||
        (wantDofDebug && !runDofThisFrame);
    const rhi::Handle<rhi::TextureView> finalHdrSampledView =
        runDofThisFrame ? pooledHdrDofView : postMbHdrView;
    const rhi::Handle<rhi::TextureView> postInputView =
        (disabledFeatureDebugView && postPass_.GetFallbackBlackView().IsValid())
            ? postPass_.GetFallbackBlackView()
            : finalHdrSampledView;
    const rhi::Handle<rhi::TextureView> activeBloomView =
        bloomActive_ ? postPass_.GetBloomSampledView() : postPass_.GetFallbackBlackView();
    const rhi::Handle<rhi::Buffer> activeExposureBuf =
        autoExposureActive_ ? postPass_.GetExposureBuffer()
                            : postPass_.GetFallbackExposureBuffer();
    const rhi::Handle<rhi::TextureView> activeLutView =
        cinematicPass_.GetLutView(colorGradingPreset_);
    const rhi::Handle<rhi::Sampler> postSampler =
        cinematicPass_.GetLinearClampSampler().IsValid() ? cinematicPass_.GetLinearClampSampler()
                                                         : linearSampler_;
    {
        std::array<rhi::BindingItem, 6> postItems{};
        postItems[0].binding = 0;
        postItems[0].textureView = postInputView;
        postItems[1].binding = 1;
        postItems[1].sampler = postSampler;
        postItems[2].binding = 2;
        postItems[2].textureView = activeBloomView;
        postItems[3].binding = 3;
        postItems[3].buffer = activeExposureBuf;
        postItems[4].binding = 4;
        postItems[4].textureView = activeLutView;
        postItems[5].binding = 5;
        postItems[5].buffer = pooledPostGradingUbo;
        r = descriptorCache_->AcquireStageSplitSet(
            {postProcessBL_, postItems, "PostProcessSet0"},
            {rhi::ShaderStageFlags::Fragment, 0, true}, postSet);
        if (!r.ok()) {
            releaseFramePooled({});
            return r;
        }
    }

    // 3. 构建声明式 RenderGraph 多通道 DAG
    renderGraph_.Reset();
    if (bindlessActive_ && bindlessHeap_.IsValid()) {
        renderGraph_.SetBindlessHeap(bindlessHeap_);
    }

    uint32_t vInstanceBuffer = 0;
    if (hasInstanceUpload) {
        vInstanceBuffer = renderGraph_.ImportExternalBuffer(
            instanceBuffer_, rhi::ResourceState::StorageRead, rhi::ResourceState::StorageRead);
    }

    uint32_t vPointLightBuffer = 0;
    if (hasPointLightUpload) {
        vPointLightBuffer = renderGraph_.ImportExternalBuffer(
            pointLightBuffer_, rhi::ResourceState::StorageRead, rhi::ResourceState::StorageRead);
    }

    uint32_t vClusterLightBuf = 0;
    uint32_t vClusterGridBuf = 0;
    uint32_t vClusterIndexBuf = 0;
    if (clusteredLightingActive_) {
        vClusterLightBuf = renderGraph_.ImportExternalBuffer(
            clusteredLightPass_.GetLightBuffer(), rhi::ResourceState::StorageRead,
            rhi::ResourceState::StorageRead);
        vClusterGridBuf = renderGraph_.ImportExternalBuffer(
            clusteredLightPass_.GetClusterGridBuffer(), rhi::ResourceState::Undefined,
            rhi::ResourceState::StorageRead);
        vClusterIndexBuf = renderGraph_.ImportExternalBuffer(
            clusteredLightPass_.GetClusterIndexBuffer(), rhi::ResourceState::Undefined,
            rhi::ResourceState::StorageRead);
    }

    std::array<uint32_t, passes::CsmShadowPass::kCascadeCount> vCsmMaps{};
    if (useCsmShadowSource) {
        for (uint32_t c = 0; c < passes::CsmShadowPass::kCascadeCount; ++c) {
            vCsmMaps[c] = renderGraph_.ImportExternalTexture(
                csmPass_.GetCascadeTexture(c), rhi::ResourceState::Undefined,
                rhi::ResourceState::ShaderRead);
        }
    }

    uint32_t vLocalShadowAtlas = 0;
    uint32_t vLocalShadowMask = 0;
    if (runLocalShadowsThisFrame) {
        if (!useLocalShadowRt) {
            vLocalShadowAtlas = renderGraph_.ImportExternalTexture(
                localShadowPass_.GetAtlasTexture(), rhi::ResourceState::Undefined,
                rhi::ResourceState::ShaderRead);
        }
        vLocalShadowMask = renderGraph_.ImportExternalTexture(
            localShadowPass_.GetMaskTexture(), rhi::ResourceState::Undefined,
            rhi::ResourceState::ShaderRead);
    }

    uint32_t vSceneDepth = 0;
    if (needSampledDepth) {
        vSceneDepth = renderGraph_.ImportExternalTexture(
            pooledDepthTex, rhi::ResourceState::Undefined, rhi::ResourceState::DepthRead);
    } else {
        rhi::TextureDesc depthDesc{};
        depthDesc.type = rhi::TextureType::Texture2D;
        depthDesc.format = depthFormat_;
        depthDesc.extent = {width, height, 1};
        depthDesc.usage = rhi::TextureUsage::DepthStencil;
        depthDesc.debugName = "TransientSceneDepth";
        vSceneDepth = renderGraph_.CreateTransientTexture(depthDesc);
    }

    uint32_t vCurrHiZ = 0;
    uint32_t vPrevHiZ = 0;
    if (hizOcclusionActive_) {
        const rhi::ResourceState currInitState = hizPass_.IsPyramidInitialized(currHiZIdx)
                                                     ? rhi::ResourceState::ShaderRead
                                                     : rhi::ResourceState::Undefined;
        vCurrHiZ = renderGraph_.ImportExternalTexture(hizPass_.GetPyramidTexture(currHiZIdx),
                                                      currInitState,
                                                      rhi::ResourceState::ShaderRead);
        if (usePrevHiZ) {
            vPrevHiZ = renderGraph_.ImportExternalTexture(hizPass_.GetPyramidTexture(prevHiZIdx),
                                                          rhi::ResourceState::ShaderRead,
                                                          rhi::ResourceState::ShaderRead);
        }
    }

    uint32_t vCurrTaa = 0;
    uint32_t vPrevTaa = 0;
    if (runTaaOrVelDebug) {
        const rhi::ResourceState taaInitState = postPass_.IsTaaHistoryInitialized(currTaaIdx)
                                                    ? rhi::ResourceState::ShaderRead
                                                    : rhi::ResourceState::Undefined;
        vCurrTaa = renderGraph_.ImportExternalTexture(postPass_.GetTaaHistoryTexture(currTaaIdx),
                                                      taaInitState,
                                                      rhi::ResourceState::ShaderRead);
        if (usePrevTaa) {
            vPrevTaa = renderGraph_.ImportExternalTexture(
                postPass_.GetTaaHistoryTexture(prevTaaIdx), rhi::ResourceState::ShaderRead,
                rhi::ResourceState::ShaderRead);
        }
    }

    uint32_t vVelocityTex = 0;
    if (runVelocityThisFrame) {
        vVelocityTex = renderGraph_.ImportExternalTexture(
            pooledVelocityTex, rhi::ResourceState::Undefined, rhi::ResourceState::ShaderRead);
    }

    uint32_t vPrevVolScatter = 0;
    uint32_t vCurrVolScatter = 0;
    uint32_t vIntegratedVol = 0;
    uint32_t vHdrVol = 0;
    if (runVolFogThisFrame) {
        vPrevVolScatter = renderGraph_.ImportExternalTexture(
            volumetricFogPass_.GetScatterVolume(prevVolIdx), rhi::ResourceState::ShaderRead,
            rhi::ResourceState::ShaderRead);
        vCurrVolScatter = renderGraph_.ImportExternalTexture(
            volumetricFogPass_.GetScatterVolume(currVolIdx), rhi::ResourceState::ShaderRead,
            rhi::ResourceState::ShaderRead);
        vIntegratedVol = renderGraph_.ImportExternalTexture(
            volumetricFogPass_.GetIntegratedVolume(), rhi::ResourceState::Undefined,
            rhi::ResourceState::ShaderRead);
        vHdrVol = renderGraph_.ImportExternalTexture(
            pooledHdrVolTex, rhi::ResourceState::Undefined, rhi::ResourceState::ShaderRead);
    }

    uint32_t vBloomTex = 0;
    if (bloomActive_) {
        vBloomTex = renderGraph_.ImportExternalTexture(
            postPass_.GetBloomTexture(), rhi::ResourceState::Undefined,
            rhi::ResourceState::ShaderRead);
    }

    uint32_t vMbTileMax = 0;
    uint32_t vMbNeighborMax = 0;
    uint32_t vHdrMotionBlur = 0;
    if (runMotionBlurThisFrame) {
        vMbTileMax = renderGraph_.ImportExternalTexture(
            cinematicPass_.GetTileMaxTexture(), rhi::ResourceState::Undefined,
            rhi::ResourceState::ShaderRead);
        vMbNeighborMax = renderGraph_.ImportExternalTexture(
            cinematicPass_.GetNeighborMaxTexture(), rhi::ResourceState::Undefined,
            rhi::ResourceState::ShaderRead);
        vHdrMotionBlur = renderGraph_.ImportExternalTexture(
            pooledHdrMotionBlurTex, rhi::ResourceState::Undefined,
            rhi::ResourceState::ShaderRead);
    }

    uint32_t vDofCoc = 0;
    uint32_t vDofBokeh = 0;
    uint32_t vHdrDof = 0;
    if (runDofThisFrame) {
        vDofCoc = renderGraph_.ImportExternalTexture(
            cinematicPass_.GetCocTexture(), rhi::ResourceState::Undefined,
            rhi::ResourceState::ShaderRead);
        vDofBokeh = renderGraph_.ImportExternalTexture(
            cinematicPass_.GetBokehHalfTexture(), rhi::ResourceState::Undefined,
            rhi::ResourceState::ShaderRead);
        vHdrDof = renderGraph_.ImportExternalTexture(
            pooledHdrDofTex, rhi::ResourceState::Undefined, rhi::ResourceState::ShaderRead);
    }

    uint32_t vExposureBuf = 0;
    uint32_t vHistogramBuf = 0;
    uint32_t vExposureStaging = 0;
    if (autoExposureActive_) {
        vExposureBuf = renderGraph_.ImportExternalBuffer(
            postPass_.GetExposureBuffer(), rhi::ResourceState::StorageReadWrite,
            rhi::ResourceState::StorageReadWrite);
        vHistogramBuf = renderGraph_.ImportExternalBuffer(
            postPass_.GetHistogramBuffer(), rhi::ResourceState::StorageReadWrite,
            rhi::ResourceState::StorageReadWrite);
        if (slot.exposureReadbackBuf.IsValid()) {
            vExposureStaging = renderGraph_.ImportExternalBuffer(
                slot.exposureReadbackBuf, rhi::ResourceState::Common, rhi::ResourceState::CopyDst);
        }
    }

    uint32_t vClusterVis = 0;
    if (meshletActive && hizOcclusionActive_ && meshletVisBuffer_.IsValid()) {
        vClusterVis = renderGraph_.ImportExternalBuffer(meshletVisBuffer_,
                                                        rhi::ResourceState::StorageReadWrite,
                                                        rhi::ResourceState::StorageReadWrite);
    }

    uint32_t vGpuStats = 0;
    if (useGpuStats) {
        vGpuStats = renderGraph_.ImportExternalBuffer(gpuStatsBuffer_,
                                                      rhi::ResourceState::StorageReadWrite,
                                                      rhi::ResourceState::StorageReadWrite);
    }

    uint32_t vStatsStaging = 0;
    if (gpuStatsReadbackActive_ && slot.statsReadbackBuf.IsValid()) {
        vStatsStaging = renderGraph_.ImportExternalBuffer(
            slot.statsReadbackBuf, rhi::ResourceState::Common, rhi::ResourceState::CopyDst);
    }

    const uint64_t drawArgsBytes =
        std::max<size_t>(1, cpuInstances_.size()) * sizeof(gpu_driven::DrawIndexedIndirectCmd);

    uint32_t vIndirectArgs = 0;
    if (meshletActive && meshletIndirectActive) {
        vIndirectArgs = renderGraph_.ImportExternalBuffer(
            pooledMeshIndirectArgs, rhi::ResourceState::Undefined,
            rhi::ResourceState::IndirectArgument);
    } else {
        rhi::BufferDesc argsBd{};
        argsBd.size = drawArgsBytes;
        argsBd.usage = rhi::BufferUsage::Storage | rhi::BufferUsage::Indirect;
        argsBd.memory = rhi::MemoryType::GpuOnly;
        argsBd.debugName = "TransientIndirectArgs";
        vIndirectArgs = renderGraph_.CreateTransientBuffer(argsBd);
    }

    rhi::BufferDesc visCntBd{};
    visCntBd.size = 16;
    visCntBd.usage = rhi::BufferUsage::Storage | rhi::BufferUsage::Indirect |
                     rhi::BufferUsage::CopyDst | rhi::BufferUsage::CopySrc;
    visCntBd.memory = rhi::MemoryType::GpuOnly;
    visCntBd.debugName = "TransientVisibleCount";
    const uint32_t vVisibleCount = renderGraph_.CreateTransientBuffer(visCntBd);

    uint32_t vOccludedList = 0;
    uint32_t vPhase2Args = 0;
    uint32_t vPhase2Count = 0;
    if (useVertexHiZCuller) {
        rhi::BufferDesc occBd{};
        occBd.size = (static_cast<uint64_t>(std::max<uint32_t>(1u, totalInst)) + 1ull) *
                     sizeof(uint32_t);
        occBd.usage = rhi::BufferUsage::Storage | rhi::BufferUsage::CopyDst;
        occBd.memory = rhi::MemoryType::GpuOnly;
        occBd.debugName = "TransientHiZOccludedList";
        vOccludedList = renderGraph_.CreateTransientBuffer(occBd);

        if (runTwoPhase) {
            rhi::BufferDesc p2ArgsBd{};
            p2ArgsBd.size = drawArgsBytes;
            p2ArgsBd.usage = rhi::BufferUsage::Storage | rhi::BufferUsage::Indirect;
            p2ArgsBd.memory = rhi::MemoryType::GpuOnly;
            p2ArgsBd.debugName = "TransientPhase2IndirectArgs";
            vPhase2Args = renderGraph_.CreateTransientBuffer(p2ArgsBd);

            rhi::BufferDesc p2CntBd = visCntBd;
            p2CntBd.debugName = "TransientPhase2DrawCount";
            vPhase2Count = renderGraph_.CreateTransientBuffer(p2CntBd);
        }
    }

    // 与 vVisibleCount 寿命严格不相交的后处理瞬态缓冲，触发 TransientResourcePool 内存别名复用
    rhi::BufferDesc postScratchBd{};
    postScratchBd.size = 256;
    postScratchBd.usage = rhi::BufferUsage::Storage | rhi::BufferUsage::CopyDst;
    postScratchBd.memory = rhi::MemoryType::GpuOnly;
    postScratchBd.debugName = "TransientPostScratch";
    const uint32_t vPostScratch = renderGraph_.CreateTransientBuffer(postScratchBd);

    uint32_t vSceneTlas = 0;
    uint32_t vSceneVertexBuf = 0;
    uint32_t vPrevSceneVertexBuf = 0;
    uint32_t vBlasPosBuf = 0;
    std::vector<uint32_t> animatedBlasIndices;
    std::vector<uint32_t> vAnimBlasIds;
    if (gpuSkinningActive_) {
        vSceneVertexBuf = renderGraph_.ImportExternalBuffer(
            sceneVertexBuffer_, rhi::ResourceState::Common, rhi::ResourceState::Common);
        if (prevSceneVertexBuffer_.IsValid() && prevVertexValid_ && runVelocityThisFrame) {
            vPrevSceneVertexBuf = renderGraph_.ImportExternalBuffer(
                prevSceneVertexBuffer_, rhi::ResourceState::VertexBuffer,
                rhi::ResourceState::VertexBuffer);
        }
        if (useRtShadowSource && blasPositionBuffer_.IsValid()) {
            for (uint32_t b = 0; b < primitiveBlases_.size() && b < blasRanges_.size(); ++b) {
                if (primitiveBlases_[b].IsValid() && blasRanges_[b].isAnimated) {
                    animatedBlasIndices.push_back(b);
                }
            }
            if (!animatedBlasIndices.empty()) {
                vBlasPosBuf = renderGraph_.ImportExternalBuffer(
                    blasPositionBuffer_, rhi::ResourceState::Common, rhi::ResourceState::Common);
                vAnimBlasIds.reserve(animatedBlasIndices.size());
                for (uint32_t b : animatedBlasIndices) {
                    vAnimBlasIds.push_back(renderGraph_.ImportExternalAccelerationStructure(
                        primitiveBlases_[b], rhi::ResourceState::AccelerationStructureRead,
                        rhi::ResourceState::AccelerationStructureRead));
                }
            }
        }
    }
    const bool hasDynamicBlasRebuild = !animatedBlasIndices.empty();

    uint32_t vShadowAoMask = 0;
    uint32_t vDenoisedShadowAo = 0;
    uint32_t vRawGtao = 0;
    uint32_t vCombinedShadowAo = 0;
    // 动态 BLAS 每 60 帧全量重建防止 BVH 退化，其余帧执行原地 Refit（Update）降低光追构建开销
    const bool periodicAsRebuild = hasDynamicBlasRebuild && ((frameIndex % 60ull) == 0ull);
    const bool blasUseUpdate =
        hasDynamicBlasRebuild && device_.GetCaps().rayTracingUpdate && !periodicAsRebuild;
    const bool tlasUseUpdate = useRtShadowSource && tlasBuiltOnce_ &&
                               device_.GetCaps().rayTracingUpdate && !periodicAsRebuild;
    if (useRtShadowSource) {
        const rhi::ResourceState tlasInitState =
            tlasBuiltOnce_ ? rhi::ResourceState::AccelerationStructureRead
                           : rhi::ResourceState::Undefined;
        vSceneTlas = renderGraph_.ImportExternalAccelerationStructure(
            sceneTlas_, tlasInitState, rhi::ResourceState::AccelerationStructureRead);
        vShadowAoMask = renderGraph_.ImportExternalTexture(
            pooledShadowAoTex, rhi::ResourceState::Undefined, rhi::ResourceState::ShaderRead);
        if (softShadowsActive_) {
            vDenoisedShadowAo = renderGraph_.ImportExternalTexture(
                pooledDenoisedShadowTex, rhi::ResourceState::Undefined,
                rhi::ResourceState::ShaderRead);
        }
    } else if (useCsmShadowSource) {
        vShadowAoMask = renderGraph_.ImportExternalTexture(
            pooledShadowAoTex, rhi::ResourceState::Undefined, rhi::ResourceState::ShaderRead);
    }
    if (gtaoActive_) {
        vRawGtao = renderGraph_.ImportExternalTexture(
            pooledRawGtaoTex, rhi::ResourceState::Undefined, rhi::ResourceState::ShaderRead);
        vCombinedShadowAo = renderGraph_.ImportExternalTexture(
            pooledCombinedShadowTex, rhi::ResourceState::Undefined, rhi::ResourceState::ShaderRead);
    }

    const uint32_t vSceneHdr = renderGraph_.ImportExternalTexture(
        pooledHdrTex, rhi::ResourceState::Undefined, rhi::ResourceState::ShaderRead);
    uint32_t vSsrSurface = 0;
    uint32_t vSsrRaw = 0;
    uint32_t vPrevSsrSvgf = 0;
    uint32_t vCurrSsrSvgf = 0;
    uint32_t vPrevSsrMoments = 0;
    uint32_t vCurrSsrMoments = 0;
    uint32_t vHdrSsr = 0;
    uint32_t vRawGi = 0;
    uint32_t vPrevGi = 0;
    uint32_t vCurrGi = 0;
    uint32_t vPrevGiMoments = 0;
    uint32_t vCurrGiMoments = 0;
    uint32_t vGiAtrous = 0;
    uint32_t vHdrGi = 0;
    uint32_t vOpaqueBg = 0;
    if (useSurfaceMrt_) {
        vSsrSurface = renderGraph_.ImportExternalTexture(
            pooledSurfaceTex, rhi::ResourceState::Undefined, rhi::ResourceState::ShaderRead);
    }
    if (runSsrThisFrame) {
        vSsrRaw = renderGraph_.ImportExternalTexture(
            pooledSsrRawTex, rhi::ResourceState::Undefined, rhi::ResourceState::ShaderRead);
        if (runSsrSvgfThisFrame) {
            const rhi::ResourceState currSsrInit = ssrPass_.IsSvgfSlotInitialized(currSsrSvgfIdx)
                                                       ? rhi::ResourceState::ShaderRead
                                                       : rhi::ResourceState::Undefined;
            vCurrSsrSvgf = renderGraph_.ImportExternalTexture(
                ssrPass_.GetSvgfHistoryTexture(currSsrSvgfIdx), currSsrInit,
                rhi::ResourceState::ShaderRead);
            vCurrSsrMoments = renderGraph_.ImportExternalTexture(
                ssrPass_.GetSvgfMomentsTexture(currSsrSvgfIdx), currSsrInit,
                rhi::ResourceState::ShaderRead);
            if (usePrevSsrSvgf) {
                vPrevSsrSvgf = renderGraph_.ImportExternalTexture(
                    ssrPass_.GetSvgfHistoryTexture(prevSsrSvgfIdx), rhi::ResourceState::ShaderRead,
                    rhi::ResourceState::ShaderRead);
                vPrevSsrMoments = renderGraph_.ImportExternalTexture(
                    ssrPass_.GetSvgfMomentsTexture(prevSsrSvgfIdx), rhi::ResourceState::ShaderRead,
                    rhi::ResourceState::ShaderRead);
            }
        }
        vHdrSsr = renderGraph_.ImportExternalTexture(
            pooledHdrSsrTex, rhi::ResourceState::Undefined, rhi::ResourceState::ShaderRead);
    }
    if (runGiThisFrame) {
        vRawGi = renderGraph_.ImportExternalTexture(
            giPass_.GetRawGiTexture(), rhi::ResourceState::Undefined,
            rhi::ResourceState::ShaderRead);
        const rhi::ResourceState currGiInit = giPass_.IsHistorySlotInitialized(currGiIdx)
                                                  ? rhi::ResourceState::ShaderRead
                                                  : rhi::ResourceState::Undefined;
        vCurrGi = renderGraph_.ImportExternalTexture(
            giPass_.GetHistoryTexture(currGiIdx), currGiInit, rhi::ResourceState::ShaderRead);
        vCurrGiMoments = renderGraph_.ImportExternalTexture(
            giPass_.GetMomentsTexture(currGiIdx), currGiInit, rhi::ResourceState::ShaderRead);
        if (usePrevGi) {
            vPrevGi = renderGraph_.ImportExternalTexture(
                giPass_.GetHistoryTexture(prevGiIdx), rhi::ResourceState::ShaderRead,
                rhi::ResourceState::ShaderRead);
            vPrevGiMoments = renderGraph_.ImportExternalTexture(
                giPass_.GetMomentsTexture(prevGiIdx), rhi::ResourceState::ShaderRead,
                rhi::ResourceState::ShaderRead);
        }
        if (runGiSvgfAtrous) {
            const rhi::ResourceState atrousInit = giPass_.IsAtrousOutputInitialized()
                                                      ? rhi::ResourceState::ShaderRead
                                                      : rhi::ResourceState::Undefined;
            vGiAtrous = renderGraph_.ImportExternalTexture(
                giPass_.GetAtrousOutputTexture(), atrousInit, rhi::ResourceState::ShaderRead);
        }
        vHdrGi = renderGraph_.ImportExternalTexture(
            pooledHdrGiTex, rhi::ResourceState::Undefined, rhi::ResourceState::ShaderRead);
    }
    if (runTransmissionCopy) {
        vOpaqueBg = renderGraph_.ImportExternalTexture(
            pooledOpaqueBgTex, rhi::ResourceState::Undefined, rhi::ResourceState::ShaderRead);
    }

    uint32_t vOutput = 0;
    if (isSwapChainTarget) {
        vOutput = renderGraph_.ImportSwapChainImage(swapChain_, targetTex, swapImageIndex,
                                                    swapImageReady);
    } else {
        vOutput = renderGraph_.ImportExternalTexture(targetTex, rhi::ResourceState::Undefined,
                                                     targetFinalState);
    }

    rhi::Result cullRecordErr = rhi::Result::Success();
    rhi::Result hizRecordErr = rhi::Result::Success();
    rhi::Result skyboxRecordErr = rhi::Result::Success();
    rhi::Result postRecordErr = rhi::Result::Success();
    rhi::Result statsEnqueueErr = rhi::Result::Success();
    rhi::ReadbackTicket pendingStatsTicket{};

    // Pass 0A (可选): 动态实例包围球异步同步到 GPU（零 WaitIdle）
    if (hasInstanceUpload) {
        std::array<graph::PassResourceUsage, 1> upUsages{{
            {vInstanceBuffer, graph::ResourceAccess::CopyDst, {}},
        }};
        const uint64_t instBytes = cpuInstances_.size() * sizeof(gpu_driven::GpuInstanceInput);
        renderGraph_.AddPass(
            "InstanceUploadSyncPass", rhi::QueueType::Graphics, upUsages,
            [pooledInstanceUploadBuf, vInstanceBuffer, instBytes](
                rhi::CommandList& cl, const graph::RenderGraphPassResources& res) {
                cl.CopyBuffer(res.GetBuffer(vInstanceBuffer), 0, pooledInstanceUploadBuf, 0,
                              instBytes);
            });
    }

    // Pass 0A-2 (可选): 动态点光源数组异步同步到 GPU（零 WaitIdle）
    if (hasPointLightUpload) {
        std::array<graph::PassResourceUsage, 1> plUpUsages{{
            {vPointLightBuffer, graph::ResourceAccess::CopyDst, {}},
        }};
        renderGraph_.AddPass(
            "PointLightUploadSyncPass", rhi::QueueType::Graphics, plUpUsages,
            [pooledPointLightUploadBuf, vPointLightBuffer](
                rhi::CommandList& cl, const graph::RenderGraphPassResources& res) {
                cl.CopyBuffer(res.GetBuffer(vPointLightBuffer), 0, pooledPointLightUploadBuf, 0,
                              sizeof(PointLightGpu) * kMaxPointLights);
            });
    }

    // Pass 0B (可选): 清零本帧 GPU 剔除统计计数缓冲
    if (useGpuStats) {
        std::array<graph::PassResourceUsage, 1> clrUsages{{
            {vGpuStats, graph::ResourceAccess::CopyDst, {}},
        }};
        renderGraph_.AddPass(
            "ClearGpuStatsPass", rhi::QueueType::Graphics, clrUsages,
            [vGpuStats](rhi::CommandList& cl, const graph::RenderGraphPassResources& res) {
                cl.ClearBuffer(res.GetBuffer(vGpuStats), 0, sizeof(gpu_driven::GpuCullStats), 0u);
            });
    }

    // Pass 0-Skin (M13 + M14 可选): 先备份上帧蒙皮顶点供 VelocityPass 计算形变速度，再执行本帧 GPU Compute 蒙皮
    if (gpuSkinningActive_) {
        if (vPrevSceneVertexBuf != 0) {
            std::array<graph::PassResourceUsage, 2> copyPrevUsages{{
                {vSceneVertexBuf, graph::ResourceAccess::CopySrc, {}},
                {vPrevSceneVertexBuf, graph::ResourceAccess::CopyDst, {}},
            }};
            const uint64_t vbBytes =
                static_cast<uint64_t>(totalSceneVertexCount_) * sizeof(SceneVertex);
            renderGraph_.AddPass(
                "PrevVertexCopyPass", rhi::QueueType::Graphics, copyPrevUsages,
                [vSceneVertexBuf, vPrevSceneVertexBuf, vbBytes](
                    rhi::CommandList& cl, const graph::RenderGraphPassResources& res) {
                    cl.CopyBuffer(res.GetBuffer(vPrevSceneVertexBuf), 0,
                                  res.GetBuffer(vSceneVertexBuf), 0, vbBytes);
                });
        }

        std::vector<graph::PassResourceUsage> skinUsages{
            {vSceneVertexBuf, graph::ResourceAccess::WriteStorage, {}},
        };
        if (hasDynamicBlasRebuild) {
            skinUsages.push_back({vBlasPosBuf, graph::ResourceAccess::WriteStorage, {}});
        }
        renderGraph_.AddPass(
            "GpuSkinningPass", rhi::QueueType::Graphics, skinUsages,
            [this, pooledBonePaletteBuf, animBoneCount, hasDynamicBlasRebuild, &postRecordErr](
                rhi::CommandList& cl, const graph::RenderGraphPassResources&) {
                const rhi::Handle<rhi::Buffer> blasOut =
                    hasDynamicBlasRebuild ? blasPositionBuffer_ : sceneVertexBuffer_;
                rhi::Result sr = skinningPass_.RecordSkinning(
                    cl, *descriptorCache_, restVertexBuffer_, skinInputBuffer_,
                    pooledBonePaletteBuf, vertexNormParamBuffer_, sceneVertexBuffer_, blasOut,
                    totalSceneVertexCount_, animBoneCount, hasDynamicBlasRebuild);
                if (!sr.ok() && postRecordErr.ok()) postRecordErr = sr;
            });

        // Pass 0-BLAS (M13 可选): 重建本帧形变图元的动态 BLAS，供随后的 TLAS 与 RayQuery 实时阴影追踪
        if (hasDynamicBlasRebuild) {
            std::vector<graph::PassResourceUsage> blasUsages{
                {vBlasPosBuf, graph::ResourceAccess::ReadStorage, {}},
            };
            for (uint32_t vId : vAnimBlasIds) {
                blasUsages.push_back({vId, graph::ResourceAccess::WriteAccelerationStructure, {}});
            }
            renderGraph_.AddPass(
                "DynamicBlasUpdatePass", rhi::QueueType::Graphics, blasUsages,
                [this, animatedBlasIndices, blasUseUpdate](rhi::CommandList& cl,
                                                           const graph::RenderGraphPassResources&) {
                    // 将 BLAS 顶点缓冲从 StorageRead 提升至 Common，使 ACCELERATION_STRUCTURE_BUILD 阶段可见
                    rhi::BarrierDesc posReady{};
                    posReady.buffer = blasPositionBuffer_;
                    posReady.before = rhi::ResourceState::StorageRead;
                    posReady.after = rhi::ResourceState::Common;
                    std::array<rhi::BarrierDesc, 1> posBarriers{posReady};
                    cl.ResourceBarriers(posBarriers);

                    for (uint32_t b : animatedBlasIndices) {
                        const auto& rng = blasRanges_[b];
                        rhi::GeometryDesc geom{};
                        geom.kind = rhi::GeometryDesc::Kind::Triangles;
                        geom.triangles.vertexBuffer = blasPositionBuffer_;
                        geom.triangles.vertexOffset =
                            static_cast<uint64_t>(rng.firstVertex) * 12ull;
                        geom.triangles.vertexCount = rng.vertexCount;
                        geom.triangles.vertexStride = 12;
                        geom.triangles.indexBuffer = blasIndexBuffer_;
                        geom.triangles.indexOffset = static_cast<uint64_t>(rng.firstIndex) * 4ull;
                        geom.triangles.indexCount = rng.indexCount;
                        geom.triangles.indexFormat = rhi::IndexFormat::UInt32;
                        geom.triangles.opaque = true;
                        std::array<rhi::GeometryDesc, 1> geoms{geom};

                        rhi::AccelerationStructureBuildDesc blasBuild{};
                        blasBuild.dst = primitiveBlases_[b];
                        blasBuild.mode = blasUseUpdate ? rhi::AccelerationStructureBuildMode::Update
                                                       : rhi::AccelerationStructureBuildMode::Build;
                        blasBuild.flags = rhi::AccelerationStructureBuildFlags::PreferFastBuild;
                        blasBuild.geometries = geoms;
                        cl.BuildAccelerationStructure(blasBuild);
                    }
                    dynamicBlasRebuildCount_ += static_cast<uint32_t>(animatedBlasIndices.size());
                });
        }
    }

    // Pass 0C (Vertex Hi-Z 模式): Phase 1 视锥 + 上帧 Hi-Z 遮挡剔除（在 DepthPrepass 之前产出紧凑绘制列表）
    if (vertexHiZMode) {
        std::vector<graph::PassResourceUsage> p1Usages{
            {vIndirectArgs, graph::ResourceAccess::WriteStorage, {}},
            {vVisibleCount, graph::ResourceAccess::ReadWriteStorage, {}},
            {vOccludedList, graph::ResourceAccess::ReadWriteStorage, {}},
        };
        if (useGpuStats) {
            p1Usages.push_back({vGpuStats, graph::ResourceAccess::ReadWriteStorage, {}});
        }
        if (usePrevHiZ) {
            p1Usages.push_back({vPrevHiZ, graph::ResourceAccess::ReadSampled, {0, hizMips, 0, 1}});
        }
        if (hasInstanceUpload) {
            p1Usages.push_back({vInstanceBuffer, graph::ResourceAccess::ReadStorage, {}});
        }
        const rhi::Handle<rhi::TextureView> p1HiZView =
            usePrevHiZ ? hizPass_.GetPyramidSampledView(prevHiZIdx) : hizPass_.GetFallbackView();
        renderGraph_.AddPass(
            "GpuHiZCullPhase1", rhi::QueueType::Graphics, p1Usages,
            [this, pooledHiZCullUbo1, vIndirectArgs, vVisibleCount, vOccludedList, vGpuStats,
             p1HiZView, opaqueCount, useGpuStats,
             &cullRecordErr](rhi::CommandList& cl, const graph::RenderGraphPassResources& res) {
                gpu_driven::GpuHiZCullPassDesc hd{};
                hd.cullUboBuffer = pooledHiZCullUbo1;
                hd.instanceDataBuffer = instanceBuffer_;
                hd.drawArgsOutputBuffer = res.GetBuffer(vIndirectArgs);
                hd.drawCountBuffer = res.GetBuffer(vVisibleCount);
                hd.occludedListBuffer = res.GetBuffer(vOccludedList);
                hd.statsBuffer = useGpuStats ? res.GetBuffer(vGpuStats) : gpuStatsBuffer_;
                hd.hizTextureView = p1HiZView;
                hd.hizClampSampler = hizPass_.GetClampSampler();
                hd.dispatchItemCount = opaqueCount;
                hd.clearDrawCount = true;
                hd.clearOccludedCount = true;
                hd.clearStats = false;
                cullRecordErr = culler_.RecordHiZCullPass(cl, *descriptorCache_, hd);
            });
    }

    // Pass 1: DepthPrepass (Graphics 队列 —— Meshlet / Vertex Hi-Z / 经典顶点 + DoubleSided / AlphaMask 深度预处理)
    std::vector<graph::PassResourceUsage> depthUsages{
        {vSceneDepth, graph::ResourceAccess::WriteDepthStencil, {0, 1, 0, 1}},
    };
    if (gpuSkinningActive_) {
        depthUsages.push_back(
            {vSceneVertexBuf,
             meshletActive ? graph::ResourceAccess::ReadStorage : graph::ResourceAccess::ReadVertex,
             {}});
    }
    if (hasInstanceUpload) {
        depthUsages.push_back({vInstanceBuffer, graph::ResourceAccess::ReadStorage, {}});
    }
    if (meshletActive && hizOcclusionActive_) {
        depthUsages.push_back({vClusterVis, graph::ResourceAccess::ReadWriteStorage, {}});
        if (usePrevHiZ) {
            depthUsages.push_back(
                {vPrevHiZ, graph::ResourceAccess::ReadSampled, {0, hizMips, 0, 1}});
        }
    }
    if (meshletActive && useGpuStats) {
        depthUsages.push_back({vGpuStats, graph::ResourceAccess::ReadWriteStorage, {}});
    }
    if (vertexHiZMode) {
        depthUsages.push_back({vIndirectArgs, graph::ResourceAccess::ReadIndirectArgs, {}});
        if (useIndirectCount) {
            depthUsages.push_back({vVisibleCount, graph::ResourceAccess::ReadIndirectArgs, {}});
        }
    }
    const uint32_t meshletDepthFlags =
        (hizOcclusionActive_
             ? (passes::MeshletPass::kFlagHiZPhase1 |
                (runTwoPhase ? 0u : passes::MeshletPass::kFlagSinglePhaseHiZ))
             : 0u) |
        (useGpuStats ? passes::MeshletPass::kFlagRecordStats : 0u) |
        (gpuSkinningActive_ ? passes::MeshletPass::kFlagDisableCone : 0u);

    renderGraph_.AddPass(
        "DepthPrepass", rhi::QueueType::Graphics, depthUsages,
        [this, vSceneDepth, vIndirectArgs, vVisibleCount, pooledDepthView, frameSet0, meshletActive,
         meshletDepthFlags, vertexHiZMode, useIndirectCount, width, height, opaqueCount](
            rhi::CommandList& cl, const graph::RenderGraphPassResources& res) {
            if (gpuSkinningActive_ && meshletActive && hasSpecialMaterials_) {
                rhi::BarrierDesc vbBoth{};
                vbBoth.buffer = sceneVertexBuffer_;
                vbBoth.before = rhi::ResourceState::StorageRead;
                vbBoth.after = rhi::ResourceState::Common;
                std::array<rhi::BarrierDesc, 1> vbArr{vbBoth};
                cl.ResourceBarriers(vbArr);
            }
            rhi::RenderPassAttachment depthAtt{};
            depthAtt.view =
                pooledDepthView.IsValid() ? pooledDepthView : res.GetTextureView(vSceneDepth);
            depthAtt.loadOp = rhi::LoadOp::Clear;
            depthAtt.storeOp = rhi::StoreOp::Store;
            depthAtt.clear.kind = rhi::ClearValue::Kind::DepthStencil;
            depthAtt.clear.depth = 1.0f;
            depthAtt.clear.stencil = 0;
            depthAtt.readOnly = false;

            rhi::RenderPassDesc rp{};
            rp.depthStencil = depthAtt;
            rp.hasDepthStencil = true;
            rp.renderArea = {0, 0, width, height};
            rp.debugName = "DepthPrepass";

            cl.BeginRenderPass(rp);
            if (opaqueCount > 0u) {
                if (meshletActive) {
                    meshletPass_.RecordDepthSliceWithFlags(cl, frameSet0, 0u, totalClusterCount_,
                                                           meshletDepthFlags);
                } else {
                    cl.SetPipeline(useHighEndShading_ ? highEndDepthPipeline_
                                                      : depthPrepassPipeline_);
                    cl.SetBindingSet(0, frameSet0);
                    cl.SetVertexBuffer(0, sceneVertexBuffer_, 0);
                    cl.SetIndexBuffer(sceneIndexBuffer_, 0, rhi::IndexFormat::UInt32);
                    if (vertexHiZMode) {
                        if (useIndirectCount) {
                            cl.DrawIndexedIndirectCount(
                                res.GetBuffer(vIndirectArgs), 0, res.GetBuffer(vVisibleCount), 0,
                                opaqueCount, sizeof(gpu_driven::DrawIndexedIndirectCmd));
                        } else {
                            cl.DrawIndexedIndirect(res.GetBuffer(vIndirectArgs), 0, opaqueCount,
                                                   sizeof(gpu_driven::DrawIndexedIndirectCmd));
                        }
                    } else if (gltfLoaded_) {
                        for (uint32_t i = 0; i < opaqueCount; ++i) {
                            const auto& inst = cpuInstances_[i];
                            cl.DrawIndexed(inst.indexCount, 1, inst.firstIndex, inst.vertexOffset,
                                           inst.firstInstance);
                        }
                    } else {
                        cl.DrawIndexed(kCubeIndexCount, opaqueCount, 0, 0, 0);
                    }
                }
            }

            // glTF 完整材质：双面不透明与 AlphaMask（含 discard）深度预处理
            if (!doubleSidedOpaqueIndices_.empty()) {
                cl.SetPipeline(useHighEndShading_ ? highEndDepthDoubleSidedPipeline_
                                                  : depthPrepassPipeline_);
                cl.SetBindingSet(0, frameSet0);
                cl.SetVertexBuffer(0, sceneVertexBuffer_, 0);
                cl.SetIndexBuffer(sceneIndexBuffer_, 0, rhi::IndexFormat::UInt32);
                for (uint32_t idx : doubleSidedOpaqueIndices_) {
                    const auto& inst = cpuInstances_[idx];
                    cl.DrawIndexed(inst.indexCount, 1, inst.firstIndex, inst.vertexOffset,
                                   inst.firstInstance);
                }
            }

            const rhi::Handle<rhi::BindlessHeap> rgHeap = res.GetBindlessHeap();
            auto drawAlphaMaskDepth = [&](const std::vector<uint32_t>& indices, bool doubleSided) {
                if (indices.empty()) return;
                if (useHighEndShading_ && bindlessActive_ && rgHeap.IsValid() &&
                    highEndAlphaMaskDepthPipeline_.IsValid()) {
                    cl.SetPipeline(doubleSided ? highEndAlphaMaskDepthDoubleSidedPipeline_
                                               : highEndAlphaMaskDepthPipeline_);
                    cl.SetBindingSet(0, frameSet0);
                    cl.SetBindlessHeap(1, 0, rgHeap);
                } else {
                    cl.SetPipeline(useHighEndShading_
                                       ? (doubleSided ? highEndDepthDoubleSidedPipeline_
                                                      : highEndDepthPipeline_)
                                       : depthPrepassPipeline_);
                    cl.SetBindingSet(0, frameSet0);
                }
                cl.SetVertexBuffer(0, sceneVertexBuffer_, 0);
                cl.SetIndexBuffer(sceneIndexBuffer_, 0, rhi::IndexFormat::UInt32);
                for (uint32_t idx : indices) {
                    const auto& inst = cpuInstances_[idx];
                    cl.DrawIndexed(inst.indexCount, 1, inst.firstIndex, inst.vertexOffset,
                                   inst.firstInstance);
                }
            };
            drawAlphaMaskDepth(alphaMaskSingleIndices_, false);
            drawAlphaMaskDepth(alphaMaskDoubleIndices_, true);
            cl.EndRenderPass();
        });

    // Pass 1A (方向二): 从当前 DepthPrepass 深度构建保守 max-depth Hi-Z 金字塔
    if (hizOcclusionActive_) {
        std::array<graph::PassResourceUsage, 2> hizBuildUsages{{
            {vSceneDepth, graph::ResourceAccess::ReadSampled, {0, 1, 0, 1}},
            {vCurrHiZ, graph::ResourceAccess::ReadWriteStorage, {0, hizMips, 0, 1}},
        }};
        renderGraph_.AddPass(
            "HiZBuildPass", rhi::QueueType::Graphics, hizBuildUsages,
            [this, pooledDepthView, currHiZIdx, &hizRecordErr](
                rhi::CommandList& cl, const graph::RenderGraphPassResources&) {
                rhi::Result hr =
                    hizPass_.RecordBuild(cl, *descriptorCache_, pooledDepthView, currHiZIdx);
                if (!hr.ok() && hizRecordErr.ok()) hizRecordErr = hr;
            });
    }

    // Pass 1A-2 (方向二两阶段补绘): 用本帧新 Hi-Z 重检 Phase 1 被遮挡对象，零闪现恢复本帧暴露物体
    if (runTwoPhase) {
        if (meshletActive) {
            std::vector<graph::PassResourceUsage> p2DepthUsages{
                {vSceneDepth, graph::ResourceAccess::WriteDepthStencil, {0, 1, 0, 1}},
                {vCurrHiZ, graph::ResourceAccess::ReadSampled, {0, hizMips, 0, 1}},
                {vClusterVis, graph::ResourceAccess::ReadWriteStorage, {}},
            };
            if (useGpuStats) {
                p2DepthUsages.push_back({vGpuStats, graph::ResourceAccess::ReadWriteStorage, {}});
            }
            if (hasInstanceUpload) {
                p2DepthUsages.push_back({vInstanceBuffer, graph::ResourceAccess::ReadStorage, {}});
            }
            if (gpuSkinningActive_) {
                p2DepthUsages.push_back({vSceneVertexBuf, graph::ResourceAccess::ReadStorage, {}});
            }
            const uint32_t p2Flags =
                passes::MeshletPass::kFlagHiZPhase2 |
                (useGpuStats ? passes::MeshletPass::kFlagRecordStats : 0u) |
                (gpuSkinningActive_ ? passes::MeshletPass::kFlagDisableCone : 0u);
            renderGraph_.AddPass(
                "DepthPrepassPhase2", rhi::QueueType::Graphics, p2DepthUsages,
                [this, pooledDepthView, frameSet0Phase2, p2Flags, width, height](
                    rhi::CommandList& cl, const graph::RenderGraphPassResources&) {
                    rhi::RenderPassAttachment depthAtt{};
                    depthAtt.view = pooledDepthView;
                    depthAtt.loadOp = rhi::LoadOp::Load;
                    depthAtt.storeOp = rhi::StoreOp::Store;
                    depthAtt.readOnly = false;

                    rhi::RenderPassDesc rp{};
                    rp.depthStencil = depthAtt;
                    rp.hasDepthStencil = true;
                    rp.renderArea = {0, 0, width, height};
                    rp.debugName = "DepthPrepassPhase2";

                    cl.BeginRenderPass(rp);
                    meshletPass_.RecordDepthSliceWithFlags(cl, frameSet0Phase2, 0u,
                                                           totalClusterCount_, p2Flags);
                    cl.EndRenderPass();
                });
        } else {
            std::vector<graph::PassResourceUsage> p2CullUsages{
                {vCurrHiZ, graph::ResourceAccess::ReadSampled, {0, hizMips, 0, 1}},
                {vOccludedList, graph::ResourceAccess::ReadStorage, {}},
                {vPhase2Args, graph::ResourceAccess::WriteStorage, {}},
                {vPhase2Count, graph::ResourceAccess::ReadWriteStorage, {}},
            };
            if (useGpuStats) {
                p2CullUsages.push_back({vGpuStats, graph::ResourceAccess::ReadWriteStorage, {}});
            }
            if (hasInstanceUpload) {
                p2CullUsages.push_back({vInstanceBuffer, graph::ResourceAccess::ReadStorage, {}});
            }
            const rhi::Handle<rhi::TextureView> currHiZView =
                hizPass_.GetPyramidSampledView(currHiZIdx);
            renderGraph_.AddPass(
                "GpuHiZCullPhase2", rhi::QueueType::Graphics, p2CullUsages,
                [this, pooledHiZCullUbo2, vPhase2Args, vPhase2Count, vOccludedList, vGpuStats,
                 currHiZView, opaqueCount, useGpuStats, &cullRecordErr](
                    rhi::CommandList& cl, const graph::RenderGraphPassResources& res) {
                    gpu_driven::GpuHiZCullPassDesc hd{};
                    hd.cullUboBuffer = pooledHiZCullUbo2;
                    hd.instanceDataBuffer = instanceBuffer_;
                    hd.drawArgsOutputBuffer = res.GetBuffer(vPhase2Args);
                    hd.drawCountBuffer = res.GetBuffer(vPhase2Count);
                    hd.occludedListBuffer = res.GetBuffer(vOccludedList);
                    hd.statsBuffer = useGpuStats ? res.GetBuffer(vGpuStats) : gpuStatsBuffer_;
                    hd.hizTextureView = currHiZView;
                    hd.hizClampSampler = hizPass_.GetClampSampler();
                    hd.dispatchItemCount = opaqueCount;
                    hd.clearDrawCount = true;
                    hd.clearOccludedCount = false;
                    hd.clearStats = false;
                    rhi::Result cr = culler_.RecordHiZCullPass(cl, *descriptorCache_, hd);
                    if (!cr.ok() && cullRecordErr.ok()) cullRecordErr = cr;
                });

            std::vector<graph::PassResourceUsage> p2DepthUsages{
                {vSceneDepth, graph::ResourceAccess::WriteDepthStencil, {0, 1, 0, 1}},
                {vPhase2Args, graph::ResourceAccess::ReadIndirectArgs, {}},
                {vPhase2Count, graph::ResourceAccess::ReadIndirectArgs, {}},
            };
            if (hasInstanceUpload) {
                p2DepthUsages.push_back({vInstanceBuffer, graph::ResourceAccess::ReadStorage, {}});
            }
            if (gpuSkinningActive_) {
                p2DepthUsages.push_back({vSceneVertexBuf, graph::ResourceAccess::ReadVertex, {}});
            }
            renderGraph_.AddPass(
                "DepthPrepassPhase2", rhi::QueueType::Graphics, p2DepthUsages,
                [this, pooledDepthView, frameSet0, vPhase2Args, vPhase2Count, width, height,
                 opaqueCount](rhi::CommandList& cl, const graph::RenderGraphPassResources& res) {
                    rhi::RenderPassAttachment depthAtt{};
                    depthAtt.view = pooledDepthView;
                    depthAtt.loadOp = rhi::LoadOp::Load;
                    depthAtt.storeOp = rhi::StoreOp::Store;
                    depthAtt.readOnly = false;

                    rhi::RenderPassDesc rp{};
                    rp.depthStencil = depthAtt;
                    rp.hasDepthStencil = true;
                    rp.renderArea = {0, 0, width, height};
                    rp.debugName = "DepthPrepassPhase2";

                    cl.BeginRenderPass(rp);
                    cl.SetPipeline(useHighEndShading_ ? highEndDepthPipeline_
                                                      : depthPrepassPipeline_);
                    cl.SetBindingSet(0, frameSet0);
                    cl.SetVertexBuffer(0, sceneVertexBuffer_, 0);
                    cl.SetIndexBuffer(sceneIndexBuffer_, 0, rhi::IndexFormat::UInt32);
                    cl.DrawIndexedIndirectCount(
                        res.GetBuffer(vPhase2Args), 0, res.GetBuffer(vPhase2Count), 0, opaqueCount,
                        sizeof(gpu_driven::DrawIndexedIndirectCmd));
                    cl.EndRenderPass();
                });
        }

        // Phase 2 补绘完毕后重建最终 Hi-Z 供下一帧 Phase 1 采样
        std::array<graph::PassResourceUsage, 2> hizFinalUsages{{
            {vSceneDepth, graph::ResourceAccess::ReadSampled, {0, 1, 0, 1}},
            {vCurrHiZ, graph::ResourceAccess::ReadWriteStorage, {0, hizMips, 0, 1}},
        }};
        renderGraph_.AddPass(
            "HiZBuildFinalPass", rhi::QueueType::Graphics, hizFinalUsages,
            [this, pooledDepthView, currHiZIdx, &hizRecordErr](
                rhi::CommandList& cl, const graph::RenderGraphPassResources&) {
                rhi::Result hr =
                    hizPass_.RecordBuild(cl, *descriptorCache_, pooledDepthView, currHiZIdx);
                if (!hr.ok() && hizRecordErr.ok()) hizRecordErr = hr;
            });
    }

    // Pass 1B (可选): TlasBuildUpdatePass (Graphics 队列 —— 首帧或动态 BLAS 帧 Build，静态帧增量 Update)
    if (useRtShadowSource) {
        std::vector<graph::PassResourceUsage> tlasUsages{
            {vSceneTlas, graph::ResourceAccess::WriteAccelerationStructure, {}},
        };
        for (uint32_t vId : vAnimBlasIds) {
            tlasUsages.push_back({vId, graph::ResourceAccess::ReadAccelerationStructure, {}});
        }
        renderGraph_.AddPass(
            "TlasBuildUpdatePass", rhi::QueueType::Graphics, tlasUsages,
            [vSceneTlas, pooledTlasInstBuf, totalInst, tlasUseUpdate](
                rhi::CommandList& cl, const graph::RenderGraphPassResources& res) {
                rhi::AccelerationStructureBuildDesc build{};
                build.dst = res.GetAccelerationStructure(vSceneTlas);
                build.mode = tlasUseUpdate ? rhi::AccelerationStructureBuildMode::Update
                                           : rhi::AccelerationStructureBuildMode::Build;
                build.flags = rhi::AccelerationStructureBuildFlags::PreferFastTrace;
                build.instanceBuffer = pooledTlasInstBuf;
                build.instanceOffset = 0;
                build.instanceCount = totalInst;
                cl.BuildAccelerationStructure(build);
            });
    }

    // M12 Pass (可选): Clustered Forward+ 光源表同步与 16x9x24 3D 视锥分簇剔除
    if (clusteredLightingActive_) {
        if (hasClusterLightUpload) {
            std::array<graph::PassResourceUsage, 1> clUpUsages{{
                {vClusterLightBuf, graph::ResourceAccess::CopyDst, {}},
            }};
            renderGraph_.AddPass(
                "ClusterLightUploadSync", rhi::QueueType::Graphics, clUpUsages,
                [pooledClusterLightUploadBuf, vClusterLightBuf](
                    rhi::CommandList& cl, const graph::RenderGraphPassResources& res) {
                    constexpr uint64_t kClBytes =
                        static_cast<uint64_t>(passes::ClusteredLightPass::kMaxLights) *
                        sizeof(passes::ClusterLightGpu);
                    cl.CopyBuffer(res.GetBuffer(vClusterLightBuf), 0,
                                  pooledClusterLightUploadBuf, 0, kClBytes);
                });
        }

        std::array<graph::PassResourceUsage, 3> clCullUsages{{
            {vClusterLightBuf, graph::ResourceAccess::ReadStorage, {}},
            {vClusterGridBuf, graph::ResourceAccess::WriteStorage, {}},
            {vClusterIndexBuf, graph::ResourceAccess::WriteStorage, {}},
        }};
        renderGraph_.AddPass(
            "ClusterLightCullPass", rhi::QueueType::Compute, clCullUsages,
            [this, pooledClusterCullUbo, &postRecordErr](rhi::CommandList& cl,
                                                         const graph::RenderGraphPassResources&) {
                rhi::Result cr =
                    clusteredLightPass_.RecordCull(cl, *descriptorCache_, pooledClusterCullUbo);
                if (!cr.ok() && postRecordErr.ok()) postRecordErr = cr;
            });
    }

    // M17 Pass (可选): 局部聚光灯/点光源实时阴影（Atlas 透视深度渲染 + RayQuery/PCF 4 通道屏幕掩码解析）
    if (runLocalShadowsThisFrame) {
        if (!useLocalShadowRt) {
            std::vector<graph::PassResourceUsage> lsDepthUsages{
                {vLocalShadowAtlas, graph::ResourceAccess::WriteDepthStencil, {0, 1, 0, 1}},
            };
            if (hasInstanceUpload) {
                lsDepthUsages.push_back({vInstanceBuffer, graph::ResourceAccess::ReadStorage, {}});
            }
            if (gpuSkinningActive_) {
                lsDepthUsages.push_back({vSceneVertexBuf, graph::ResourceAccess::ReadVertex, {}});
            }
            renderGraph_.AddPass(
                "LocalShadowAtlasDepthPass", rhi::QueueType::Graphics, lsDepthUsages,
                [this, pooledLocalShadowUbo, activeLocalShadowCount, localShadowUbo,
                 &postRecordErr](rhi::CommandList& cl, const graph::RenderGraphPassResources&) {
                    rhi::Result lr = localShadowPass_.RecordAtlasDepth(
                        cl, *descriptorCache_, pooledLocalShadowUbo, instanceBuffer_,
                        sceneVertexBuffer_, sceneIndexBuffer_, cpuInstances_,
                        instanceIsTransparent_, activeLocalShadowCount, localShadowUbo);
                    if (!lr.ok() && postRecordErr.ok()) postRecordErr = lr;
                });
        }

        std::vector<graph::PassResourceUsage> lsResolveUsages{
            {vSceneDepth, graph::ResourceAccess::ReadSampled, {0, 1, 0, 1}},
            {vClusterLightBuf, graph::ResourceAccess::ReadStorage, {}},
            {vLocalShadowMask, graph::ResourceAccess::WriteStorage, {0, 1, 0, 1}},
        };
        if (useLocalShadowRt) {
            lsResolveUsages.push_back(
                {vSceneTlas, graph::ResourceAccess::ReadAccelerationStructure, {}});
        } else {
            lsResolveUsages.push_back(
                {vLocalShadowAtlas, graph::ResourceAccess::ReadSampled, {0, 1, 0, 1}});
        }
        renderGraph_.AddPass(
            "LocalShadowResolvePass", rhi::QueueType::Graphics, lsResolveUsages,
            [this, pooledCameraUbo, pooledLocalShadowUbo, pooledDepthView, useLocalShadowRt, width,
             height, &postRecordErr](rhi::CommandList& cl,
                                     const graph::RenderGraphPassResources&) {
                rhi::Result lr = localShadowPass_.RecordResolve(
                    cl, *descriptorCache_, pooledCameraUbo, pooledLocalShadowUbo,
                    clusteredLightPass_.GetLightBuffer(), pooledDepthView, sceneTlas_,
                    useLocalShadowRt, width, height);
                if (!lr.ok() && postRecordErr.ok()) postRecordErr = lr;
            });
    }

    // M12 Pass (可选): 3 级 CSM 级联阴影深度渲染（无光追硬件通用软阴影）
    if (useCsmShadowSource) {
        std::vector<graph::PassResourceUsage> csmDepthUsages{
            {vCsmMaps[0], graph::ResourceAccess::WriteDepthStencil, {0, 1, 0, 1}},
            {vCsmMaps[1], graph::ResourceAccess::WriteDepthStencil, {0, 1, 0, 1}},
            {vCsmMaps[2], graph::ResourceAccess::WriteDepthStencil, {0, 1, 0, 1}},
        };
        if (hasInstanceUpload) {
            csmDepthUsages.push_back({vInstanceBuffer, graph::ResourceAccess::ReadStorage, {}});
        }
        if (gpuSkinningActive_) {
            csmDepthUsages.push_back({vSceneVertexBuf, graph::ResourceAccess::ReadVertex, {}});
        }
        renderGraph_.AddPass(
            "CsmDepthPass", rhi::QueueType::Graphics, csmDepthUsages,
            [this, pooledCsmUbo, &postRecordErr](rhi::CommandList& cl,
                                                 const graph::RenderGraphPassResources&) {
                rhi::Result cr = csmPass_.RecordCascadeDepths(
                    cl, *descriptorCache_, pooledCsmUbo, instanceBuffer_, sceneVertexBuffer_,
                    sceneIndexBuffer_, cpuInstances_, instanceIsTransparent_);
                if (!cr.ok() && postRecordErr.ok()) postRecordErr = cr;
            });
    }

    // M14 Pass (可选): VelocityPass —— 复用 DepthPrepass 只读深度输出逐像素 RG16Float 动态运动矢量
    if (runVelocityThisFrame) {
        std::vector<graph::PassResourceUsage> velUsages{
            {vSceneDepth, graph::ResourceAccess::ReadDepthStencil, {0, 1, 0, 1}},
            {vVelocityTex, graph::ResourceAccess::WriteRenderTarget, {0, 1, 0, 1}},
        };
        if (hasInstanceUpload) {
            velUsages.push_back({vInstanceBuffer, graph::ResourceAccess::ReadStorage, {}});
        }
        if (gpuSkinningActive_) {
            velUsages.push_back({vSceneVertexBuf, graph::ResourceAccess::ReadVertex, {}});
            if (vPrevSceneVertexBuf != 0) {
                velUsages.push_back({vPrevSceneVertexBuf, graph::ResourceAccess::ReadVertex, {}});
            }
        }
        renderGraph_.AddPass(
            "VelocityPass", rhi::QueueType::Graphics, velUsages,
            [this, pooledVelocityUbo, pooledVelocityView, pooledDepthView, width, height,
             &postRecordErr](rhi::CommandList& cl, const graph::RenderGraphPassResources&) {
                const rhi::Handle<rhi::Buffer> prevVb =
                    (gpuSkinningActive_ && prevVertexValid_ && prevSceneVertexBuffer_.IsValid())
                        ? prevSceneVertexBuffer_
                        : sceneVertexBuffer_;
                rhi::Result vr = velocityPass_.RecordVelocityPass(
                    cl, *descriptorCache_, pooledVelocityUbo, instanceBuffer_, sceneVertexBuffer_,
                    prevVb, sceneIndexBuffer_, pooledVelocityView, pooledDepthView, width, height,
                    cpuInstances_, instanceIsTransparent_, gltfLoaded_, kCubeIndexCount);
                if (!vr.ok() && postRecordErr.ok()) postRecordErr = vr;
            });
    }

    // M14 Pass (可选): Froxel 3D 体积雾注入（RayQuery TLAS 或 3 级 CSM 实时光束 + Clustered 聚光/点光 + 时域重投影）与前向积分
    if (runVolFogThisFrame) {
        std::vector<graph::PassResourceUsage> volInjUsages{
            {vPrevVolScatter, graph::ResourceAccess::ReadSampled, {0, 1, 0, 1}},
            {vCurrVolScatter, graph::ResourceAccess::WriteStorage, {0, 1, 0, 1}},
        };
        if (useVolumetricRayQuery) {
            volInjUsages.push_back(
                {vSceneTlas, graph::ResourceAccess::ReadAccelerationStructure, {}});
        } else if (useCsmShadowSource) {
            volInjUsages.push_back({vCsmMaps[0], graph::ResourceAccess::ReadSampled, {0, 1, 0, 1}});
            volInjUsages.push_back({vCsmMaps[1], graph::ResourceAccess::ReadSampled, {0, 1, 0, 1}});
            volInjUsages.push_back({vCsmMaps[2], graph::ResourceAccess::ReadSampled, {0, 1, 0, 1}});
        }
        if (clusteredLightingActive_) {
            volInjUsages.push_back({vClusterLightBuf, graph::ResourceAccess::ReadStorage, {}});
        }
        if (!useVolumetricRayQuery && runLocalShadowsThisFrame && !useLocalShadowRt) {
            volInjUsages.push_back(
                {vLocalShadowAtlas, graph::ResourceAccess::ReadSampled, {0, 1, 0, 1}});
        }
        std::array<rhi::Handle<rhi::TextureView>, 3> csmViews{};
        if (useCsmShadowSource) {
            for (uint32_t c = 0; c < 3u; ++c) csmViews[c] = csmPass_.GetCascadeView(c);
        }
        const rhi::Handle<rhi::Buffer> clBuf =
            clusteredLightingActive_ ? clusteredLightPass_.GetLightBuffer()
                                     : rhi::Handle<rhi::Buffer>{};
        const rhi::Handle<rhi::TextureView> volLocalAtlas =
            (!useVolumetricRayQuery && runLocalShadowsThisFrame && !useLocalShadowRt)
                ? localShadowPass_.GetAtlasView()
                : rhi::Handle<rhi::TextureView>{};
        renderGraph_.AddPass(
            "VolumetricInjectPass", rhi::QueueType::Graphics, volInjUsages,
            [this, pooledCameraUbo, pooledVolFogUbo, pooledCsmUbo, clBuf, prevVolIdx, currVolIdx,
             usePrevVolFog, csmViews, useVolumetricRayQuery, volLocalAtlas, pooledLocalShadowUbo,
             &postRecordErr](rhi::CommandList& cl, const graph::RenderGraphPassResources&) {
                rhi::Result vr = volumetricFogPass_.RecordInject(
                    cl, *descriptorCache_, pooledCameraUbo, pooledVolFogUbo, pooledCsmUbo, clBuf,
                    prevVolIdx, currVolIdx, usePrevVolFog, csmViews, sceneTlas_,
                    useVolumetricRayQuery, volLocalAtlas, pooledLocalShadowUbo);
                if (!vr.ok() && postRecordErr.ok()) postRecordErr = vr;
            });

        std::array<graph::PassResourceUsage, 2> volIntUsages{{
            {vCurrVolScatter, graph::ResourceAccess::ReadSampled, {0, 1, 0, 1}},
            {vIntegratedVol, graph::ResourceAccess::WriteStorage, {0, 1, 0, 1}},
        }};
        renderGraph_.AddPass(
            "VolumetricIntegratePass", rhi::QueueType::Graphics, volIntUsages,
            [this, pooledCameraUbo, pooledVolFogUbo, currVolIdx, &postRecordErr](
                rhi::CommandList& cl, const graph::RenderGraphPassResources&) {
                rhi::Result vr = volumetricFogPass_.RecordIntegrate(
                    cl, *descriptorCache_, pooledCameraUbo, pooledVolFogUbo, currVolIdx);
                if (!vr.ok() && postRecordErr.ok()) postRecordErr = vr;
            });
    }

    // Pass 2: GpuFrustumCull / MeshletPrepareIndirect (Async Compute 队列 —— 与 Graphics 前置通道并行重叠)
    const uint32_t midInst = opaqueCount / 2u;
    uint32_t slice0Clusters = 0u;
    for (uint32_t i = 0; i < midInst && i < instanceMeshletCounts_.size(); ++i) {
        slice0Clusters += instanceMeshletCounts_[i];
    }
    const uint32_t slice1Clusters =
        (totalClusterCount_ >= slice0Clusters) ? (totalClusterCount_ - slice0Clusters) : 0u;

    if (!vertexHiZMode && opaqueCount > 0u) {
        std::vector<graph::PassResourceUsage> cullUsages{
            {vIndirectArgs, graph::ResourceAccess::WriteStorage, {}},
            {vVisibleCount, graph::ResourceAccess::WriteStorage, {}},
        };
        if (hasInstanceUpload) {
            cullUsages.push_back({vInstanceBuffer, graph::ResourceAccess::ReadStorage, {}});
        }
        if (!meshletActive && useVertexHiZCuller) {
            cullUsages.push_back({vOccludedList, graph::ResourceAccess::ReadWriteStorage, {}});
            if (useGpuStats) {
                cullUsages.push_back({vGpuStats, graph::ResourceAccess::ReadWriteStorage, {}});
            }
        }
        renderGraph_.AddPass(
            meshletActive ? "MeshletPrepareIndirect" : "GpuFrustumCull", rhi::QueueType::Compute,
            cullUsages,
            [this, vIndirectArgs, vVisibleCount, vOccludedList, vGpuStats, pooledFrustumUbo,
             pooledHiZCullUbo1, frustum, meshletActive, meshletIndirectActive, useVertexHiZCuller,
             useGpuStats, midInst, opaqueCount, slice0Clusters, slice1Clusters, &cullRecordErr](
                rhi::CommandList& cl, const graph::RenderGraphPassResources& res) {
                if (meshletActive) {
                    cl.ClearBuffer(res.GetBuffer(vVisibleCount), 0, 4, 0u);
                    if (meshletIndirectActive) {
                        cullRecordErr = meshletPass_.RecordPrepareIndirectPass(
                            cl, *descriptorCache_, pooledFrustumUbo, instanceBuffer_,
                            res.GetBuffer(vIndirectArgs), 0u, midInst, midInst,
                            opaqueCount - midInst, opaqueCount, slice0Clusters, slice1Clusters,
                            totalClusterCount_);
                    }
                } else if (useVertexHiZCuller) {
                    gpu_driven::GpuHiZCullPassDesc hd{};
                    hd.cullUboBuffer = pooledHiZCullUbo1;
                    hd.instanceDataBuffer = instanceBuffer_;
                    hd.drawArgsOutputBuffer = res.GetBuffer(vIndirectArgs);
                    hd.drawCountBuffer = res.GetBuffer(vVisibleCount);
                    hd.occludedListBuffer = res.GetBuffer(vOccludedList);
                    hd.statsBuffer = useGpuStats ? res.GetBuffer(vGpuStats) : gpuStatsBuffer_;
                    hd.hizTextureView = hizPass_.GetFallbackView();
                    hd.hizClampSampler = hizPass_.GetClampSampler();
                    hd.dispatchItemCount = opaqueCount;
                    hd.clearDrawCount = true;
                    hd.clearOccludedCount = true;
                    hd.clearStats = false;
                    cullRecordErr = culler_.RecordHiZCullPass(cl, *descriptorCache_, hd);
                } else {
                    gpu_driven::GpuCullDispatchDesc cd{};
                    cd.instanceDataBuffer = instanceBuffer_;
                    cd.drawArgsOutputBuffer = res.GetBuffer(vIndirectArgs);
                    cd.drawCountBuffer = res.GetBuffer(vVisibleCount);
                    cd.maxDrawCount = opaqueCount;
                    cullRecordErr = culler_.RecordCullPass(cl, cd, frustum, false);
                }
            });
    }

    // Pass 2B (可选): RayQueryShadowPass 或 CsmShadowResolvePass —— 输出屏幕空间阴影/AO 掩码
    if (useRtShadowSource) {
        std::array<graph::PassResourceUsage, 3> rtShadowUsages{{
            {vSceneDepth, graph::ResourceAccess::ReadSampled, {0, 1, 0, 1}},
            {vSceneTlas, graph::ResourceAccess::ReadAccelerationStructure, {}},
            {vShadowAoMask, graph::ResourceAccess::WriteStorage, {0, 1, 0, 1}},
        }};
        renderGraph_.AddPass(
            "RayQueryShadowPass", rhi::QueueType::Graphics, rtShadowUsages,
            [this, rtShadowSet, width, height](rhi::CommandList& cl,
                                               const graph::RenderGraphPassResources&) {
                cl.SetPipeline(rtShadowPipeline_);
                cl.SetBindingSet(0, rtShadowSet);
                cl.Dispatch((width + 7u) / 8u, (height + 7u) / 8u, 1u);
            });

        // Pass 2C (方向一软阴影双边降噪): 3x3 深度感知空间双边滤波平滑 4-tap 半影
        if (softShadowsActive_) {
            std::array<graph::PassResourceUsage, 3> denoiseUsages{{
                {vShadowAoMask, graph::ResourceAccess::ReadSampled, {0, 1, 0, 1}},
                {vSceneDepth, graph::ResourceAccess::ReadSampled, {0, 1, 0, 1}},
                {vDenoisedShadowAo, graph::ResourceAccess::WriteStorage, {0, 1, 0, 1}},
            }};
            renderGraph_.AddPass(
                "ShadowDenoisePass", rhi::QueueType::Graphics, denoiseUsages,
                [this, pooledShadowAoView, pooledDepthView, pooledDenoisedShadowView, width,
                 height, &postRecordErr](rhi::CommandList& cl,
                                         const graph::RenderGraphPassResources&) {
                    rhi::Result pr = postPass_.RecordShadowDenoise(
                        cl, *descriptorCache_, pooledShadowAoView, pooledDepthView,
                        pooledDenoisedShadowView, width, height);
                    if (!pr.ok() && postRecordErr.ok()) postRecordErr = pr;
                });
        }
    } else if (useCsmShadowSource) {
        std::array<graph::PassResourceUsage, 5> csmResUsages{{
            {vSceneDepth, graph::ResourceAccess::ReadSampled, {0, 1, 0, 1}},
            {vCsmMaps[0], graph::ResourceAccess::ReadSampled, {0, 1, 0, 1}},
            {vCsmMaps[1], graph::ResourceAccess::ReadSampled, {0, 1, 0, 1}},
            {vCsmMaps[2], graph::ResourceAccess::ReadSampled, {0, 1, 0, 1}},
            {vShadowAoMask, graph::ResourceAccess::WriteStorage, {0, 1, 0, 1}},
        }};
        renderGraph_.AddPass(
            "CsmShadowResolvePass", rhi::QueueType::Graphics, csmResUsages,
            [this, pooledCameraUbo, pooledCsmUbo, pooledDepthView, pooledShadowAoView, width,
             height, &postRecordErr](rhi::CommandList& cl,
                                     const graph::RenderGraphPassResources&) {
                rhi::Result cr = csmPass_.RecordResolve(
                    cl, *descriptorCache_, pooledCameraUbo, pooledCsmUbo, pooledDepthView,
                    pooledShadowAoView, width, height);
                if (!cr.ok() && postRecordErr.ok()) postRecordErr = cr;
            });
    }

    // Pass 2D (M10 GTAO): 屏幕空间地平线环境光遮蔽 + 3x3 深度感知双边模糊并与 ShadowAO 合成
    if (gtaoActive_) {
        std::array<graph::PassResourceUsage, 2> gtaoUsages{{
            {vSceneDepth, graph::ResourceAccess::ReadSampled, {0, 1, 0, 1}},
            {vRawGtao, graph::ResourceAccess::WriteStorage, {0, 1, 0, 1}},
        }};
        renderGraph_.AddPass(
            "GtaoPass", rhi::QueueType::Graphics, gtaoUsages,
            [this, pooledCameraUbo, pooledDepthView, pooledRawGtaoView, width, height,
             &postRecordErr](rhi::CommandList& cl, const graph::RenderGraphPassResources&) {
                rhi::Result gr = gtaoPass_.RecordGtao(
                    cl, *descriptorCache_, pooledCameraUbo, pooledDepthView, pooledRawGtaoView,
                    width, height, config_.gtaoRadius, config_.gtaoIntensity, 0.04f);
                if (!gr.ok() && postRecordErr.ok()) postRecordErr = gr;
            });

        std::vector<graph::PassResourceUsage> blurUsages{
            {vRawGtao, graph::ResourceAccess::ReadSampled, {0, 1, 0, 1}},
            {vSceneDepth, graph::ResourceAccess::ReadSampled, {0, 1, 0, 1}},
            {vCombinedShadowAo, graph::ResourceAccess::WriteStorage, {0, 1, 0, 1}},
        };
        if (hasDynamicShadows) {
            const uint32_t baseShadowRes =
                (useRtShadowSource && softShadowsActive_) ? vDenoisedShadowAo : vShadowAoMask;
            blurUsages.push_back(
                {baseShadowRes, graph::ResourceAccess::ReadSampled, {0, 1, 0, 1}});
        }
        const rhi::Handle<rhi::TextureView> baseShadowView =
            hasDynamicShadows
                ? ((useRtShadowSource && softShadowsActive_) ? pooledDenoisedShadowView
                                                             : pooledShadowAoView)
                : defaultShadowAoView_;
        renderGraph_.AddPass(
            "GtaoBlurCompositePass", rhi::QueueType::Graphics, blurUsages,
            [this, pooledRawGtaoView, baseShadowView, pooledDepthView, pooledCombinedShadowView,
             width, height, hasDynamicShadows, &postRecordErr](
                rhi::CommandList& cl, const graph::RenderGraphPassResources&) {
                rhi::Result br = gtaoPass_.RecordBlurAndComposite(
                    cl, *descriptorCache_, pooledRawGtaoView, baseShadowView, pooledDepthView,
                    pooledCombinedShadowView, width, height, config_.gtaoStrength,
                    hasDynamicShadows);
                if (!br.ok() && postRecordErr.ok()) postRecordErr = br;
            });
    }

    // 可选诊断死通道：仅写未被任何外部目标引用的瞬态纹理，验证真实管线中的 Dead-Pass 自动剔除
    if (config_.enableCulledDiagnosticPass) {
        rhi::TextureDesc diagDesc{};
        diagDesc.type = rhi::TextureType::Texture2D;
        diagDesc.format = rhi::Format::RGBA8Unorm;
        diagDesc.extent = {width, height, 1};
        diagDesc.usage = rhi::TextureUsage::ColorAttachment;
        diagDesc.debugName = "UnusedDiagHeatmap";
        const uint32_t vUnusedDiag = renderGraph_.CreateTransientTexture(diagDesc);
        std::array<graph::PassResourceUsage, 2> diagUsages{{
            {vSceneDepth, graph::ResourceAccess::ReadDepthStencil, {0, 1, 0, 1}},
            {vUnusedDiag, graph::ResourceAccess::WriteRenderTarget, {0, 1, 0, 1}},
        }};
        renderGraph_.AddPass("UnusedDiagnosticHeatmap", rhi::QueueType::Graphics, diagUsages,
                             [](rhi::CommandList&, const graph::RenderGraphPassResources&) {});
    }

    // Pass 3: OpaqueScenePass (Graphics 队列，汇合 DepthPrepass、Hi-Z、阴影/GTAO、Clustered 光源与剔除结果)
    std::vector<graph::PassResourceUsage> opaqueUsages{
        {vSceneDepth, graph::ResourceAccess::ReadDepthStencil, {0, 1, 0, 1}},
        {vSceneHdr, graph::ResourceAccess::WriteRenderTarget, {0, 1, 0, 1}},
    };
    if (useSurfaceMrt_) {
        opaqueUsages.push_back(
            {vSsrSurface, graph::ResourceAccess::WriteRenderTarget, {0, 1, 0, 1}});
    }
    if (opaqueCount > 0u) {
        opaqueUsages.push_back({vIndirectArgs, graph::ResourceAccess::ReadIndirectArgs, {}});
    }
    if (gpuSkinningActive_) {
        opaqueUsages.push_back(
            {vSceneVertexBuf,
             meshletActive ? graph::ResourceAccess::ReadStorage : graph::ResourceAccess::ReadVertex,
             {}});
    }
    if (hasInstanceUpload) {
        opaqueUsages.push_back({vInstanceBuffer, graph::ResourceAccess::ReadStorage, {}});
    }
    if (hasPointLightUpload) {
        opaqueUsages.push_back({vPointLightBuffer, graph::ResourceAccess::ReadStorage, {}});
    }
    if (clusteredLightingActive_) {
        opaqueUsages.push_back({vClusterLightBuf, graph::ResourceAccess::ReadStorage, {}});
        opaqueUsages.push_back({vClusterGridBuf, graph::ResourceAccess::ReadStorage, {}});
        opaqueUsages.push_back({vClusterIndexBuf, graph::ResourceAccess::ReadStorage, {}});
    }
    if (runLocalShadowsThisFrame) {
        opaqueUsages.push_back(
            {vLocalShadowMask, graph::ResourceAccess::ReadSampled, {0, 1, 0, 1}});
    }
    if (meshletActive && hizOcclusionActive_) {
        opaqueUsages.push_back({vClusterVis, graph::ResourceAccess::ReadStorage, {}});
    }
    if (vertexHiZMode && useIndirectCount) {
        opaqueUsages.push_back({vVisibleCount, graph::ResourceAccess::ReadIndirectArgs, {}});
    }
    if (vertexHiZMode && runTwoPhase) {
        opaqueUsages.push_back({vPhase2Args, graph::ResourceAccess::ReadIndirectArgs, {}});
        opaqueUsages.push_back({vPhase2Count, graph::ResourceAccess::ReadIndirectArgs, {}});
    }
    if (gtaoActive_) {
        opaqueUsages.push_back(
            {vCombinedShadowAo, graph::ResourceAccess::ReadSampled, {0, 1, 0, 1}});
    } else if (hasDynamicShadows) {
        const uint32_t activeShadowRes =
            (useRtShadowSource && softShadowsActive_) ? vDenoisedShadowAo : vShadowAoMask;
        opaqueUsages.push_back(
            {activeShadowRes, graph::ResourceAccess::ReadSampled, {0, 1, 0, 1}});
    }

    std::array<rhi::Handle<rhi::CommandList>, 2> trackedSecondaries{};
    rhi::Result secRecordErr = rhi::Result::Success();

    renderGraph_.AddPass(
        "OpaqueScenePass", rhi::QueueType::Graphics, opaqueUsages,
        [this, &slot, vSceneDepth, vIndirectArgs, vVisibleCount, vPhase2Args, vPhase2Count,
         pooledDepthView, pooledHdrView, pooledSurfaceView, frameSet0, shadingSet1, frustum,
         meshletActive, vertexHiZMode, useIndirectCount, runTwoPhase, width, height, opaqueCount,
         midInst, slice0Clusters, slice1Clusters, &trackedSecondaries,
         &secRecordErr](rhi::CommandList& cl, const graph::RenderGraphPassResources& res) {
            rhi::RenderPassAttachment colorAtt{};
            colorAtt.view = pooledHdrView;
            colorAtt.loadOp = rhi::LoadOp::Clear;
            colorAtt.storeOp = rhi::StoreOp::Store;
            colorAtt.clear.kind = rhi::ClearValue::Kind::Color;
            colorAtt.clear.color = {0.04f, 0.07f, 0.14f, 1.0f};
            std::vector<rhi::RenderPassAttachment> colors{colorAtt};
            if (useSurfaceMrt_ && pooledSurfaceView.IsValid()) {
                rhi::RenderPassAttachment surfAtt{};
                surfAtt.view = pooledSurfaceView;
                surfAtt.loadOp = rhi::LoadOp::Clear;
                surfAtt.storeOp = rhi::StoreOp::Store;
                surfAtt.clear.kind = rhi::ClearValue::Kind::Color;
                surfAtt.clear.color = {0.0f, 0.0f, 1.0f, 0.0f};
                colors.push_back(surfAtt);
            }

            rhi::RenderPassAttachment depthAtt{};
            depthAtt.view =
                pooledDepthView.IsValid() ? pooledDepthView : res.GetTextureView(vSceneDepth);
            depthAtt.loadOp = rhi::LoadOp::Load;
            depthAtt.storeOp = rhi::StoreOp::Store;
            depthAtt.readOnly = true;

            rhi::RenderPassDesc rp{};
            rp.colorAttachments = colors;
            rp.depthStencil = depthAtt;
            rp.hasDepthStencil = true;
            rp.renderArea = {0, 0, width, height};
            rp.debugName = "OpaqueScenePass";

            const rhi::Handle<rhi::Buffer> indirectArgsBuf =
                (opaqueCount > 0u) ? res.GetBuffer(vIndirectArgs) : rhi::Handle<rhi::Buffer>{};
            const rhi::Handle<rhi::BindlessHeap> rgHeap = res.GetBindlessHeap();

            auto recordSlice = [&](rhi::CommandList& drawCl, uint32_t firstIdx, uint32_t count,
                                   uint32_t firstCluster, uint32_t clusterCount,
                                   uint64_t meshIndirectSlotIdx) {
                if (meshletActive) {
                    if (clusterCount == 0) return;
                    if (hizOcclusionActive_) {
                        const uint32_t opaqueFlags =
                            passes::MeshletPass::kFlagUsePrecomputedVis |
                            (gpuSkinningActive_ ? passes::MeshletPass::kFlagDisableCone : 0u);
                        meshletPass_.RecordOpaqueSliceWithFlags(
                            drawCl, frameSet0, shadingSet1, rgHeap, firstCluster, clusterCount,
                            opaqueFlags, indirectArgsBuf, meshIndirectSlotIdx * 16ull);
                    } else {
                        meshletPass_.RecordOpaqueSlice(drawCl, frameSet0, shadingSet1, rgHeap,
                                                       firstCluster, clusterCount, indirectArgsBuf,
                                                       meshIndirectSlotIdx * 16ull,
                                                       gpuSkinningActive_);
                    }
                    return;
                }
                if (count == 0) return;

                drawCl.SetPipeline(useHighEndShading_ ? highEndOpaquePipeline_
                                                      : opaqueScenePipeline_);
                drawCl.SetBindingSet(0, frameSet0);
                drawCl.SetBindingSet(1, shadingSet1);
                if (useHighEndShading_ && bindlessActive_ && rgHeap.IsValid()) {
                    drawCl.SetBindlessHeap(2, 0, rgHeap);
                }
                drawCl.SetVertexBuffer(0, sceneVertexBuffer_, 0);
                drawCl.SetIndexBuffer(sceneIndexBuffer_, 0, rhi::IndexFormat::UInt32);
                if (vertexHiZMode && useIndirectCount) {
                    drawCl.DrawIndexedIndirectCount(
                        indirectArgsBuf, 0, res.GetBuffer(vVisibleCount), 0, opaqueCount,
                        sizeof(gpu_driven::DrawIndexedIndirectCmd));
                    if (runTwoPhase) {
                        drawCl.DrawIndexedIndirectCount(
                            res.GetBuffer(vPhase2Args), 0, res.GetBuffer(vPhase2Count), 0,
                            opaqueCount, sizeof(gpu_driven::DrawIndexedIndirectCmd));
                    }
                } else if (culler_.IsGpuDrivenActive()) {
                    const uint64_t byteOff =
                        static_cast<uint64_t>(firstIdx) *
                        sizeof(gpu_driven::DrawIndexedIndirectCmd);
                    drawCl.DrawIndexedIndirect(indirectArgsBuf, byteOff, count,
                                               sizeof(gpu_driven::DrawIndexedIndirectCmd));
                } else {
                    for (uint32_t i = firstIdx; i < firstIdx + count; ++i) {
                        const auto& inst = cpuInstances_[i];
                        if (!gpu_driven::IndirectDrawDispatcher::TestSphereFrustumCpu(inst,
                                                                                      frustum)) {
                            continue;
                        }
                        drawCl.DrawIndexed(inst.indexCount, 1, inst.firstIndex, inst.vertexOffset,
                                           inst.firstInstance);
                    }
                }
            };

            cl.BeginRenderPass(rp);
            if (opaqueCount > 0u) {
                if (!useIndirectCount && config_.useSecondaryInOpaquePass &&
                    slot.secondaryContexts.size() >= 2 && opaqueCount >= 2u) {
                    std::vector<rhi::Format> inhColors{hdrFormat_};
                    if (useSurfaceMrt_) {
                        inhColors.push_back(rhi::Format::RGBA16Float);
                    }
                    rhi::RenderPassInheritanceDesc inh{};
                    inh.colorFormats = inhColors;
                    inh.depthStencilFormat = depthFormat_;
                    inh.sampleCount = 1;
                    inh.depthReadOnly = true;
                    inh.renderArea = {0, 0, width, height};

                    const uint32_t ranges[2][2] = {{0u, midInst}, {midInst, opaqueCount - midInst}};
                    const uint32_t clusterRanges[2][2] = {{0u, slice0Clusters},
                                                          {slice0Clusters, slice1Clusters}};
                    std::array<rhi::CommandList*, 2> secPtrs{nullptr, nullptr};
                    std::array<rhi::Result, 2> secRes{rhi::Result::Success(),
                                                      rhi::Result::Success()};

                    std::thread t0([&, this]() {
                        rhi::Result ar = slot.secondaryContexts[0]->AcquireSecondaryCommandList(
                            inh, trackedSecondaries[0]);
                        if (!ar.ok()) {
                            secRes[0] = ar;
                            return;
                        }
                        secPtrs[0] = device_.GetCommandList(trackedSecondaries[0]);
                        secRes[0] = secPtrs[0]->Begin();
                        if (!secRes[0].ok()) return;
                        recordSlice(*secPtrs[0], ranges[0][0], ranges[0][1], clusterRanges[0][0],
                                    clusterRanges[0][1], 0ull);
                        secRes[0] = secPtrs[0]->End();
                    });
                    std::thread t1([&, this]() {
                        rhi::Result ar = slot.secondaryContexts[1]->AcquireSecondaryCommandList(
                            inh, trackedSecondaries[1]);
                        if (!ar.ok()) {
                            secRes[1] = ar;
                            return;
                        }
                        secPtrs[1] = device_.GetCommandList(trackedSecondaries[1]);
                        secRes[1] = secPtrs[1]->Begin();
                        if (!secRes[1].ok()) return;
                        recordSlice(*secPtrs[1], ranges[1][0], ranges[1][1], clusterRanges[1][0],
                                    clusterRanges[1][1], 1ull);
                        secRes[1] = secPtrs[1]->End();
                    });
                    t0.join();
                    t1.join();

                    if (!secRes[0].ok()) {
                        secRecordErr = secRes[0];
                    } else if (!secRes[1].ok()) {
                        secRecordErr = secRes[1];
                    } else {
                        cl.ExecuteSecondary(secPtrs);
                    }
                } else {
                    recordSlice(cl, 0u, opaqueCount, 0u, totalClusterCount_, 2ull);
                }
            }

            // glTF 完整材质：单面 AlphaMask 与双面 OPAQUE/AlphaMask 图元（共享同帧深度缓冲与光追阴影）
            auto drawSpecialOpaqueList = [&](const std::vector<uint32_t>& list, bool doubleSided) {
                if (list.empty()) return;
                cl.SetPipeline(useHighEndShading_
                                   ? (doubleSided ? highEndOpaqueDoubleSidedPipeline_
                                                  : highEndOpaquePipeline_)
                                   : opaqueScenePipeline_);
                cl.SetBindingSet(0, frameSet0);
                cl.SetBindingSet(1, shadingSet1);
                if (useHighEndShading_ && bindlessActive_ && rgHeap.IsValid()) {
                    cl.SetBindlessHeap(2, 0, rgHeap);
                }
                cl.SetVertexBuffer(0, sceneVertexBuffer_, 0);
                cl.SetIndexBuffer(sceneIndexBuffer_, 0, rhi::IndexFormat::UInt32);
                for (uint32_t idx : list) {
                    const auto& inst = cpuInstances_[idx];
                    cl.DrawIndexed(inst.indexCount, 1, inst.firstIndex, inst.vertexOffset,
                                   inst.firstInstance);
                }
            };
            drawSpecialOpaqueList(alphaMaskSingleIndices_, false);
            drawSpecialOpaqueList(doubleSidedOpaqueIndices_, true);
            drawSpecialOpaqueList(alphaMaskDoubleIndices_, true);
            cl.EndRenderPass();
        });

    // Pass 3A (可选): SkyboxPass —— 全屏远平面 z=1.0 只读深度 Early-Z 背景天空盒渲染
    if (skyboxActive_) {
        std::array<graph::PassResourceUsage, 2> skyUsages{{
            {vSceneDepth, graph::ResourceAccess::ReadDepthStencil, {0, 1, 0, 1}},
            {vSceneHdr, graph::ResourceAccess::WriteRenderTarget, {0, 1, 0, 1}},
        }};
        const bool useSkyEnvTex = iblBaker_.IsSupported() && iblBaker_.GetSkyEnvView().IsValid();
        const rhi::Handle<rhi::TextureView> skyEnvView =
            useSkyEnvTex ? iblBaker_.GetSkyEnvView() : albedoView_;
        const rhi::Handle<rhi::Sampler> skySampler =
            useSkyEnvTex ? iblBaker_.GetEnvSampler() : linearSampler_;
        renderGraph_.AddPass(
            "SkyboxPass", rhi::QueueType::Graphics, skyUsages,
            [this, vSceneDepth, pooledHdrView, pooledDepthView, pooledCameraUbo, skyEnvView,
             skySampler, useSkyEnvTex, width, height,
             &skyboxRecordErr](rhi::CommandList& cl, const graph::RenderGraphPassResources& res) {
                rhi::RenderPassAttachment colorAtt{};
                colorAtt.view = pooledHdrView;
                colorAtt.loadOp = rhi::LoadOp::Load;
                colorAtt.storeOp = rhi::StoreOp::Store;
                std::array<rhi::RenderPassAttachment, 1> colors{colorAtt};

                rhi::RenderPassAttachment depthAtt{};
                depthAtt.view =
                    pooledDepthView.IsValid() ? pooledDepthView : res.GetTextureView(vSceneDepth);
                depthAtt.loadOp = rhi::LoadOp::Load;
                depthAtt.storeOp = rhi::StoreOp::Store;
                depthAtt.readOnly = true;

                rhi::RenderPassDesc rp{};
                rp.colorAttachments = colors;
                rp.depthStencil = depthAtt;
                rp.hasDepthStencil = true;
                rp.renderArea = {0, 0, width, height};
                rp.debugName = "SkyboxPass";

                cl.BeginRenderPass(rp);
                rhi::Result sr = skyboxPass_.Record(cl, *descriptorCache_, pooledCameraUbo,
                                                    skyEnvView, skySampler, useSkyEnvTex,
                                                    config_.skyboxExposure, 2.6f);
                if (!sr.ok() && skyboxRecordErr.ok()) skyboxRecordErr = sr;
                cl.EndRenderPass();
            });
    }

    // Pass 3A-1 (M12 Hi-Z SSR): 层级深度光线步进屏幕空间反射 + 粗糙度感知 3x3 双边合成
    if (runSsrThisFrame) {
        std::vector<graph::PassResourceUsage> ssrTraceUsages{
            {vSceneHdr, graph::ResourceAccess::ReadSampled, {0, 1, 0, 1}},
            {vSceneDepth, graph::ResourceAccess::ReadSampled, {0, 1, 0, 1}},
            {vSsrSurface, graph::ResourceAccess::ReadSampled, {0, 1, 0, 1}},
            {vSsrRaw, graph::ResourceAccess::WriteStorage, {0, 1, 0, 1}},
        };
        if (hizOcclusionActive_) {
            ssrTraceUsages.push_back(
                {vCurrHiZ, graph::ResourceAccess::ReadSampled, {0, hizMips, 0, 1}});
        }
        if (useRtReflThisFrame) {
            ssrTraceUsages.push_back(
                {vSceneTlas, graph::ResourceAccess::ReadAccelerationStructure, {}});
            if (gpuSkinningActive_) {
                ssrTraceUsages.push_back({vSceneVertexBuf, graph::ResourceAccess::ReadStorage, {}});
            }
            if (hasInstanceUpload) {
                ssrTraceUsages.push_back({vInstanceBuffer, graph::ResourceAccess::ReadStorage, {}});
            }
        }
        const rhi::Handle<rhi::TextureView> ssrHiZView =
            hizOcclusionActive_ ? hizPass_.GetPyramidSampledView(currHiZIdx)
                                : hizPass_.GetFallbackView();
        const uint32_t ssrHiZMaxMip =
            (hizOcclusionActive_ && hizMips > 1u) ? (hizMips - 1u) : 0u;
        passes::SsrRtTraceInputs ssrRtIn{};
        ssrRtIn.sceneTlas = sceneTlas_;
        ssrRtIn.instanceBuffer = instanceBuffer_;
        ssrRtIn.materialBuffer = pbrMaterialBuffer_;
        ssrRtIn.vertexBuffer = sceneVertexBuffer_;
        ssrRtIn.indexBuffer = sceneIndexBuffer_;
        ssrRtIn.hasSkyEnv = iblBaker_.GetSkyEnvView().IsValid();
        ssrRtIn.skyEnvView = ssrRtIn.hasSkyEnv ? iblBaker_.GetSkyEnvView() : albedoView_;
        ssrRtIn.enableRtFallback = useRtReflThisFrame;
        ssrRtIn.debugRtSourceMode = wantRtReflDebug;
        ssrRtIn.framePhase = static_cast<float>(frameIndex % 64ull);
        renderGraph_.AddPass(
            useRtReflThisFrame ? "SsrRtTracePass" : "SsrTracePass", rhi::QueueType::Graphics,
            ssrTraceUsages,
            [this, pooledCameraUbo, pooledHdrView, pooledDepthView, ssrHiZView, pooledSurfaceView,
             pooledSsrRawView, width, height, ssrHiZMaxMip, ssrRtIn, &postRecordErr](
                rhi::CommandList& cl, const graph::RenderGraphPassResources&) {
                rhi::Result sr = ssrPass_.RecordTrace(
                    cl, *descriptorCache_, pooledCameraUbo, pooledHdrView, pooledDepthView,
                    ssrHiZView, pooledSurfaceView, pooledSsrRawView, width, height,
                    config_.ssrMaxDistance, config_.ssrMaxRoughness, config_.ssrThickness,
                    ssrHiZMaxMip, &ssrRtIn);
                if (!sr.ok() && postRecordErr.ok()) postRecordErr = sr;
            });

        if (runSsrSvgfThisFrame) {
            std::vector<graph::PassResourceUsage> ssrSvgfUsages{
                {vSsrRaw, graph::ResourceAccess::ReadSampled, {0, 1, 0, 1}},
                {vSceneDepth, graph::ResourceAccess::ReadSampled, {0, 1, 0, 1}},
                {vSsrSurface, graph::ResourceAccess::ReadSampled, {0, 1, 0, 1}},
                {vCurrSsrSvgf, graph::ResourceAccess::WriteStorage, {0, 1, 0, 1}},
                {vCurrSsrMoments, graph::ResourceAccess::WriteStorage, {0, 1, 0, 1}},
            };
            if (usePrevSsrSvgf) {
                ssrSvgfUsages.push_back(
                    {vPrevSsrSvgf, graph::ResourceAccess::ReadSampled, {0, 1, 0, 1}});
                ssrSvgfUsages.push_back(
                    {vPrevSsrMoments, graph::ResourceAccess::ReadSampled, {0, 1, 0, 1}});
            }
            if (runVelocityThisFrame) {
                ssrSvgfUsages.push_back(
                    {vVelocityTex, graph::ResourceAccess::ReadSampled, {0, 1, 0, 1}});
            }
            renderGraph_.AddPass(
                "SsrSvgfPass", rhi::QueueType::Graphics, ssrSvgfUsages,
                [this, pooledCameraUbo, pooledSsrRawView, pooledDepthView, pooledSurfaceView,
                 pooledVelocityView, prevSsrSvgfIdx, currSsrSvgfIdx, usePrevSsrSvgf,
                 &postRecordErr](rhi::CommandList& cl, const graph::RenderGraphPassResources&) {
                    rhi::Result sr = ssrPass_.RecordSvgfDenoise(
                        cl, *descriptorCache_, pooledCameraUbo, pooledSsrRawView, pooledDepthView,
                        pooledSurfaceView, pooledVelocityView, postPass_.GetFallbackBlackView(),
                        prevSsrSvgfIdx, currSsrSvgfIdx, usePrevSsrSvgf, 0.84f);
                    if (!sr.ok() && postRecordErr.ok()) postRecordErr = sr;
                });
        }

        const uint32_t vSsrCompInput = runSsrSvgfThisFrame ? vCurrSsrSvgf : vSsrRaw;
        const rhi::Handle<rhi::TextureView> ssrCompInputView =
            runSsrSvgfThisFrame ? ssrPass_.GetSvgfHistoryView(currSsrSvgfIdx) : pooledSsrRawView;
        std::array<graph::PassResourceUsage, 5> ssrCompUsages{{
            {vSceneHdr, graph::ResourceAccess::ReadSampled, {0, 1, 0, 1}},
            {vSsrCompInput, graph::ResourceAccess::ReadSampled, {0, 1, 0, 1}},
            {vSsrSurface, graph::ResourceAccess::ReadSampled, {0, 1, 0, 1}},
            {vSceneDepth, graph::ResourceAccess::ReadSampled, {0, 1, 0, 1}},
            {vHdrSsr, graph::ResourceAccess::WriteStorage, {0, 1, 0, 1}},
        }};
        const bool debugSsrOnly = (currentDebugView_ == DebugViewMode::Ssr || wantRtReflDebug);
        renderGraph_.AddPass(
            "SsrCompositePass", rhi::QueueType::Graphics, ssrCompUsages,
            [this, pooledCameraUbo, pooledHdrView, ssrCompInputView, pooledSurfaceView,
             pooledDepthView, pooledHdrSsrView, width, height, debugSsrOnly, &postRecordErr](
                rhi::CommandList& cl, const graph::RenderGraphPassResources&) {
                rhi::Result sr = ssrPass_.RecordComposite(
                    cl, *descriptorCache_, pooledCameraUbo, pooledHdrView, ssrCompInputView,
                    pooledSurfaceView, pooledDepthView, pooledHdrSsrView, width, height,
                    config_.ssrIntensity, debugSsrOnly);
                if (!sr.ok() && postRecordErr.ok()) postRecordErr = sr;
            });
    }

    const uint32_t vPreGiHdr = runSsrThisFrame ? vHdrSsr : vSceneHdr;

    // Pass 3A-1.5 (M15 实时动态全局光照): 半分辨率 SSGI/RayQuery 漫反射反弹 -> 5x5 时空双边降噪 -> 全分辨率合成
    if (runGiThisFrame) {
        std::vector<graph::PassResourceUsage> giTraceUsages{
            {vPreGiHdr, graph::ResourceAccess::ReadSampled, {0, 1, 0, 1}},
            {vSceneDepth, graph::ResourceAccess::ReadSampled, {0, 1, 0, 1}},
            {vSsrSurface, graph::ResourceAccess::ReadSampled, {0, 1, 0, 1}},
            {vRawGi, graph::ResourceAccess::WriteStorage, {0, 1, 0, 1}},
        };
        if (useGiRayQuery) {
            giTraceUsages.push_back(
                {vSceneTlas, graph::ResourceAccess::ReadAccelerationStructure, {}});
        }
        const float giPhase = static_cast<float>(frameIndex % 64ull);
        renderGraph_.AddPass(
            "GiTracePass", rhi::QueueType::Graphics, giTraceUsages,
            [this, pooledCameraUbo, preGiHdrView, pooledDepthView, pooledSurfaceView, useGiRayQuery,
             giPhase, &postRecordErr](rhi::CommandList& cl,
                                      const graph::RenderGraphPassResources&) {
                rhi::Result gr = giPass_.RecordTrace(
                    cl, *descriptorCache_, pooledCameraUbo, preGiHdrView, pooledDepthView,
                    pooledSurfaceView, sceneTlas_, useGiRayQuery, config_.giMaxDistance,
                    config_.giThickness, giPhase, 0.18f);
                if (!gr.ok() && postRecordErr.ok()) postRecordErr = gr;
            });

        std::vector<graph::PassResourceUsage> giDenoiseUsages{
            {vRawGi, graph::ResourceAccess::ReadSampled, {0, 1, 0, 1}},
            {vSceneDepth, graph::ResourceAccess::ReadSampled, {0, 1, 0, 1}},
            {vSsrSurface, graph::ResourceAccess::ReadSampled, {0, 1, 0, 1}},
            {vCurrGi, graph::ResourceAccess::WriteStorage, {0, 1, 0, 1}},
            {vCurrGiMoments, graph::ResourceAccess::WriteStorage, {0, 1, 0, 1}},
        };
        if (usePrevGi) {
            giDenoiseUsages.push_back({vPrevGi, graph::ResourceAccess::ReadSampled, {0, 1, 0, 1}});
            giDenoiseUsages.push_back(
                {vPrevGiMoments, graph::ResourceAccess::ReadSampled, {0, 1, 0, 1}});
        }
        if (runVelocityThisFrame) {
            giDenoiseUsages.push_back(
                {vVelocityTex, graph::ResourceAccess::ReadSampled, {0, 1, 0, 1}});
        }
        renderGraph_.AddPass(
            "GiDenoisePass", rhi::QueueType::Graphics, giDenoiseUsages,
            [this, pooledCameraUbo, pooledDepthView, pooledSurfaceView, pooledVelocityView,
             prevGiIdx, currGiIdx, usePrevGi, &postRecordErr](
                rhi::CommandList& cl, const graph::RenderGraphPassResources&) {
                rhi::Result gr = giPass_.RecordDenoise(
                    cl, *descriptorCache_, pooledCameraUbo, pooledDepthView, pooledSurfaceView,
                    pooledVelocityView, postPass_.GetFallbackBlackView(), prevGiIdx, currGiIdx,
                    usePrevGi, 0.84f, svgfActive_);
                if (!gr.ok() && postRecordErr.ok()) postRecordErr = gr;
            });

        if (runGiSvgfAtrous) {
            std::array<graph::PassResourceUsage, 4> atrousUsages{{
                {vCurrGi, graph::ResourceAccess::ReadSampled, {0, 1, 0, 1}},
                {vSceneDepth, graph::ResourceAccess::ReadSampled, {0, 1, 0, 1}},
                {vSsrSurface, graph::ResourceAccess::ReadSampled, {0, 1, 0, 1}},
                {vGiAtrous, graph::ResourceAccess::WriteStorage, {0, 1, 0, 1}},
            }};
            renderGraph_.AddPass(
                "GiSvgfAtrousPass", rhi::QueueType::Graphics, atrousUsages,
                [this, pooledCameraUbo, pooledDepthView, pooledSurfaceView, currGiIdx,
                 &postRecordErr](rhi::CommandList& cl, const graph::RenderGraphPassResources&) {
                    rhi::Result gr = giPass_.RecordSvgfAtrous(
                        cl, *descriptorCache_, pooledCameraUbo, pooledDepthView, pooledSurfaceView,
                        currGiIdx);
                    if (!gr.ok() && postRecordErr.ok()) postRecordErr = gr;
                });
        }

        const uint32_t vGiCompInput = runGiSvgfAtrous ? vGiAtrous : vCurrGi;
        const rhi::Handle<rhi::TextureView> giCompInputView =
            runGiSvgfAtrous ? giPass_.GetAtrousOutputView() : giPass_.GetHistoryView(currGiIdx);
        const uint32_t giDebugMode = wantVarianceDebug ? 2u : (wantGiDebug ? 1u : 0u);
        std::array<graph::PassResourceUsage, 5> giCompUsages{{
            {vPreGiHdr, graph::ResourceAccess::ReadSampled, {0, 1, 0, 1}},
            {vGiCompInput, graph::ResourceAccess::ReadSampled, {0, 1, 0, 1}},
            {vSceneDepth, graph::ResourceAccess::ReadSampled, {0, 1, 0, 1}},
            {vSsrSurface, graph::ResourceAccess::ReadSampled, {0, 1, 0, 1}},
            {vHdrGi, graph::ResourceAccess::WriteStorage, {0, 1, 0, 1}},
        }};
        renderGraph_.AddPass(
            "GiCompositePass", rhi::QueueType::Graphics, giCompUsages,
            [this, pooledCameraUbo, preGiHdrView, pooledDepthView, pooledSurfaceView,
             pooledHdrGiView, giCompInputView, width, height, giDebugMode, &postRecordErr](
                rhi::CommandList& cl, const graph::RenderGraphPassResources&) {
                rhi::Result gr = giPass_.RecordComposite(
                    cl, *descriptorCache_, pooledCameraUbo, preGiHdrView, pooledDepthView,
                    pooledSurfaceView, pooledHdrGiView, giCompInputView, width, height,
                    config_.giIntensity, giDebugMode);
                if (!gr.ok() && postRecordErr.ok()) postRecordErr = gr;
            });
    }

    const uint32_t vLitHdr = runGiThisFrame ? vHdrGi : vPreGiHdr;

    // Pass 3A-1.8 (M15 KHR_materials_transmission): 拷贝不透明+SSR+GI HDR 背景供物理玻璃折射采样
    if (runTransmissionCopy) {
        std::array<graph::PassResourceUsage, 2> copyBgUsages{{
            {vLitHdr, graph::ResourceAccess::CopySrc, {0, 1, 0, 1}},
            {vOpaqueBg, graph::ResourceAccess::CopyDst, {0, 1, 0, 1}},
        }};
        renderGraph_.AddPass(
            "CopyOpaqueBgPass", rhi::QueueType::Graphics, copyBgUsages,
            [vLitHdr, vOpaqueBg, width, height](rhi::CommandList& cl,
                                                const graph::RenderGraphPassResources& res) {
                rhi::CopyTextureDesc cd{};
                cd.dst = res.GetTexture(vOpaqueBg);
                cd.src = res.GetTexture(vLitHdr);
                cd.extent = {width, height, 1};
                cl.CopyTexture(cd);
            });
    }

    // Pass 3A-2 (可选): TransparentPass —— glTF BLEND 半透明与 KHR_materials_transmission 物理折射材质由远及近排序绘制
    if (!transparentInstances_.empty() && useHighEndShading_ &&
        currentDebugView_ != DebugViewMode::Ssr && !wantRtReflDebug && !wantGiDebug) {
        std::vector<TransparentInstanceRef> sortedTrans = transparentInstances_;
        std::sort(sortedTrans.begin(), sortedTrans.end(),
                  [this, camPos](const TransparentInstanceRef& a,
                                 const TransparentInstanceRef& b) {
                      const auto& ia = cpuInstances_[a.instanceIndex];
                      const auto& ib = cpuInstances_[b.instanceIndex];
                      const float dax = ia.centerAndRadius[0] - camPos.x;
                      const float day = ia.centerAndRadius[1] - camPos.y;
                      const float daz = ia.centerAndRadius[2] - camPos.z;
                      const float dbx = ib.centerAndRadius[0] - camPos.x;
                      const float dby = ib.centerAndRadius[1] - camPos.y;
                      const float dbz = ib.centerAndRadius[2] - camPos.z;
                      const float daSq = dax * dax + day * day + daz * daz;
                      const float dbSq = dbx * dbx + dby * dby + dbz * dbz;
                      if (daSq != dbSq) return daSq > dbSq;  // 由远及近（Back-to-Front）
                      return a.instanceIndex < b.instanceIndex;
                  });

        std::vector<graph::PassResourceUsage> transUsages{
            {vSceneDepth, graph::ResourceAccess::ReadDepthStencil, {0, 1, 0, 1}},
            {vLitHdr, graph::ResourceAccess::WriteRenderTarget, {0, 1, 0, 1}},
        };
        if (gpuSkinningActive_) {
            transUsages.push_back({vSceneVertexBuf, graph::ResourceAccess::ReadVertex, {}});
        }
        if (hasInstanceUpload) {
            transUsages.push_back({vInstanceBuffer, graph::ResourceAccess::ReadStorage, {}});
        }
        if (hasPointLightUpload) {
            transUsages.push_back({vPointLightBuffer, graph::ResourceAccess::ReadStorage, {}});
        }
        if (clusteredLightingActive_) {
            transUsages.push_back({vClusterLightBuf, graph::ResourceAccess::ReadStorage, {}});
            transUsages.push_back({vClusterGridBuf, graph::ResourceAccess::ReadStorage, {}});
            transUsages.push_back({vClusterIndexBuf, graph::ResourceAccess::ReadStorage, {}});
        }
        if (runLocalShadowsThisFrame) {
            transUsages.push_back(
                {vLocalShadowMask, graph::ResourceAccess::ReadSampled, {0, 1, 0, 1}});
        }
        if (gtaoActive_) {
            transUsages.push_back(
                {vCombinedShadowAo, graph::ResourceAccess::ReadSampled, {0, 1, 0, 1}});
        } else if (hasDynamicShadows) {
            const uint32_t activeShadowRes =
                (useRtShadowSource && softShadowsActive_) ? vDenoisedShadowAo : vShadowAoMask;
            transUsages.push_back(
                {activeShadowRes, graph::ResourceAccess::ReadSampled, {0, 1, 0, 1}});
        }

        if (runTransmissionCopy) {
            transUsages.push_back({vOpaqueBg, graph::ResourceAccess::ReadSampled, {0, 1, 0, 1}});
        }
        const rhi::Handle<rhi::BindingSet> activeTransShadingSet1 =
            (runTransmissionCopy && transparentShadingSet1.IsValid()) ? transparentShadingSet1
                                                                      : shadingSet1;
        renderGraph_.AddPass(
            "TransparentPass", rhi::QueueType::Graphics, transUsages,
            [this, vSceneDepth, litHdrView, pooledDepthView, frameSet0, activeTransShadingSet1,
             width, height, sortedTrans = std::move(sortedTrans)](
                rhi::CommandList& cl, const graph::RenderGraphPassResources& res) {
                rhi::RenderPassAttachment colorAtt{};
                colorAtt.view = litHdrView;
                colorAtt.loadOp = rhi::LoadOp::Load;
                colorAtt.storeOp = rhi::StoreOp::Store;
                std::array<rhi::RenderPassAttachment, 1> colors{colorAtt};

                rhi::RenderPassAttachment depthAtt{};
                depthAtt.view =
                    pooledDepthView.IsValid() ? pooledDepthView : res.GetTextureView(vSceneDepth);
                depthAtt.loadOp = rhi::LoadOp::Load;
                depthAtt.storeOp = rhi::StoreOp::Store;
                depthAtt.readOnly = true;

                rhi::RenderPassDesc rp{};
                rp.colorAttachments = colors;
                rp.depthStencil = depthAtt;
                rp.hasDepthStencil = true;
                rp.renderArea = {0, 0, width, height};
                rp.debugName = "TransparentPass";

                const rhi::Handle<rhi::BindlessHeap> rgHeap = res.GetBindlessHeap();
                cl.BeginRenderPass(rp);
                cl.SetVertexBuffer(0, sceneVertexBuffer_, 0);
                cl.SetIndexBuffer(sceneIndexBuffer_, 0, rhi::IndexFormat::UInt32);

                int currentMode = -1;
                for (const auto& tref : sortedTrans) {
                    const int mode = tref.doubleSided ? 1 : 0;
                    if (mode != currentMode) {
                        currentMode = mode;
                        cl.SetPipeline(tref.doubleSided ? highEndTransparentDoubleSidedPipeline_
                                                        : highEndTransparentPipeline_);
                        cl.SetBindingSet(0, frameSet0);
                        cl.SetBindingSet(1, activeTransShadingSet1);
                        if (bindlessActive_ && rgHeap.IsValid()) {
                            cl.SetBindlessHeap(2, 0, rgHeap);
                        }
                    }
                    const auto& inst = cpuInstances_[tref.instanceIndex];
                    cl.DrawIndexed(inst.indexCount, 1, inst.firstIndex, inst.vertexOffset,
                                   inst.firstInstance);
                }
                cl.EndRenderPass();
            });
    }

    // Pass 3B (可选): 非阻塞异步回读真实 GPU 剔除统计计数（零帧内 WaitIdle）
    if (gpuStatsReadbackActive_ && useGpuStats && slot.statsReadbackBuf.IsValid()) {
        std::array<graph::PassResourceUsage, 2> rbUsages{{
            {vGpuStats, graph::ResourceAccess::CopySrc, {}},
            {vStatsStaging, graph::ResourceAccess::CopyDst, {}},
        }};
        renderGraph_.AddPass(
            "GpuStatsReadbackPass", rhi::QueueType::Graphics, rbUsages,
            [this, vGpuStats, vStatsStaging, &pendingStatsTicket, &statsEnqueueErr](
                rhi::CommandList& cl, const graph::RenderGraphPassResources& res) {
                rhi::ReadbackDesc rbd{};
                rbd.stagingBuffer = res.GetBuffer(vStatsStaging);
                rbd.bufferOffset = 0;
                rbd.srcBuffer = res.GetBuffer(vGpuStats);
                rbd.srcOffset = 0;
                rbd.srcSize = sizeof(gpu_driven::GpuCullStats);
                statsEnqueueErr =
                    device_.GetReadbackManager()->Enqueue(cl, rbd, &pendingStatsTicket);
            },
            true);
    }

    // M14 Pass (可选): VolumetricApplyPass —— 三线性采样 3D 体积光查找表并与 HDR 场景/天空盒合成
    if (runVolFogThisFrame) {
        std::array<graph::PassResourceUsage, 4> volApplyUsages{{
            {vLitHdr, graph::ResourceAccess::ReadSampled, {0, 1, 0, 1}},
            {vSceneDepth, graph::ResourceAccess::ReadSampled, {0, 1, 0, 1}},
            {vIntegratedVol, graph::ResourceAccess::ReadSampled, {0, 1, 0, 1}},
            {vHdrVol, graph::ResourceAccess::WriteStorage, {0, 1, 0, 1}},
        }};
        renderGraph_.AddPass(
            "VolumetricApplyPass", rhi::QueueType::Graphics, volApplyUsages,
            [this, pooledCameraUbo, pooledVolFogUbo, litHdrView, pooledDepthView, pooledHdrVolView,
             width, height, wantVolumetricDebug, &postRecordErr](
                rhi::CommandList& cl, const graph::RenderGraphPassResources&) {
                rhi::Result vr = volumetricFogPass_.RecordApply(
                    cl, *descriptorCache_, pooledCameraUbo, pooledVolFogUbo, litHdrView,
                    pooledDepthView, pooledHdrVolView, width, height,
                    config_.volumetricFogStrength, wantVolumetricDebug);
                if (!vr.ok() && postRecordErr.ok()) postRecordErr = vr;
            });
    }

    const uint32_t vPostVolHdr = runVolFogThisFrame ? vHdrVol : vLitHdr;

    // Pass 3C (方向一 + M14 运动矢量 TAA): 逐像素动态运动矢量重投影 + YCoCg 方差钳位时域抗锯齿解析
    if (runTaaOrVelDebug) {
        std::vector<graph::PassResourceUsage> taaUsages{
            {vPostVolHdr, graph::ResourceAccess::ReadSampled, {0, 1, 0, 1}},
            {vSceneDepth, graph::ResourceAccess::ReadSampled, {0, 1, 0, 1}},
            {vCurrTaa, graph::ResourceAccess::WriteStorage, {0, 1, 0, 1}},
        };
        if (runVelocityThisFrame) {
            taaUsages.push_back(
                {vVelocityTex, graph::ResourceAccess::ReadSampled, {0, 1, 0, 1}});
        }
        if (usePrevTaa) {
            taaUsages.push_back({vPrevTaa, graph::ResourceAccess::ReadSampled, {0, 1, 0, 1}});
        }
        renderGraph_.AddPass(
            "TaaResolvePass", rhi::QueueType::Graphics, taaUsages,
            [this, pooledCameraUbo, postVolHdrView, pooledDepthView, pooledVelocityView, prevTaaIdx,
             currTaaIdx, usePrevTaa, wantVelocityDebug, &postRecordErr](
                rhi::CommandList& cl, const graph::RenderGraphPassResources&) {
                rhi::Result pr = postPass_.RecordTaaResolve(
                    cl, *descriptorCache_, pooledCameraUbo, postVolHdrView, pooledDepthView,
                    prevTaaIdx, currTaaIdx, usePrevTaa, 0.14f, pooledVelocityView,
                    wantVelocityDebug);
                if (!pr.ok() && postRecordErr.ok()) postRecordErr = pr;
            });
    }

    const uint32_t vPostTaaHdr = runTaaOrVelDebug ? vCurrTaa : vPostVolHdr;

    // Pass 3C-2 (M16 逐像素动态运动模糊): 16x16 TileMax -> 3x3 NeighborMax -> McGuire 深度感知双向收集
    if (runMotionBlurThisFrame) {
        std::vector<graph::PassResourceUsage> mbTileUsages{
            {vSceneDepth, graph::ResourceAccess::ReadSampled, {0, 1, 0, 1}},
            {vMbTileMax, graph::ResourceAccess::WriteStorage, {0, 1, 0, 1}},
        };
        if (runVelocityThisFrame) {
            mbTileUsages.push_back(
                {vVelocityTex, graph::ResourceAccess::ReadSampled, {0, 1, 0, 1}});
        }
        renderGraph_.AddPass(
            "MotionBlurTileMaxPass", rhi::QueueType::Graphics, mbTileUsages,
            [this, pooledCameraUbo, pooledVelocityView, pooledDepthView, runVelocityThisFrame,
             displayWidth, displayHeight, &postRecordErr](
                rhi::CommandList& cl, const graph::RenderGraphPassResources&) {
                rhi::Result mr = cinematicPass_.RecordMotionBlurTileMax(
                    cl, *descriptorCache_, pooledCameraUbo, pooledVelocityView, pooledDepthView,
                    postPass_.GetFallbackBlackView(), runVelocityThisFrame,
                    config_.motionBlurShutter, config_.motionBlurMaxPixels, displayWidth,
                    displayHeight);
                if (!mr.ok() && postRecordErr.ok()) postRecordErr = mr;
            });

        std::array<graph::PassResourceUsage, 3> mbNbrUsages{{
            {vMbTileMax, graph::ResourceAccess::ReadSampled, {0, 1, 0, 1}},
            {vSceneDepth, graph::ResourceAccess::ReadSampled, {0, 1, 0, 1}},
            {vMbNeighborMax, graph::ResourceAccess::WriteStorage, {0, 1, 0, 1}},
        }};
        renderGraph_.AddPass(
            "MotionBlurNeighborMaxPass", rhi::QueueType::Graphics, mbNbrUsages,
            [this, pooledCameraUbo, pooledDepthView, displayWidth, displayHeight, &postRecordErr](
                rhi::CommandList& cl, const graph::RenderGraphPassResources&) {
                rhi::Result mr = cinematicPass_.RecordMotionBlurNeighborMax(
                    cl, *descriptorCache_, pooledCameraUbo, pooledDepthView,
                    config_.motionBlurShutter, config_.motionBlurMaxPixels, displayWidth,
                    displayHeight);
                if (!mr.ok() && postRecordErr.ok()) postRecordErr = mr;
            });

        std::vector<graph::PassResourceUsage> mbGatherUsages{
            {vPostTaaHdr, graph::ResourceAccess::ReadSampled, {0, 1, 0, 1}},
            {vMbNeighborMax, graph::ResourceAccess::ReadSampled, {0, 1, 0, 1}},
            {vSceneDepth, graph::ResourceAccess::ReadSampled, {0, 1, 0, 1}},
            {vHdrMotionBlur, graph::ResourceAccess::WriteStorage, {0, 1, 0, 1}},
        };
        if (runVelocityThisFrame) {
            mbGatherUsages.push_back(
                {vVelocityTex, graph::ResourceAccess::ReadSampled, {0, 1, 0, 1}});
        }
        const float mbPhase = static_cast<float>(frameIndex % 64ull);
        renderGraph_.AddPass(
            "MotionBlurPass", rhi::QueueType::Graphics, mbGatherUsages,
            [this, pooledCameraUbo, postTaaHdrView, pooledVelocityView, pooledDepthView,
             pooledHdrMotionBlurView, runVelocityThisFrame, mbPhase, displayWidth, displayHeight,
             &postRecordErr](rhi::CommandList& cl, const graph::RenderGraphPassResources&) {
                rhi::Result mr = cinematicPass_.RecordMotionBlurGather(
                    cl, *descriptorCache_, pooledCameraUbo, postTaaHdrView, pooledVelocityView,
                    pooledDepthView, postPass_.GetFallbackBlackView(), pooledHdrMotionBlurView,
                    runVelocityThisFrame, config_.motionBlurShutter, config_.motionBlurMaxPixels,
                    mbPhase, displayWidth, displayHeight);
                if (!mr.ok() && postRecordErr.ok()) postRecordErr = mr;
            });
    }

    const uint32_t vPostMbHdr = runMotionBlurThisFrame ? vHdrMotionBlur : vPostTaaHdr;

    // Pass 3C-3 (M16 物理散景景深 DOF): 全分辨率 CoC -> 半分辨率 16-tap Vogel Bokeh -> 全分辨率合成
    if (runDofThisFrame) {
        std::array<graph::PassResourceUsage, 2> cocUsages{{
            {vSceneDepth, graph::ResourceAccess::ReadSampled, {0, 1, 0, 1}},
            {vDofCoc, graph::ResourceAccess::WriteStorage, {0, 1, 0, 1}},
        }};
        renderGraph_.AddPass(
            "DofCocPass", rhi::QueueType::Graphics, cocUsages,
            [this, pooledCameraUbo, pooledDepthView, &postRecordErr](
                rhi::CommandList& cl, const graph::RenderGraphPassResources&) {
                rhi::Result dr = cinematicPass_.RecordDofCoc(
                    cl, *descriptorCache_, pooledCameraUbo, pooledDepthView, dofFocusDistance_,
                    dofFocusRange_, 0.65f, 1.0f);
                if (!dr.ok() && postRecordErr.ok()) postRecordErr = dr;
            });

        std::array<graph::PassResourceUsage, 3> bokehUsages{{
            {vPostMbHdr, graph::ResourceAccess::ReadSampled, {0, 1, 0, 1}},
            {vDofCoc, graph::ResourceAccess::ReadSampled, {0, 1, 0, 1}},
            {vDofBokeh, graph::ResourceAccess::WriteStorage, {0, 1, 0, 1}},
        }};
        const float dofPhase = static_cast<float>(frameIndex % 64ull);
        renderGraph_.AddPass(
            "DofBokehPass", rhi::QueueType::Graphics, bokehUsages,
            [this, postMbHdrView, dofPhase, &postRecordErr](
                rhi::CommandList& cl, const graph::RenderGraphPassResources&) {
                rhi::Result dr = cinematicPass_.RecordDofBokeh(
                    cl, *descriptorCache_, postMbHdrView, config_.dofMaxBokehRadius,
                    config_.dofBokehBoost, dofPhase);
                if (!dr.ok() && postRecordErr.ok()) postRecordErr = dr;
            });

        std::array<graph::PassResourceUsage, 4> compUsages{{
            {vPostMbHdr, graph::ResourceAccess::ReadSampled, {0, 1, 0, 1}},
            {vDofBokeh, graph::ResourceAccess::ReadSampled, {0, 1, 0, 1}},
            {vDofCoc, graph::ResourceAccess::ReadSampled, {0, 1, 0, 1}},
            {vHdrDof, graph::ResourceAccess::WriteStorage, {0, 1, 0, 1}},
        }};
        renderGraph_.AddPass(
            "DofCompositePass", rhi::QueueType::Graphics, compUsages,
            [this, postMbHdrView, pooledHdrDofView, wantDofDebug, &postRecordErr](
                rhi::CommandList& cl, const graph::RenderGraphPassResources&) {
                rhi::Result dr = cinematicPass_.RecordDofComposite(
                    cl, *descriptorCache_, postMbHdrView, pooledHdrDofView, config_.dofStrength,
                    wantDofDebug);
                if (!dr.ok() && postRecordErr.ok()) postRecordErr = dr;
            });
    }

    const uint32_t vFinalHdr = runDofThisFrame ? vHdrDof : vPostMbHdr;

    // Pass 3D (方向一 Bloom): 5 级半分辨率 Karis 亮部提取 + 降采样 + Tent 升采样泛光
    if (bloomActive_) {
        std::array<graph::PassResourceUsage, 2> bloomUsages{{
            {vFinalHdr, graph::ResourceAccess::ReadSampled, {0, 1, 0, 1}},
            {vBloomTex, graph::ResourceAccess::ReadWriteStorage, {0, bloomMips, 0, 1}},
        }};
        renderGraph_.AddPass(
            "BloomMipChainPass", rhi::QueueType::Graphics, bloomUsages,
            [this, finalHdrSampledView, displayWidth, displayHeight, &postRecordErr](
                rhi::CommandList& cl, const graph::RenderGraphPassResources&) {
                rhi::Result pr = postPass_.RecordBloom(
                    cl, *descriptorCache_, finalHdrSampledView, displayWidth, displayHeight,
                    config_.bloomThreshold, 0.5f);
                if (!pr.ok() && postRecordErr.ok()) postRecordErr = pr;
            });
    }

    // Pass 3E (M10 Compute Auto-Exposure): 256-bin Log2 亮度直方图 + 百分位裁剪 + 时域人眼自适应
    rhi::ReadbackTicket pendingExposureTicket{};
    rhi::Result exposureEnqueueErr = rhi::Result::Success();
    if (autoExposureActive_) {
        std::array<graph::PassResourceUsage, 3> aeUsages{{
            {vFinalHdr, graph::ResourceAccess::ReadSampled, {0, 1, 0, 1}},
            {vHistogramBuf, graph::ResourceAccess::ReadWriteStorage, {}},
            {vExposureBuf, graph::ResourceAccess::ReadWriteStorage, {}},
        }};
        const bool doAeReset = autoExposureResetPending_;
        renderGraph_.AddPass(
            "AutoExposurePass", rhi::QueueType::Graphics, aeUsages,
            [this, finalHdrSampledView, displayWidth, displayHeight, dtSeconds, doAeReset,
             &postRecordErr](rhi::CommandList& cl, const graph::RenderGraphPassResources&) {
                rhi::Result pr = postPass_.RecordAutoExposure(
                    cl, *descriptorCache_, finalHdrSampledView, displayWidth, displayHeight,
                    dtSeconds, config_.autoExposureKeyValue, config_.autoExposureMin,
                    config_.autoExposureMax, config_.autoExposureSpeed, doAeReset);
                if (!pr.ok() && postRecordErr.ok()) postRecordErr = pr;
            });

        if (vExposureStaging != 0) {
            std::array<graph::PassResourceUsage, 2> aeRbUsages{{
                {vExposureBuf, graph::ResourceAccess::CopySrc, {}},
                {vExposureStaging, graph::ResourceAccess::CopyDst, {}},
            }};
            renderGraph_.AddPass(
                "AutoExposureReadbackPass", rhi::QueueType::Graphics, aeRbUsages,
                [this, vExposureBuf, vExposureStaging, &pendingExposureTicket,
                 &exposureEnqueueErr](rhi::CommandList& cl,
                                      const graph::RenderGraphPassResources& res) {
                    rhi::ReadbackDesc rbd{};
                    rbd.stagingBuffer = res.GetBuffer(vExposureStaging);
                    rbd.bufferOffset = 0;
                    rbd.srcBuffer = res.GetBuffer(vExposureBuf);
                    rbd.srcOffset = 0;
                    rbd.srcSize = 16;
                    exposureEnqueueErr =
                        device_.GetReadbackManager()->Enqueue(cl, rbd, &pendingExposureTicket);
                },
                true);
        }
    }

    // Pass 4: PostProcessToneMap (Graphics 队列，合成 Bloom/AutoExposure 并输出 ACES Filmic 色调映射图像)
    std::vector<graph::PassResourceUsage> postUsages{
        {vFinalHdr, graph::ResourceAccess::ReadSampled, {0, 1, 0, 1}},
        {vPostScratch, graph::ResourceAccess::CopyDst, {}},
        {vOutput, graph::ResourceAccess::WriteRenderTarget, {0, 1, 0, 1}},
    };
    if (bloomActive_) {
        postUsages.push_back({vBloomTex, graph::ResourceAccess::ReadSampled, {0, bloomMips, 0, 1}});
    }
    if (autoExposureActive_) {
        postUsages.push_back({vExposureBuf, graph::ResourceAccess::ReadStorage, {}});
    }
    renderGraph_.AddPass(
        "PostProcessToneMap", rhi::QueueType::Graphics, postUsages,
        [this, vPostScratch, vOutput, postSet, displayWidth, displayHeight](
            rhi::CommandList& cl, const graph::RenderGraphPassResources& res) {
            cl.ClearBuffer(res.GetBuffer(vPostScratch), 0, 16, 0x3F800000u);

            rhi::RenderPassAttachment outAtt{};
            outAtt.view = res.GetTextureView(vOutput);
            outAtt.loadOp = rhi::LoadOp::Clear;
            outAtt.storeOp = rhi::StoreOp::Store;
            outAtt.clear.kind = rhi::ClearValue::Kind::Color;
            outAtt.clear.color = {0.0f, 0.0f, 0.0f, 1.0f};
            std::array<rhi::RenderPassAttachment, 1> colors{outAtt};

            rhi::RenderPassDesc rp{};
            rp.colorAttachments = colors;
            rp.renderArea = {0, 0, displayWidth, displayHeight};
            rp.debugName = "PostProcessToneMap";

            float postExposure = autoExposureActive_ ? 1.0f : 1.15f;
            float postVignette = 0.55f;
            float postGammaInv = 1.0f / 2.2f;
            float postBloom = bloomActive_ ? config_.bloomIntensity : 0.0f;
            if (currentDebugView_ != DebugViewMode::Final) {
                postExposure = -1.0f;
                postVignette = 0.0f;
                postGammaInv = (currentDebugView_ == DebugViewMode::Albedo ||
                                currentDebugView_ == DebugViewMode::Ssr)
                                   ? (1.0f / 2.2f)
                                   : 0.0f;
                postBloom = 0.0f;
            }
            const float pc[4] = {postExposure, postVignette, postGammaInv, postBloom};
            cl.BeginRenderPass(rp);
            cl.SetPipeline(postProcessPipeline_);
            cl.SetBindingSet(0, postSet);
            cl.SetPushConstants(0, std::as_bytes(std::span(pc)));
            cl.Draw(3, 1, 0, 0);
            cl.EndRenderPass();
        });

    // Pass 5: DebugHudOverlay (Graphics 队列，自绘调试统计与 IME 文本叠加层)
    rhi::Result hudRecordErr = rhi::Result::Success();
    if (config_.enableHudOverlay && pooledHudVb.IsValid()) {
        std::array<graph::PassResourceUsage, 1> hudUsages{{
            {vOutput, graph::ResourceAccess::WriteRenderTarget, {0, 1, 0, 1}},
        }};
        renderGraph_.AddPass(
            "DebugHudOverlay", rhi::QueueType::Graphics, hudUsages,
            [this, vOutput, displayWidth, displayHeight, pooledHudVb, &hudRecordErr](
                rhi::CommandList& cl, const graph::RenderGraphPassResources& res) {
                hudRecordErr = hudPass_.RecordOverlay(
                    cl, *descriptorCache_, res.GetTextureView(vOutput), displayWidth, displayHeight,
                    pooledHudVb);
            });
    }

    r = renderGraph_.Compile(device_);
    if (!r.ok()) {
        releaseFramePooled({});
        return r;
    }

    std::vector<rhi::CommandContext*> ctxPtrs;
    ctxPtrs.reserve(slot.workerContexts.size());
    for (auto& uptr : slot.workerContexts) {
        ctxPtrs.push_back(uptr.get());
    }

    rhi::SubmissionToken finalTok{};
    r = renderGraph_.ExecuteParallel(device_, ctxPtrs, &finalTok);

    for (size_t i = 0; i < trackedSecondaries.size(); ++i) {
        if (trackedSecondaries[i].IsValid() && i < slot.secondaryContexts.size()) {
            (void)slot.secondaryContexts[i]->FinalizeAndTrack(trackedSecondaries[i], finalTok);
        }
    }

    const auto submittedTokens = renderGraph_.GetLastSubmittedTokens();
    slot.inFlightTokens.assign(submittedTokens.begin(), submittedTokens.end());
    releaseFramePooled(submittedTokens);

    if (!r.ok()) return r;
    if (!cullRecordErr.ok()) return cullRecordErr;
    if (!hizRecordErr.ok()) return hizRecordErr;
    if (!skyboxRecordErr.ok()) return skyboxRecordErr;
    if (!postRecordErr.ok()) return postRecordErr;
    if (!statsEnqueueErr.ok()) return statsEnqueueErr;
    if (!exposureEnqueueErr.ok()) return exposureEnqueueErr;
    if (!secRecordErr.ok()) return secRecordErr;
    if (!hudRecordErr.ok()) return hudRecordErr;

    if (gpuStatsReadbackActive_ && pendingStatsTicket.size > 0 && finalTok.IsValid()) {
        rhi::Result regRes = device_.GetReadbackManager()->Register(finalTok, pendingStatsTicket);
        if (regRes.ok()) {
            slot.statsReadbackTicket = pendingStatsTicket;
            slot.statsReadbackPending = true;
        }
    }
    if (autoExposureActive_) {
        autoExposureResetPending_ = false;
        if (pendingExposureTicket.size > 0 && finalTok.IsValid()) {
            rhi::Result regRes =
                device_.GetReadbackManager()->Register(finalTok, pendingExposureTicket);
            if (regRes.ok()) {
                slot.exposureReadbackTicket = pendingExposureTicket;
                slot.exposureReadbackPending = true;
            }
        }
    }

    if (hasInstanceUpload) {
        instancesDirty_ = false;
    }
    if (hasPointLightUpload) {
        pointLightsDirty_ = false;
    }
    if (hasClusterLightUpload) {
        clusterLightsDirty_ = false;
    }

    prevViewProj_ = unjitteredViewProj;
    hasPrevViewProj_ = true;
    prevCamPos_[0] = camPos.x;
    prevCamPos_[1] = camPos.y;
    prevCamPos_[2] = camPos.z;
    prevCamForward_[0] = camFwd.x;
    prevCamForward_[1] = camFwd.y;
    prevCamForward_[2] = camFwd.z;
    prevJitterX_ = currJitterX;
    prevJitterY_ = currJitterY;
    if (gpuSkinningActive_) {
        prevVertexValid_ = true;
    }
    if (hizOcclusionActive_) {
        hizPass_.MarkPyramidInitialized(currHiZIdx);
        prevHiZValid_ = true;
        currHiZSlot_ ^= 1u;
    }
    if (runVolFogThisFrame) {
        volumetricFogPass_.MarkScatterSlotInitialized(currVolIdx);
        volFogHistoryValid_ = true;
        currVolFogSlot_ ^= 1u;
    }
    if (runSsrSvgfThisFrame) {
        ssrPass_.MarkSvgfSlotInitialized(currSsrSvgfIdx);
        ssrSvgfHistoryValid_ = true;
        currSsrSvgfSlot_ ^= 1u;
    }
    if (runGiThisFrame) {
        giPass_.MarkHistorySlotInitialized(currGiIdx);
        if (runGiSvgfAtrous) {
            giPass_.MarkAtrousOutputInitialized();
        }
        giHistoryValid_ = true;
        currGiSlot_ ^= 1u;
    }
    if (runTaaOrVelDebug) {
        postPass_.MarkTaaHistoryInitialized(currTaaIdx);
        if (taaActive_ && !wantVelocityDebug) {
            taaHistoryValid_ = true;
            currTaaSlot_ ^= 1u;
        }
    }

    if (useRtShadowSource) {
        if (tlasUseUpdate) {
            ++tlasUpdateCount_;
        } else {
            ++tlasBuildCount_;
            tlasBuiltOnce_ = true;
        }
    }

    // 4. 汇总本帧可观测统计快照
    lastStats_.graph = renderGraph_.GetStats();
    uint64_t totalCtxHits = 0;
    uint64_t totalCtxMisses = 0;
    for (const auto& fs : frameSlots_) {
        for (const auto& wc : fs.workerContexts) {
            const auto st = wc->GetStats();
            totalCtxHits += st.poolHits;
            totalCtxMisses += st.poolMisses;
        }
        for (const auto& sc : fs.secondaryContexts) {
            const auto st = sc->GetStats();
            totalCtxHits += st.poolHits;
            totalCtxMisses += st.poolMisses;
        }
    }
    lastStats_.cmdContextHits = totalCtxHits;
    lastStats_.cmdContextMisses = totalCtxMisses;

    const auto dcStats = descriptorCache_->GetCacheStats();
    lastStats_.descriptorCacheHits = dcStats.cacheHits;
    lastStats_.descriptorCacheMisses = dcStats.cacheMisses;

    const auto rpStats = resourcePool_->GetStats();
    lastStats_.resourcePoolBufferHits = rpStats.bufferHits;
    lastStats_.resourcePoolBufferMisses = rpStats.bufferMisses;
    lastStats_.resourcePoolTextureHits = rpStats.textureHits;
    lastStats_.resourcePoolTextureMisses = rpStats.textureMisses;
    lastStats_.totalInstances = totalInst;
    lastStats_.visibleInstances = cpuVisibleEstimate;
    lastStats_.totalMeshlets = totalClusterCount_;
    lastStats_.gltfLoaded = gltfLoaded_;
    lastStats_.gpuDrivenActive = meshletActive || culler_.IsGpuDrivenActive();
    lastStats_.bindlessActive = bindlessActive_;
    lastStats_.rayTracedShadowsActive = rayTracedShadowsActive_;
    lastStats_.meshletActive = meshletActive;
    lastStats_.meshletIndirectActive = meshletIndirectActive;
    lastStats_.hizOcclusionActive = hizOcclusionActive_;
    lastStats_.twoPhaseHiZActive = twoPhaseHiZActive_ && (meshletActive || useIndirectCount);
    lastStats_.multiDrawIndirectCountActive = culler_.IsMultiDrawIndirectCountActive();
    lastStats_.gpuStatsValid = gpuStatsValid_;
    lastStats_.gpuVisibleInstances = lastGpuCullStats_.visibleInstances;
    lastStats_.gpuFrustumCulled = lastGpuCullStats_.frustumCulled;
    lastStats_.gpuHiZCulled = lastGpuCullStats_.hizCulled;
    lastStats_.gpuVisibleMeshlets = lastGpuCullStats_.visibleMeshlets;
    lastStats_.iblActive = iblActive_;
    lastStats_.skyboxActive = skyboxActive_;
    lastStats_.normalMappingActive = normalMappingActive_;
    lastStats_.pointLightsActive = pointLightsActive_;
    lastStats_.activePointLightCount =
        pointLightsActive_ ? static_cast<uint32_t>(cpuPointLights_.size()) : 0u;
    lastStats_.softShadowsActive = softShadowsActive_;
    lastStats_.bloomActive = bloomActive_;
    lastStats_.taaActive = taaActive_;
    lastStats_.srgbTexturesActive = srgbTexturesActive_;
    lastStats_.mipmapsActive = mipmapsActive_;
    lastStats_.gtaoActive = gtaoActive_;
    lastStats_.autoExposureActive = autoExposureActive_;
    lastStats_.externalHdrEnvActive = externalHdrEnvActive_;
    lastStats_.exposureReadbackValid = exposureReadbackValid_;
    lastStats_.adaptedExposure = lastAdaptedExposure_;
    lastStats_.avgLuminance = lastAvgLuminance_;
    lastStats_.opaqueInstanceCount =
        standardOpaqueCount_ + static_cast<uint32_t>(doubleSidedOpaqueIndices_.size());
    lastStats_.alphaMaskedInstanceCount =
        static_cast<uint32_t>(alphaMaskSingleIndices_.size() + alphaMaskDoubleIndices_.size());
    uint32_t dsCount =
        static_cast<uint32_t>(doubleSidedOpaqueIndices_.size() + alphaMaskDoubleIndices_.size());
    for (const auto& t : transparentInstances_) {
        if (t.doubleSided) ++dsCount;
    }
    lastStats_.doubleSidedInstanceCount = dsCount;
    lastStats_.transparentInstanceCount = static_cast<uint32_t>(transparentInstances_.size());
    lastStats_.tlasBuildCount = tlasBuildCount_;
    lastStats_.tlasUpdateCount = tlasUpdateCount_;
    {
        const auto& profSnap = gpuProfiler_.GetLastSnapshot();
        lastStats_.gpuProfilerActive = gpuProfiler_.IsEnabled();
        lastStats_.gpuProfileValid = profSnap.valid;
        lastStats_.gpuTotalMs = profSnap.totalGpuMs;
        lastStats_.gpuSpanMs = profSnap.spanGpuMs;
        lastStats_.debugView = currentDebugView_;
    }
    lastStats_.csmShadowsActive = useCsmShadowSource;
    lastStats_.clusteredLightingActive = clusteredLightingActive_;
    lastStats_.activeClusterLightCount =
        clusteredLightingActive_ ? static_cast<uint32_t>(cpuClusterLights_.size()) : 0u;
    lastStats_.ssrActive = ssrActive_;
    lastStats_.animationActive = animationActive_;
    lastStats_.gpuSkinningActive = gpuSkinningActive_;
    lastStats_.animationPaused = animator_.IsPaused();
    lastStats_.animationTimeSec = animator_.GetCurrentTime();
    lastStats_.animationDurationSec = animator_.GetDuration();
    lastStats_.animationSpeed = animator_.GetPlaybackSpeed();
    lastStats_.animationBoneCount = animator_.GetBoneCount();
    lastStats_.dynamicBlasRebuildCount = dynamicBlasRebuildCount_;
    lastStats_.motionVectorsActive = runVelocityThisFrame;
    lastStats_.volumetricFogActive = runVolFogThisFrame;
    lastStats_.volumetricRayQueryActive = useVolumetricRayQuery;
    lastStats_.giActive = runGiThisFrame;
    lastStats_.giRayQueryActive = useGiRayQuery;
    lastStats_.clearcoatMaterialCount = clearcoatMaterialCount_;
    lastStats_.transmissiveInstanceCount = transmissiveInstanceCount_;
    lastStats_.motionBlurActive = runMotionBlurThisFrame;
    lastStats_.dofActive = runDofThisFrame;
    lastStats_.taauUpscalingActive = taauUpscalingThisFrame;
    lastStats_.activeRenderScale = activeScale;
    lastStats_.internalRenderWidth = width;
    lastStats_.internalRenderHeight = height;
    lastStats_.toneMapOperator = toneMapOperator_;
    lastStats_.colorGradingPreset = colorGradingPreset_;
    lastStats_.rtReflectionsActive = useRtReflThisFrame;
    lastStats_.localLightShadowsActive = runLocalShadowsThisFrame && activeLocalShadowCount > 0u;
    lastStats_.localLightShadowRayQueryActive =
        lastStats_.localLightShadowsActive && useLocalShadowRt;
    lastStats_.activeLocalShadowLightCount = activeLocalShadowCount;
    lastStats_.svgfActive = (runGiSvgfAtrous || runSsrSvgfThisFrame);
    lastStats_.advancedPbrMaterialCount = advancedPbrMaterialCount_;
    activeLocalShadowLightCount_ = activeLocalShadowCount;

    if (outFinalToken) *outFinalToken = finalTok;
    return rhi::Result::Success();
}

void SceneRenderer::ShutdownResources() {
    for (auto& slot : frameSlots_) {
        for (const auto& tok : slot.inFlightTokens) {
            if (tok.IsValid()) {
                (void)device_.WaitForToken(tok, 2000000000ull);
            }
        }
        slot.inFlightTokens.clear();
        slot.statsReadbackPending = false;
        slot.statsReadbackTicket = {};
        if (slot.statsReadbackBuf.IsValid()) {
            (void)device_.Destroy(slot.statsReadbackBuf);
            slot.statsReadbackBuf = {};
        }
        slot.exposureReadbackPending = false;
        slot.exposureReadbackTicket = {};
        if (slot.exposureReadbackBuf.IsValid()) {
            (void)device_.Destroy(slot.exposureReadbackBuf);
            slot.exposureReadbackBuf = {};
        }
        for (auto& sc : slot.secondaryContexts) {
            if (sc) sc->Shutdown();
        }
        slot.secondaryContexts.clear();
        for (auto& wc : slot.workerContexts) {
            if (wc) wc->Shutdown();
        }
        slot.workerContexts.clear();
    }
    frameSlots_.clear();

    renderGraph_.SetGpuProfiler(nullptr);
    renderGraph_.Shutdown(device_);
    gpuProfiler_.Shutdown();
    hudPass_.Shutdown();
    postPass_.Shutdown();
    cinematicPass_.Shutdown();
    giPass_.Shutdown();
    volumetricFogPass_.Shutdown();
    velocityPass_.Shutdown();
    skinningPass_.Shutdown();
    skyboxPass_.Shutdown();
    iblBaker_.Shutdown();
    ssrPass_.Shutdown();
    clusteredLightPass_.Shutdown();
    localShadowPass_.Shutdown();
    csmPass_.Shutdown();
    gtaoPass_.Shutdown();
    hizPass_.Shutdown();
    meshletPass_.Shutdown();
    culler_.Shutdown();

    if (descriptorCache_) {
        descriptorCache_->Shutdown();
        descriptorCache_.reset();
    }

    auto destroyCachedViews = [this](std::unordered_map<uint32_t, CachedViewEntry>& map) {
        for (auto& [_, entry] : map) {
            if (entry.view.IsValid()) {
                (void)device_.Destroy(entry.view);
            }
        }
        map.clear();
    };
    destroyCachedViews(pooledHdrViews_);
    destroyCachedViews(pooledDepthViews_);
    destroyCachedViews(pooledShadowAoViews_);
    destroyCachedViews(pooledDenoisedShadowViews_);
    destroyCachedViews(pooledRawGtaoViews_);
    destroyCachedViews(pooledCombinedShadowViews_);
    destroyCachedViews(pooledSurfaceViews_);
    destroyCachedViews(pooledSsrRawViews_);
    destroyCachedViews(pooledHdrSsrViews_);
    destroyCachedViews(pooledVelocityViews_);
    destroyCachedViews(pooledHdrVolViews_);
    destroyCachedViews(pooledHdrGiViews_);
    destroyCachedViews(pooledOpaqueBgViews_);
    destroyCachedViews(pooledHdrMotionBlurViews_);
    destroyCachedViews(pooledHdrDofViews_);

    if (resourcePool_) {
        resourcePool_->Shutdown();
        resourcePool_.reset();
    }

    if (bindlessHeap_.IsValid()) {
        if (rhi::BindlessHeap* heap = device_.GetBindlessHeap(bindlessHeap_)) {
            for (const auto& idx : allocatedBindlessIndices_) {
                (void)heap->Free(idx, {});
            }
        }
        allocatedBindlessIndices_.clear();
        (void)device_.Destroy(bindlessHeap_);
        bindlessHeap_ = {};
    }

    // 严格先销毁 PSO，再销毁 PipelineLayout / BindingLayout / Shader / 资源（C-28）
    auto destroyHandle = [this](auto& h) {
        if (h.IsValid()) {
            (void)device_.Destroy(h);
            h = {};
        }
    };

    destroyHandle(postProcessPipeline_);
    destroyHandle(highEndTransparentDoubleSidedPipeline_);
    destroyHandle(highEndTransparentPipeline_);
    destroyHandle(highEndOpaqueDoubleSidedPipeline_);
    destroyHandle(highEndOpaquePipeline_);
    destroyHandle(highEndAlphaMaskDepthDoubleSidedPipeline_);
    destroyHandle(highEndAlphaMaskDepthPipeline_);
    destroyHandle(highEndDepthDoubleSidedPipeline_);
    destroyHandle(highEndDepthPipeline_);
    destroyHandle(rtShadowPipeline_);
    destroyHandle(opaqueScenePipeline_);
    destroyHandle(depthPrepassPipeline_);

    destroyHandle(postProcessPL_);
    destroyHandle(highEndOpaquePL_);
    destroyHandle(highEndAlphaDepthPL_);
    destroyHandle(highEndDepthPL_);
    destroyHandle(rtShadowPL_);
    destroyHandle(opaqueScenePL_);
    destroyHandle(depthPrepassPL_);

    destroyHandle(postProcessBL_);
    destroyHandle(bindlessTableBL_);
    destroyHandle(highEndShadingBL_);
    destroyHandle(highEndFrameBL_);
    destroyHandle(rtShadowBL_);
    destroyHandle(sceneFragmentBL_);
    destroyHandle(sceneVertexBL_);

    destroyHandle(postFs_);
    destroyHandle(postVs_);
    destroyHandle(highEndAlphaMaskDepthFs_);
    destroyHandle(highEndPbrMrtFs_);
    destroyHandle(highEndPbrFs_);
    destroyHandle(highEndLitVs_);
    destroyHandle(rtShadowCs_);
    destroyHandle(sceneFs_);
    destroyHandle(sceneVs_);
    destroyHandle(depthVs_);

    destroyHandle(sceneTlas_);
    for (auto& bh : primitiveBlases_) destroyHandle(bh);
    primitiveBlases_.clear();
    blasRanges_.clear();
    destroyHandle(blasIndexBuffer_);
    destroyHandle(blasPositionBuffer_);
    destroyHandle(vertexNormParamBuffer_);
    destroyHandle(skinInputBuffer_);
    destroyHandle(restVertexBuffer_);

    destroyHandle(clampSampler_);
    destroyHandle(linearSampler_);
    destroyHandle(defaultShadowAoView_);
    destroyHandle(defaultShadowAoTex_);

    for (auto& pv : pbrTextureViews_) destroyHandle(pv);
    pbrTextureViews_.clear();
    for (auto& pt : pbrTextures_) destroyHandle(pt);
    pbrTextures_.clear();
    pbrTextureMipCounts_.clear();
    destroyHandle(pointLightBuffer_);
    destroyHandle(pbrMaterialBuffer_);

    destroyHandle(albedoView_);
    destroyHandle(albedoTexture_);
    destroyHandle(gpuStatsBuffer_);
    destroyHandle(meshletVisBuffer_);
    destroyHandle(meshletClusterBuffer_);
    destroyHandle(meshletTriBuffer_);
    destroyHandle(meshletVertIndexBuffer_);
    destroyHandle(meshletDescBuffer_);
    destroyHandle(instanceBuffer_);
    destroyHandle(sceneIndexBuffer_);
    destroyHandle(prevSceneVertexBuffer_);
    destroyHandle(sceneVertexBuffer_);

    cpuInstances_.clear();
    cpuPointLights_.clear();
    cpuClusterLights_.clear();
    instanceMeshletCounts_.clear();
    instanceBlasIndices_.clear();
    instanceIsTransparent_.clear();
    doubleSidedOpaqueIndices_.clear();
    alphaMaskSingleIndices_.clear();
    alphaMaskDoubleIndices_.clear();
    transparentInstances_.clear();
    gltfLoaded_ = false;
    hasSpecialMaterials_ = false;
    materialCount_ = kPbrMaterialCount;
    standardOpaqueCount_ = 0;
    totalClusterCount_ = 0;

    anyHighEndRequested_ = false;
    useHighEndShading_ = false;
    bindlessActive_ = false;
    rayTracedShadowsActive_ = false;
    hizOcclusionActive_ = false;
    twoPhaseHiZActive_ = false;
    gpuStatsReadbackActive_ = false;
    iblActive_ = false;
    skyboxActive_ = false;
    normalMappingActive_ = false;
    pointLightsActive_ = false;
    softShadowsActive_ = false;
    bloomActive_ = false;
    taaActive_ = false;
    srgbTexturesActive_ = false;
    mipmapsActive_ = false;
    gtaoActive_ = false;
    autoExposureActive_ = false;
    externalHdrEnvActive_ = false;
    csmShadowsActive_ = false;
    clusteredLightingActive_ = false;
    ssrActive_ = false;
    clusterLightsDirty_ = false;
    animationActive_ = false;
    gpuSkinningActive_ = false;
    manualAnimTimePending_ = false;
    totalSceneVertexCount_ = 0;
    dynamicBlasRebuildCount_ = 0;
    motionVectorsActive_ = false;
    volumetricFogActive_ = false;
    giActive_ = false;
    motionBlurActive_ = false;
    dofActive_ = false;
    rtReflectionsActive_ = false;
    localLightShadowsActive_ = false;
    activeLocalShadowLightCount_ = 0;
    localShadowModeWasRt_ = false;
    localShadowBindlessIdx_ = {};
    currentRenderScale_ = 1.0f;
    dofFocusDistance_ = 10.5f;
    dofFocusRange_ = 3.5f;
    toneMapOperator_ = passes::ToneMapOperator::Aces;
    colorGradingPreset_ = passes::ColorGradingPreset::Neutral;
    useSurfaceMrt_ = false;
    giHistoryValid_ = false;
    currGiSlot_ = 0;
    ssrSvgfHistoryValid_ = false;
    currSsrSvgfSlot_ = 0;
    hasTransmissiveMaterials_ = false;
    clearcoatMaterialCount_ = 0;
    transmissiveInstanceCount_ = 0;
    advancedPbrMaterialCount_ = 0;
    prevVertexValid_ = false;
    volFogHistoryValid_ = false;
    currVolFogSlot_ = 0;
    animator_.Reset();
    bindlessClusterLightSlot_ = 0;
    bindlessClusterGridSlot_ = 0;
    bindlessClusterIndexSlot_ = 0;
    autoExposureResetPending_ = true;
    exposureReadbackValid_ = false;
    lastAdaptedExposure_ = 1.0f;
    lastAvgLuminance_ = 0.18f;
    prevHiZValid_ = false;
    currHiZSlot_ = 0;
    taaHistoryValid_ = false;
    currTaaSlot_ = 0;
    prevJitterX_ = 0.0f;
    prevJitterY_ = 0.0f;
    hasPrevViewProj_ = false;
    instancesDirty_ = false;
    pointLightsDirty_ = false;
    gpuStatsValid_ = false;
    lastGpuCullStats_ = {};
    tlasBuiltOnce_ = false;
    tlasBuildCount_ = 0;
    tlasUpdateCount_ = 0;
    bindlessSamplerSlot_ = 0;
    bindlessMaterialBufSlot_ = 0;
    bindlessIblIrrSlot_ = 0;
    bindlessIblPrefilterSlot_ = 0;
    bindlessIblBrdfSlot_ = 0;
    bindlessPointLightBufSlot_ = 0;
    currentOutputFormat_ = rhi::Format::Undefined;
    initialized_ = false;
}

}  // namespace renderer
