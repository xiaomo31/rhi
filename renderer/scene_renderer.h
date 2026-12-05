#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "renderer/graph/gpu_profiler.h"
#include "renderer/graph/render_graph.h"
#include "renderer/passes/cinematic_post_pass.h"
#include "renderer/passes/clustered_light_pass.h"
#include "renderer/passes/csm_shadow_pass.h"
#include "renderer/passes/local_shadow_pass.h"
#include "renderer/passes/debug_hud_pass.h"
#include "renderer/passes/gi_pass.h"
#include "renderer/passes/gpu_driven_culler.h"
#include "renderer/passes/gtao_pass.h"
#include "renderer/passes/hiz_pyramid_pass.h"
#include "renderer/passes/ibl_baker.h"
#include "renderer/passes/meshlet_pass.h"
#include "renderer/passes/post_process_pass.h"
#include "renderer/passes/skinning_pass.h"
#include "renderer/passes/skybox_pass.h"
#include "renderer/passes/ssr_pass.h"
#include "renderer/passes/velocity_pass.h"
#include "renderer/passes/volumetric_fog_pass.h"
#include "renderer/scene/fps_camera.h"
#include "renderer/scene/gltf_animator.h"
#include "rhi/core/rhi.h"

namespace renderer {

struct alignas(16) PointLightGpu {
    float posAndRadius[4] = {0.0f, 3.0f, 0.0f, 12.0f};      // xyz = 世界位置, w = 作用半径
    float colorAndIntensity[4] = {1.0f, 0.9f, 0.8f, 4.0f};  // rgb = 线性颜色, w = 光强
};
static_assert(sizeof(PointLightGpu) == 32, "PointLightGpu must match std430 layout");

enum class DebugViewMode : uint32_t {
    Final = 0,
    Depth = 1,
    WorldNormal = 2,
    Albedo = 3,
    RoughnessMetal = 4,
    Shadow = 5,
    AmbientOcclusion = 6,
    MeshletCluster = 7,
    Ssr = 8,
    LightClusterHeatmap = 9,
    Velocity = 10,
    Volumetric = 11,
    GlobalIllumination = 12,
    DepthOfField = 13,
    RtReflections = 14,
    SvgfVariance = 15,
    Count = 16,
};

inline const char* DebugViewModeName(DebugViewMode mode) noexcept {
    switch (mode) {
        case DebugViewMode::Final: return "FINAL";
        case DebugViewMode::Depth: return "DEPTH";
        case DebugViewMode::WorldNormal: return "NORMAL";
        case DebugViewMode::Albedo: return "ALBEDO";
        case DebugViewMode::RoughnessMetal: return "ROUGH-METAL";
        case DebugViewMode::Shadow: return "SHADOW";
        case DebugViewMode::AmbientOcclusion: return "GTAO-AO";
        case DebugViewMode::MeshletCluster: return "MESHLET";
        case DebugViewMode::Ssr: return "SSR";
        case DebugViewMode::LightClusterHeatmap: return "CLUSTERS";
        case DebugViewMode::Velocity: return "VELOCITY";
        case DebugViewMode::Volumetric: return "VOLUMETRIC";
        case DebugViewMode::GlobalIllumination: return "GI";
        case DebugViewMode::DepthOfField: return "DOF-COC";
        case DebugViewMode::RtReflections: return "RT-REFL";
        case DebugViewMode::SvgfVariance: return "VARIANCE";
        case DebugViewMode::Count: break;
    }
    return "FINAL";
}

struct SceneRendererConfig {
    uint32_t instanceCount = 64;
    uint32_t workerContextCount = 2;      // >1 时启用 RenderGraph::ExecuteParallel 多上下文并行录制
    bool useSecondaryInOpaquePass = true; // 主不透明通道内使用 Secondary CommandList 并行分片
    bool forceCpuCullingFallback = false;
    bool enableHudOverlay = true;
    bool enableCulledDiagnosticPass = true;

    // 高阶渲染特性开关（启用后按后端 Caps 自动协商激活，设备不支持时优雅降级）
    bool enableBindlessMaterials = false; // M8 BindlessHeap 多材质 GGX PBR 着色
    bool enableRayTracedShadows = false;  // M9 动态 BLAS/TLAS + RayQuery 阴影与环境光遮蔽
    bool enableMeshletPipeline = false;   // R-03 Task + Mesh Shader 两级 GPU-Driven 剔除与渲染

    // 方向二：两阶段 Hi-Z 遮挡剔除 + RA-R-02 DrawIndexedIndirectCount + 异步 GPU 真实统计回读
    bool enableHiZOcclusionCulling = false; // 构建 Hi-Z 深度金字塔并在 Compute/Task 中执行遮挡剔除
    bool enableTwoPhaseHiZ = true;          // 启用两阶段补绘（当上一帧遮挡体移开时本帧零闪现恢复）
    bool enableGpuStatsReadback = false;    // 非阻塞 ReadbackManager 异步回读真实 GPU 可见数/剔除数

    // 方向一：实时光照与画质进阶（Compute IBL + Skybox + TBN 法线贴图 + 多点光源 + 软阴影降噪 + Bloom + TAA）
    bool enableIbl = false;                 // 启动期一次性 Compute 烘焙 Split-Sum IBL（天空/辐照度/预滤波/BRDF LUT）
    float iblIntensity = 1.0f;              // IBL 环境光增益
    bool enableSkybox = false;              // 渲染程序化大气 / Compute SkyEnv 天空盒背景（远平面 Early-Z 零过绘）
    float skyboxExposure = 1.0f;            // 天空盒背景亮度倍率
    bool enableNormalMapping = false;       // 切线空间法线贴图 TBN 扰动
    bool enablePointLights = false;         // 多点光源动态 SSBO（最多 16 盏）
    bool enableSoftShadows = false;         // 4-tap IGN 旋转泊松盘软阴影 + 3x3 深度感知双边降噪
    float softShadowConeAngle = 0.065f;     // 太阳软阴影半影张角（弧度）
    bool enableBloom = false;               // 5 级半分辨率 Mip-Chain Bloom 泛光
    float bloomThreshold = 0.95f;           // Bloom 亮部提取阈值
    float bloomIntensity = 0.35f;           // Bloom 合成强度
    bool enableTaa = false;                 // Halton(2,3) 抖动 + 深度重投影 + 3x3 AABB 钳位 TAA

    // M10：真实感画质闭环（sRGB 色彩空间 + Mipmap/各向异性 + GTAO 接触遮蔽 + Compute 自动曝光 + 外部 .hdr 环境贴图）
    bool enableSrgbTextures = false;        // 颜色贴图（BaseColor/Emissive）使用 RGBA8UnormSrgb 硬件 sRGB->Linear 解码
    bool enableMipmaps = false;             // 生成完整 Mipmap 链（sRGB 感知线性降采样）并开启各向异性过滤
    uint32_t maxAnisotropy = 8;             // 各向异性过滤上限（自动钳制至 Caps.maxSamplerAnisotropy）
    bool enableGtao = false;                // 屏幕空间地平线环境光遮蔽（GTAO）+ 3x3 深度感知双边模糊
    float gtaoRadius = 1.35f;               // GTAO 世界空间采样半径
    float gtaoIntensity = 1.35f;            // GTAO 对比度幂次
    float gtaoStrength = 0.85f;             // GTAO 叠加权重 [0, 1]
    bool enableAutoExposure = false;        // Compute 256-bin Log2 亮度直方图 + 时域人眼自适应曝光
    float autoExposureKeyValue = 0.24f;     // 目标中灰键值（越大画面越亮）
    float autoExposureMin = 0.22f;          // 自动曝光倍率下限
    float autoExposureMax = 3.20f;          // 自动曝光倍率上限
    float autoExposureSpeed = 3.0f;         // 时域适应速度（1/s）
    std::string hdrEnvironmentPath;         // 可选 Radiance .hdr 等距柱状环境贴图路径（为空时使用程序化天空）

    // M11：GPU Pass 级时间戳性能剖析器 + RenderGraph 拓扑导出 + 中间缓冲可视化调试视图
    bool enableGpuProfiler = true;          // 开启 RenderGraph 逐 Pass GPU 时间戳非阻塞剖析
    bool showProfilerHud = true;            // 在 DebugHudPass 右上角显示 GPU 耗时排行与帧时波形
    DebugViewMode debugView = DebugViewMode::Final;  // 实时渲染可视化诊断模式

    // M12：3 级 CSM 级联阴影 + Clustered Forward+ 256 多光源（点光+聚光灯）+ Hi-Z 屏幕空间反射 (SSR)
    bool enableCsmShadows = false;          // 3 级纹素对齐级联阴影贴图 + 9-tap IGN 旋转 PCF（无光追硬件通用）
    bool preferCsmOverRayQuery = false;     // 同时开启 RayQuery 与 CSM 时优先以 CSM 作为主阴影源（便于实机对比）
    uint32_t csmMapSize = 1024;             // 单级阴影贴图分辨率（256..2048）
    float csmMaxDistance = 48.0f;           // 级联阴影最大覆盖距离
    float csmPcfRadius = 1.75f;             // PCF 软阴影采样半径（纹素）
    bool enableClusteredLighting = false;   // 16x9x24 3D 视锥分簇 Forward+ 光照剔除（最多 256 盏点光/聚光灯）
    std::vector<passes::ClusterLightGpu> initialClusterLights;  // 可选初始 Clustered 光源表（空时自动生成 24 盏展示光源）
    bool enableSsr = false;                 // Hi-Z 层级加速屏幕空间反射 + 粗糙度感知 3x3 双边合成
    float ssrMaxDistance = 24.0f;           // SSR 最大光线步进世界距离
    float ssrMaxRoughness = 0.65f;          // 参与 SSR 追踪的最大表面粗糙度
    float ssrThickness = 0.45f;             // 屏幕空间深度厚度容差
    float ssrIntensity = 0.85f;             // SSR 反射合成强度

    // M13：动态场景、glTF 2.0 节点层级关键帧动画 + GPU Compute 骨骼蒙皮 + 动态 BLAS 重建
    bool enableAnimation = true;            // 载入含动画/蒙皮 glTF 时启用实时关键帧与 GPU 蒙皮
    float animationSpeed = 1.0f;            // 动画播放速率倍率
    bool animationPaused = false;           // 启动时是否暂停动画（可运行期 M 键切换）

    // M14：逐像素动态运动矢量（零重影动画 TAA）+ Froxel 3D 体积雾与实时光束（God Rays）
    bool enableMotionVectors = true;        // 开启 TAA 时同步渲染 RG16Float 逐像素动态运动矢量缓冲
    bool enableVolumetricFog = false;       // 96x54x48 3D Froxel 体积雾与实时光束（支持 RayQuery / CSM + Clustered 聚光灯）
    float volumetricFogDensity = 0.012f;    // 基础体积雾密度
    float volumetricFogHeightFalloff = 0.30f;  // 高度指数衰减系数
    float volumetricFogAnisotropy = 0.65f;  // Henyey-Greenstein 前向散射各向异性系数 g
    float volumetricFogStrength = 1.0f;     // 体积雾合成强度倍率
    float volumetricFogNear = 0.5f;         // Froxel 近裁面距离
    float volumetricFogFar = 42.0f;         // Froxel 远裁面距离

    // M15：实时动态全局光照（半分辨率 SSGI + RayQuery 混合漫反射反弹 + 时空双边降噪）+ 清漆/折射材质
    bool enableGi = false;                  // 开启实时动态漫反射 GI（含颜色溢色与时空降噪）
    float giIntensity = 1.15f;              // GI 间接光叠加强度
    float giMaxDistance = 8.0f;             // GI 追踪最大世界距离
    float giThickness = 0.55f;              // 屏幕空间深度厚度容差

    // M16：电影级相机后处理（Tile-based 动态运动模糊 + 物理散景景深 DOF + TAAU 时域超分/DRS + AgX & 3D LUT Color Grading）
    bool enableMotionBlur = false;          // TileMax+NeighborMax+McGuire 深度感知双向动态运动模糊
    float motionBlurShutter = 0.75f;        // 运动模糊快门倍率
    float motionBlurMaxPixels = 24.0f;      // 运动模糊最大像素半径
    bool enableDof = false;                 // 物理薄透镜 CoC + 半分辨率 16-tap Vogel Disk 散景景深
    float dofFocusDistance = 10.5f;         // 对焦距离（米）
    float dofFocusRange = 3.5f;             // 景深过渡范围（米）
    float dofMaxBokehRadius = 10.0f;        // 最大散景光圈半径（全分辨率像素）
    float dofBokehBoost = 0.28f;            // 高亮光斑散景权重增益
    float dofStrength = 1.0f;               // 景深合成强度 [0..1]
    float renderScale = 1.0f;               // 内部渲染比例 [0.5..1.0]，<1.0 且开启 TAA 时激活 TAAU 时域超分
    bool enableDynamicResolution = false;   // 基于 GPU Profiler 耗时自动调节渲染比例的动态分辨率缩放 (DRS)
    float drsTargetFrameMs = 10.0f;         // DRS 目标 GPU 帧预算（毫秒）
    float drsMinScale = 0.60f;              // DRS 最小渲染比例下限
    passes::ToneMapOperator toneMapOperator = passes::ToneMapOperator::Aces;
    passes::ColorGradingPreset colorGradingPreset = passes::ColorGradingPreset::Neutral;
    float colorLutStrength = 1.0f;          // 非 Neutral LUT 预设时的 3D LUT 混合强度 [0..1]
    float colorTemperature = 0.0f;          // 白平衡色温偏移 [-1..1]
    float colorTint = 0.0f;                 // 白平衡色调偏移 [-1..1]
    float colorSaturation = 1.0f;           // 饱和度 [0..2]
    float colorContrast = 1.0f;             // 对比度 [0.5..2]
    float chromaticAberration = 0.0f;       // 镜头边缘径向色散强度 [0..2]
    float filmGrainStrength = 0.0f;         // 时域胶片颗粒强度 [0..0.2]

    // M17：混合硬件光追反射（SSR → RayQuery 回退）+ 局部聚光灯/点光源实时阴影（RayQuery / 2x2 Shadow Atlas）
    bool enableRtReflections = false;       // 在 SSR 未命中/边缘/背向相机时自动回落至硬件 RayQuery TLAS 反射
    bool enableLocalLightShadows = false;   // 为 Clustered Forward+ 最亮 4 盏聚光灯/点光源启用实时阴影（同步接入体积雾）
    bool preferLocalShadowAtlas = false;    // 即使支持 RayQuery 也强制使用 2x2 1024x1024 透视阴影图集（便于对比验证）

    // M18：动态太阳方向（默认 45° 方位角 / 53.4° 高度角，等价原 {0.42, 0.80, 0.42}）供交互式调试 UI 实时扫光
    float sunAzimuthDeg = 45.0f;
    float sunElevationDeg = 53.4f;

    // M19：SVGF 方差引导时空降噪（GI 3 级 À-Trous Wavelet + 混合 RT 反射时域方差降噪）
    bool enableSvgf = true;

    // 可选 glTF 2.0 / GLB 场景路径（为空时使用内置程序化立方体场景）
    std::string gltfModelPath;

    // 可选自定义程序化立方体实例列表（非空且 gltfModelPath 为空时覆盖内置环形布局，便于遮挡/压力测试）
    std::vector<gpu_driven::GpuInstanceInput> customProceduralInstances;

    // 可选初始点光源列表（enablePointLights=true 且为空时自动填充 3 盏展示点光源）
    std::vector<PointLightGpu> initialPointLights;

    static SceneRendererConfig HighEnd() noexcept {
        SceneRendererConfig cfg{};
        cfg.enableBindlessMaterials = true;
        cfg.enableRayTracedShadows = true;
        cfg.enableMeshletPipeline = true;
        return cfg;
    }
};

struct SceneFrameTextState {
    bool imeActive = false;
    std::string imePreedit;
    uint32_t imeCursorOffset = 0;
    uint32_t imeSelectionLength = 0;
    std::string committedText;
    uint32_t droppedFileCount = 0;
};

struct SceneRendererStats {
    graph::RenderGraphStats graph{};
    uint64_t cmdContextHits = 0;
    uint64_t cmdContextMisses = 0;
    uint64_t descriptorCacheHits = 0;
    uint64_t descriptorCacheMisses = 0;
    uint64_t resourcePoolBufferHits = 0;
    uint64_t resourcePoolBufferMisses = 0;
    uint64_t resourcePoolTextureHits = 0;
    uint64_t resourcePoolTextureMisses = 0;
    uint32_t totalInstances = 0;
    uint32_t visibleInstances = 0;
    uint32_t totalMeshlets = 0;
    bool gltfLoaded = false;
    bool gpuDrivenActive = false;
    bool bindlessActive = false;
    bool rayTracedShadowsActive = false;
    bool meshletActive = false;
    bool meshletIndirectActive = false;
    bool hizOcclusionActive = false;
    bool twoPhaseHiZActive = false;
    bool multiDrawIndirectCountActive = false;
    bool gpuStatsValid = false;
    uint32_t gpuVisibleInstances = 0;
    uint32_t gpuFrustumCulled = 0;
    uint32_t gpuHiZCulled = 0;
    uint32_t gpuVisibleMeshlets = 0;
    bool iblActive = false;
    bool skyboxActive = false;
    bool normalMappingActive = false;
    bool pointLightsActive = false;
    uint32_t activePointLightCount = 0;
    bool softShadowsActive = false;
    bool bloomActive = false;
    bool taaActive = false;
    bool srgbTexturesActive = false;
    bool mipmapsActive = false;
    bool gtaoActive = false;
    bool autoExposureActive = false;
    bool externalHdrEnvActive = false;
    bool exposureReadbackValid = false;
    float adaptedExposure = 1.0f;
    float avgLuminance = 0.18f;
    uint32_t opaqueInstanceCount = 0;
    uint32_t alphaMaskedInstanceCount = 0;
    uint32_t doubleSidedInstanceCount = 0;
    uint32_t transparentInstanceCount = 0;
    uint32_t tlasBuildCount = 0;
    uint32_t tlasUpdateCount = 0;
    // M11：GPU 时间戳剖析与当前可视化视图统计
    bool gpuProfilerActive = false;
    bool gpuProfileValid = false;
    double gpuTotalMs = 0.0;
    double gpuSpanMs = 0.0;
    DebugViewMode debugView = DebugViewMode::Final;
    // M12：CSM 级联阴影 + Clustered Forward+ + Hi-Z SSR 状态
    bool csmShadowsActive = false;
    bool clusteredLightingActive = false;
    uint32_t activeClusterLightCount = 0;
    bool ssrActive = false;
    // M13：glTF 关键帧动画 + GPU Compute 骨骼蒙皮 + 动态 BLAS 重建统计
    bool animationActive = false;
    bool gpuSkinningActive = false;
    bool animationPaused = false;
    float animationTimeSec = 0.0f;
    float animationDurationSec = 0.0f;
    float animationSpeed = 1.0f;
    uint32_t animationBoneCount = 0;
    uint32_t dynamicBlasRebuildCount = 0;
    // M14：逐像素动态运动矢量 + Froxel 3D 体积雾状态
    bool motionVectorsActive = false;
    bool volumetricFogActive = false;
    bool volumetricRayQueryActive = false;
    // M15：实时动态 GI + 清漆/折射材质统计
    bool giActive = false;
    bool giRayQueryActive = false;
    uint32_t clearcoatMaterialCount = 0;
    uint32_t transmissiveInstanceCount = 0;
    // M16：电影级后处理、TAAU 时域超分与色彩管理统计
    bool motionBlurActive = false;
    bool dofActive = false;
    bool taauUpscalingActive = false;
    float activeRenderScale = 1.0f;
    uint32_t internalRenderWidth = 0;
    uint32_t internalRenderHeight = 0;
    passes::ToneMapOperator toneMapOperator = passes::ToneMapOperator::Aces;
    passes::ColorGradingPreset colorGradingPreset = passes::ColorGradingPreset::Neutral;
    // M17：混合硬件光追反射与局部光源实时阴影统计
    bool rtReflectionsActive = false;
    bool localLightShadowsActive = false;
    bool localLightShadowRayQueryActive = false;
    uint32_t activeLocalShadowLightCount = 0;
    // M19：SVGF 方差引导时空降噪与高阶材质扩展统计
    bool svgfActive = false;
    uint32_t advancedPbrMaterialCount = 0;
};

// 新一代端到端场景渲染器：
// 串联 RenderGraph（含 R-01 Async Compute 重叠与 AccelerationStructure 依赖调度）、
// CommandContext、阶段拆分 DescriptorCache、ResourcePool、Bindless 多材质 GGX PBR、
// Compute 预计算 Split-Sum IBL、切线空间法线贴图 TBN、多点光源、动态 BLAS/TLAS + RayQuery 软阴影与双边降噪、
// R-03 数据驱动 Task+Mesh GPU-Driven 管线、两阶段 Hi-Z 遮挡剔除、RA-R-02 DrawIndexedIndirectCount、
// 异步 GPU 统计回读、Mip-Chain Bloom + TAA 后处理链、glTF 2.0/GLB 资产加载与自绘 HUD/IME 叠加层。
// 严格仅依赖 rhi/core 与标准库，零原生 API 类型，帧内零全局阻塞。
class SceneRenderer {
public:
    static constexpr uint32_t kPbrMaterialCount = 4;
    static constexpr uint32_t kMaxPointLights = 16;

    SceneRenderer(rhi::Device& device, rhi::Handle<rhi::SwapChain> swapChain = {},
                  const SceneRendererConfig& config = {});
    ~SceneRenderer();

    [[nodiscard]] rhi::Result Initialize(
        rhi::Format offscreenTargetFormat = rhi::Format::RGBA8Unorm);

    // 推进相机漫游输入与自绘文本/IME 状态
    void UpdateCamera(const scene::CameraInputState& input, float dtSeconds) noexcept;
    void SetTextOverlayState(const SceneFrameTextState& textState);

    // 动态更新单个实例的世界包围球（帧内经池化 Upload 缓冲异步同步到 GPU，零 WaitIdle）
    void UpdateInstanceBound(uint32_t instanceIdx, float cx, float cy, float cz,
                             float radius) noexcept;

    // 动态更新点光源列表（最多 kMaxPointLights 盏，帧内异步同步到 GPU，零 WaitIdle）
    void SetPointLights(std::span<const PointLightGpu> lights);

    // M12：动态更新 Clustered Forward+ 光源列表（最多 256 盏点光/聚光灯，帧内异步同步，零 WaitIdle）
    void SetClusterLights(std::span<const passes::ClusterLightGpu> lights);

    scene::FpsCamera& GetCamera() noexcept { return camera_; }
    const scene::FpsCamera& GetCamera() const noexcept { return camera_; }
    const SceneRendererConfig& GetConfig() const noexcept { return config_; }

    // 交换链帧渲染入口（Acquire -> RenderGraph 多通道录制提交 -> Present）
    [[nodiscard]] rhi::Result RenderFrame(uint64_t frameIndex, float dtSeconds = 0.01667f);

    // 离屏纹理渲染入口（供无窗口自动化像素一致性与回读验证使用）
    [[nodiscard]] rhi::Result RenderToTexture(uint64_t frameIndex, float dtSeconds,
                                              rhi::Handle<rhi::Texture> targetTexture,
                                              rhi::ResourceState targetFinalState,
                                              rhi::SubmissionToken* outToken = nullptr);

    void OnResize(uint32_t width, uint32_t height);
    void ShutdownResources();

    // M11：运行期零卡顿切换可视化视图、GPU 剖析面板与导出拓扑/Chrome Trace
    void SetDebugViewMode(DebugViewMode mode) noexcept;
    DebugViewMode GetDebugViewMode() const noexcept { return currentDebugView_; }
    void CycleDebugViewMode() noexcept;
    void SetShowProfilerHud(bool show) noexcept { showProfilerHud_ = show; }
    bool GetShowProfilerHud() const noexcept { return showProfilerHud_; }
    bool IsGpuProfilerActive() const noexcept { return gpuProfiler_.IsEnabled(); }
    const graph::GpuProfilerSnapshot& GetLastGpuProfile() const noexcept {
        return gpuProfiler_.GetLastSnapshot();
    }
    std::string ExportRenderGraphDot() const { return renderGraph_.ExportGraphvizDot(); }
    std::string ExportRenderGraphMermaid() const { return renderGraph_.ExportMermaid(); }
    std::string ExportChromeTraceJson() const { return gpuProfiler_.ExportChromeTraceJson(); }

    // M13：运行期零卡顿控制 glTF 动画播放、倍速与确定性时间定位
    void SetAnimationPaused(bool paused) noexcept;
    bool IsAnimationPaused() const noexcept { return animator_.IsPaused(); }
    void SetAnimationSpeed(float speed) noexcept;
    float GetAnimationSpeed() const noexcept { return animator_.GetPlaybackSpeed(); }
    void SetAnimationTime(float seconds) noexcept;
    float GetAnimationTime() const noexcept { return animator_.GetCurrentTime(); }
    float GetAnimationDuration() const noexcept { return animator_.GetDuration(); }
    bool IsAnimationActive() const noexcept { return animationActive_; }
    bool IsGpuSkinningActive() const noexcept { return gpuSkinningActive_; }
    uint32_t GetAnimationBoneCount() const noexcept { return animator_.GetBoneCount(); }
    bool IsMotionVectorsActive() const noexcept { return motionVectorsActive_; }
    bool IsVolumetricFogActive() const noexcept { return volumetricFogActive_; }
    bool IsVolumetricRayQueryActive() const noexcept {
        return volumetricFogActive_ && volumetricFogPass_.IsRayQueryInjectSupported() &&
               rayTracedShadowsActive_ && !config_.preferCsmOverRayQuery;
    }
    bool IsGiActive() const noexcept { return giActive_; }
    bool IsGiRayQueryActive() const noexcept {
        return giActive_ && giPass_.IsRayQueryGiSupported() && rayTracedShadowsActive_ &&
               !config_.preferCsmOverRayQuery;
    }

    // 运行期零重建即时开关（避免销毁/重建 SceneRenderer 引起卡顿与历史重置闪屏；
    // 若对应 Pass/Surface MRT 未在初始化期建立则返回 false，由调用方按需回退重建）
    bool SetGiEnabled(bool enabled) noexcept;
    bool SetSsrEnabled(bool enabled) noexcept;
    bool SetVolumetricFogEnabled(bool enabled) noexcept;

    // M16：运行期零重建即时调节电影级后处理、TAAU 渲染比例、色调映射与 3D LUT 风格
    bool SetMotionBlurEnabled(bool enabled) noexcept;
    bool SetDofEnabled(bool enabled) noexcept;
    void SetDofFocus(float focusDistance, float focusRange) noexcept;
    void SetRenderScale(float scale) noexcept;
    float GetRenderScale() const noexcept { return currentRenderScale_; }
    void SetToneMapOperator(passes::ToneMapOperator op) noexcept;
    passes::ToneMapOperator GetToneMapOperator() const noexcept { return toneMapOperator_; }
    void CycleToneMapOperator() noexcept;
    void SetColorGradingPreset(passes::ColorGradingPreset preset) noexcept;
    passes::ColorGradingPreset GetColorGradingPreset() const noexcept {
        return colorGradingPreset_;
    }
    void CycleColorGradingPreset() noexcept;
    bool IsMotionBlurActive() const noexcept { return motionBlurActive_; }
    bool IsDofActive() const noexcept { return dofActive_; }

    // M17：运行期零重建即时开关混合硬件光追反射与局部光源实时阴影
    bool SetRtReflectionsEnabled(bool enabled) noexcept;
    bool SetLocalLightShadowsEnabled(bool enabled) noexcept;
    bool IsRtReflectionsActive() const noexcept { return rtReflectionsActive_; }
    bool IsLocalLightShadowsActive() const noexcept { return localLightShadowsActive_; }

    // M19：运行期零重建即时开关 SVGF 方差引导时空降噪（GI + 混合 RT 反射）
    void SetSvgfEnabled(bool enabled) noexcept;
    bool IsSvgfActive() const noexcept { return svgfActive_; }

    // M18：运行期零重建实时参数调节器（供交互式调试 UI 与 JSON 预设热应用使用）
    void SetSunAngles(float azimuthDeg, float elevationDeg) noexcept;
    void SetIblIntensity(float intensity) noexcept;
    void SetGtaoStrength(float strength) noexcept;
    void SetGiIntensity(float intensity) noexcept;
    void SetSsrIntensity(float intensity) noexcept;
    void SetVolumetricFogParams(float density, float anisotropy, float strength) noexcept;
    void SetMotionBlurParams(float shutter, float maxPixels) noexcept;
    void SetDofParams(float focusDistance, float focusRange, float maxBokehRadius,
                      float strength) noexcept;
    void SetBloomParams(float threshold, float intensity) noexcept;
    void SetAutoExposureKey(float keyValue) noexcept;
    void SetDynamicResolutionEnabled(bool enabled) noexcept;
    void SetColorGradingParams(float lutStrength, float temperature, float tint, float saturation,
                               float contrast) noexcept;
    void SetLensEffects(float chromaticAberration, float filmGrain) noexcept;
    void ApplyLivePresetConfig(const SceneRendererConfig& preset) noexcept;
    void SetCustomOverlayVertices(std::span<const passes::HudVertex> verts);

    SceneRendererStats GetLastFrameStats() const noexcept { return lastStats_; }
    bool IsGpuDrivenActive() const noexcept {
        return meshletPass_.IsMeshletActive() || culler_.IsGpuDrivenActive();
    }
    bool IsBindlessActive() const noexcept { return bindlessActive_; }
    bool IsRayTracedShadowsActive() const noexcept { return rayTracedShadowsActive_; }
    bool IsMeshletActive() const noexcept { return meshletPass_.IsMeshletActive(); }
    bool IsHiZOcclusionActive() const noexcept { return hizOcclusionActive_; }
    bool IsMultiDrawIndirectCountActive() const noexcept {
        return culler_.IsMultiDrawIndirectCountActive();
    }
    bool IsIblActive() const noexcept { return iblActive_; }
    bool IsSkyboxActive() const noexcept { return skyboxActive_; }
    bool IsNormalMappingActive() const noexcept { return normalMappingActive_; }
    bool IsPointLightsActive() const noexcept { return pointLightsActive_; }
    bool IsSoftShadowsActive() const noexcept { return softShadowsActive_; }
    bool IsBloomActive() const noexcept { return bloomActive_; }
    bool IsTaaActive() const noexcept { return taaActive_; }
    bool IsSrgbTexturesActive() const noexcept { return srgbTexturesActive_; }
    bool IsMipmapsActive() const noexcept { return mipmapsActive_; }
    bool IsGtaoActive() const noexcept { return gtaoActive_; }
    bool IsAutoExposureActive() const noexcept { return autoExposureActive_; }
    bool IsExternalHdrEnvActive() const noexcept { return externalHdrEnvActive_; }
    bool IsCsmShadowsActive() const noexcept { return csmShadowsActive_; }
    bool IsClusteredLightingActive() const noexcept { return clusteredLightingActive_; }
    bool IsSsrActive() const noexcept { return ssrActive_; }
    bool IsGltfLoaded() const noexcept { return gltfLoaded_; }
    uint32_t GetTotalMeshletCount() const noexcept { return totalClusterCount_; }
    uint32_t GetTransparentInstanceCount() const noexcept {
        return static_cast<uint32_t>(transparentInstances_.size());
    }

private:
    struct CachedViewEntry {
        uint32_t generation = 0;
        rhi::Handle<rhi::TextureView> view{};
    };

    [[nodiscard]] rhi::Result ExecuteFrameGraph(
        uint64_t frameIndex, float dtSeconds, uint32_t width, uint32_t height,
        rhi::Format outputFormat, bool isSwapChainTarget, uint32_t swapImageIndex,
        const rhi::SubmissionToken& swapImageReady, rhi::Handle<rhi::Texture> targetTex,
        rhi::ResourceState targetFinalState, rhi::SubmissionToken* outFinalToken);

    [[nodiscard]] rhi::Result EnsureOutputPipelines(rhi::Format outputFormat);
    rhi::Handle<rhi::TextureView> GetOrCreatePooledView(
        std::unordered_map<uint32_t, CachedViewEntry>& cache, rhi::Handle<rhi::Texture> tex,
        rhi::Format format, const char* debugName);

    rhi::Device& device_;
    rhi::Handle<rhi::SwapChain> swapChain_{};
    SceneRendererConfig config_{};
    bool initialized_ = false;

    bool anyHighEndRequested_ = false;
    bool useHighEndShading_ = false;
    bool bindlessActive_ = false;
    bool rayTracedShadowsActive_ = false;
    bool hizOcclusionActive_ = false;
    bool twoPhaseHiZActive_ = false;
    bool gpuStatsReadbackActive_ = false;
    bool iblActive_ = false;
    bool skyboxActive_ = false;
    bool normalMappingActive_ = false;
    bool pointLightsActive_ = false;
    bool softShadowsActive_ = false;
    bool bloomActive_ = false;
    bool taaActive_ = false;
    bool srgbTexturesActive_ = false;
    bool mipmapsActive_ = false;
    bool gtaoActive_ = false;
    bool autoExposureActive_ = false;
    bool externalHdrEnvActive_ = false;
    bool csmShadowsActive_ = false;
    bool clusteredLightingActive_ = false;
    bool ssrActive_ = false;
    bool clusterLightsDirty_ = false;
    bool animationActive_ = false;
    bool gpuSkinningActive_ = false;
    bool manualAnimTimePending_ = false;
    uint32_t totalSceneVertexCount_ = 0;
    uint32_t dynamicBlasRebuildCount_ = 0;
    bool motionVectorsActive_ = false;
    bool volumetricFogActive_ = false;
    bool giActive_ = false;
    bool motionBlurActive_ = false;
    bool dofActive_ = false;
    bool rtReflectionsActive_ = false;
    bool localLightShadowsActive_ = false;
    bool svgfActive_ = true;
    uint32_t activeLocalShadowLightCount_ = 0;
    bool localShadowModeWasRt_ = false;
    float currentRenderScale_ = 1.0f;
    float dofFocusDistance_ = 10.5f;
    float dofFocusRange_ = 3.5f;
    passes::ToneMapOperator toneMapOperator_ = passes::ToneMapOperator::Aces;
    passes::ColorGradingPreset colorGradingPreset_ = passes::ColorGradingPreset::Neutral;
    bool useSurfaceMrt_ = false;
    bool giHistoryValid_ = false;
    uint32_t currGiSlot_ = 0;
    bool ssrSvgfHistoryValid_ = false;
    uint32_t currSsrSvgfSlot_ = 0;
    bool hasTransmissiveMaterials_ = false;
    uint32_t clearcoatMaterialCount_ = 0;
    uint32_t transmissiveInstanceCount_ = 0;
    uint32_t advancedPbrMaterialCount_ = 0;
    bool prevVertexValid_ = false;
    bool volFogHistoryValid_ = false;
    uint32_t currVolFogSlot_ = 0;
    float prevCamPos_[3] = {0.0f, 3.2f, 10.5f};
    float prevCamForward_[3] = {0.0f, 0.0f, -1.0f};
    bool autoExposureResetPending_ = true;
    bool exposureReadbackValid_ = false;
    float lastAdaptedExposure_ = 1.0f;
    float lastAvgLuminance_ = 0.18f;
    DebugViewMode currentDebugView_ = DebugViewMode::Final;
    bool showProfilerHud_ = true;
    bool tlasBuiltOnce_ = false;
    uint32_t tlasBuildCount_ = 0;
    uint32_t tlasUpdateCount_ = 0;

    bool prevHiZValid_ = false;
    uint32_t currHiZSlot_ = 0;
    bool taaHistoryValid_ = false;
    uint32_t currTaaSlot_ = 0;
    float prevJitterX_ = 0.0f;
    float prevJitterY_ = 0.0f;
    scene::Mat4 prevViewProj_{};
    bool hasPrevViewProj_ = false;
    bool instancesDirty_ = false;
    bool pointLightsDirty_ = false;

    bool gpuStatsValid_ = false;
    gpu_driven::GpuCullStats lastGpuCullStats_{};

    rhi::Format hdrFormat_ = rhi::Format::RGBA16Float;
    rhi::Format depthFormat_ = rhi::Format::D32Float;
    rhi::Format currentOutputFormat_ = rhi::Format::Undefined;

    scene::FpsCamera camera_{};
    SceneFrameTextState textState_{};
    SceneRendererStats lastStats_{};

    std::unique_ptr<rhi::DescriptorCache> descriptorCache_;
    std::unique_ptr<rhi::ResourcePool> resourcePool_;
    graph::GpuProfiler gpuProfiler_;
    graph::RenderGraph renderGraph_;
    gpu_driven::IndirectDrawDispatcher culler_;
    passes::MeshletPass meshletPass_;
    passes::HiZPyramidPass hizPass_;
    passes::GtaoPass gtaoPass_;
    passes::CsmShadowPass csmPass_;
    passes::LocalShadowPass localShadowPass_;
    passes::ClusteredLightPass clusteredLightPass_;
    passes::SsrPass ssrPass_;
    passes::IblBaker iblBaker_;
    passes::SkyboxPass skyboxPass_;
    passes::SkinningPass skinningPass_;
    passes::VelocityPass velocityPass_;
    passes::VolumetricFogPass volumetricFogPass_;
    passes::GiPass giPass_;
    passes::CinematicPostPass cinematicPass_;
    passes::PostProcessPass postPass_;
    passes::DebugHudPass hudPass_;
    scene::GltfAnimator animator_;

    struct FrameSlot {
        std::vector<std::unique_ptr<rhi::CommandContext>> workerContexts;
        std::vector<std::unique_ptr<rhi::CommandContext>> secondaryContexts;
        std::vector<rhi::SubmissionToken> inFlightTokens;
        rhi::Handle<rhi::Buffer> statsReadbackBuf{};
        rhi::ReadbackTicket statsReadbackTicket{};
        bool statsReadbackPending = false;
        rhi::Handle<rhi::Buffer> exposureReadbackBuf{};
        rhi::ReadbackTicket exposureReadbackTicket{};
        bool exposureReadbackPending = false;
    };
    std::vector<FrameSlot> frameSlots_;

    // 静态常驻场景几何、实例、Meshlet 簇数据与基础纹理
    struct TransparentInstanceRef {
        uint32_t instanceIndex = 0;
        bool doubleSided = false;
    };
    bool gltfLoaded_ = false;
    bool hasSpecialMaterials_ = false;
    uint32_t materialCount_ = kPbrMaterialCount;
    uint32_t standardOpaqueCount_ = 0;
    uint32_t totalClusterCount_ = 0;
    std::vector<gpu_driven::GpuInstanceInput> cpuInstances_;
    std::vector<uint32_t> instanceMeshletCounts_;
    std::vector<uint32_t> instanceBlasIndices_;
    std::vector<uint8_t> instanceIsTransparent_;
    std::vector<uint32_t> doubleSidedOpaqueIndices_;
    std::vector<uint32_t> alphaMaskSingleIndices_;
    std::vector<uint32_t> alphaMaskDoubleIndices_;
    std::vector<TransparentInstanceRef> transparentInstances_;
    std::vector<PointLightGpu> cpuPointLights_;
    std::vector<passes::ClusterLightGpu> cpuClusterLights_;
    rhi::Handle<rhi::Buffer> sceneVertexBuffer_{};
    rhi::Handle<rhi::Buffer> prevSceneVertexBuffer_{};
    rhi::Handle<rhi::Buffer> sceneIndexBuffer_{};
    rhi::Handle<rhi::Buffer> instanceBuffer_{};
    rhi::Handle<rhi::Buffer> meshletDescBuffer_{};
    rhi::Handle<rhi::Buffer> meshletVertIndexBuffer_{};
    rhi::Handle<rhi::Buffer> meshletTriBuffer_{};
    rhi::Handle<rhi::Buffer> meshletClusterBuffer_{};
    rhi::Handle<rhi::Buffer> meshletVisBuffer_{};
    rhi::Handle<rhi::Buffer> gpuStatsBuffer_{};
    rhi::Handle<rhi::Buffer> pointLightBuffer_{};
    rhi::Handle<rhi::Texture> albedoTexture_{};
    rhi::Handle<rhi::TextureView> albedoView_{};
    rhi::Handle<rhi::Sampler> linearSampler_{};
    rhi::Handle<rhi::Sampler> clampSampler_{};

    // Bindless 多材质 GGX PBR / IBL / 点光源资源（M8 + 方向一 + M10）
    rhi::Handle<rhi::BindlessHeap> bindlessHeap_{};
    std::vector<rhi::Handle<rhi::Texture>> pbrTextures_;
    std::vector<uint32_t> pbrTextureMipCounts_;
    std::vector<rhi::Handle<rhi::TextureView>> pbrTextureViews_;
    rhi::Handle<rhi::Buffer> pbrMaterialBuffer_{};
    std::vector<rhi::BindlessIndex> allocatedBindlessIndices_;
    uint32_t bindlessSamplerSlot_ = 0;
    uint32_t bindlessMaterialBufSlot_ = 0;
    uint32_t bindlessIblIrrSlot_ = 0;
    uint32_t bindlessIblPrefilterSlot_ = 0;
    uint32_t bindlessIblBrdfSlot_ = 0;
    uint32_t bindlessPointLightBufSlot_ = 0;
    uint32_t bindlessClusterLightSlot_ = 0;
    uint32_t bindlessClusterGridSlot_ = 0;
    uint32_t bindlessClusterIndexSlot_ = 0;
    rhi::BindlessIndex localShadowBindlessIdx_{};

    // 默认 1x1 白色阴影/AO 回退纹理与动态 BLAS/TLAS + RayQuery 阴影资源（M9 + M13）
    struct BlasPrimitiveRange {
        uint32_t firstVertex = 0;
        uint32_t vertexCount = 0;
        uint32_t firstIndex = 0;
        uint32_t indexCount = 0;
        bool isAnimated = false;
    };
    rhi::Handle<rhi::Texture> defaultShadowAoTex_{};
    rhi::Handle<rhi::TextureView> defaultShadowAoView_{};
    rhi::Handle<rhi::Buffer> blasPositionBuffer_{};
    rhi::Handle<rhi::Buffer> blasIndexBuffer_{};
    std::vector<BlasPrimitiveRange> blasRanges_;
    std::vector<rhi::Handle<rhi::AccelerationStructure>> primitiveBlases_;
    rhi::Handle<rhi::AccelerationStructure> sceneTlas_{};

    // M13：GPU Compute 蒙皮静态输入缓冲（绑定姿态顶点、关节权重与图元归一化参数）
    rhi::Handle<rhi::Buffer> restVertexBuffer_{};
    rhi::Handle<rhi::Buffer> skinInputBuffer_{};
    rhi::Handle<rhi::Buffer> vertexNormParamBuffer_{};
    rhi::Handle<rhi::Shader> rtShadowCs_{};
    rhi::Handle<rhi::BindingLayout> rtShadowBL_{};
    rhi::Handle<rhi::PipelineLayout> rtShadowPL_{};
    rhi::Handle<rhi::Pipeline> rtShadowPipeline_{};

    // 经典阶段拆分绑定布局与多 Pass 着色器/管线
    rhi::Handle<rhi::Shader> depthVs_{};
    rhi::Handle<rhi::Shader> sceneVs_{};
    rhi::Handle<rhi::Shader> sceneFs_{};
    rhi::Handle<rhi::Shader> postVs_{};
    rhi::Handle<rhi::Shader> postFs_{};
    rhi::Handle<rhi::BindingLayout> sceneVertexBL_{};    // Set 0: Vertex Camera UBO + Instance SSBO
    rhi::Handle<rhi::BindingLayout> sceneFragmentBL_{};  // Set 1: Fragment Albedo Texture + Sampler
    rhi::Handle<rhi::PipelineLayout> depthPrepassPL_{};
    rhi::Handle<rhi::Pipeline> depthPrepassPipeline_{};
    rhi::Handle<rhi::PipelineLayout> opaqueScenePL_{};
    rhi::Handle<rhi::Pipeline> opaqueScenePipeline_{};

    // 高阶 PBR / Meshlet 共用绑定布局与管线（含 DoubleSided / AlphaMask / Transparent）
    rhi::Handle<rhi::Shader> highEndLitVs_{};
    rhi::Handle<rhi::Shader> highEndPbrFs_{};
    rhi::Handle<rhi::Shader> highEndPbrMrtFs_{};
    rhi::Handle<rhi::Shader> highEndAlphaMaskDepthFs_{};
    rhi::Handle<rhi::BindingLayout> highEndFrameBL_{};    // Set 0: Camera UBO + Instance SSBO + Meshlet/HiZ SSBOs
    rhi::Handle<rhi::BindingLayout> highEndShadingBL_{};  // Set 1: ShadowAo + FallbackAlbedo + Sampler
    rhi::Handle<rhi::BindingLayout> bindlessTableBL_{};   // Set 2: Dedicated BindlessTable
    rhi::Handle<rhi::PipelineLayout> highEndDepthPL_{};
    rhi::Handle<rhi::PipelineLayout> highEndAlphaDepthPL_{};
    rhi::Handle<rhi::Pipeline> highEndDepthPipeline_{};
    rhi::Handle<rhi::Pipeline> highEndDepthDoubleSidedPipeline_{};
    rhi::Handle<rhi::Pipeline> highEndAlphaMaskDepthPipeline_{};
    rhi::Handle<rhi::Pipeline> highEndAlphaMaskDepthDoubleSidedPipeline_{};
    rhi::Handle<rhi::PipelineLayout> highEndOpaquePL_{};
    rhi::Handle<rhi::Pipeline> highEndOpaquePipeline_{};
    rhi::Handle<rhi::Pipeline> highEndOpaqueDoubleSidedPipeline_{};
    rhi::Handle<rhi::Pipeline> highEndTransparentPipeline_{};
    rhi::Handle<rhi::Pipeline> highEndTransparentDoubleSidedPipeline_{};

    rhi::Handle<rhi::BindingLayout> postProcessBL_{};
    rhi::Handle<rhi::PipelineLayout> postProcessPL_{};
    rhi::Handle<rhi::Pipeline> postProcessPipeline_{};

    std::unordered_map<uint32_t, CachedViewEntry> pooledHdrViews_;
    std::unordered_map<uint32_t, CachedViewEntry> pooledDepthViews_;
    std::unordered_map<uint32_t, CachedViewEntry> pooledShadowAoViews_;
    std::unordered_map<uint32_t, CachedViewEntry> pooledDenoisedShadowViews_;
    std::unordered_map<uint32_t, CachedViewEntry> pooledRawGtaoViews_;
    std::unordered_map<uint32_t, CachedViewEntry> pooledCombinedShadowViews_;
    std::unordered_map<uint32_t, CachedViewEntry> pooledSurfaceViews_;
    std::unordered_map<uint32_t, CachedViewEntry> pooledSsrRawViews_;
    std::unordered_map<uint32_t, CachedViewEntry> pooledHdrSsrViews_;
    std::unordered_map<uint32_t, CachedViewEntry> pooledVelocityViews_;
    std::unordered_map<uint32_t, CachedViewEntry> pooledHdrVolViews_;
    std::unordered_map<uint32_t, CachedViewEntry> pooledHdrGiViews_;
    std::unordered_map<uint32_t, CachedViewEntry> pooledOpaqueBgViews_;
    std::unordered_map<uint32_t, CachedViewEntry> pooledHdrMotionBlurViews_;
    std::unordered_map<uint32_t, CachedViewEntry> pooledHdrDofViews_;

    // M18：附加交互式调试 UI 顶点缓存（零拷贝合批至 DebugHudPass 单 DrawCall）
    std::vector<passes::HudVertex> customOverlayVertices_;
};

}  // namespace renderer
