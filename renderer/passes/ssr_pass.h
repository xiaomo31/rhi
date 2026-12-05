#pragma once

#include <array>
#include <cstdint>

#include "rhi/core/rhi.h"

namespace renderer::passes {

struct SsrRtTraceInputs {
    rhi::Handle<rhi::AccelerationStructure> sceneTlas{};
    rhi::Handle<rhi::Buffer> instanceBuffer{};
    rhi::Handle<rhi::Buffer> materialBuffer{};
    rhi::Handle<rhi::Buffer> vertexBuffer{};
    rhi::Handle<rhi::Buffer> indexBuffer{};
    rhi::Handle<rhi::TextureView> skyEnvView{};
    bool enableRtFallback = false;
    bool debugRtSourceMode = false;
    bool hasSkyEnv = false;
    float framePhase = 0.0f;
};

// M12 + M17：Hi-Z 层级加速屏幕空间反射（SSR）+ 硬件 RayQuery 混合反射回退 + 粗糙度感知 3×3 双边合成
//   1. RecordTrace：消费 Opaque+Skybox HDR、全分辨率 Depth、Hi-Z 金字塔与 Surface MRT，执行 Hi-Z 跳步 +
//      4 步二分精炼；M17 启用硬件 RayQuery 混合反射时，SSR 未命中、屏幕边缘低置信度或背向相机反射光线自动回落至
//      动态 TLAS 硬件光线追踪（读取实时蒙皮顶点/索引/材质缓冲 + 1-tap 太阳阴影 + 天空环境回退），输出 RGBA16Float。
//   2. RecordComposite：执行粗糙度驱动的 3×3 深度敏感双边滤波，按 Fresnel 权重与原 HDR 场景无缝融合
//      （并支持 DebugViewMode::Ssr 反射缓冲视图与 DebugViewMode::RtReflections 混合来源诊断视图）。
class SsrPass {
public:
    SsrPass() = default;
    ~SsrPass();

    [[nodiscard]] rhi::Result Initialize(rhi::Device& device);
    void Shutdown();

    bool IsSupported() const noexcept { return supported_; }
    bool IsRtReflectionSupported() const noexcept { return rtSupported_; }
    bool IsSvgfSupported() const noexcept { return svgfPipeline_.IsValid(); }

    // M19：确保 SSR/RT 反射 SVGF 双份乒乓历史与矩纹理就绪
    [[nodiscard]] rhi::Result EnsureSvgfTargets(uint32_t width, uint32_t height, bool& outResized);
    rhi::Handle<rhi::Texture> GetSvgfHistoryTexture(uint32_t slot) const noexcept {
        return svgfHistory_[slot & 1u].texture;
    }
    rhi::Handle<rhi::TextureView> GetSvgfHistoryView(uint32_t slot) const noexcept {
        return svgfHistory_[slot & 1u].view;
    }
    rhi::Handle<rhi::Texture> GetSvgfMomentsTexture(uint32_t slot) const noexcept {
        return svgfMoments_[slot & 1u].texture;
    }
    rhi::Handle<rhi::TextureView> GetSvgfMomentsView(uint32_t slot) const noexcept {
        return svgfMoments_[slot & 1u].view;
    }
    bool IsSvgfSlotInitialized(uint32_t slot) const noexcept {
        return svgfHistory_[slot & 1u].initializedOnce;
    }
    void MarkSvgfSlotInitialized(uint32_t slot) noexcept {
        svgfHistory_[slot & 1u].initializedOnce = true;
        svgfMoments_[slot & 1u].initializedOnce = true;
    }

    [[nodiscard]] rhi::Result RecordSvgfDenoise(
        rhi::CommandList& cmd, rhi::DescriptorCache& descriptorCache,
        rhi::Handle<rhi::Buffer> cameraUbo, rhi::Handle<rhi::TextureView> ssrRawView,
        rhi::Handle<rhi::TextureView> depthView, rhi::Handle<rhi::TextureView> surfaceView,
        rhi::Handle<rhi::TextureView> velocityView, rhi::Handle<rhi::TextureView> fallbackZeroView,
        uint32_t prevSlot, uint32_t currSlot, bool historyValid,
        float temporalBlend = 0.84f) const;

    [[nodiscard]] rhi::Result RecordTrace(
        rhi::CommandList& cmd, rhi::DescriptorCache& descriptorCache,
        rhi::Handle<rhi::Buffer> cameraUbo, rhi::Handle<rhi::TextureView> hdrSceneView,
        rhi::Handle<rhi::TextureView> depthView, rhi::Handle<rhi::TextureView> hizView,
        rhi::Handle<rhi::TextureView> surfaceView, rhi::Handle<rhi::TextureView> outSsrRawView,
        uint32_t width, uint32_t height, float maxDistance = 24.0f, float maxRoughness = 0.65f,
        float thickness = 0.45f, uint32_t hizMaxMip = 0u,
        const SsrRtTraceInputs* rtInputs = nullptr) const;

    [[nodiscard]] rhi::Result RecordComposite(
        rhi::CommandList& cmd, rhi::DescriptorCache& descriptorCache,
        rhi::Handle<rhi::Buffer> cameraUbo, rhi::Handle<rhi::TextureView> hdrSceneView,
        rhi::Handle<rhi::TextureView> ssrRawView, rhi::Handle<rhi::TextureView> surfaceView,
        rhi::Handle<rhi::TextureView> depthView, rhi::Handle<rhi::TextureView> outHdrSsrView,
        uint32_t width, uint32_t height, float ssrIntensity = 0.85f,
        bool debugSsrOnly = false) const;

private:
    struct SvgfSlot {
        rhi::Handle<rhi::Texture> texture{};
        rhi::Handle<rhi::TextureView> view{};
        bool initializedOnce = false;
    };

    void DestroySvgfTargets();

    rhi::Device* device_ = nullptr;
    bool supported_ = false;
    bool rtSupported_ = false;
    uint32_t svgfW_ = 0;
    uint32_t svgfH_ = 0;
    std::array<SvgfSlot, 2> svgfHistory_{};
    std::array<SvgfSlot, 2> svgfMoments_{};

    rhi::Handle<rhi::Sampler> linearSampler_{};
    rhi::Handle<rhi::Sampler> pointSampler_{};

    rhi::Handle<rhi::Shader> traceCs_{};
    rhi::Handle<rhi::BindingLayout> traceBL_{};
    rhi::Handle<rhi::PipelineLayout> tracePL_{};
    rhi::Handle<rhi::Pipeline> tracePipeline_{};

    rhi::Handle<rhi::Shader> traceRtCs_{};
    rhi::Handle<rhi::BindingLayout> traceRtBL_{};
    rhi::Handle<rhi::PipelineLayout> traceRtPL_{};
    rhi::Handle<rhi::Pipeline> traceRtPipeline_{};

    rhi::Handle<rhi::Shader> svgfCs_{};
    rhi::Handle<rhi::BindingLayout> svgfBL_{};
    rhi::Handle<rhi::PipelineLayout> svgfPL_{};
    rhi::Handle<rhi::Pipeline> svgfPipeline_{};

    rhi::Handle<rhi::Shader> compCs_{};
    rhi::Handle<rhi::BindingLayout> compBL_{};
    rhi::Handle<rhi::PipelineLayout> compPL_{};
    rhi::Handle<rhi::Pipeline> compPipeline_{};
};

}  // namespace renderer::passes
