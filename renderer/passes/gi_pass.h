#pragma once

#include <array>
#include <cstdint>

#include "rhi/core/rhi.h"

namespace renderer::passes {

// M15 + M19：实时动态全局光照通道（半分辨率 SSGI + RayQuery 混合漫反射反弹 + SVGF 时域矩方差估计 &
// 3 级 À-Trous Wavelet 边保持降噪 + 全分辨率合成 / GI 与 SVGF 方差热力图调试视图）
class GiPass {
public:
    GiPass() = default;
    ~GiPass();

    [[nodiscard]] rhi::Result Initialize(rhi::Device& device);
    void Shutdown();

    bool IsSupported() const noexcept { return supported_; }
    bool IsRayQueryGiSupported() const noexcept { return rtGiSupported_; }

    // 确保半分辨率 RawGI、双份乒乓历史/矩纹理与 À-Trous 滤波纹理就绪；尺寸变化时自动重建并重置历史
    [[nodiscard]] rhi::Result EnsureTargets(uint32_t fullWidth, uint32_t fullHeight,
                                            bool& outResized);

    rhi::Handle<rhi::Texture> GetRawGiTexture() const noexcept { return rawGiTex_; }
    rhi::Handle<rhi::TextureView> GetRawGiView() const noexcept { return rawGiView_; }
    rhi::Handle<rhi::Texture> GetHistoryTexture(uint32_t slot) const noexcept {
        return history_[slot & 1u].texture;
    }
    rhi::Handle<rhi::TextureView> GetHistoryView(uint32_t slot) const noexcept {
        return history_[slot & 1u].view;
    }
    rhi::Handle<rhi::Texture> GetMomentsTexture(uint32_t slot) const noexcept {
        return moments_[slot & 1u].texture;
    }
    rhi::Handle<rhi::TextureView> GetMomentsView(uint32_t slot) const noexcept {
        return moments_[slot & 1u].view;
    }
    rhi::Handle<rhi::Texture> GetAtrousOutputTexture() const noexcept { return atrousTex_[0]; }
    rhi::Handle<rhi::TextureView> GetAtrousOutputView() const noexcept { return atrousView_[0]; }

    bool IsHistorySlotInitialized(uint32_t slot) const noexcept {
        return history_[slot & 1u].initializedOnce;
    }
    void MarkHistorySlotInitialized(uint32_t slot) noexcept {
        history_[slot & 1u].initializedOnce = true;
        moments_[slot & 1u].initializedOnce = true;
    }
    bool IsAtrousOutputInitialized() const noexcept { return atrousInitialized_[0]; }
    void MarkAtrousOutputInitialized() noexcept { atrousInitialized_[0] = true; }

    uint32_t GetHalfWidth() const noexcept { return halfW_; }
    uint32_t GetHalfHeight() const noexcept { return halfH_; }

    [[nodiscard]] rhi::Result RecordTrace(
        rhi::CommandList& cmd, rhi::DescriptorCache& descriptorCache,
        rhi::Handle<rhi::Buffer> cameraUbo, rhi::Handle<rhi::TextureView> hdrSceneView,
        rhi::Handle<rhi::TextureView> depthView, rhi::Handle<rhi::TextureView> surfaceView,
        rhi::Handle<rhi::AccelerationStructure> sceneTlas, bool useRayQuery, float maxDistance,
        float thickness, float framePhase, float skyBounceWeight = 0.25f) const;

    [[nodiscard]] rhi::Result RecordDenoise(
        rhi::CommandList& cmd, rhi::DescriptorCache& descriptorCache,
        rhi::Handle<rhi::Buffer> cameraUbo, rhi::Handle<rhi::TextureView> depthView,
        rhi::Handle<rhi::TextureView> surfaceView, rhi::Handle<rhi::TextureView> velocityView,
        rhi::Handle<rhi::TextureView> fallbackZeroView, uint32_t prevSlot, uint32_t currSlot,
        bool historyValid, float temporalBlend = 0.84f, bool useSvgf = true) const;

    // M19：3 级 À-Trous Wavelet 方差引导边保持滤波（step = 1, 2, 4 -> 等效 15x15 大感受野）
    [[nodiscard]] rhi::Result RecordSvgfAtrous(
        rhi::CommandList& cmd, rhi::DescriptorCache& descriptorCache,
        rhi::Handle<rhi::Buffer> cameraUbo, rhi::Handle<rhi::TextureView> depthView,
        rhi::Handle<rhi::TextureView> surfaceView, uint32_t currSlot) const;

    // debugMode: 0 = 正常合成, 1 = GI 漫反射视图, 2 = SVGF 方差热力图
    [[nodiscard]] rhi::Result RecordComposite(
        rhi::CommandList& cmd, rhi::DescriptorCache& descriptorCache,
        rhi::Handle<rhi::Buffer> cameraUbo, rhi::Handle<rhi::TextureView> litHdrView,
        rhi::Handle<rhi::TextureView> depthView, rhi::Handle<rhi::TextureView> surfaceView,
        rhi::Handle<rhi::TextureView> outHdrView, rhi::Handle<rhi::TextureView> denoisedGiView,
        uint32_t fullWidth, uint32_t fullHeight, float intensity, uint32_t debugMode) const;

private:
    struct HistorySlot {
        rhi::Handle<rhi::Texture> texture{};
        rhi::Handle<rhi::TextureView> view{};
        bool initializedOnce = false;
    };

    void DestroyTargets();

    rhi::Device* device_ = nullptr;
    bool supported_ = false;
    bool rtGiSupported_ = false;

    uint32_t halfW_ = 0;
    uint32_t halfH_ = 0;
    rhi::Handle<rhi::Texture> rawGiTex_{};
    rhi::Handle<rhi::TextureView> rawGiView_{};
    std::array<HistorySlot, 2> history_{};
    std::array<HistorySlot, 2> moments_{};
    std::array<rhi::Handle<rhi::Texture>, 2> atrousTex_{};
    std::array<rhi::Handle<rhi::TextureView>, 2> atrousView_{};
    mutable std::array<bool, 2> atrousInitialized_{false, false};

    rhi::Handle<rhi::Sampler> linearSampler_{};
    rhi::Handle<rhi::Sampler> pointSampler_{};

    rhi::Handle<rhi::Shader> traceSsgiCs_{};
    rhi::Handle<rhi::BindingLayout> traceSsgiBL_{};
    rhi::Handle<rhi::PipelineLayout> traceSsgiPL_{};
    rhi::Handle<rhi::Pipeline> traceSsgiPipeline_{};

    rhi::Handle<rhi::Shader> traceRtCs_{};
    rhi::Handle<rhi::BindingLayout> traceRtBL_{};
    rhi::Handle<rhi::PipelineLayout> traceRtPL_{};
    rhi::Handle<rhi::Pipeline> traceRtPipeline_{};

    rhi::Handle<rhi::Shader> denoiseCs_{};
    rhi::Handle<rhi::BindingLayout> denoiseBL_{};
    rhi::Handle<rhi::PipelineLayout> denoisePL_{};
    rhi::Handle<rhi::Pipeline> denoisePipeline_{};

    rhi::Handle<rhi::Shader> atrousCs_{};
    rhi::Handle<rhi::BindingLayout> atrousBL_{};
    rhi::Handle<rhi::PipelineLayout> atrousPL_{};
    rhi::Handle<rhi::Pipeline> atrousPipeline_{};

    rhi::Handle<rhi::Shader> compositeCs_{};
    rhi::Handle<rhi::BindingLayout> compositeBL_{};
    rhi::Handle<rhi::PipelineLayout> compositePL_{};
    rhi::Handle<rhi::Pipeline> compositePipeline_{};
};

}  // namespace renderer::passes
