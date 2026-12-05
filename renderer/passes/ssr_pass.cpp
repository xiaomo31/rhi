#include "renderer/passes/ssr_pass.h"

#include <array>
#include <cstddef>
#include <span>

#include "renderer/generated/compiled_shaders.h"

namespace renderer::passes {

SsrPass::~SsrPass() { Shutdown(); }

rhi::Result SsrPass::Initialize(rhi::Device& device) {
    Shutdown();
    device_ = &device;

    const rhi::Caps& caps = device.GetCaps();
    const auto rgba16Sup = device.QueryFormatSupport(rhi::Format::RGBA16Float);
    const auto d32Sup = device.QueryFormatSupport(rhi::Format::D32Float);
    if (!caps.computeShader ||
        !rhi::Has(rgba16Sup, rhi::FormatSupport::Storage | rhi::FormatSupport::Sampled |
                                 rhi::FormatSupport::ColorAttachment) ||
        !rhi::Has(d32Sup, rhi::FormatSupport::Sampled)) {
        supported_ = false;
        rtSupported_ = false;
        return rhi::Result::Success();
    }

    rhi::SamplerDesc ls{};
    ls.minFilter = rhi::Filter::Linear;
    ls.magFilter = rhi::Filter::Linear;
    ls.mipFilter = rhi::Filter::Linear;
    ls.addressU = rhi::AddressMode::ClampToEdge;
    ls.addressV = rhi::AddressMode::ClampToEdge;
    ls.addressW = rhi::AddressMode::ClampToEdge;
    ls.debugName = "SsrLinearClampSampler";
    rhi::Result r = device.CreateSampler(ls, linearSampler_);
    if (!r.ok()) {
        Shutdown();
        return r;
    }

    rhi::SamplerDesc ps = ls;
    ps.minFilter = rhi::Filter::Nearest;
    ps.magFilter = rhi::Filter::Nearest;
    ps.mipFilter = rhi::Filter::Nearest;
    ps.debugName = "SsrPointClampSampler";
    r = device.CreateSampler(ps, pointSampler_);
    if (!r.ok()) {
        Shutdown();
        return r;
    }

    const rhi::ShaderLanguage lang = caps.shaderLanguage;

    // 1A. SsrTracePass (纯屏幕空间 Hi-Z SSR 变体)
    {
        r = device.CreateShader(
            {rhi::ShaderStage::Compute, lang,
             compiled_shaders::SpvBytes(compiled_shaders::kSsrTraceCompSpv), "main", "SsrTraceCS"},
            traceCs_);
        if (!r.ok()) {
            Shutdown();
            return r;
        }

        std::array<rhi::BindingLayoutItem, 8> entries{{
            {0, rhi::BindingType::UniformBuffer, 1, rhi::ShaderStageFlags::Compute, false, {}},
            {1, rhi::BindingType::SampledTexture, 1, rhi::ShaderStageFlags::Compute, false, {}},
            {2, rhi::BindingType::SampledTexture, 1, rhi::ShaderStageFlags::Compute, false, {}},
            {3, rhi::BindingType::SampledTexture, 1, rhi::ShaderStageFlags::Compute, false, {}},
            {4, rhi::BindingType::SampledTexture, 1, rhi::ShaderStageFlags::Compute, false, {}},
            {5, rhi::BindingType::Sampler, 1, rhi::ShaderStageFlags::Compute, false, {}},
            {6, rhi::BindingType::Sampler, 1, rhi::ShaderStageFlags::Compute, false, {}},
            {7, rhi::BindingType::StorageTexture, 1, rhi::ShaderStageFlags::Compute, false, {}},
        }};
        r = device.CreateBindingLayout({entries, "SsrTraceBL"}, traceBL_);
        if (!r.ok()) {
            Shutdown();
            return r;
        }

        std::array<rhi::Handle<rhi::BindingLayout>, 1> sets{traceBL_};
        r = device.CreatePipelineLayout({sets, 32, "SsrTracePL"}, tracePL_);
        if (!r.ok()) {
            Shutdown();
            return r;
        }

        rhi::PipelineDesc pd{};
        pd.type = rhi::PipelineType::Compute;
        pd.computeShader = traceCs_;
        pd.layout = tracePL_;
        pd.debugName = "SsrTracePSO";
        r = device.CreatePipeline(pd, tracePipeline_);
        if (!r.ok()) {
            Shutdown();
            return r;
        }
    }

    // 1B. M17 SsrTraceRtPass (Hi-Z SSR + 硬件 RayQuery TLAS 混合反射回退变体)
    if (caps.rayQuery) {
        r = device.CreateShader(
            {rhi::ShaderStage::Compute, lang,
             compiled_shaders::SpvBytes(compiled_shaders::kSsrTraceRtCompSpv), "main",
             "SsrTraceRtCS"},
            traceRtCs_);
        if (!r.ok()) {
            Shutdown();
            return r;
        }

        std::array<rhi::BindingLayoutItem, 14> entries{{
            {0, rhi::BindingType::UniformBuffer, 1, rhi::ShaderStageFlags::Compute, false, {}},
            {1, rhi::BindingType::SampledTexture, 1, rhi::ShaderStageFlags::Compute, false, {}},
            {2, rhi::BindingType::SampledTexture, 1, rhi::ShaderStageFlags::Compute, false, {}},
            {3, rhi::BindingType::SampledTexture, 1, rhi::ShaderStageFlags::Compute, false, {}},
            {4, rhi::BindingType::SampledTexture, 1, rhi::ShaderStageFlags::Compute, false, {}},
            {5, rhi::BindingType::Sampler, 1, rhi::ShaderStageFlags::Compute, false, {}},
            {6, rhi::BindingType::Sampler, 1, rhi::ShaderStageFlags::Compute, false, {}},
            {7, rhi::BindingType::StorageTexture, 1, rhi::ShaderStageFlags::Compute, false, {}},
            {8, rhi::BindingType::AccelerationStructure, 1, rhi::ShaderStageFlags::Compute, false,
             {}},
            {9, rhi::BindingType::ReadOnlyStorageBuffer, 1, rhi::ShaderStageFlags::Compute, false,
             {}},
            {10, rhi::BindingType::ReadOnlyStorageBuffer, 1, rhi::ShaderStageFlags::Compute, false,
             {}},
            {11, rhi::BindingType::ReadOnlyStorageBuffer, 1, rhi::ShaderStageFlags::Compute, false,
             {}},
            {12, rhi::BindingType::ReadOnlyStorageBuffer, 1, rhi::ShaderStageFlags::Compute, false,
             {}},
            {13, rhi::BindingType::SampledTexture, 1, rhi::ShaderStageFlags::Compute, false, {}},
        }};
        r = device.CreateBindingLayout({entries, "SsrTraceRtBL"}, traceRtBL_);
        if (!r.ok()) {
            Shutdown();
            return r;
        }

        std::array<rhi::Handle<rhi::BindingLayout>, 1> sets{traceRtBL_};
        r = device.CreatePipelineLayout({sets, 32, "SsrTraceRtPL"}, traceRtPL_);
        if (!r.ok()) {
            Shutdown();
            return r;
        }

        rhi::PipelineDesc pd{};
        pd.type = rhi::PipelineType::Compute;
        pd.computeShader = traceRtCs_;
        pd.layout = traceRtPL_;
        pd.debugName = "SsrTraceRtPSO";
        r = device.CreatePipeline(pd, traceRtPipeline_);
        if (!r.ok()) {
            Shutdown();
            return r;
        }
        rtSupported_ = true;
    }

    // 1C. M19 SsrSvgfPass (时域重投影 + 粗糙度自适应方差引导降噪)
    {
        r = device.CreateShader(
            {rhi::ShaderStage::Compute, lang,
             compiled_shaders::SpvBytes(compiled_shaders::kSsrSvgfCompSpv), "main", "SsrSvgfCS"},
            svgfCs_);
        if (!r.ok()) {
            Shutdown();
            return r;
        }

        std::array<rhi::BindingLayoutItem, 11> entries{{
            {0, rhi::BindingType::UniformBuffer, 1, rhi::ShaderStageFlags::Compute, false, {}},
            {1, rhi::BindingType::SampledTexture, 1, rhi::ShaderStageFlags::Compute, false, {}},
            {2, rhi::BindingType::SampledTexture, 1, rhi::ShaderStageFlags::Compute, false, {}},
            {3, rhi::BindingType::SampledTexture, 1, rhi::ShaderStageFlags::Compute, false, {}},
            {4, rhi::BindingType::SampledTexture, 1, rhi::ShaderStageFlags::Compute, false, {}},
            {5, rhi::BindingType::SampledTexture, 1, rhi::ShaderStageFlags::Compute, false, {}},
            {6, rhi::BindingType::SampledTexture, 1, rhi::ShaderStageFlags::Compute, false, {}},
            {7, rhi::BindingType::Sampler, 1, rhi::ShaderStageFlags::Compute, false, {}},
            {8, rhi::BindingType::Sampler, 1, rhi::ShaderStageFlags::Compute, false, {}},
            {9, rhi::BindingType::StorageTexture, 1, rhi::ShaderStageFlags::Compute, false, {}},
            {10, rhi::BindingType::StorageTexture, 1, rhi::ShaderStageFlags::Compute, false, {}},
        }};
        r = device.CreateBindingLayout({entries, "SsrSvgfBL"}, svgfBL_);
        if (!r.ok()) {
            Shutdown();
            return r;
        }
        std::array<rhi::Handle<rhi::BindingLayout>, 1> sets{svgfBL_};
        r = device.CreatePipelineLayout({sets, 16, "SsrSvgfPL"}, svgfPL_);
        if (!r.ok()) {
            Shutdown();
            return r;
        }
        rhi::PipelineDesc pd{};
        pd.type = rhi::PipelineType::Compute;
        pd.computeShader = svgfCs_;
        pd.layout = svgfPL_;
        pd.debugName = "SsrSvgfPSO";
        r = device.CreatePipeline(pd, svgfPipeline_);
        if (!r.ok()) {
            Shutdown();
            return r;
        }
    }

    // 2. SsrCompositePass (ssr_composite.comp)
    {
        r = device.CreateShader(
            {rhi::ShaderStage::Compute, lang,
             compiled_shaders::SpvBytes(compiled_shaders::kSsrCompositeCompSpv), "main",
             "SsrCompositeCS"},
            compCs_);
        if (!r.ok()) {
            Shutdown();
            return r;
        }

        std::array<rhi::BindingLayoutItem, 7> entries{{
            {0, rhi::BindingType::UniformBuffer, 1, rhi::ShaderStageFlags::Compute, false, {}},
            {1, rhi::BindingType::SampledTexture, 1, rhi::ShaderStageFlags::Compute, false, {}},
            {2, rhi::BindingType::SampledTexture, 1, rhi::ShaderStageFlags::Compute, false, {}},
            {3, rhi::BindingType::SampledTexture, 1, rhi::ShaderStageFlags::Compute, false, {}},
            {4, rhi::BindingType::SampledTexture, 1, rhi::ShaderStageFlags::Compute, false, {}},
            {5, rhi::BindingType::Sampler, 1, rhi::ShaderStageFlags::Compute, false, {}},
            {6, rhi::BindingType::StorageTexture, 1, rhi::ShaderStageFlags::Compute, false, {}},
        }};
        r = device.CreateBindingLayout({entries, "SsrCompositeBL"}, compBL_);
        if (!r.ok()) {
            Shutdown();
            return r;
        }

        std::array<rhi::Handle<rhi::BindingLayout>, 1> sets{compBL_};
        r = device.CreatePipelineLayout({sets, 16, "SsrCompositePL"}, compPL_);
        if (!r.ok()) {
            Shutdown();
            return r;
        }

        rhi::PipelineDesc pd{};
        pd.type = rhi::PipelineType::Compute;
        pd.computeShader = compCs_;
        pd.layout = compPL_;
        pd.debugName = "SsrCompositePSO";
        r = device.CreatePipeline(pd, compPipeline_);
        if (!r.ok()) {
            Shutdown();
            return r;
        }
    }

    supported_ = true;
    return rhi::Result::Success();
}

void SsrPass::DestroySvgfTargets() {
    if (!device_) return;
    auto destroyIf = [this](auto& h) {
        if (h.IsValid()) {
            (void)device_->Destroy(h);
            h = {};
        }
    };
    for (auto& s : svgfHistory_) {
        destroyIf(s.view);
        destroyIf(s.texture);
        s.initializedOnce = false;
    }
    for (auto& m : svgfMoments_) {
        destroyIf(m.view);
        destroyIf(m.texture);
        m.initializedOnce = false;
    }
    svgfW_ = 0;
    svgfH_ = 0;
}

void SsrPass::Shutdown() {
    if (!device_) return;
    DestroySvgfTargets();
    auto destroyIf = [this](auto& h) {
        if (h.IsValid()) {
            (void)device_->Destroy(h);
            h = {};
        }
    };
    destroyIf(compPipeline_);
    destroyIf(compPL_);
    destroyIf(compBL_);
    destroyIf(compCs_);
    destroyIf(svgfPipeline_);
    destroyIf(svgfPL_);
    destroyIf(svgfBL_);
    destroyIf(svgfCs_);
    destroyIf(traceRtPipeline_);
    destroyIf(traceRtPL_);
    destroyIf(traceRtBL_);
    destroyIf(traceRtCs_);
    destroyIf(tracePipeline_);
    destroyIf(tracePL_);
    destroyIf(traceBL_);
    destroyIf(traceCs_);
    destroyIf(pointSampler_);
    destroyIf(linearSampler_);
    supported_ = false;
    rtSupported_ = false;
    device_ = nullptr;
}

rhi::Result SsrPass::RecordTrace(
    rhi::CommandList& cmd, rhi::DescriptorCache& descriptorCache,
    rhi::Handle<rhi::Buffer> cameraUbo, rhi::Handle<rhi::TextureView> hdrSceneView,
    rhi::Handle<rhi::TextureView> depthView, rhi::Handle<rhi::TextureView> hizView,
    rhi::Handle<rhi::TextureView> surfaceView, rhi::Handle<rhi::TextureView> outSsrRawView,
    uint32_t width, uint32_t height, float maxDistance, float maxRoughness, float thickness,
    uint32_t hizMaxMip, const SsrRtTraceInputs* rtInputs) const {
    if (!supported_ || !tracePipeline_.IsValid()) {
        return rhi::Result::Failure(rhi::ErrorCode::InvalidState, "SsrPass not initialized");
    }

    const bool useRt =
        rtInputs && rtInputs->enableRtFallback && rtSupported_ && traceRtPipeline_.IsValid() &&
        rtInputs->sceneTlas.IsValid() && rtInputs->instanceBuffer.IsValid() &&
        rtInputs->materialBuffer.IsValid() && rtInputs->vertexBuffer.IsValid() &&
        rtInputs->indexBuffer.IsValid() && rtInputs->skyEnvView.IsValid();

    const float pc[8] = {
        maxDistance,
        maxRoughness,
        thickness,
        static_cast<float>(hizMaxMip),
        useRt ? 1.0f : 0.0f,
        (rtInputs && rtInputs->debugRtSourceMode) ? 1.0f : 0.0f,
        rtInputs ? rtInputs->framePhase : 0.0f,
        (rtInputs && rtInputs->hasSkyEnv) ? 1.0f : 0.0f,
    };

    if (useRt) {
        std::array<rhi::BindingItem, 14> items{};
        items[0].binding = 0;
        items[0].buffer = cameraUbo;
        items[1].binding = 1;
        items[1].textureView = hdrSceneView;
        items[2].binding = 2;
        items[2].textureView = depthView;
        items[3].binding = 3;
        items[3].textureView = hizView;
        items[4].binding = 4;
        items[4].textureView = surfaceView;
        items[5].binding = 5;
        items[5].sampler = linearSampler_;
        items[6].binding = 6;
        items[6].sampler = pointSampler_;
        items[7].binding = 7;
        items[7].textureView = outSsrRawView;
        items[8].binding = 8;
        items[8].accelerationStructure = rtInputs->sceneTlas;
        items[9].binding = 9;
        items[9].buffer = rtInputs->instanceBuffer;
        items[10].binding = 10;
        items[10].buffer = rtInputs->materialBuffer;
        items[11].binding = 11;
        items[11].buffer = rtInputs->vertexBuffer;
        items[12].binding = 12;
        items[12].buffer = rtInputs->indexBuffer;
        items[13].binding = 13;
        items[13].textureView = rtInputs->skyEnvView;

        rhi::Handle<rhi::BindingSet> bs{};
        rhi::StageSplitBindingHint hint{rhi::ShaderStageFlags::Compute, 0, false};
        rhi::Result r =
            descriptorCache.AcquireStageSplitSet({traceRtBL_, items, "SsrTraceRtBS"}, hint, bs);
        if (!r.ok()) return r;

        cmd.SetPipeline(traceRtPipeline_);
        cmd.SetBindingSet(0, bs);
        cmd.SetPushConstants(0, std::as_bytes(std::span(pc)));
        cmd.Dispatch((width + 7u) / 8u, (height + 7u) / 8u, 1u);
        return rhi::Result::Success();
    }

    std::array<rhi::BindingItem, 8> items{};
    items[0].binding = 0;
    items[0].buffer = cameraUbo;
    items[1].binding = 1;
    items[1].textureView = hdrSceneView;
    items[2].binding = 2;
    items[2].textureView = depthView;
    items[3].binding = 3;
    items[3].textureView = hizView;
    items[4].binding = 4;
    items[4].textureView = surfaceView;
    items[5].binding = 5;
    items[5].sampler = linearSampler_;
    items[6].binding = 6;
    items[6].sampler = pointSampler_;
    items[7].binding = 7;
    items[7].textureView = outSsrRawView;

    rhi::Handle<rhi::BindingSet> bs{};
    rhi::StageSplitBindingHint hint{rhi::ShaderStageFlags::Compute, 0, false};
    rhi::Result r = descriptorCache.AcquireStageSplitSet({traceBL_, items, "SsrTraceBS"}, hint, bs);
    if (!r.ok()) return r;

    cmd.SetPipeline(tracePipeline_);
    cmd.SetBindingSet(0, bs);
    cmd.SetPushConstants(0, std::as_bytes(std::span(pc)));
    cmd.Dispatch((width + 7u) / 8u, (height + 7u) / 8u, 1u);
    return rhi::Result::Success();
}

rhi::Result SsrPass::EnsureSvgfTargets(uint32_t width, uint32_t height, bool& outResized) {
    outResized = false;
    if (!supported_ || !device_ || !svgfPipeline_.IsValid()) return rhi::Result::Success();
    const uint32_t w = std::max<uint32_t>(1u, width);
    const uint32_t h = std::max<uint32_t>(1u, height);
    if (w == svgfW_ && h == svgfH_ && svgfHistory_[0].texture.IsValid() &&
        svgfMoments_[0].texture.IsValid()) {
        return rhi::Result::Success();
    }

    DestroySvgfTargets();
    outResized = true;

    rhi::TextureDesc td{};
    td.type = rhi::TextureType::Texture2D;
    td.format = rhi::Format::RGBA16Float;
    td.extent = {w, h, 1};
    td.usage = rhi::TextureUsage::Storage | rhi::TextureUsage::Sampled;
    td.memory = rhi::MemoryType::GpuOnly;

    for (uint32_t i = 0; i < 2; ++i) {
        td.debugName = (i == 0) ? "SsrSvgfHist_A" : "SsrSvgfHist_B";
        rhi::Result r = device_->CreateTexture(td, svgfHistory_[i].texture);
        if (!r.ok()) return r;
        r = device_->CreateTextureView(
            {svgfHistory_[i].texture, rhi::TextureViewType::Texture2D, rhi::Format::RGBA16Float},
            svgfHistory_[i].view);
        if (!r.ok()) return r;
        svgfHistory_[i].initializedOnce = false;

        td.debugName = (i == 0) ? "SsrSvgfMoments_A" : "SsrSvgfMoments_B";
        r = device_->CreateTexture(td, svgfMoments_[i].texture);
        if (!r.ok()) return r;
        r = device_->CreateTextureView(
            {svgfMoments_[i].texture, rhi::TextureViewType::Texture2D, rhi::Format::RGBA16Float},
            svgfMoments_[i].view);
        if (!r.ok()) return r;
        svgfMoments_[i].initializedOnce = false;
    }

    svgfW_ = w;
    svgfH_ = h;
    return rhi::Result::Success();
}

rhi::Result SsrPass::RecordSvgfDenoise(
    rhi::CommandList& cmd, rhi::DescriptorCache& descriptorCache,
    rhi::Handle<rhi::Buffer> cameraUbo, rhi::Handle<rhi::TextureView> ssrRawView,
    rhi::Handle<rhi::TextureView> depthView, rhi::Handle<rhi::TextureView> surfaceView,
    rhi::Handle<rhi::TextureView> velocityView, rhi::Handle<rhi::TextureView> fallbackZeroView,
    uint32_t prevSlot, uint32_t currSlot, bool historyValid, float temporalBlend) const {
    if (!supported_ || !svgfPipeline_.IsValid() || !svgfHistory_[currSlot & 1u].view.IsValid() ||
        !svgfMoments_[currSlot & 1u].view.IsValid()) {
        return rhi::Result::Success();
    }

    const rhi::Handle<rhi::TextureView> prevReflView =
        historyValid ? svgfHistory_[prevSlot & 1u].view : fallbackZeroView;
    const rhi::Handle<rhi::TextureView> prevMomView =
        historyValid ? svgfMoments_[prevSlot & 1u].view : fallbackZeroView;
    const bool hasVel = velocityView.IsValid();
    const rhi::Handle<rhi::TextureView> velBind = hasVel ? velocityView : fallbackZeroView;

    std::array<rhi::BindingItem, 11> items{};
    items[0].binding = 0;
    items[0].buffer = cameraUbo;
    items[1].binding = 1;
    items[1].textureView = ssrRawView;
    items[2].binding = 2;
    items[2].textureView = prevReflView;
    items[3].binding = 3;
    items[3].textureView = prevMomView;
    items[4].binding = 4;
    items[4].textureView = depthView;
    items[5].binding = 5;
    items[5].textureView = surfaceView;
    items[6].binding = 6;
    items[6].textureView = velBind;
    items[7].binding = 7;
    items[7].sampler = linearSampler_;
    items[8].binding = 8;
    items[8].sampler = pointSampler_;
    items[9].binding = 9;
    items[9].textureView = svgfHistory_[currSlot & 1u].view;
    items[10].binding = 10;
    items[10].textureView = svgfMoments_[currSlot & 1u].view;

    rhi::Handle<rhi::BindingSet> bs{};
    rhi::StageSplitBindingHint hint{rhi::ShaderStageFlags::Compute, 0, true};
    rhi::Result r = descriptorCache.AcquireStageSplitSet({svgfBL_, items, "SsrSvgfBS"}, hint, bs);
    if (!r.ok()) return r;

    const float pc[4] = {historyValid ? 1.0f : 0.0f, hasVel ? 1.0f : 0.0f, temporalBlend, 0.0f};
    cmd.SetPipeline(svgfPipeline_);
    cmd.SetBindingSet(0, bs);
    cmd.SetPushConstants(0, std::as_bytes(std::span(pc)));
    cmd.Dispatch((svgfW_ + 7u) / 8u, (svgfH_ + 7u) / 8u, 1u);
    return rhi::Result::Success();
}

rhi::Result SsrPass::RecordComposite(
    rhi::CommandList& cmd, rhi::DescriptorCache& descriptorCache,
    rhi::Handle<rhi::Buffer> cameraUbo, rhi::Handle<rhi::TextureView> hdrSceneView,
    rhi::Handle<rhi::TextureView> ssrRawView, rhi::Handle<rhi::TextureView> surfaceView,
    rhi::Handle<rhi::TextureView> depthView, rhi::Handle<rhi::TextureView> outHdrSsrView,
    uint32_t width, uint32_t height, float ssrIntensity, bool debugSsrOnly) const {
    if (!supported_ || !compPipeline_.IsValid()) {
        return rhi::Result::Failure(rhi::ErrorCode::InvalidState, "SsrPass not initialized");
    }

    std::array<rhi::BindingItem, 7> items{};
    items[0].binding = 0;
    items[0].buffer = cameraUbo;
    items[1].binding = 1;
    items[1].textureView = hdrSceneView;
    items[2].binding = 2;
    items[2].textureView = ssrRawView;
    items[3].binding = 3;
    items[3].textureView = surfaceView;
    items[4].binding = 4;
    items[4].textureView = depthView;
    items[5].binding = 5;
    items[5].sampler = linearSampler_;
    items[6].binding = 6;
    items[6].textureView = outHdrSsrView;

    rhi::Handle<rhi::BindingSet> bs{};
    rhi::StageSplitBindingHint hint{rhi::ShaderStageFlags::Compute, 0, false};
    rhi::Result r =
        descriptorCache.AcquireStageSplitSet({compBL_, items, "SsrCompositeBS"}, hint, bs);
    if (!r.ok()) return r;

    const float pc[4] = {ssrIntensity, debugSsrOnly ? 1.0f : 0.0f, 0.0f, 0.0f};
    cmd.SetPipeline(compPipeline_);
    cmd.SetBindingSet(0, bs);
    cmd.SetPushConstants(0, std::as_bytes(std::span(pc)));
    cmd.Dispatch((width + 7u) / 8u, (height + 7u) / 8u, 1u);
    return rhi::Result::Success();
}

}  // namespace renderer::passes
