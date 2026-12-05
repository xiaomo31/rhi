#include "renderer/passes/gi_pass.h"

#include <algorithm>
#include <array>
#include <span>

#include "renderer/generated/compiled_shaders.h"

namespace renderer::passes {

GiPass::~GiPass() { Shutdown(); }

rhi::Result GiPass::Initialize(rhi::Device& device) {
    Shutdown();
    device_ = &device;

    const auto& caps = device.GetCaps();
    const auto rgba16Sup = device.QueryFormatSupport(rhi::Format::RGBA16Float);
    if (!caps.computeShader ||
        !rhi::Has(rgba16Sup, rhi::FormatSupport::Storage | rhi::FormatSupport::Sampled)) {
        return rhi::Result::Success();
    }

    const auto lang = caps.shaderLanguage;

    rhi::SamplerDesc lsd{};
    lsd.minFilter = rhi::Filter::Linear;
    lsd.magFilter = rhi::Filter::Linear;
    lsd.mipFilter = rhi::Filter::Nearest;
    lsd.addressU = rhi::AddressMode::ClampToEdge;
    lsd.addressV = rhi::AddressMode::ClampToEdge;
    lsd.debugName = "GiLinearClampSampler";
    rhi::Result r = device.CreateSampler(lsd, linearSampler_);
    if (!r.ok()) {
        Shutdown();
        return r;
    }

    rhi::SamplerDesc psd = lsd;
    psd.minFilter = rhi::Filter::Nearest;
    psd.magFilter = rhi::Filter::Nearest;
    psd.debugName = "GiPointClampSampler";
    r = device.CreateSampler(psd, pointSampler_);
    if (!r.ok()) {
        Shutdown();
        return r;
    }

    // 1. GiTrace (SSGI 通用路径)
    {
        r = device.CreateShader(
            {rhi::ShaderStage::Compute, lang,
             compiled_shaders::SpvBytes(compiled_shaders::kGiTraceSsgiCompSpv), "main",
             "GiTraceSsgiCS"},
            traceSsgiCs_);
        if (!r.ok()) {
            Shutdown();
            return r;
        }

        std::array<rhi::BindingLayoutItem, 7> items{{
            {0, rhi::BindingType::UniformBuffer, 1, rhi::ShaderStageFlags::Compute, false, {}},
            {1, rhi::BindingType::SampledTexture, 1, rhi::ShaderStageFlags::Compute, false, {}},
            {2, rhi::BindingType::SampledTexture, 1, rhi::ShaderStageFlags::Compute, false, {}},
            {3, rhi::BindingType::SampledTexture, 1, rhi::ShaderStageFlags::Compute, false, {}},
            {4, rhi::BindingType::Sampler, 1, rhi::ShaderStageFlags::Compute, false, {}},
            {5, rhi::BindingType::Sampler, 1, rhi::ShaderStageFlags::Compute, false, {}},
            {6, rhi::BindingType::StorageTexture, 1, rhi::ShaderStageFlags::Compute, false, {}},
        }};
        r = device.CreateBindingLayout({items, "GiTraceSsgiBL"}, traceSsgiBL_);
        if (!r.ok()) {
            Shutdown();
            return r;
        }
        std::array<rhi::Handle<rhi::BindingLayout>, 1> ls{traceSsgiBL_};
        r = device.CreatePipelineLayout({ls, 16, "GiTraceSsgiPL"}, traceSsgiPL_);
        if (!r.ok()) {
            Shutdown();
            return r;
        }
        rhi::PipelineDesc pso{};
        pso.type = rhi::PipelineType::Compute;
        pso.computeShader = traceSsgiCs_;
        pso.layout = traceSsgiPL_;
        pso.debugName = "GiTraceSsgiPSO";
        r = device.CreatePipeline(pso, traceSsgiPipeline_);
        if (!r.ok()) {
            Shutdown();
            return r;
        }
    }

    // 2. GiTrace (SSGI + RayQuery 混合光追遮挡增强路径)
    if (caps.rayQuery) {
        r = device.CreateShader(
            {rhi::ShaderStage::Compute, lang,
             compiled_shaders::SpvBytes(compiled_shaders::kGiTraceRtCompSpv), "main", "GiTraceRtCS"},
            traceRtCs_);
        if (!r.ok()) {
            Shutdown();
            return r;
        }

        std::array<rhi::BindingLayoutItem, 8> items{{
            {0, rhi::BindingType::UniformBuffer, 1, rhi::ShaderStageFlags::Compute, false, {}},
            {1, rhi::BindingType::SampledTexture, 1, rhi::ShaderStageFlags::Compute, false, {}},
            {2, rhi::BindingType::SampledTexture, 1, rhi::ShaderStageFlags::Compute, false, {}},
            {3, rhi::BindingType::SampledTexture, 1, rhi::ShaderStageFlags::Compute, false, {}},
            {4, rhi::BindingType::Sampler, 1, rhi::ShaderStageFlags::Compute, false, {}},
            {5, rhi::BindingType::Sampler, 1, rhi::ShaderStageFlags::Compute, false, {}},
            {6, rhi::BindingType::StorageTexture, 1, rhi::ShaderStageFlags::Compute, false, {}},
            {7, rhi::BindingType::AccelerationStructure, 1, rhi::ShaderStageFlags::Compute, false,
             {}},
        }};
        r = device.CreateBindingLayout({items, "GiTraceRtBL"}, traceRtBL_);
        if (!r.ok()) {
            Shutdown();
            return r;
        }
        std::array<rhi::Handle<rhi::BindingLayout>, 1> ls{traceRtBL_};
        r = device.CreatePipelineLayout({ls, 16, "GiTraceRtPL"}, traceRtPL_);
        if (!r.ok()) {
            Shutdown();
            return r;
        }
        rhi::PipelineDesc pso{};
        pso.type = rhi::PipelineType::Compute;
        pso.computeShader = traceRtCs_;
        pso.layout = traceRtPL_;
        pso.debugName = "GiTraceRtPSO";
        r = device.CreatePipeline(pso, traceRtPipeline_);
        if (!r.ok()) {
            Shutdown();
            return r;
        }
        rtGiSupported_ = true;
    }

    // 3. GiDenoise (M19 SVGF 时域重投影 + 一/二阶矩方差估计，兼容传统 5x5 双边回退)
    {
        r = device.CreateShader(
            {rhi::ShaderStage::Compute, lang,
             compiled_shaders::SpvBytes(compiled_shaders::kGiDenoiseCompSpv), "main",
             "GiDenoiseCS"},
            denoiseCs_);
        if (!r.ok()) {
            Shutdown();
            return r;
        }

        std::array<rhi::BindingLayoutItem, 11> items{{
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
        r = device.CreateBindingLayout({items, "GiDenoiseBL"}, denoiseBL_);
        if (!r.ok()) {
            Shutdown();
            return r;
        }
        std::array<rhi::Handle<rhi::BindingLayout>, 1> ls{denoiseBL_};
        r = device.CreatePipelineLayout({ls, 16, "GiDenoisePL"}, denoisePL_);
        if (!r.ok()) {
            Shutdown();
            return r;
        }
        rhi::PipelineDesc pso{};
        pso.type = rhi::PipelineType::Compute;
        pso.computeShader = denoiseCs_;
        pso.layout = denoisePL_;
        pso.debugName = "GiDenoisePSO";
        r = device.CreatePipeline(pso, denoisePipeline_);
        if (!r.ok()) {
            Shutdown();
            return r;
        }
    }

    // 4. GiSvgfAtrous (M19 3 级 À-Trous Wavelet 方差引导边保持滤波)
    {
        r = device.CreateShader(
            {rhi::ShaderStage::Compute, lang,
             compiled_shaders::SpvBytes(compiled_shaders::kGiSvgfAtrousCompSpv), "main",
             "GiSvgfAtrousCS"},
            atrousCs_);
        if (!r.ok()) {
            Shutdown();
            return r;
        }

        std::array<rhi::BindingLayoutItem, 6> items{{
            {0, rhi::BindingType::UniformBuffer, 1, rhi::ShaderStageFlags::Compute, false, {}},
            {1, rhi::BindingType::SampledTexture, 1, rhi::ShaderStageFlags::Compute, false, {}},
            {2, rhi::BindingType::SampledTexture, 1, rhi::ShaderStageFlags::Compute, false, {}},
            {3, rhi::BindingType::SampledTexture, 1, rhi::ShaderStageFlags::Compute, false, {}},
            {4, rhi::BindingType::Sampler, 1, rhi::ShaderStageFlags::Compute, false, {}},
            {5, rhi::BindingType::StorageTexture, 1, rhi::ShaderStageFlags::Compute, false, {}},
        }};
        r = device.CreateBindingLayout({items, "GiSvgfAtrousBL"}, atrousBL_);
        if (!r.ok()) {
            Shutdown();
            return r;
        }
        std::array<rhi::Handle<rhi::BindingLayout>, 1> ls{atrousBL_};
        r = device.CreatePipelineLayout({ls, 16, "GiSvgfAtrousPL"}, atrousPL_);
        if (!r.ok()) {
            Shutdown();
            return r;
        }
        rhi::PipelineDesc pso{};
        pso.type = rhi::PipelineType::Compute;
        pso.computeShader = atrousCs_;
        pso.layout = atrousPL_;
        pso.debugName = "GiSvgfAtrousPSO";
        r = device.CreatePipeline(pso, atrousPipeline_);
        if (!r.ok()) {
            Shutdown();
            return r;
        }
    }

    // 5. GiComposite (全分辨率合成 + GI / SVGF 方差热力图调试视图)
    {
        r = device.CreateShader(
            {rhi::ShaderStage::Compute, lang,
             compiled_shaders::SpvBytes(compiled_shaders::kGiCompositeCompSpv), "main",
             "GiCompositeCS"},
            compositeCs_);
        if (!r.ok()) {
            Shutdown();
            return r;
        }

        std::array<rhi::BindingLayoutItem, 8> items{{
            {0, rhi::BindingType::UniformBuffer, 1, rhi::ShaderStageFlags::Compute, false, {}},
            {1, rhi::BindingType::SampledTexture, 1, rhi::ShaderStageFlags::Compute, false, {}},
            {2, rhi::BindingType::SampledTexture, 1, rhi::ShaderStageFlags::Compute, false, {}},
            {3, rhi::BindingType::SampledTexture, 1, rhi::ShaderStageFlags::Compute, false, {}},
            {4, rhi::BindingType::SampledTexture, 1, rhi::ShaderStageFlags::Compute, false, {}},
            {5, rhi::BindingType::Sampler, 1, rhi::ShaderStageFlags::Compute, false, {}},
            {6, rhi::BindingType::Sampler, 1, rhi::ShaderStageFlags::Compute, false, {}},
            {7, rhi::BindingType::StorageTexture, 1, rhi::ShaderStageFlags::Compute, false, {}},
        }};
        r = device.CreateBindingLayout({items, "GiCompositeBL"}, compositeBL_);
        if (!r.ok()) {
            Shutdown();
            return r;
        }
        std::array<rhi::Handle<rhi::BindingLayout>, 1> ls{compositeBL_};
        r = device.CreatePipelineLayout({ls, 16, "GiCompositePL"}, compositePL_);
        if (!r.ok()) {
            Shutdown();
            return r;
        }
        rhi::PipelineDesc pso{};
        pso.type = rhi::PipelineType::Compute;
        pso.computeShader = compositeCs_;
        pso.layout = compositePL_;
        pso.debugName = "GiCompositePSO";
        r = device.CreatePipeline(pso, compositePipeline_);
        if (!r.ok()) {
            Shutdown();
            return r;
        }
    }

    supported_ = true;
    return rhi::Result::Success();
}

void GiPass::DestroyTargets() {
    if (!device_) return;
    auto destroy = [this](auto& h) {
        if (h.IsValid()) {
            (void)device_->Destroy(h);
            h = {};
        }
    };
    destroy(rawGiView_);
    destroy(rawGiTex_);
    for (auto& s : history_) {
        destroy(s.view);
        destroy(s.texture);
        s.initializedOnce = false;
    }
    for (auto& m : moments_) {
        destroy(m.view);
        destroy(m.texture);
        m.initializedOnce = false;
    }
    for (uint32_t i = 0; i < 2; ++i) {
        destroy(atrousView_[i]);
        destroy(atrousTex_[i]);
        atrousInitialized_[i] = false;
    }
    halfW_ = 0;
    halfH_ = 0;
}

void GiPass::Shutdown() {
    if (!device_) return;
    DestroyTargets();
    auto destroy = [this](auto& h) {
        if (h.IsValid()) {
            (void)device_->Destroy(h);
            h = {};
        }
    };
    destroy(compositePipeline_);
    destroy(compositePL_);
    destroy(compositeBL_);
    destroy(compositeCs_);
    destroy(atrousPipeline_);
    destroy(atrousPL_);
    destroy(atrousBL_);
    destroy(atrousCs_);
    destroy(denoisePipeline_);
    destroy(denoisePL_);
    destroy(denoiseBL_);
    destroy(denoiseCs_);
    destroy(traceRtPipeline_);
    destroy(traceRtPL_);
    destroy(traceRtBL_);
    destroy(traceRtCs_);
    destroy(traceSsgiPipeline_);
    destroy(traceSsgiPL_);
    destroy(traceSsgiBL_);
    destroy(traceSsgiCs_);
    destroy(pointSampler_);
    destroy(linearSampler_);
    rtGiSupported_ = false;
    supported_ = false;
    device_ = nullptr;
}

rhi::Result GiPass::EnsureTargets(uint32_t fullWidth, uint32_t fullHeight, bool& outResized) {
    outResized = false;
    if (!supported_ || !device_) return rhi::Result::Success();
    const uint32_t hw = std::max<uint32_t>(1u, (fullWidth + 1u) / 2u);
    const uint32_t hh = std::max<uint32_t>(1u, (fullHeight + 1u) / 2u);
    if (hw == halfW_ && hh == halfH_ && rawGiTex_.IsValid() && history_[0].texture.IsValid() &&
        moments_[0].texture.IsValid() && atrousTex_[0].IsValid()) {
        return rhi::Result::Success();
    }

    DestroyTargets();
    outResized = true;

    rhi::TextureDesc td{};
    td.type = rhi::TextureType::Texture2D;
    td.format = rhi::Format::RGBA16Float;
    td.extent = {hw, hh, 1};
    td.usage = rhi::TextureUsage::Storage | rhi::TextureUsage::Sampled;
    td.memory = rhi::MemoryType::GpuOnly;
    td.debugName = "GiRawHalfRes";
    rhi::Result r = device_->CreateTexture(td, rawGiTex_);
    if (!r.ok()) return r;
    r = device_->CreateTextureView(
        {rawGiTex_, rhi::TextureViewType::Texture2D, rhi::Format::RGBA16Float}, rawGiView_);
    if (!r.ok()) return r;

    for (uint32_t i = 0; i < 2; ++i) {
        td.debugName = (i == 0) ? "GiHistoryHalfRes_A" : "GiHistoryHalfRes_B";
        r = device_->CreateTexture(td, history_[i].texture);
        if (!r.ok()) return r;
        r = device_->CreateTextureView(
            {history_[i].texture, rhi::TextureViewType::Texture2D, rhi::Format::RGBA16Float},
            history_[i].view);
        if (!r.ok()) return r;
        history_[i].initializedOnce = false;

        td.debugName = (i == 0) ? "GiMomentsHalfRes_A" : "GiMomentsHalfRes_B";
        r = device_->CreateTexture(td, moments_[i].texture);
        if (!r.ok()) return r;
        r = device_->CreateTextureView(
            {moments_[i].texture, rhi::TextureViewType::Texture2D, rhi::Format::RGBA16Float},
            moments_[i].view);
        if (!r.ok()) return r;
        moments_[i].initializedOnce = false;

        td.debugName = (i == 0) ? "GiSvgfAtrous_A" : "GiSvgfAtrous_B";
        r = device_->CreateTexture(td, atrousTex_[i]);
        if (!r.ok()) return r;
        r = device_->CreateTextureView(
            {atrousTex_[i], rhi::TextureViewType::Texture2D, rhi::Format::RGBA16Float},
            atrousView_[i]);
        if (!r.ok()) return r;
        atrousInitialized_[i] = false;
    }

    halfW_ = hw;
    halfH_ = hh;
    return rhi::Result::Success();
}

rhi::Result GiPass::RecordTrace(rhi::CommandList& cmd, rhi::DescriptorCache& descriptorCache,
                                rhi::Handle<rhi::Buffer> cameraUbo,
                                rhi::Handle<rhi::TextureView> hdrSceneView,
                                rhi::Handle<rhi::TextureView> depthView,
                                rhi::Handle<rhi::TextureView> surfaceView,
                                rhi::Handle<rhi::AccelerationStructure> sceneTlas, bool useRayQuery,
                                float maxDistance, float thickness, float framePhase,
                                float skyBounceWeight) const {
    if (!supported_ || !rawGiView_.IsValid()) return rhi::Result::Success();

    const bool runRt = useRayQuery && rtGiSupported_ && sceneTlas.IsValid();
    rhi::Handle<rhi::BindingSet> set{};

    if (runRt) {
        std::array<rhi::BindingItem, 8> items{};
        items[0].binding = 0;
        items[0].buffer = cameraUbo;
        items[1].binding = 1;
        items[1].textureView = hdrSceneView;
        items[2].binding = 2;
        items[2].textureView = depthView;
        items[3].binding = 3;
        items[3].textureView = surfaceView;
        items[4].binding = 4;
        items[4].sampler = linearSampler_;
        items[5].binding = 5;
        items[5].sampler = pointSampler_;
        items[6].binding = 6;
        items[6].textureView = rawGiView_;
        items[7].binding = 7;
        items[7].accelerationStructure = sceneTlas;

        rhi::Result r = descriptorCache.AcquireStageSplitSet(
            {traceRtBL_, items, "GiTraceRtSet"}, {rhi::ShaderStageFlags::Compute, 0, true}, set);
        if (!r.ok()) return r;
        cmd.SetPipeline(traceRtPipeline_);
    } else {
        std::array<rhi::BindingItem, 7> items{};
        items[0].binding = 0;
        items[0].buffer = cameraUbo;
        items[1].binding = 1;
        items[1].textureView = hdrSceneView;
        items[2].binding = 2;
        items[2].textureView = depthView;
        items[3].binding = 3;
        items[3].textureView = surfaceView;
        items[4].binding = 4;
        items[4].sampler = linearSampler_;
        items[5].binding = 5;
        items[5].sampler = pointSampler_;
        items[6].binding = 6;
        items[6].textureView = rawGiView_;

        rhi::Result r = descriptorCache.AcquireStageSplitSet(
            {traceSsgiBL_, items, "GiTraceSsgiSet"}, {rhi::ShaderStageFlags::Compute, 0, true},
            set);
        if (!r.ok()) return r;
        cmd.SetPipeline(traceSsgiPipeline_);
    }

    const float pc[4] = {maxDistance, thickness, framePhase, skyBounceWeight};
    cmd.SetBindingSet(0, set);
    cmd.SetPushConstants(0, std::as_bytes(std::span(pc)));
    cmd.Dispatch((halfW_ + 7u) / 8u, (halfH_ + 7u) / 8u, 1u);
    return rhi::Result::Success();
}

rhi::Result GiPass::RecordDenoise(rhi::CommandList& cmd, rhi::DescriptorCache& descriptorCache,
                                  rhi::Handle<rhi::Buffer> cameraUbo,
                                  rhi::Handle<rhi::TextureView> depthView,
                                  rhi::Handle<rhi::TextureView> surfaceView,
                                  rhi::Handle<rhi::TextureView> velocityView,
                                  rhi::Handle<rhi::TextureView> fallbackZeroView, uint32_t prevSlot,
                                  uint32_t currSlot, bool historyValid, float temporalBlend,
                                  bool useSvgf) const {
    if (!supported_ || !rawGiView_.IsValid() || !history_[currSlot & 1u].view.IsValid() ||
        !moments_[currSlot & 1u].view.IsValid()) {
        return rhi::Result::Success();
    }

    const rhi::Handle<rhi::TextureView> prevGiView =
        historyValid ? history_[prevSlot & 1u].view : fallbackZeroView;
    const rhi::Handle<rhi::TextureView> prevMomView =
        historyValid ? moments_[prevSlot & 1u].view : fallbackZeroView;
    const bool hasVel = velocityView.IsValid();
    const rhi::Handle<rhi::TextureView> velBind = hasVel ? velocityView : fallbackZeroView;

    std::array<rhi::BindingItem, 11> items{};
    items[0].binding = 0;
    items[0].buffer = cameraUbo;
    items[1].binding = 1;
    items[1].textureView = rawGiView_;
    items[2].binding = 2;
    items[2].textureView = prevGiView;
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
    items[9].textureView = history_[currSlot & 1u].view;
    items[10].binding = 10;
    items[10].textureView = moments_[currSlot & 1u].view;

    rhi::Handle<rhi::BindingSet> set{};
    rhi::Result r = descriptorCache.AcquireStageSplitSet(
        {denoiseBL_, items, "GiDenoiseSet"}, {rhi::ShaderStageFlags::Compute, 0, true}, set);
    if (!r.ok()) return r;

    const float pc[4] = {temporalBlend, historyValid ? 1.0f : 0.0f, hasVel ? 1.0f : 0.0f,
                         useSvgf ? 1.0f : 0.0f};
    cmd.SetPipeline(denoisePipeline_);
    cmd.SetBindingSet(0, set);
    cmd.SetPushConstants(0, std::as_bytes(std::span(pc)));
    cmd.Dispatch((halfW_ + 7u) / 8u, (halfH_ + 7u) / 8u, 1u);
    return rhi::Result::Success();
}

rhi::Result GiPass::RecordSvgfAtrous(rhi::CommandList& cmd, rhi::DescriptorCache& descriptorCache,
                                     rhi::Handle<rhi::Buffer> cameraUbo,
                                     rhi::Handle<rhi::TextureView> depthView,
                                     rhi::Handle<rhi::TextureView> surfaceView,
                                     uint32_t currSlot) const {
    if (!supported_ || !atrousPipeline_.IsValid() || !atrousView_[0].IsValid() ||
        !atrousView_[1].IsValid() || !history_[currSlot & 1u].view.IsValid()) {
        return rhi::Result::Success();
    }

    const uint32_t gx = (halfW_ + 7u) / 8u;
    const uint32_t gy = (halfH_ + 7u) / 8u;

    auto dispatchLevel = [&](rhi::Handle<rhi::TextureView> srcView,
                             rhi::Handle<rhi::TextureView> dstView, float stepSize,
                             const char* label) -> rhi::Result {
        std::array<rhi::BindingItem, 6> items{};
        items[0].binding = 0;
        items[0].buffer = cameraUbo;
        items[1].binding = 1;
        items[1].textureView = srcView;
        items[2].binding = 2;
        items[2].textureView = depthView;
        items[3].binding = 3;
        items[3].textureView = surfaceView;
        items[4].binding = 4;
        items[4].sampler = pointSampler_;
        items[5].binding = 5;
        items[5].textureView = dstView;

        rhi::Handle<rhi::BindingSet> set{};
        rhi::Result r = descriptorCache.AcquireStageSplitSet(
            {atrousBL_, items, label}, {rhi::ShaderStageFlags::Compute, 0, true}, set);
        if (!r.ok()) return r;

        const float pc[4] = {stepSize, 4.0f, 24.0f, 1.0f};
        cmd.SetPipeline(atrousPipeline_);
        cmd.SetBindingSet(0, set);
        cmd.SetPushConstants(0, std::as_bytes(std::span(pc)));
        cmd.Dispatch(gx, gy, 1u);
        return rhi::Result::Success();
    };

    // Level 0 (step=1): history[curr] (ShaderRead) -> atrous[0] (UnorderedAccess)
    rhi::Result r = dispatchLevel(history_[currSlot & 1u].view, atrousView_[0], 1.0f, "GiAtrousL0");
    if (!r.ok()) return r;

    // Barrier: atrous[0] UAV->SR, atrous[1] (SR/Undef)->UAV
    {
        std::array<rhi::BarrierDesc, 2> bs{};
        bs[0].texture = atrousTex_[0];
        bs[0].range = {0, 1, 0, 1};
        bs[0].before = rhi::ResourceState::StorageWrite;
        bs[0].after = rhi::ResourceState::ShaderRead;
        bs[1].texture = atrousTex_[1];
        bs[1].range = {0, 1, 0, 1};
        bs[1].before = atrousInitialized_[1] ? rhi::ResourceState::ShaderRead
                                             : rhi::ResourceState::Undefined;
        bs[1].after = rhi::ResourceState::StorageWrite;
        cmd.ResourceBarriers(bs);
    }

    // Level 1 (step=2): atrous[0] (ShaderRead) -> atrous[1] (UnorderedAccess)
    r = dispatchLevel(atrousView_[0], atrousView_[1], 2.0f, "GiAtrousL1");
    if (!r.ok()) return r;

    // Barrier: atrous[1] UAV->SR, atrous[0] SR->UAV
    {
        std::array<rhi::BarrierDesc, 2> bs{};
        bs[0].texture = atrousTex_[1];
        bs[0].range = {0, 1, 0, 1};
        bs[0].before = rhi::ResourceState::StorageWrite;
        bs[0].after = rhi::ResourceState::ShaderRead;
        bs[1].texture = atrousTex_[0];
        bs[1].range = {0, 1, 0, 1};
        bs[1].before = rhi::ResourceState::ShaderRead;
        bs[1].after = rhi::ResourceState::StorageWrite;
        cmd.ResourceBarriers(bs);
        atrousInitialized_[1] = true;
    }

    // Level 2 (step=4): atrous[1] (ShaderRead) -> atrous[0] (UnorderedAccess)
    return dispatchLevel(atrousView_[1], atrousView_[0], 4.0f, "GiAtrousL2");
}

rhi::Result GiPass::RecordComposite(rhi::CommandList& cmd, rhi::DescriptorCache& descriptorCache,
                                    rhi::Handle<rhi::Buffer> cameraUbo,
                                    rhi::Handle<rhi::TextureView> litHdrView,
                                    rhi::Handle<rhi::TextureView> depthView,
                                    rhi::Handle<rhi::TextureView> surfaceView,
                                    rhi::Handle<rhi::TextureView> outHdrView,
                                    rhi::Handle<rhi::TextureView> denoisedGiView,
                                    uint32_t fullWidth, uint32_t fullHeight, float intensity,
                                    uint32_t debugMode) const {
    if (!supported_ || !denoisedGiView.IsValid()) return rhi::Result::Success();

    std::array<rhi::BindingItem, 8> items{};
    items[0].binding = 0;
    items[0].buffer = cameraUbo;
    items[1].binding = 1;
    items[1].textureView = litHdrView;
    items[2].binding = 2;
    items[2].textureView = denoisedGiView;
    items[3].binding = 3;
    items[3].textureView = depthView;
    items[4].binding = 4;
    items[4].textureView = surfaceView;
    items[5].binding = 5;
    items[5].sampler = linearSampler_;
    items[6].binding = 6;
    items[6].sampler = pointSampler_;
    items[7].binding = 7;
    items[7].textureView = outHdrView;

    rhi::Handle<rhi::BindingSet> set{};
    rhi::Result r = descriptorCache.AcquireStageSplitSet(
        {compositeBL_, items, "GiCompositeSet"}, {rhi::ShaderStageFlags::Compute, 0, true}, set);
    if (!r.ok()) return r;

    const float pc[4] = {intensity, static_cast<float>(debugMode), 0.0f, 0.0f};
    cmd.SetPipeline(compositePipeline_);
    cmd.SetBindingSet(0, set);
    cmd.SetPushConstants(0, std::as_bytes(std::span(pc)));
    cmd.Dispatch((fullWidth + 7u) / 8u, (fullHeight + 7u) / 8u, 1u);
    return rhi::Result::Success();
}

}  // namespace renderer::passes
