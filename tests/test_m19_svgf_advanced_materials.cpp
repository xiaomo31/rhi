#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "renderer/assets/gltf_loader.h"
#include "renderer/scene_renderer.h"
#include "rhi/core/rhi.h"

namespace {

int gFailures = 0;

#define EXPECT_TRUE(cond, msg)                                                                  \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << " (" << (msg) << ")\n";    \
            ++gFailures;                                                                        \
        }                                                                                       \
    } while (0)

#define EXPECT_OK(res, msg)                                                                     \
    do {                                                                                        \
        const rhi::Result _r = (res);                                                           \
        if (!_r.ok()) {                                                                         \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << " (" << (msg)              \
                      << "): " << _r.message << "\n";                                           \
            ++gFailures;                                                                        \
        }                                                                                       \
    } while (0)

struct ReadbackImage {
    uint32_t width = 0;
    uint32_t height = 0;
    std::vector<uint8_t> rgba;
};

bool RenderAndReadback(rhi::Device& device, renderer::SceneRenderer& sr, uint32_t width,
                       uint32_t height, uint64_t& frameIndex, uint32_t warmupFrames,
                       ReadbackImage& outImg) {
    rhi::TextureDesc td{};
    td.type = rhi::TextureType::Texture2D;
    td.format = rhi::Format::RGBA8Unorm;
    td.extent = {width, height, 1};
    td.usage = rhi::TextureUsage::ColorAttachment | rhi::TextureUsage::CopySrc;
    td.memory = rhi::MemoryType::GpuOnly;
    td.debugName = "M19TargetTex";

    rhi::Handle<rhi::Texture> tex{};
    if (!device.CreateTexture(td, tex).ok()) return false;

    rhi::SubmissionToken lastTok{};
    for (uint32_t i = 0; i < warmupFrames; ++i) {
        if (!sr.RenderToTexture(frameIndex++, 1.0f / 60.0f, tex, rhi::ResourceState::CopySrc,
                                &lastTok)
                 .ok()) {
            (void)device.Destroy(tex);
            return false;
        }
        if (i + 1 < warmupFrames) {
            if (!device.WaitForToken(lastTok, 5000000000ull).ok()) {
                (void)device.Destroy(tex);
                return false;
            }
        }
    }

    const size_t byteSize = static_cast<size_t>(width) * height * 4u;
    rhi::BufferDesc rbDesc{};
    rbDesc.size = byteSize;
    rbDesc.usage = rhi::BufferUsage::CopyDst;
    rbDesc.memory = rhi::MemoryType::Readback;
    rbDesc.debugName = "M19ReadbackBuf";

    rhi::Handle<rhi::Buffer> rbBuf{};
    if (!device.CreateBuffer(rbDesc, rbBuf).ok()) {
        (void)device.Destroy(tex);
        return false;
    }

    rhi::CommandListDesc cld{};
    cld.queueType = rhi::QueueType::Graphics;
    cld.debugName = "M19CopyCL";
    rhi::Handle<rhi::CommandList> clH{};
    if (!device.CreateCommandList(cld, clH).ok()) {
        (void)device.Destroy(rbBuf);
        (void)device.Destroy(tex);
        return false;
    }

    rhi::CommandList* cl = device.GetCommandList(clH);
    rhi::ReadbackTicket tk{};
    bool ok = cl->Begin().ok() &&
              device.GetReadbackManager()
                  ->Enqueue(*cl,
                            {rbBuf, tex, 0, 0, rhi::TextureAspect::All, {width, height, 1}, 0, 0},
                            &tk)
                  .ok() &&
              cl->End().ok();
    if (ok) {
        std::array<rhi::CommandList*, 1> cls{cl};
        std::array<rhi::SubmissionToken, 1> waits{lastTok};
        rhi::SubmissionToken copyTok{};
        ok = device.GetQueue(rhi::QueueType::Graphics)
                 ->Submit({cls, waits, "M19CopySubmit"}, &copyTok)
                 .ok() &&
             device.GetReadbackManager()->Register(copyTok, tk).ok();
        if (ok) {
            std::vector<std::byte> raw(byteSize);
            ok = device.GetReadbackManager()->WaitFor(tk, raw, 5000000000ull).ok();
            (void)device.WaitForToken(copyTok, 5000000000ull);
            if (ok) {
                outImg.width = width;
                outImg.height = height;
                outImg.rgba.resize(byteSize);
                std::memcpy(outImg.rgba.data(), raw.data(), byteSize);
            }
        }
    }

    (void)device.Destroy(clH);
    (void)device.Destroy(rbBuf);
    (void)device.Destroy(tex);
    device.CollectGarbage();
    return ok;
}

void CheckNoValidationErrors(rhi::Device& dev, const char* phase) {
    if (!dev.GetDebugLayer()) return;
    auto diags = dev.GetDebugLayer()->GetRecentDiagnostics();
    uint32_t errs = 0;
    for (const auto& d : diags) {
        if (d.severity == rhi::Severity::Error) {
            std::cerr << "[ValidationError][" << phase << "] " << d.message << "\n";
            ++errs;
        }
    }
    EXPECT_TRUE(errs == 0u, std::string("Validation errors during ") + phase);
}

double MeanRgbDiff(const ReadbackImage& a, const ReadbackImage& b) {
    if (a.width != b.width || a.height != b.height || a.rgba.size() != b.rgba.size() ||
        a.rgba.empty()) {
        return 0.0;
    }
    double sum = 0.0;
    const size_t n = static_cast<size_t>(a.width) * a.height;
    for (size_t i = 0; i < n; ++i) {
        sum += std::abs(int(a.rgba[i * 4 + 0]) - int(b.rgba[i * 4 + 0]));
        sum += std::abs(int(a.rgba[i * 4 + 1]) - int(b.rgba[i * 4 + 1]));
        sum += std::abs(int(a.rgba[i * 4 + 2]) - int(b.rgba[i * 4 + 2]));
    }
    return sum / (static_cast<double>(n) * 3.0);
}

double MeanHighFreqNoise(const ReadbackImage& img) {
    if (img.width < 4 || img.height < 4) return 0.0;
    double sum = 0.0;
    size_t count = 0;
    for (uint32_t y = 1; y + 1 < img.height; ++y) {
        for (uint32_t x = 1; x + 1 < img.width; ++x) {
            const size_t i = (static_cast<size_t>(y) * img.width + x) * 4u;
            const size_t ir = i + 4u;
            const size_t id = i + static_cast<size_t>(img.width) * 4u;
            const double gx = std::abs(int(img.rgba[i]) - int(img.rgba[ir])) +
                              std::abs(int(img.rgba[i + 1]) - int(img.rgba[ir + 1])) +
                              std::abs(int(img.rgba[i + 2]) - int(img.rgba[ir + 2]));
            const double gy = std::abs(int(img.rgba[i]) - int(img.rgba[id])) +
                              std::abs(int(img.rgba[i + 1]) - int(img.rgba[id + 1])) +
                              std::abs(int(img.rgba[i + 2]) - int(img.rgba[id + 2]));
            sum += (gx + gy) / 6.0;
            ++count;
        }
    }
    return count > 0 ? sum / static_cast<double>(count) : 0.0;
}

void RegionMeanRgb(const ReadbackImage& img, uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1,
                   double outRgb[3]) {
    outRgb[0] = outRgb[1] = outRgb[2] = 0.0;
    x1 = std::min(x1, img.width);
    y1 = std::min(y1, img.height);
    size_t n = 0;
    for (uint32_t y = y0; y < y1; ++y) {
        for (uint32_t x = x0; x < x1; ++x) {
            const size_t i = (static_cast<size_t>(y) * img.width + x) * 4u;
            outRgb[0] += img.rgba[i + 0];
            outRgb[1] += img.rgba[i + 1];
            outRgb[2] += img.rgba[i + 2];
            ++n;
        }
    }
    if (n > 0) {
        outRgb[0] /= static_cast<double>(n);
        outRgb[1] /= static_cast<double>(n);
        outRgb[2] /= static_cast<double>(n);
    }
}

// ============================================================================
// [M19-1] glTF 2.0 四大高阶 PBR 扩展解析单测
// ============================================================================
void TestGltfAdvancedMaterialsParsing() {
    std::cout << "[M19-1] Testing glTF 2.0 volume/sheen/anisotropy/iridescence parsing...\n";

    renderer::assets::LoadedSceneAsset asset{};
    EXPECT_OK(renderer::assets::LoadGltfFromFile("assets/models/advanced_pbr_materials_showcase.glb",
                                                 asset),
              "Load advanced_pbr_materials_showcase.glb");
    EXPECT_TRUE(asset.materials.size() == 9u, "Expected 9 materials in M19 showcase");

    bool foundSheen = false;
    bool foundAniso = false;
    bool foundIrid = false;
    bool foundEmeraldVol = false;
    bool foundAmberVol = false;

    for (const auto& m : asset.materials) {
        if (m.name == "RoyalVelvetSheen") {
            foundSheen = (m.sheenColorFactor[0] > 0.9f && m.sheenRoughnessFactor > 0.35f);
        } else if (m.name == "BrushedGoldAnisotropy") {
            foundAniso = (m.anisotropyStrength > 0.85f && m.anisotropyRotation > 0.2f);
        } else if (m.name == "OpticalIridescenceSphere") {
            foundIrid = (m.iridescenceFactor > 0.95f && m.iridescenceIor > 1.25f &&
                         m.iridescenceThicknessMax > 500.0f);
        } else if (m.name == "EmeraldVolumeGlass") {
            foundEmeraldVol = (m.transmissionFactor > 0.9f && m.volumeThickness > 1.5f &&
                               m.volumeAttenuationColor[1] > m.volumeAttenuationColor[0] + 0.5f);
        } else if (m.name == "AmberVolumeGlass") {
            foundAmberVol = (m.transmissionFactor > 0.9f && m.volumeThickness > 1.4f &&
                             m.volumeAttenuationColor[0] > m.volumeAttenuationColor[2] + 0.7f);
        }
    }

    EXPECT_TRUE(foundSheen, "KHR_materials_sheen parsed accurately");
    EXPECT_TRUE(foundAniso, "KHR_materials_anisotropy parsed accurately");
    EXPECT_TRUE(foundIrid, "KHR_materials_iridescence parsed accurately");
    EXPECT_TRUE(foundEmeraldVol, "KHR_materials_volume (Emerald) parsed accurately");
    EXPECT_TRUE(foundAmberVol, "KHR_materials_volume (Amber) parsed accurately");
    std::cout << "  -> glTF 2.0 M19 material extensions parsing PASSED\n";
}

// ============================================================================
// [M19-2] 四大扩展材质 GPU 实机渲染像素验证（Volume 吸收 / Sheen / Anisotropy / Iridescence）
// ============================================================================
void TestAdvancedMaterialsGpuShading(rhi::Device& device) {
    std::cout << "[M19-2] Testing Vulkan GPU shading for volume/sheen/anisotropy/iridescence...\n";

    constexpr uint32_t kW = 384;
    constexpr uint32_t kH = 216;

    renderer::SceneRendererConfig cfg = renderer::SceneRendererConfig::HighEnd();
    cfg.gltfModelPath = "assets/models/advanced_pbr_materials_showcase.glb";
    cfg.hdrEnvironmentPath = "assets/env/studio_sunset.hdr";
    cfg.enableIbl = true;
    cfg.enableSkybox = true;
    cfg.enableSoftShadows = true;
    cfg.enableGtao = true;
    cfg.enableSsr = true;
    cfg.enableRtReflections = true;
    cfg.enableGi = true;
    cfg.enableSvgf = true;
    cfg.enableAutoExposure = true;
    cfg.enableClusteredLighting = true;
    cfg.enableHudOverlay = false;

    renderer::SceneRenderer sr(device, {}, cfg);
    EXPECT_OK(sr.Initialize(rhi::Format::RGBA8Unorm), "M19-2 SceneRenderer::Initialize");
    sr.GetCamera().SetPosition(0.0f, 1.35f, 5.2f);
    sr.GetCamera().SetAngles(0.0f, -0.10f);

    uint64_t frameIdx = 0;
    ReadbackImage img{};
    EXPECT_TRUE(RenderAndReadback(device, sr, kW, kH, frameIdx, 5, img),
                "Render advanced PBR showcase");

    const auto st = sr.GetLastFrameStats();
    EXPECT_TRUE(st.advancedPbrMaterialCount == 5u,
                "Stats reports 5 advanced M19 PBR materials (sheen/aniso/irid/2x volume)");
    EXPECT_TRUE(st.svgfActive, "SVGF denoiser active during showcase render");

    // 抽检 5 大展品精确投影区域（左->右：天鹅绒 / 拉丝金环 / 薄膜干涉球 / 翡翠厚玻璃 / 琥珀厚玻璃）
    double velvetRgb[3], anisoRgb[3], iridRgb[3], emeraldRgb[3], amberRgb[3];
    RegionMeanRgb(img, 70, 102, 108, 148, velvetRgb);
    RegionMeanRgb(img, 122, 96, 162, 146, anisoRgb);
    RegionMeanRgb(img, 174, 102, 210, 150, iridRgb);
    RegionMeanRgb(img, 226, 102, 260, 148, emeraldRgb);
    RegionMeanRgb(img, 276, 98, 312, 148, amberRgb);

    EXPECT_TRUE(emeraldRgb[1] > emeraldRgb[0] + 2.5 &&
                    (emeraldRgb[1] - emeraldRgb[0]) > (amberRgb[1] - amberRgb[0]) + 25.0,
                "Emerald volume glass Beer-Lambert absorption yields green-dominant tint vs Amber");
    EXPECT_TRUE(amberRgb[0] > amberRgb[2] + 25.0,
                "Amber volume glass Beer-Lambert absorption yields warm amber-dominant tint");
    EXPECT_TRUE(anisoRgb[0] > 40.0 && anisoRgb[1] > 30.0,
                "Brushed anisotropic gold torus renders bright golden specular");
    EXPECT_TRUE(velvetRgb[0] > 20.0 && iridRgb[0] + iridRgb[1] + iridRgb[2] > 60.0,
                "Velvet sheen and optical iridescence spheres render brightly");

    sr.ShutdownResources();
    CheckNoValidationErrors(device, "M19-2 Advanced Materials GPU Shading");
    std::cout << "  -> Advanced PBR shading PASSED | Velvet=(" << velvetRgb[0] << ","
              << velvetRgb[1] << "," << velvetRgb[2] << "), Aniso=(" << anisoRgb[0] << ","
              << anisoRgb[1] << "," << anisoRgb[2] << "), Irid=(" << iridRgb[0] << ","
              << iridRgb[1] << "," << iridRgb[2] << "), Emerald=(" << emeraldRgb[0] << ","
              << emeraldRgb[1] << "," << emeraldRgb[2] << "), Amber=(" << amberRgb[0] << ","
              << amberRgb[1] << "," << amberRgb[2] << ")\n";
}

// ============================================================================
// [M19-3] SVGF 方差引导时空降噪（GI + 混合 RT 反射）与 VARIANCE 调试视图验证
// ============================================================================
void TestSvgfDenoiserAndVarianceView(rhi::Device& device) {
    std::cout << "[M19-3] Testing SVGF variance-guided denoiser (GI + RT Refl) & VARIANCE view...\n";

    constexpr uint32_t kW = 384;
    constexpr uint32_t kH = 216;

    renderer::SceneRendererConfig cfg = renderer::SceneRendererConfig::HighEnd();
    cfg.gltfModelPath = "assets/models/gi_clearcoat_glass_showcase.glb";
    cfg.hdrEnvironmentPath = "assets/env/studio_sunset.hdr";
    cfg.enableHiZOcclusionCulling = true;
    cfg.enableIbl = true;
    cfg.enableSkybox = true;
    cfg.enableSoftShadows = true;
    cfg.enableGtao = true;
    cfg.enableSsr = true;
    cfg.enableRtReflections = true;
    cfg.enableGi = true;
    cfg.enableSvgf = false;
    cfg.enableTaa = false;
    cfg.enableHudOverlay = false;

    renderer::SceneRenderer sr(device, {}, cfg);
    EXPECT_OK(sr.Initialize(rhi::Format::RGBA8Unorm), "M19-3 SceneRenderer::Initialize");
    sr.GetCamera().SetPosition(0.0f, 3.2f, 10.5f);
    sr.GetCamera().SetAngles(0.0f, -0.22f);
    sr.SetDebugViewMode(renderer::DebugViewMode::GlobalIllumination);

    uint64_t frameIdx = 0;
    ReadbackImage imgLegacyGi{}, imgSvgfGi{}, imgVariance{};

    // 1. SVGF OFF 基准（旧版单次双边滤波）
    EXPECT_TRUE(RenderAndReadback(device, sr, kW, kH, frameIdx, 3, imgLegacyGi),
                "Render GI with SVGF OFF");
    const double legacyNoise = MeanHighFreqNoise(imgLegacyGi);
    EXPECT_TRUE(!sr.GetLastFrameStats().svgfActive, "svgfActive must be false when disabled");

    // 2. 零重建开启 SVGF（时域矩方差估计 + 3 级 À-Trous Wavelet）
    sr.SetSvgfEnabled(true);
    EXPECT_TRUE(RenderAndReadback(device, sr, kW, kH, frameIdx, 6, imgSvgfGi),
                "Render GI with SVGF ON");
    const double svgfNoise = MeanHighFreqNoise(imgSvgfGi);
    const double giDiff = MeanRgbDiff(imgLegacyGi, imgSvgfGi);
    EXPECT_TRUE(sr.GetLastFrameStats().svgfActive, "svgfActive must be true when enabled");
    EXPECT_TRUE(svgfNoise < legacyNoise,
                "SVGF 3-level À-Trous + temporal variance must measurably reduce GI high-freq noise");
    EXPECT_TRUE(giDiff > 0.35, "SVGF output differs clearly from legacy bilateral filter");

    // 3. 切换至第 16 个调试视图 DebugViewMode::SvgfVariance (VARIANCE 热力图)
    sr.SetDebugViewMode(renderer::DebugViewMode::SvgfVariance);
    EXPECT_TRUE(RenderAndReadback(device, sr, kW, kH, frameIdx, 2, imgVariance),
                "Render SVGF VARIANCE debug view");
    uint32_t coloredVarPx = 0;
    const size_t nPx = static_cast<size_t>(kW) * kH;
    for (size_t i = 0; i < nPx; ++i) {
        const int r = imgVariance.rgba[i * 4 + 0];
        const int g = imgVariance.rgba[i * 4 + 1];
        const int b = imgVariance.rgba[i * 4 + 2];
        if (r + g + b > 35 && (std::abs(r - g) > 8 || std::abs(g - b) > 8)) {
            ++coloredVarPx;
        }
    }
    EXPECT_TRUE(coloredVarPx > 5000u, "VARIANCE debug heatmap renders vivid non-zero pixels");

    // 4. 切换回 Final 并验证 SSR+RT Refl SVGF 零重建关闭/重启无报错
    sr.SetDebugViewMode(renderer::DebugViewMode::Final);
    ReadbackImage imgFinalOn{}, imgFinalOff{};
    EXPECT_TRUE(RenderAndReadback(device, sr, kW, kH, frameIdx, 3, imgFinalOn),
                "Render Final with SVGF ON");
    sr.SetSvgfEnabled(false);
    EXPECT_TRUE(RenderAndReadback(device, sr, kW, kH, frameIdx, 2, imgFinalOff),
                "Render Final with SVGF OFF");
    sr.SetSvgfEnabled(true);
    EXPECT_TRUE(RenderAndReadback(device, sr, kW, kH, frameIdx, 2, imgFinalOn),
                "Render Final with SVGF re-enabled");

    sr.ShutdownResources();
    CheckNoValidationErrors(device, "M19-3 SVGF Denoiser & Variance View");
    std::cout << "  -> SVGF denoiser PASSED (legacyNoise=" << legacyNoise
              << " -> svgfNoise=" << svgfNoise << ", giDiff=" << giDiff
              << ", varianceHeatPx=" << coloredVarPx << ")\n";
}

// ============================================================================
// [M19-4] 全满血 M19+M18+M17+M16 --cinematic 45-Pass 管线与动态 OnResize 稳定性
// ============================================================================
void TestFullM19CinematicStackAndResize(rhi::Device& device) {
    std::cout << "[M19-4] Testing full M19 cinematic stack (SVGF GI + RT Refl + AdvMats) & Resize...\n";

    renderer::SceneRendererConfig cfg = renderer::SceneRendererConfig::HighEnd();
    cfg.gltfModelPath = "assets/models/advanced_pbr_materials_showcase.glb";
    cfg.hdrEnvironmentPath = "assets/env/studio_sunset.hdr";
    cfg.enableHiZOcclusionCulling = true;
    cfg.enableTwoPhaseHiZ = true;
    cfg.enableIbl = true;
    cfg.enableSkybox = true;
    cfg.enableNormalMapping = true;
    cfg.enableSoftShadows = true;
    cfg.enableBloom = true;
    cfg.enableTaa = true;
    cfg.enableSrgbTextures = true;
    cfg.enableMipmaps = true;
    cfg.enableGtao = true;
    cfg.enableAutoExposure = true;
    cfg.enableCsmShadows = true;
    cfg.enableClusteredLighting = true;
    cfg.enableSsr = true;
    cfg.enableRtReflections = true;
    cfg.enableLocalLightShadows = true;
    cfg.enableVolumetricFog = true;
    cfg.enableGi = true;
    cfg.enableSvgf = true;
    cfg.enableMotionBlur = true;
    cfg.enableDof = true;
    cfg.renderScale = 0.75f;
    cfg.toneMapOperator = renderer::passes::ToneMapOperator::AgX;
    cfg.enableHudOverlay = true;
    cfg.showProfilerHud = true;

    renderer::SceneRenderer sr(device, {}, cfg);
    EXPECT_OK(sr.Initialize(rhi::Format::RGBA8Unorm), "M19-4 SceneRenderer::Initialize");
    sr.GetCamera().SetPosition(0.0f, 1.55f, 5.8f);
    sr.GetCamera().SetAngles(0.0f, -0.14f);

    uint64_t frameIdx = 0;
    ReadbackImage imgA{}, imgB{};
    EXPECT_TRUE(RenderAndReadback(device, sr, 384, 216, frameIdx, 3, imgA), "Full M19 384x216");
    sr.OnResize(320, 180);
    EXPECT_TRUE(RenderAndReadback(device, sr, 320, 180, frameIdx, 3, imgB), "Full M19 320x180");

    const auto st = sr.GetLastFrameStats();
    EXPECT_TRUE(st.svgfActive && st.giActive && st.ssrActive && st.taauUpscalingActive,
                "All M19+M17+M16 features active after Resize");
    EXPECT_TRUE(st.graph.livePasses >= 40u, "Full M19 cinematic graph has >= 40 live passes");

    sr.ShutdownResources();
    CheckNoValidationErrors(device, "M19-4 Full Cinematic Stack & Resize");
    std::cout << "  -> Full M19 Cinematic Stack PASSED (LivePasses=" << st.graph.livePasses
              << ", svgf=" << st.svgfActive << ", advMats=" << st.advancedPbrMaterialCount
              << ", rtRefl=" << st.rtReflectionsActive << ")\n";
}

}  // namespace

int main() {
    std::cout << "=== M19 SVGF Spatiotemporal Denoiser & Advanced PBR Materials Suite ===\n";

    TestGltfAdvancedMaterialsParsing();

    rhi::DeviceDesc devDesc{};
    devDesc.backend = rhi::BackendType::Vulkan;
    devDesc.enableDebugLayer = true;
    devDesc.framesInFlight = 2;
    devDesc.appName = "TestM19SvgfAdvancedMaterials";
    const std::array<rhi::QueueType, 2> queues{rhi::QueueType::Graphics, rhi::QueueType::Compute};
    devDesc.requestedQueues = queues;

    std::unique_ptr<rhi::Device> device;
    rhi::Result r = rhi::CreateDevice(devDesc, device);
    if (!r.ok() && r.code == rhi::ErrorCode::Unsupported) {
        devDesc.requestedQueues = {};
        r = rhi::CreateDevice(devDesc, device);
    }
    if (!r.ok() || !device) {
        std::cerr << "[SKIP] Vulkan device unavailable: " << r.message << "\n";
        return gFailures == 0 ? 0 : 1;
    }

    std::cout << "[M19] Adapter: " << device->GetAdapterInfo().name
              << " (rayQuery=" << (device->GetCaps().rayQuery ? "on" : "off")
              << ", meshShader=" << (device->GetCaps().meshShader ? "on" : "off") << ")\n";

    TestAdvancedMaterialsGpuShading(*device);
    TestSvgfDenoiserAndVarianceView(*device);
    TestFullM19CinematicStackAndResize(*device);

    (void)device->WaitIdle();
    EXPECT_OK(device->Shutdown(), "Device::Shutdown");
    device.reset();

    if (gFailures > 0) {
        std::cerr << "=== M19 SUITE FAILED (" << gFailures << " failures) ===\n";
        return 1;
    }
    std::cout << "=== ALL M19 SVGF & ADVANCED PBR MATERIALS TESTS PASSED! ===\n";
    return 0;
}
