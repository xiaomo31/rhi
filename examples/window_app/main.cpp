#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>

#include "renderer/scene_preset.h"
#include "renderer/scene_renderer.h"
#include "renderer/ui/debug_ui.h"
#include "rhi/core/rhi.h"
#include "rhi/platform/platform.h"

namespace {

// 常用跨平台键值约定（兼容 ASCII / GLFW 大写键码）
constexpr uint32_t kKeyW = 'W';
constexpr uint32_t kKeyS = 'S';
constexpr uint32_t kKeyA = 'A';
constexpr uint32_t kKeyD = 'D';
constexpr uint32_t kKeyE = 'E';
constexpr uint32_t kKeyQ = 'Q';
constexpr uint32_t kKeyO = 'O';
constexpr uint32_t kKeySpace = 32u;
constexpr uint32_t kKeyShift = 340u;
constexpr uint32_t kKeyRShift = 344u;
constexpr uint32_t kKeyEnter = 257u;
constexpr uint32_t kKeyTab = 258u;
constexpr uint32_t kKeyEscape = 256u;
constexpr uint32_t kKey0 = '0';
constexpr uint32_t kKey1 = '1';
constexpr uint32_t kKey2 = '2';
constexpr uint32_t kKey3 = '3';
constexpr uint32_t kKey4 = '4';
constexpr uint32_t kKey5 = '5';
constexpr uint32_t kKey6 = '6';
constexpr uint32_t kKey7 = '7';
constexpr uint32_t kKey8 = '8';
constexpr uint32_t kKey9 = '9';
constexpr uint32_t kKeyV = 'V';
constexpr uint32_t kKeyP = 'P';
constexpr uint32_t kKeyG = 'G';
constexpr uint32_t kKeyM = 'M';
constexpr uint32_t kKeyN = 'N';
constexpr uint32_t kKeyI = 'I';
constexpr uint32_t kKeyB = 'B';
constexpr uint32_t kKeyF = 'F';
constexpr uint32_t kKeyT = 'T';
constexpr uint32_t kKeyC = 'C';
constexpr uint32_t kKeyU = 'U';
constexpr uint32_t kKeyR = 'R';
constexpr uint32_t kKeyL = 'L';
constexpr uint32_t kKeyH = 'H';
constexpr uint32_t kKeyK = 'K';

bool FileExistsReadable(const std::string& path) {
    if (path.empty()) return false;
    std::ifstream ifs(path, std::ios::in | std::ios::binary);
    return ifs.good();
}

std::string PathBasename(const std::string& path) {
    const size_t pos = path.find_last_of("/\\");
    return (pos == std::string::npos) ? path : path.substr(pos + 1);
}

bool EndsWithIgnoreCase(const std::string& s, const char* suffix) {
    const std::string suf(suffix);
    if (s.size() < suf.size()) return false;
    const size_t off = s.size() - suf.size();
    for (size_t i = 0; i < suf.size(); ++i) {
        char a = s[off + i];
        char b = suf[i];
        if (a >= 'A' && a <= 'Z') a = static_cast<char>(a - 'A' + 'a');
        if (b >= 'A' && b <= 'Z') b = static_cast<char>(b - 'A' + 'a');
        if (a != b) return false;
    }
    return true;
}

bool WriteTextFile(const std::string& path, const std::string& content) {
    std::ofstream ofs(path, std::ios::out | std::ios::trunc);
    if (!ofs.is_open()) return false;
    ofs << content;
    return ofs.good();
}

renderer::DebugViewMode ParseDebugViewArg(const std::string& s) {
    if (s == "depth") return renderer::DebugViewMode::Depth;
    if (s == "normal" || s == "normals") return renderer::DebugViewMode::WorldNormal;
    if (s == "albedo") return renderer::DebugViewMode::Albedo;
    if (s == "rm" || s == "roughness" || s == "metal") return renderer::DebugViewMode::RoughnessMetal;
    if (s == "shadow" || s == "shadows") return renderer::DebugViewMode::Shadow;
    if (s == "ao" || s == "gtao") return renderer::DebugViewMode::AmbientOcclusion;
    if (s == "meshlet" || s == "cluster") return renderer::DebugViewMode::MeshletCluster;
    if (s == "ssr" || s == "reflection") return renderer::DebugViewMode::Ssr;
    if (s == "clusters" || s == "lights") return renderer::DebugViewMode::LightClusterHeatmap;
    if (s == "velocity" || s == "motion" || s == "mv") return renderer::DebugViewMode::Velocity;
    if (s == "volumetric" || s == "fog" || s == "godrays") return renderer::DebugViewMode::Volumetric;
    if (s == "gi" || s == "ssgi" || s == "indirect") return renderer::DebugViewMode::GlobalIllumination;
    if (s == "dof" || s == "coc" || s == "bokeh") return renderer::DebugViewMode::DepthOfField;
    if (s == "rt-refl" || s == "rtrefl" || s == "rtr") {
        return renderer::DebugViewMode::RtReflections;
    }
    if (s == "variance" || s == "svgf" || s == "var") {
        return renderer::DebugViewMode::SvgfVariance;
    }
    return renderer::DebugViewMode::Final;
}

renderer::passes::ToneMapOperator ParseToneMapArg(const std::string& s) {
    if (s == "agx") return renderer::passes::ToneMapOperator::AgX;
    if (s == "agx-punchy" || s == "punchy") return renderer::passes::ToneMapOperator::AgXPunchy;
    return renderer::passes::ToneMapOperator::Aces;
}

renderer::passes::ColorGradingPreset ParseLutArg(const std::string& s) {
    if (s == "warm" || s == "filmic-warm") return renderer::passes::ColorGradingPreset::FilmicWarm;
    if (s == "teal-orange" || s == "cyber") {
        return renderer::passes::ColorGradingPreset::CyberTealOrange;
    }
    if (s == "noir" || s == "mono" || s == "bw") {
        return renderer::passes::ColorGradingPreset::NoirMonochrome;
    }
    return renderer::passes::ColorGradingPreset::Neutral;
}

struct AppInputTracker {
    bool keyW = false;
    bool keyS = false;
    bool keyA = false;
    bool keyD = false;
    bool keyE = false;
    bool keyQ = false;
    bool keyShift = false;
    bool windowFocused = true;
    bool toggleBindlessRequested = false;
    bool toggleRtShadowRequested = false;
    bool toggleMeshletRequested = false;
    bool toggleGtaoRequested = false;
    bool toggleAutoExposureRequested = false;
    bool toggleCsmModeRequested = false;
    bool toggleSsrRequested = false;
    bool toggleClusteredRequested = false;
    bool toggleVolFogRequested = false;
    bool toggleGiRequested = false;
    bool toggleMotionBlurRequested = false;
    bool toggleDofRequested = false;
    bool cycleToneMapRequested = false;
    bool cycleLutRequested = false;
    bool cycleRenderScaleRequested = false;
    bool toggleRtReflRequested = false;
    bool toggleLocalShadowRequested = false;
    bool toggleSvgfRequested = false;
    bool cycleDebugViewRequested = false;
    bool resetDebugViewRequested = false;
    bool toggleProfilerHudRequested = false;
    bool dumpProfileArtifactsRequested = false;
    bool toggleAnimPauseRequested = false;
    bool cycleAnimSpeedRequested = false;
    bool toggleOrbitRequested = false;
    bool toggleUiRequested = false;
    bool quitRequested = false;
    bool hadManualCameraInput = false;
    bool hadKeyboardOrGamepadMove = false;
    float wheelDeltaY = 0.0f;
    float mouseLogicalX = 0.0f;
    float mouseLogicalY = 0.0f;
    bool mouseLeftDown = false;
    bool mouseLeftPressed = false;
    bool mouseLeftReleased = false;

    renderer::scene::CameraInputState ConsumeFrameInput(
        rhi::platform::WindowHost& window, rhi::platform::InputController& input,
        rhi::platform::TextAndClipboardService& textSvc,
        const rhi::platform::GamepadSubsystem& gamepad, bool hasRealWindow) {
        renderer::scene::CameraInputState state{};
        toggleBindlessRequested = false;
        toggleRtShadowRequested = false;
        toggleMeshletRequested = false;
        toggleGtaoRequested = false;
        toggleAutoExposureRequested = false;
        toggleCsmModeRequested = false;
        toggleSsrRequested = false;
        toggleClusteredRequested = false;
        toggleVolFogRequested = false;
        toggleGiRequested = false;
        toggleMotionBlurRequested = false;
        toggleDofRequested = false;
        cycleToneMapRequested = false;
        cycleLutRequested = false;
        cycleRenderScaleRequested = false;
        toggleRtReflRequested = false;
        toggleLocalShadowRequested = false;
        toggleSvgfRequested = false;
        cycleDebugViewRequested = false;
        resetDebugViewRequested = false;
        toggleProfilerHudRequested = false;
        dumpProfileArtifactsRequested = false;
        toggleAnimPauseRequested = false;
        cycleAnimSpeedRequested = false;
        toggleOrbitRequested = false;
        toggleUiRequested = false;
        quitRequested = false;
        hadManualCameraInput = false;
        hadKeyboardOrGamepadMove = false;
        wheelDeltaY = 0.0f;
        mouseLeftPressed = false;
        mouseLeftReleased = false;

        for (const auto& ev : input.GetEvents()) {
            switch (ev.type) {
                case rhi::platform::InputEventType::FocusLost:
                    windowFocused = false;
                    keyW = keyS = keyA = keyD = keyE = keyQ = keyShift = false;
                    mouseLeftDown = false;
                    break;
                case rhi::platform::InputEventType::FocusGained:
                    windowFocused = true;
                    break;
                case rhi::platform::InputEventType::KeyDown:
                case rhi::platform::InputEventType::KeyUp: {
                    const bool down = (ev.type == rhi::platform::InputEventType::KeyDown);
                    // IME 激活期间不把字母或数字键当作控制热键（窗口文档 C-08）
                    if (textSvc.IsTextInputActive() && ev.keyCode != kKeyEnter &&
                        ev.keyCode != kKeyEscape) {
                        break;
                    }
                    if (ev.keyCode == kKeyW || ev.keyCode == 'w') keyW = down;
                    else if (ev.keyCode == kKeyS || ev.keyCode == 's') keyS = down;
                    else if (ev.keyCode == kKeyA || ev.keyCode == 'a') keyA = down;
                    else if (ev.keyCode == kKeyD || ev.keyCode == 'd') keyD = down;
                    else if (ev.keyCode == kKeyE || ev.keyCode == 'e') keyE = down;
                    else if (ev.keyCode == kKeyQ || ev.keyCode == 'q') keyQ = down;
                    else if (ev.keyCode == kKeyShift || ev.keyCode == kKeyRShift) keyShift = down;
                    else if (down && !ev.isRepeat && ev.keyCode == kKey1) toggleBindlessRequested = true;
                    else if (down && !ev.isRepeat && ev.keyCode == kKey2) toggleRtShadowRequested = true;
                    else if (down && !ev.isRepeat && ev.keyCode == kKey3) toggleMeshletRequested = true;
                    else if (down && !ev.isRepeat && ev.keyCode == kKey4) toggleGtaoRequested = true;
                    else if (down && !ev.isRepeat && ev.keyCode == kKey5) toggleAutoExposureRequested = true;
                    else if (down && !ev.isRepeat && ev.keyCode == kKey6) toggleCsmModeRequested = true;
                    else if (down && !ev.isRepeat && ev.keyCode == kKey7) toggleSsrRequested = true;
                    else if (down && !ev.isRepeat && ev.keyCode == kKey8) toggleClusteredRequested = true;
                    else if (down && !ev.isRepeat && ev.keyCode == kKey9) toggleVolFogRequested = true;
                    else if (down && !ev.isRepeat && (ev.keyCode == kKeyI || ev.keyCode == 'i')) {
                        toggleGiRequested = true;
                    } else if (down && !ev.isRepeat && (ev.keyCode == kKeyB || ev.keyCode == 'b')) {
                        toggleMotionBlurRequested = true;
                    } else if (down && !ev.isRepeat && (ev.keyCode == kKeyF || ev.keyCode == 'f')) {
                        toggleDofRequested = true;
                    } else if (down && !ev.isRepeat && (ev.keyCode == kKeyT || ev.keyCode == 't')) {
                        cycleToneMapRequested = true;
                    } else if (down && !ev.isRepeat && (ev.keyCode == kKeyC || ev.keyCode == 'c')) {
                        cycleLutRequested = true;
                    } else if (down && !ev.isRepeat && (ev.keyCode == kKeyU || ev.keyCode == 'u')) {
                        cycleRenderScaleRequested = true;
                    } else if (down && !ev.isRepeat && (ev.keyCode == kKeyR || ev.keyCode == 'r')) {
                        toggleRtReflRequested = true;
                    } else if (down && !ev.isRepeat && (ev.keyCode == kKeyL || ev.keyCode == 'l')) {
                        toggleLocalShadowRequested = true;
                    } else if (down && !ev.isRepeat && (ev.keyCode == kKeyK || ev.keyCode == 'k')) {
                        toggleSvgfRequested = true;
                    }
                    else if (down && !ev.isRepeat && ev.keyCode == kKey0) resetDebugViewRequested = true;
                    else if (down && !ev.isRepeat && (ev.keyCode == kKeyV || ev.keyCode == 'v')) {
                        cycleDebugViewRequested = true;
                    } else if (down && !ev.isRepeat && (ev.keyCode == kKeyP || ev.keyCode == 'p')) {
                        toggleProfilerHudRequested = true;
                    } else if (down && !ev.isRepeat && (ev.keyCode == kKeyG || ev.keyCode == 'g')) {
                        dumpProfileArtifactsRequested = true;
                    } else if (down && !ev.isRepeat && (ev.keyCode == kKeyM || ev.keyCode == 'm')) {
                        toggleAnimPauseRequested = true;
                    } else if (down && !ev.isRepeat && (ev.keyCode == kKeyN || ev.keyCode == 'n')) {
                        cycleAnimSpeedRequested = true;
                    } else if (down && !ev.isRepeat &&
                             (ev.keyCode == kKeyO || ev.keyCode == 'o' ||
                              ev.keyCode == kKeySpace)) {
                        toggleOrbitRequested = true;
                    } else if (down && !ev.isRepeat &&
                               (ev.keyCode == kKeyTab || ev.keyCode == kKeyH ||
                                ev.keyCode == 'h')) {
                        toggleUiRequested = true;
                    } else if (down && !ev.isRepeat && ev.keyCode == kKeyEnter) {
                        if (textSvc.IsTextInputActive()) {
                            textSvc.EndTextInput(window);
                            if (!hasRealWindow) {
                                (void)input.SetPointerLock(window, true);
                            }
                        } else {
                            (void)input.SetPointerLock(window, false);
                            textSvc.BeginTextInput(window, {16, 170, 360, 28});
                        }
                    } else if (down && !ev.isRepeat && ev.keyCode == kKeyEscape) {
                        if (textSvc.IsTextInputActive()) {
                            textSvc.EndTextInput(window);
                        } else if (hasRealWindow) {
                            quitRequested = true;
                        }
                    }
                    break;
                }
                case rhi::platform::InputEventType::MouseMove:
                    mouseLogicalX = ev.x;
                    mouseLogicalY = ev.y;
                    break;
                case rhi::platform::InputEventType::MouseButtonDown:
                    mouseLogicalX = ev.x;
                    mouseLogicalY = ev.y;
                    if (ev.keyCode == 0u) {
                        if (!mouseLeftDown) mouseLeftPressed = true;
                        mouseLeftDown = true;
                    }
                    break;
                case rhi::platform::InputEventType::MouseButtonUp:
                    mouseLogicalX = ev.x;
                    mouseLogicalY = ev.y;
                    if (ev.keyCode == 0u) {
                        if (mouseLeftDown) mouseLeftReleased = true;
                        mouseLeftDown = false;
                    }
                    break;
                case rhi::platform::InputEventType::MouseRawDelta:
                    if (!textSvc.IsTextInputActive()) {
                        state.rawMouseDx += ev.x;
                        state.rawMouseDy += ev.y;
                        if (ev.x != 0.0f || ev.y != 0.0f) {
                            hadManualCameraInput = true;
                        }
                    }
                    break;
                case rhi::platform::InputEventType::MouseWheel:
                    wheelDeltaY += ev.y;
                    if (!textSvc.IsTextInputActive() && ev.y != 0.0f) {
                        state.moveForward += ev.y * 2.5f;
                        hadManualCameraInput = true;
                    }
                    break;
                default:
                    break;
            }
        }

        if (keyW) state.moveForward += 1.0f;
        if (keyS) state.moveForward -= 1.0f;
        if (keyD) state.moveRight += 1.0f;
        if (keyA) state.moveRight -= 1.0f;
        if (keyE) state.moveUp += 1.0f;
        if (keyQ) state.moveUp -= 1.0f;
        state.sprint = keyShift;
        if (keyW || keyS || keyA || keyD || keyE || keyQ) {
            hadManualCameraInput = true;
            hadKeyboardOrGamepadMove = true;
        }

        rhi::platform::GamepadState gp{};
        if (!textSvc.IsTextInputActive() && gamepad.PollGamepad(0, windowFocused, gp) &&
            gp.connected) {
            state.moveRight += gp.leftStickX;
            state.moveForward += gp.leftStickY;
            state.rawMouseDx += gp.rightStickX * 18.0f;
            state.rawMouseDy += gp.rightStickY * 18.0f;
            state.moveUp += (gp.rightTrigger - gp.leftTrigger);
            if (std::abs(gp.leftStickX) > 0.05f || std::abs(gp.leftStickY) > 0.05f ||
                std::abs(gp.rightStickX) > 0.05f || std::abs(gp.rightStickY) > 0.05f) {
                hadManualCameraInput = true;
                hadKeyboardOrGamepadMove = true;
            }
        }
        return state;
    }
};

void InjectHeadlessDemoScenario(uint64_t frameIndex, rhi::platform::WindowHost& host,
                                rhi::platform::InputController& input,
                                rhi::platform::TextAndClipboardService& textSvc,
                                rhi::platform::GamepadSubsystem& gamepad) {
    const uint64_t tsBase = (frameIndex + 1) * 16666667ull;
    if (frameIndex == 0) {
        // 第 0 帧：按下 W 键 + 原始鼠标向右微转视角
        rhi::platform::InputEvent kd{};
        kd.type = rhi::platform::InputEventType::KeyDown;
        kd.timestampNs = tsBase;
        kd.keyCode = kKeyW;
        input.InjectEvent(host, kd);
        input.InjectRawMouseSample(host, 45.0f, -12.0f, tsBase + 100);
    } else if (frameIndex == 1) {
        // 第 1 帧：叠加手柄摇杆平移与视角转动
        rhi::platform::GamepadState gs{};
        gs.connected = true;
        gs.leftStickX = 0.5f;
        gs.leftStickY = 0.8f;
        gs.rightStickX = -0.3f;
        gs.timestampNs = tsBase;
        gamepad.SimulateGamepadState(0, gs);
    } else if (frameIndex == 2) {
        // 第 2 帧：松开 W，回车打开自绘 UI 的 IME 文本输入框并注入拼音预编辑串
        rhi::platform::GamepadState gs{};
        gs.connected = false;
        gamepad.SimulateGamepadState(0, gs);

        rhi::platform::InputEvent ku{};
        ku.type = rhi::platform::InputEventType::KeyUp;
        ku.timestampNs = tsBase;
        ku.keyCode = kKeyW;
        input.InjectEvent(host, ku);

        rhi::platform::InputEvent enterEv{};
        enterEv.type = rhi::platform::InputEventType::KeyDown;
        enterEv.timestampNs = tsBase + 200;
        enterEv.keyCode = kKeyEnter;
        input.InjectEvent(host, enterEv);
    } else if (frameIndex == 3) {
        // 第 3 帧：IME 组合预编辑显示在 DebugHudOverlay 上
        (void)textSvc.SimulateImeComposition(host, "nihao_rhi", 5, 4);
    } else if (frameIndex == 4) {
        // 第 4 帧：提交 UTF-8 文本并关闭 IME，恢复 FPS 指针锁定漫游
        (void)textSvc.SimulateTextCommit(host, "Hello RHI Scene!");
        (void)textSvc.SetClipboardText("Hello RHI Scene!");
        textSvc.EndTextInput(host);
        (void)input.SetPointerLock(host, true);

        std::array<std::string, 1> dropped{"assets/cube_scene.gltf"};
        textSvc.SimulateFileDrop(host, dropped);
    } else if (frameIndex == 5) {
        // 第 5 帧：模拟窗口 DPI / 尺寸动态调整以验证 SwapChain Resize 与 ResourcePool 冷裁剪
        host.SimulateDpiScale(1.25f);
        host.SimulateResize(1280, 720);
    }
}

}  // namespace

int main(int argc, char** argv) {
    std::string gltfModelPath;
    std::string hdrEnvPath;
    std::string cliPresetPath;
    std::string dumpGraphPath;
    std::string dumpTracePath;
    int cliUiOverride = 0;  // 0 = auto (ON for real window, OFF for headless), 1 = ON, -1 = OFF
    renderer::DebugViewMode cliDebugView = renderer::DebugViewMode::Final;
    bool cliEnableProfiler = true;
    bool cliHiZ = false;
    bool cliIbl = false;
    bool cliSkybox = false;
    bool cliNormalMap = false;
    bool cliPointLights = false;
    bool cliSoftShadows = false;
    bool cliBloom = false;
    bool cliTaa = false;
    bool cliSrgb = false;
    bool cliMipmaps = false;
    bool cliGtao = false;
    bool cliAutoExposure = false;
    bool cliCsm = false;
    bool cliPreferCsm = false;
    bool cliClusteredLights = false;
    bool cliSsr = false;
    bool cliVolumetricFog = false;
    bool cliGi = false;
    float cliGiIntensity = 1.15f;
    bool cliMotionBlur = false;
    bool cliDof = false;
    float cliDofFocus = 10.5f;
    float cliDofRange = 3.5f;
    float cliRenderScale = 1.0f;
    bool cliDrs = false;
    renderer::passes::ToneMapOperator cliToneMap = renderer::passes::ToneMapOperator::Aces;
    renderer::passes::ColorGradingPreset cliLut = renderer::passes::ColorGradingPreset::Neutral;
    float cliChromatic = 0.0f;
    float cliFilmGrain = 0.0f;
    bool cliRtReflections = false;
    bool cliLocalShadows = false;
    bool cliPreferLocalAtlas = false;
    bool cliSvgf = true;
    bool cliMotionVectors = true;
    float cliFogDensity = 0.012f;
    float cliFogAnisotropy = 0.65f;
    bool cliEnableAnim = true;
    bool cliPauseAnim = false;
    float cliAnimSpeed = 1.0f;
    int cliOrbitOverride = 0;  // 0 = auto (ON for real window, OFF for headless), 1 = ON, -1 = OFF
    uint32_t cliWidth = 1280;
    uint32_t cliHeight = 720;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--gltf" && i + 1 < argc) {
            gltfModelPath = argv[++i];
        } else if (arg == "--hdr" && i + 1 < argc) {
            hdrEnvPath = argv[++i];
        } else if (arg == "--preset" && i + 1 < argc) {
            cliPresetPath = argv[++i];
        } else if (arg == "--ui") {
            cliUiOverride = 1;
        } else if (arg == "--no-ui") {
            cliUiOverride = -1;
        } else if (arg == "--debug-view" && i + 1 < argc) {
            cliDebugView = ParseDebugViewArg(argv[++i]);
        } else if (arg == "--no-profiler") {
            cliEnableProfiler = false;
        } else if (arg == "--dump-graph" && i + 1 < argc) {
            dumpGraphPath = argv[++i];
        } else if (arg == "--dump-trace" && i + 1 < argc) {
            dumpTracePath = argv[++i];
        } else if (arg == "--width" && i + 1 < argc) {
            const int v = std::atoi(argv[++i]);
            if (v >= 160 && v <= 7680) cliWidth = static_cast<uint32_t>(v);
        } else if (arg == "--height" && i + 1 < argc) {
            const int v = std::atoi(argv[++i]);
            if (v >= 120 && v <= 4320) cliHeight = static_cast<uint32_t>(v);
        } else if (arg == "--orbit") {
            cliOrbitOverride = 1;
        } else if (arg == "--no-orbit") {
            cliOrbitOverride = -1;
        } else if (arg == "--hiz") {
            cliHiZ = true;
        } else if (arg == "--ibl") {
            cliIbl = true;
        } else if (arg == "--skybox") {
            cliSkybox = true;
        } else if (arg == "--normal-map") {
            cliNormalMap = true;
        } else if (arg == "--point-lights") {
            cliPointLights = true;
        } else if (arg == "--soft-shadows") {
            cliSoftShadows = true;
        } else if (arg == "--bloom") {
            cliBloom = true;
        } else if (arg == "--taa") {
            cliTaa = true;
        } else if (arg == "--srgb") {
            cliSrgb = true;
        } else if (arg == "--mipmaps") {
            cliMipmaps = true;
        } else if (arg == "--gtao") {
            cliGtao = true;
        } else if (arg == "--auto-exposure") {
            cliAutoExposure = true;
        } else if (arg == "--csm") {
            cliCsm = true;
        } else if (arg == "--prefer-csm") {
            cliCsm = true;
            cliPreferCsm = true;
        } else if (arg == "--clustered-lights") {
            cliClusteredLights = true;
        } else if (arg == "--ssr") {
            cliSsr = true;
        } else if (arg == "--volumetric-fog") {
            cliVolumetricFog = true;
        } else if (arg == "--gi") {
            cliGi = true;
        } else if (arg == "--gi-intensity" && i + 1 < argc) {
            const float gi = static_cast<float>(std::atof(argv[++i]));
            if (gi >= 0.0f && gi <= 5.0f) cliGiIntensity = gi;
        } else if (arg == "--motion-blur") {
            cliMotionBlur = true;
        } else if (arg == "--dof") {
            cliDof = true;
        } else if (arg == "--dof-focus" && i + 1 < argc) {
            const float fd = static_cast<float>(std::atof(argv[++i]));
            if (fd >= 0.25f && fd <= 200.0f) cliDofFocus = fd;
        } else if (arg == "--dof-range" && i + 1 < argc) {
            const float fr = static_cast<float>(std::atof(argv[++i]));
            if (fr >= 0.15f && fr <= 100.0f) cliDofRange = fr;
        } else if (arg == "--render-scale" && i + 1 < argc) {
            const float rs = static_cast<float>(std::atof(argv[++i]));
            if (rs >= 0.5f && rs <= 1.0f) cliRenderScale = rs;
        } else if (arg == "--drs") {
            cliDrs = true;
        } else if (arg == "--tonemap" && i + 1 < argc) {
            cliToneMap = ParseToneMapArg(argv[++i]);
        } else if (arg == "--lut" && i + 1 < argc) {
            cliLut = ParseLutArg(argv[++i]);
        } else if (arg == "--chromatic" && i + 1 < argc) {
            const float ca = static_cast<float>(std::atof(argv[++i]));
            if (ca >= 0.0f && ca <= 2.0f) cliChromatic = ca;
        } else if (arg == "--film-grain" && i + 1 < argc) {
            const float fg = static_cast<float>(std::atof(argv[++i]));
            if (fg >= 0.0f && fg <= 0.25f) cliFilmGrain = fg;
        } else if (arg == "--rt-reflections") {
            cliSsr = true;
            cliRtReflections = true;
        } else if (arg == "--local-shadows") {
            cliClusteredLights = true;
            cliLocalShadows = true;
        } else if (arg == "--prefer-local-atlas") {
            cliClusteredLights = true;
            cliLocalShadows = true;
            cliPreferLocalAtlas = true;
        } else if (arg == "--svgf") {
            cliSvgf = true;
        } else if (arg == "--no-svgf") {
            cliSvgf = false;
        } else if (arg == "--cinematic") {
            cliHiZ = cliIbl = cliSkybox = cliNormalMap = cliPointLights = cliSoftShadows =
                cliBloom = cliTaa = cliSrgb = cliMipmaps = cliGtao = cliAutoExposure =
                    cliCsm = cliClusteredLights = cliSsr = cliVolumetricFog = cliGi =
                        cliMotionBlur = cliDof = cliRtReflections = cliLocalShadows = true;
            cliToneMap = renderer::passes::ToneMapOperator::AgX;
            cliChromatic = 0.25f;
            cliFilmGrain = 0.015f;
        } else if (arg == "--fog-density" && i + 1 < argc) {
            const float d = static_cast<float>(std::atof(argv[++i]));
            if (d >= 0.0f && d <= 2.0f) cliFogDensity = d;
        } else if (arg == "--fog-anisotropy" && i + 1 < argc) {
            const float g = static_cast<float>(std::atof(argv[++i]));
            if (g >= -0.85f && g <= 0.85f) cliFogAnisotropy = g;
        } else if (arg == "--no-motion-vectors") {
            cliMotionVectors = false;
        } else if (arg == "--no-anim") {
            cliEnableAnim = false;
        } else if (arg == "--pause-anim") {
            cliPauseAnim = true;
        } else if (arg == "--anim-speed" && i + 1 < argc) {
            const float sp = static_cast<float>(std::atof(argv[++i]));
            if (sp > 0.0f && sp <= 10.0f) cliAnimSpeed = sp;
        } else if (arg == "--ultra") {
            cliHiZ = cliIbl = cliSkybox = cliNormalMap = cliPointLights = cliSoftShadows =
                cliBloom = cliTaa = cliSrgb = cliMipmaps = cliGtao = cliAutoExposure =
                    cliCsm = cliClusteredLights = cliSsr = cliVolumetricFog = cliGi = true;
        } else if (arg == "--help" || arg == "-h") {
            std::cout << "Usage: window_app [--gltf <path>] [--hdr <path>] [--width <w>] [--height <h>] "
                         "[--orbit|--no-orbit] [--hiz] [--ibl] [--skybox] [--normal-map] "
                         "[--point-lights] [--soft-shadows] [--bloom] [--taa] "
                         "[--srgb] [--mipmaps] [--gtao] [--auto-exposure] "
                         "[--csm] [--prefer-csm] [--clustered-lights] [--ssr] "
                         "[--volumetric-fog] [--fog-density <f>] [--fog-anisotropy <f>] [--no-motion-vectors] "
                         "[--gi] [--gi-intensity <f>] [--motion-blur] [--dof] [--dof-focus <m>] [--dof-range <m>] "
                         "[--render-scale <0.5..1.0>] [--drs] [--tonemap <aces|agx|agx-punchy>] "
                         "[--lut <neutral|warm|teal-orange|noir>] [--chromatic <f>] [--film-grain <f>] "
                         "[--rt-reflections] [--local-shadows] [--prefer-local-atlas] [--svgf|--no-svgf] "
                         "[--preset <json>] [--ui|--no-ui] "
                         "[--anim-speed <f>] [--pause-anim] [--no-anim] [--ultra] [--cinematic] "
                         "[--debug-view <final|depth|normal|albedo|rm|shadow|ao|meshlet|ssr|clusters|velocity|volumetric|gi|dof|rt-refl|variance>] "
                         "[--no-profiler] [--dump-graph <dot>] [--dump-trace <json>]\n"
                         "Controls (real window): Drag/Touch=Look, WASD/QE=Move, Wheel=Zoom, "
                         "Tab/H=Toggle Interactive Debug UI, O/Space=Toggle Auto-Orbit, "
                         "1-9=Toggle BL/RT/MESH/GTAO/AE/CSM/SSR/CLUSTER/FOG, "
                         "I=Toggle GI, R=Toggle RT-Reflections, L=Toggle LocalShadows, B=Toggle MotionBlur, "
                         "F=Toggle DOF, T=Cycle ToneMap, C=Cycle 3D LUT, U=Cycle TAAU Scale, "
                         "V=Cycle Debug View, 0=Final View, P=Toggle GPU Profiler HUD, "
                         "G=Dump Graph/Trace, Esc=Quit (Drop .glb/.gltf/.hdr/.json to hot-reload)\n";
            return 0;
        }
    }

    // 1. 创建平台窗口宿主与配套显示/输入/文本/电源子系统
    rhi::platform::WindowDesc winDesc{};
    winDesc.width = cliWidth;
    winDesc.height = cliHeight;
    winDesc.title = "RHI SceneRenderer End-to-End Demo";
    winDesc.headlessMaxFrames = 8;

    std::unique_ptr<rhi::platform::WindowHost> host;
    rhi::Result r = rhi::platform::CreateWindowHost(winDesc, host);
    if (!r.ok()) {
        std::cerr << "CreateWindowHost failed: " << r.message << "\n";
        return 1;
    }

    std::unique_ptr<rhi::platform::DisplayManager> displayMgr;
    std::unique_ptr<rhi::platform::InputController> inputCtrl;
    std::unique_ptr<rhi::platform::GamepadSubsystem> gamepadSub;
    std::unique_ptr<rhi::platform::TextAndClipboardService> textSvc;
    std::unique_ptr<rhi::platform::PlatformPowerAndPresent> powerSvc;

    if (!rhi::platform::CreateDisplayManager(displayMgr).ok() ||
        !rhi::platform::CreateInputController(inputCtrl).ok() ||
        !rhi::platform::CreateGamepadSubsystem(gamepadSub).ok() ||
        !rhi::platform::CreateTextAndClipboardService(textSvc).ok() ||
        !rhi::platform::CreatePlatformPowerAndPresent(powerSvc).ok()) {
        std::cerr << "Failed to initialize platform services\n";
        return 1;
    }

    const bool hasRealWindow = (host->GetBackend() != rhi::platform::WindowBackend::Headless);
    inputCtrl->AttachWindow(*host);
    textSvc->AttachWindow(*host, inputCtrl.get());
    (void)inputCtrl->SetRawMouseInput(*host, true);
    // 真窗口（含手机 Termux:X11 触屏拖拽）默认不强锁光标，避免触控失效；Headless 保持原演示状态
    if (!hasRealWindow) {
        (void)inputCtrl->SetPointerLock(*host, true);
    }

    rhi::platform::PowerAndDisplayPolicy powerPolicy{};
    powerPolicy.preventScreensaver = true;
    powerPolicy.preventSystemSleep = true;
    powerPolicy.pauseOnFocusLost = true;
    (void)powerSvc->ApplyPowerPolicy(powerPolicy);

    const char* winName = (host->GetBackend() == rhi::platform::WindowBackend::Glfw)
                              ? "GLFW"
                              : (host->GetBackend() == rhi::platform::WindowBackend::Sdl2
                                     ? "SDL2"
                                     : "Headless");
    uint32_t displayCount = 0;
    (void)displayMgr->EnumerateDisplays({}, &displayCount);
    std::cout << "[WindowApp] Window backend: " << winName
              << " | Displays: " << displayCount << "\n";

    // 2. 配置呈现扩展并创建 RHI Device
    rhi::DeviceDesc devDesc{};
    devDesc.framesInFlight = 2;
    devDesc.enableStats = true;
    devDesc.appName = "RHI_Scene_Window_Demo";

    if (hasRealWindow) {
        devDesc.backend = rhi::BackendType::Vulkan;
        devDesc.enablePresentation = true;
        devDesc.requiredInstanceExtensions = host->GetRequiredVulkanExtensions();
    } else {
        devDesc.backend = rhi::BackendType::Null;
    }

    const std::array<rhi::QueueType, 2> requestedQueues{
        rhi::QueueType::Graphics,
        rhi::QueueType::Compute,
    };
    devDesc.requestedQueues = requestedQueues;

    std::unique_ptr<rhi::Device> device;
    r = rhi::CreateDevice(devDesc, device);
    if (!r.ok() && r.code == rhi::ErrorCode::Unsupported) {
        devDesc.requestedQueues = {};
        r = rhi::CreateDevice(devDesc, device);
    }
    if (!r.ok()) {
        std::cerr << "CreateDevice failed: " << r.message << "\n";
        return 1;
    }
    std::cout << "[WindowApp] RHI Device: " << device->GetAdapterInfo().name
              << " (apiVersion=" << device->GetCaps().apiVersion
              << ", computeQueue=" << (device->GetCaps().computeQueue ? "on" : "off")
              << ", bindless=" << (device->GetCaps().bindless ? "on" : "off")
              << ", rayQuery=" << (device->GetCaps().rayQuery ? "on" : "off")
              << ", meshShader=" << (device->GetCaps().meshShader ? "on" : "off") << ")\n";

    // 3. 创建 Surface（真窗口下）与 SwapChain
    rhi::Handle<rhi::SwapChain> swapChain{};
    const rhi::Extent2D fbSize = host->GetFramebufferSize();
    rhi::SwapChainDesc scDesc{};
    scDesc.width = fbSize.width;
    scDesc.height = fbSize.height;
    scDesc.imageCount = 2;
    scDesc.presentMode = rhi::PresentMode::Fifo;
    scDesc.format = hasRealWindow ? rhi::Format::BGRA8Unorm : rhi::Format::RGBA8Unorm;
    if (hasRealWindow) {
        void* vkSurface = nullptr;
        r = host->CreateVulkanSurface(*device, &vkSurface);
        if (!r.ok()) {
            std::cerr << "CreateVulkanSurface failed: " << r.message << "\n";
            (void)device->Shutdown();
            return 1;
        }
        bool canPresent = false;
        r = rhi::platform::CheckQueueSurfaceSupport(*device, rhi::QueueType::Graphics, vkSurface,
                                                    &canPresent);
        if (!r.ok() || !canPresent) {
            std::cerr << "Graphics queue does not support presenting to surface\n";
            rhi::platform::DestroyVulkanSurface(*device, vkSurface);
            (void)device->Shutdown();
            return 1;
        }
        scDesc.nativeSurface = vkSurface;
        scDesc.ownsSurface = true;
    }
    r = device->CreateSwapChain(scDesc, swapChain);
    if (!r.ok()) {
        std::cerr << "CreateSwapChain failed: " << r.message << "\n";
        (void)device->Shutdown();
        return 1;
    }

    // 4. 初始化高阶多通道场景渲染器（Bindless PBR + 动态 TLAS RayQuery 阴影/AO + R-03 Meshlet + HUD）
    renderer::SceneRendererConfig sceneCfg = renderer::SceneRendererConfig::HighEnd();
    sceneCfg.instanceCount = 64;
    sceneCfg.workerContextCount = 2;
    sceneCfg.useSecondaryInOpaquePass = true;
    sceneCfg.enableHudOverlay = true;
    sceneCfg.enableCulledDiagnosticPass = true;
    sceneCfg.gltfModelPath = gltfModelPath;
    sceneCfg.hdrEnvironmentPath = hdrEnvPath;
    sceneCfg.enableHiZOcclusionCulling = cliHiZ;
    sceneCfg.enableTwoPhaseHiZ = cliHiZ;
    sceneCfg.enableGpuStatsReadback = cliHiZ;
    sceneCfg.enableIbl = cliIbl;
    sceneCfg.enableSkybox = cliSkybox;
    sceneCfg.enableNormalMapping = cliNormalMap;
    sceneCfg.enablePointLights = cliPointLights;
    sceneCfg.enableSoftShadows = cliSoftShadows;
    sceneCfg.enableBloom = cliBloom;
    sceneCfg.enableTaa = cliTaa;
    sceneCfg.enableSrgbTextures = cliSrgb;
    sceneCfg.enableMipmaps = cliMipmaps;
    sceneCfg.enableGtao = cliGtao;
    sceneCfg.enableAutoExposure = cliAutoExposure;
    sceneCfg.enableGpuProfiler = cliEnableProfiler;
    sceneCfg.showProfilerHud = cliEnableProfiler;
    sceneCfg.debugView = cliDebugView;
    sceneCfg.enableCsmShadows = cliCsm;
    sceneCfg.preferCsmOverRayQuery = cliPreferCsm;
    sceneCfg.enableClusteredLighting = cliClusteredLights;
    sceneCfg.enableSsr = cliSsr;
    sceneCfg.enableMotionVectors = cliMotionVectors;
    sceneCfg.enableVolumetricFog = cliVolumetricFog;
    sceneCfg.volumetricFogDensity = cliFogDensity;
    sceneCfg.volumetricFogAnisotropy = cliFogAnisotropy;
    sceneCfg.enableGi = cliGi;
    sceneCfg.giIntensity = cliGiIntensity;
    sceneCfg.enableMotionBlur = cliMotionBlur;
    sceneCfg.enableDof = cliDof;
    sceneCfg.dofFocusDistance = cliDofFocus;
    sceneCfg.dofFocusRange = cliDofRange;
    sceneCfg.renderScale = cliRenderScale;
    sceneCfg.enableDynamicResolution = cliDrs;
    sceneCfg.toneMapOperator = cliToneMap;
    sceneCfg.colorGradingPreset = cliLut;
    sceneCfg.chromaticAberration = cliChromatic;
    sceneCfg.filmGrainStrength = cliFilmGrain;
    sceneCfg.enableRtReflections = cliRtReflections;
    sceneCfg.enableLocalLightShadows = cliLocalShadows;
    sceneCfg.preferLocalShadowAtlas = cliPreferLocalAtlas;
    sceneCfg.enableSvgf = cliSvgf;
    sceneCfg.enableAnimation = cliEnableAnim;
    sceneCfg.animationPaused = cliPauseAnim;
    sceneCfg.animationSpeed = cliAnimSpeed;

    const std::string presetFilePath =
        cliPresetPath.empty() ? std::string("render_preset.json") : cliPresetPath;
    if (!cliPresetPath.empty()) {
        std::string loadErr;
        if (renderer::LoadRenderPresetFile(cliPresetPath, sceneCfg, &loadErr)) {
            std::cout << "[WindowApp] Loaded render preset: " << cliPresetPath << "\n";
        } else {
            std::cerr << "[WindowApp] Warning: failed to load preset '" << cliPresetPath
                      << "': " << loadErr << "\n";
        }
    }
    const renderer::SceneRendererConfig defaultSceneCfg = sceneCfg;

    auto sceneRenderer = std::make_unique<renderer::SceneRenderer>(*device, swapChain, sceneCfg);
    r = sceneRenderer->Initialize();
    if (!r.ok()) {
        std::cerr << "SceneRenderer::Initialize failed: " << r.message << "\n";
        (void)device->Shutdown();
        return 1;
    }
    if (sceneRenderer->IsGltfLoaded()) {
        std::cout << "[WindowApp] Loaded glTF scene: " << gltfModelPath
                  << " | MeshletClusters=" << sceneRenderer->GetTotalMeshletCount();
        if (sceneRenderer->IsAnimationActive()) {
            std::cout << " | Anim=ON(GpuSkin="
                      << (sceneRenderer->IsGpuSkinningActive() ? "ON" : "OFF")
                      << ", Bones=" << sceneRenderer->GetAnimationBoneCount()
                      << ", Duration=" << sceneRenderer->GetAnimationDuration() << "s)";
        }
        std::cout << "\n";
    }

    // 5. 端到端主循环（输入采样 -> 交互式调试 UI / 文件拖放热重载 -> 相机推进 -> IME 叠加 -> RenderGraph 渲染）
    AppInputTracker inputTracker{};
    renderer::ui::DebugUiContext debugUi{};
    bool uiVisible = (cliUiOverride != 0) ? (cliUiOverride > 0) : hasRealWindow;
    bool orbitEnabled = (cliOrbitOverride != 0) ? (cliOrbitOverride > 0) : hasRealWindow;
    float orbitAngleRad = 0.0f;
    float orbitRadius = 10.5f;
    constexpr float kOrbitTargetY = 0.75f;
    constexpr float kOrbitSpeedRadPerSec = 0.35f;
    if (hasRealWindow) {
        std::cout << "[WindowApp] Auto-Orbit: " << (orbitEnabled ? "ON" : "OFF")
                  << " | Debug UI: " << (uiVisible ? "ON" : "OFF")
                  << " (Tab/H=Toggle UI, Drag/Touch or WASD=Camera, O/Space=Orbit, Esc=Quit)\n";
    }

    auto rebuildRendererPreservingCamera = [&]() -> bool {
        const auto savedPos = sceneRenderer->GetCamera().GetPosition();
        const float savedYaw = sceneRenderer->GetCamera().GetYawRad();
        const float savedPitch = sceneRenderer->GetCamera().GetPitchRad();
        const float savedAnimTime = sceneRenderer->GetAnimationTime();
        (void)device->WaitIdle();
        sceneRenderer->ShutdownResources();
        sceneRenderer = std::make_unique<renderer::SceneRenderer>(*device, swapChain, sceneCfg);
        if (!sceneRenderer->Initialize().ok()) return false;
        sceneRenderer->GetCamera().SetPosition(savedPos.x, savedPos.y, savedPos.z);
        sceneRenderer->GetCamera().SetAngles(savedYaw, savedPitch);
        if (sceneRenderer->IsAnimationActive()) {
            sceneRenderer->SetAnimationTime(savedAnimTime);
        }
        return true;
    };

    uint64_t frameIndex = 0;
    auto prevTime = std::chrono::steady_clock::now();

    while (true) {
        host->PollEvents();
        if (host->ShouldClose()) break;

        if (!hasRealWindow) {
            InjectHeadlessDemoScenario(frameIndex, *host, *inputCtrl, *textSvc, *gamepadSub);
        }

        const auto now = std::chrono::steady_clock::now();
        float dtSeconds = std::chrono::duration<float>(now - prevTime).count();
        prevTime = now;
        if (!hasRealWindow || dtSeconds <= 0.0f || dtSeconds > 0.25f) {
            dtSeconds = 1.0f / 60.0f;
        }

        rhi::SwapChain* sc = device->GetSwapChain(swapChain);
        if (host->ConsumeResized()) {
            const rhi::Extent2D sz = host->GetFramebufferSize();
            (void)sc->Resize(sz.width, sz.height);
            sceneRenderer->OnResize(sz.width, sz.height);
        }
        if (sc->GetExtent().width == 0 || sc->GetExtent().height == 0) {
            continue;
        }

        auto camInput = inputTracker.ConsumeFrameInput(*host, *inputCtrl, *textSvc,
                                                       *gamepadSub, hasRealWindow);
        if (inputTracker.quitRequested) {
            break;
        }
        if (inputTracker.toggleUiRequested) {
            uiVisible = !uiVisible;
            if (!uiVisible) {
                sceneRenderer->SetCustomOverlayVertices({});
            }
            std::cout << "[WindowApp] Interactive Debug UI: " << (uiVisible ? "ON" : "OFF")
                      << "\n";
        }

        bool rebuildRequested = false;

        // 处理文件拖放热重载（.glb/.gltf 模型、.hdr 环境贴图、.json 渲染预设）
        const auto droppedFiles = textSvc->GetDroppedFiles();
        if (!droppedFiles.empty()) {
            for (const auto& path : droppedFiles) {
                if (!FileExistsReadable(path)) continue;
                if (EndsWithIgnoreCase(path, ".glb") || EndsWithIgnoreCase(path, ".gltf")) {
                    sceneCfg.gltfModelPath = path;
                    rebuildRequested = true;
                    debugUi.ShowToast("LOADED GLTF: " + PathBasename(path));
                    std::cout << "[WindowApp] FileDrop hot-reload glTF: " << path << "\n";
                } else if (EndsWithIgnoreCase(path, ".hdr")) {
                    sceneCfg.hdrEnvironmentPath = path;
                    sceneCfg.enableIbl = true;
                    sceneCfg.enableSkybox = true;
                    rebuildRequested = true;
                    debugUi.ShowToast("LOADED HDR: " + PathBasename(path));
                    std::cout << "[WindowApp] FileDrop hot-reload HDR: " << path << "\n";
                } else if (EndsWithIgnoreCase(path, ".json")) {
                    const std::string prevGltf = sceneCfg.gltfModelPath;
                    const std::string prevHdr = sceneCfg.hdrEnvironmentPath;
                    std::string err;
                    if (renderer::LoadRenderPresetFile(path, sceneCfg, &err)) {
                        sceneRenderer->ApplyLivePresetConfig(sceneCfg);
                        if ((sceneCfg.gltfModelPath != prevGltf &&
                             (sceneCfg.gltfModelPath.empty() ||
                              FileExistsReadable(sceneCfg.gltfModelPath))) ||
                            (sceneCfg.hdrEnvironmentPath != prevHdr &&
                             (sceneCfg.hdrEnvironmentPath.empty() ||
                              FileExistsReadable(sceneCfg.hdrEnvironmentPath)))) {
                            rebuildRequested = true;
                        }
                        debugUi.ShowToast("LOADED PRESET: " + PathBasename(path));
                        std::cout << "[WindowApp] FileDrop loaded preset: " << path << "\n";
                    } else {
                        debugUi.ShowToast("PRESET ERR: " + err, 4.0f, true);
                    }
                }
            }
        }

        // 构建零外部依赖交互式调试 UI 面板（早于相机更新，确保面板交互隔离镜头拖拽/滚轮）
        bool uiCapturedMouse = false;
        if (uiVisible) {
            const rhi::Extent2D fbExtent = sc->GetExtent();
            const rhi::Extent2D logExtent = host->GetLogicalSize();
            const float coordScaleX =
                (logExtent.width > 0)
                    ? static_cast<float>(fbExtent.width) / static_cast<float>(logExtent.width)
                    : 1.0f;
            const float coordScaleY =
                (logExtent.height > 0)
                    ? static_cast<float>(fbExtent.height) / static_cast<float>(logExtent.height)
                    : 1.0f;

            renderer::ui::UiInputState uiIn{};
            uiIn.mouseX = inputTracker.mouseLogicalX * coordScaleX;
            uiIn.mouseY = inputTracker.mouseLogicalY * coordScaleY;
            uiIn.mouseDown = inputTracker.mouseLeftDown;
            uiIn.mousePressed = inputTracker.mouseLeftPressed;
            uiIn.mouseReleased = inputTracker.mouseLeftReleased;
            uiIn.wheelDeltaY = inputTracker.wheelDeltaY;
            uiIn.fbWidth = fbExtent.width;
            uiIn.fbHeight = fbExtent.height;
            uiIn.dtSeconds = dtSeconds;

            debugUi.BeginFrame(uiIn);
            const float hudScale = (fbExtent.width >= 640 && fbExtent.height >= 360) ? 2.0f : 1.0f;
            const float panelDefaultX = 6.0f * hudScale;
            const float panelDefaultY = 125.0f * hudScale;
            const float panelW = std::min(336.0f, static_cast<float>(fbExtent.width) * 0.32f);
            const float panelMaxH =
                std::max(160.0f, static_cast<float>(fbExtent.height) - panelDefaultY - 12.0f);
            if (debugUi.BeginPanel("inspector", "RHI INSPECTOR [TAB/H]", panelDefaultX,
                                   panelDefaultY, panelW, panelMaxH)) {
                if (debugUi.Section("sec_scene", "SCENE & ASSETS", false)) {
                    const int assetRow0 = debugUi.ButtonRow2(
                        "btn_adv_mats", "ADV MATS",
                        sceneCfg.gltfModelPath.find("advanced_pbr") != std::string::npos,
                        "btn_gi_glass", "GI+GLASS",
                        sceneCfg.gltfModelPath.find("gi_clearcoat") != std::string::npos);
                    if (assetRow0 == 1 &&
                        FileExistsReadable("assets/models/advanced_pbr_materials_showcase.glb")) {
                        sceneCfg.gltfModelPath = "assets/models/advanced_pbr_materials_showcase.glb";
                        rebuildRequested = true;
                        debugUi.ShowToast("SCENE: ADVANCED PBR MATERIALS");
                    } else if (assetRow0 == 2 &&
                               FileExistsReadable("assets/models/gi_clearcoat_glass_showcase.glb")) {
                        sceneCfg.gltfModelPath = "assets/models/gi_clearcoat_glass_showcase.glb";
                        rebuildRequested = true;
                        debugUi.ShowToast("SCENE: GI+GLASS SHOWCASE");
                    }

                    const int assetRow1 = debugUi.ButtonRow2(
                        "btn_robot", "ANIM ROBOT",
                        sceneCfg.gltfModelPath.find("animated_robot") != std::string::npos,
                        "btn_pbr", "PBR SCENE",
                        sceneCfg.gltfModelPath.find("pbr_showcase") != std::string::npos);
                    if (assetRow1 == 1 &&
                        FileExistsReadable("assets/models/animated_robot_showcase.glb")) {
                        sceneCfg.gltfModelPath = "assets/models/animated_robot_showcase.glb";
                        rebuildRequested = true;
                        debugUi.ShowToast("SCENE: ANIMATED ROBOT");
                    } else if (assetRow1 == 2 &&
                               FileExistsReadable("assets/models/pbr_showcase.glb")) {
                        sceneCfg.gltfModelPath = "assets/models/pbr_showcase.glb";
                        rebuildRequested = true;
                        debugUi.ShowToast("SCENE: PBR SHOWCASE");
                    }

                    if (debugUi.Button("btn_proc", "PROCEDURAL CUBES",
                                       sceneCfg.gltfModelPath.empty())) {
                        sceneCfg.gltfModelPath.clear();
                        rebuildRequested = true;
                        debugUi.ShowToast("SCENE: PROCEDURAL CUBES");
                    }

                    const int envRow = debugUi.ButtonRow2(
                        "btn_hdr_sunset", "HDR SUNSET", !sceneCfg.hdrEnvironmentPath.empty(),
                        "btn_sky_proc", "PROC SKY", sceneCfg.hdrEnvironmentPath.empty());
                    if (envRow == 1 && FileExistsReadable("assets/env/studio_sunset.hdr")) {
                        sceneCfg.hdrEnvironmentPath = "assets/env/studio_sunset.hdr";
                        sceneCfg.enableIbl = true;
                        sceneCfg.enableSkybox = true;
                        rebuildRequested = true;
                        debugUi.ShowToast("ENV: studio_sunset.hdr");
                    } else if (envRow == 2) {
                        sceneCfg.hdrEnvironmentPath.clear();
                        rebuildRequested = true;
                        debugUi.ShowToast("ENV: PROCEDURAL SKY");
                    }

                    if (debugUi.Checkbox("chk_orbit", "Auto-Orbit Camera", &orbitEnabled)) {
                        if (orbitEnabled) {
                            const auto p = sceneRenderer->GetCamera().GetPosition();
                            orbitRadius = std::clamp(std::sqrt(p.x * p.x + p.z * p.z), 4.0f, 24.0f);
                            orbitAngleRad = std::atan2(p.x, p.z);
                        }
                    }
                    if (sceneRenderer->IsAnimationActive()) {
                        bool animPaused = sceneRenderer->IsAnimationPaused();
                        if (debugUi.Checkbox("chk_anim_pause", "Pause Animation", &animPaused)) {
                            sceneRenderer->SetAnimationPaused(animPaused);
                            sceneCfg.animationPaused = animPaused;
                        }
                        float animSpeed = sceneRenderer->GetAnimationSpeed();
                        if (debugUi.SliderFloat("sld_anim_spd", "Anim Speed", &animSpeed, 0.1f,
                                                3.0f, "%.2fx")) {
                            sceneRenderer->SetAnimationSpeed(animSpeed);
                            sceneCfg.animationSpeed = animSpeed;
                        }
                    }
                }

                if (debugUi.Section("sec_lighting", "LIGHTING & RAYTRACING", true)) {
                    bool sunChanged = false;
                    sunChanged |= debugUi.SliderFloat("sld_sun_az", "Sun Azimuth",
                                                      &sceneCfg.sunAzimuthDeg, 0.0f, 360.0f,
                                                      "%.0f deg");
                    sunChanged |= debugUi.SliderFloat("sld_sun_el", "Sun Elevation",
                                                      &sceneCfg.sunElevationDeg, 8.0f, 82.0f,
                                                      "%.0f deg");
                    if (sunChanged) {
                        sceneRenderer->SetSunAngles(sceneCfg.sunAzimuthDeg,
                                                    sceneCfg.sunElevationDeg);
                    }
                    if (debugUi.SliderFloat("sld_ibl", "IBL Intensity", &sceneCfg.iblIntensity,
                                            0.0f, 3.0f, "%.2f")) {
                        sceneRenderer->SetIblIntensity(sceneCfg.iblIntensity);
                    }
                    if (debugUi.SliderFloat("sld_gtao", "GTAO Strength", &sceneCfg.gtaoStrength,
                                            0.0f, 1.0f, "%.2f")) {
                        sceneRenderer->SetGtaoStrength(sceneCfg.gtaoStrength);
                    }
                    bool giOn = sceneRenderer->IsGiActive();
                    if (debugUi.Checkbox("chk_gi", "Real-Time GI", &giOn)) {
                        sceneCfg.enableGi = giOn;
                        if (!sceneRenderer->SetGiEnabled(giOn)) rebuildRequested = true;
                    }
                    if (debugUi.SliderFloat("sld_gi_int", "GI Intensity", &sceneCfg.giIntensity,
                                            0.0f, 3.0f, "%.2f")) {
                        sceneRenderer->SetGiIntensity(sceneCfg.giIntensity);
                    }
                    bool ssrOn = sceneRenderer->IsSsrActive();
                    if (debugUi.Checkbox("chk_ssr", "Hi-Z SSR", &ssrOn)) {
                        sceneCfg.enableSsr = ssrOn;
                        if (!sceneRenderer->SetSsrEnabled(ssrOn)) rebuildRequested = true;
                    }
                    bool rtReflOn = sceneRenderer->IsRtReflectionsActive();
                    if (debugUi.Checkbox("chk_rtrefl", "Hybrid RT Refl", &rtReflOn)) {
                        sceneCfg.enableRtReflections = rtReflOn;
                        if (!sceneRenderer->SetRtReflectionsEnabled(rtReflOn)) {
                            rebuildRequested = true;
                        }
                    }
                    if (debugUi.SliderFloat("sld_ssr_int", "Refl Intensity", &sceneCfg.ssrIntensity,
                                            0.0f, 2.0f, "%.2f")) {
                        sceneRenderer->SetSsrIntensity(sceneCfg.ssrIntensity);
                    }
                    bool locShdOn = sceneRenderer->IsLocalLightShadowsActive();
                    if (debugUi.Checkbox("chk_locshd", "Local Light Shadows", &locShdOn)) {
                        sceneCfg.enableLocalLightShadows = locShdOn;
                        if (!sceneRenderer->SetLocalLightShadowsEnabled(locShdOn)) {
                            rebuildRequested = true;
                        }
                    }
                    bool svgfOn = sceneRenderer->IsSvgfActive();
                    if (debugUi.Checkbox("chk_svgf", "SVGF Denoiser [K]", &svgfOn)) {
                        sceneCfg.enableSvgf = svgfOn;
                        sceneRenderer->SetSvgfEnabled(svgfOn);
                        debugUi.ShowToast(svgfOn ? "SVGF DENOISER: ON" : "SVGF DENOISER: OFF");
                    }
                }

                if (debugUi.Section("sec_fog", "VOLUMETRIC FOG", false)) {
                    bool fogOn = sceneRenderer->IsVolumetricFogActive();
                    if (debugUi.Checkbox("chk_fog", "Froxel 3D Fog", &fogOn)) {
                        sceneCfg.enableVolumetricFog = fogOn;
                        if (!sceneRenderer->SetVolumetricFogEnabled(fogOn)) {
                            rebuildRequested = true;
                        }
                    }
                    bool fogChanged = false;
                    fogChanged |= debugUi.SliderFloat("sld_fog_den", "Fog Density",
                                                      &sceneCfg.volumetricFogDensity, 0.0f, 0.08f,
                                                      "%.3f");
                    fogChanged |= debugUi.SliderFloat("sld_fog_g", "Anisotropy (g)",
                                                      &sceneCfg.volumetricFogAnisotropy, -0.5f,
                                                      0.85f, "%.2f");
                    fogChanged |= debugUi.SliderFloat("sld_fog_str", "Fog Strength",
                                                      &sceneCfg.volumetricFogStrength, 0.0f, 2.5f,
                                                      "%.2f");
                    if (fogChanged) {
                        sceneRenderer->SetVolumetricFogParams(sceneCfg.volumetricFogDensity,
                                                              sceneCfg.volumetricFogAnisotropy,
                                                              sceneCfg.volumetricFogStrength);
                    }
                }

                if (debugUi.Section("sec_post", "CAMERA & POST", false)) {
                    float rs = sceneRenderer->GetRenderScale();
                    if (debugUi.SliderFloat("sld_rs", "TAAU Render Scale", &rs, 0.50f, 1.00f,
                                            "%.2f")) {
                        sceneRenderer->SetRenderScale(rs);
                        sceneCfg.renderScale = rs;
                    }
                    if (debugUi.Checkbox("chk_drs", "Dynamic Res (DRS)",
                                         &sceneCfg.enableDynamicResolution)) {
                        sceneRenderer->SetDynamicResolutionEnabled(
                            sceneCfg.enableDynamicResolution);
                    }
                    bool mbOn = sceneRenderer->IsMotionBlurActive();
                    if (debugUi.Checkbox("chk_mb", "Motion Blur", &mbOn)) {
                        sceneCfg.enableMotionBlur = mbOn;
                        (void)sceneRenderer->SetMotionBlurEnabled(mbOn);
                    }
                    if (debugUi.SliderFloat("sld_mb_sh", "MB Shutter", &sceneCfg.motionBlurShutter,
                                            0.0f, 1.5f, "%.2f")) {
                        sceneRenderer->SetMotionBlurParams(sceneCfg.motionBlurShutter,
                                                           sceneCfg.motionBlurMaxPixels);
                    }
                    bool dofOn = sceneRenderer->IsDofActive();
                    if (debugUi.Checkbox("chk_dof", "Bokeh DOF", &dofOn)) {
                        sceneCfg.enableDof = dofOn;
                        (void)sceneRenderer->SetDofEnabled(dofOn);
                    }
                    bool dofChanged = false;
                    dofChanged |= debugUi.SliderFloat("sld_dof_f", "DOF Focus (m)",
                                                      &sceneCfg.dofFocusDistance, 1.0f, 30.0f,
                                                      "%.1f");
                    dofChanged |= debugUi.SliderFloat("sld_dof_r", "DOF Range (m)",
                                                      &sceneCfg.dofFocusRange, 0.5f, 15.0f, "%.1f");
                    dofChanged |= debugUi.SliderFloat("sld_dof_s", "DOF Strength",
                                                      &sceneCfg.dofStrength, 0.0f, 1.0f, "%.2f");
                    if (dofChanged) {
                        sceneRenderer->SetDofParams(sceneCfg.dofFocusDistance,
                                                    sceneCfg.dofFocusRange,
                                                    sceneCfg.dofMaxBokehRadius,
                                                    sceneCfg.dofStrength);
                    }
                    if (debugUi.SliderFloat("sld_bloom", "Bloom Intensity",
                                            &sceneCfg.bloomIntensity, 0.0f, 1.5f, "%.2f")) {
                        sceneRenderer->SetBloomParams(sceneCfg.bloomThreshold,
                                                      sceneCfg.bloomIntensity);
                    }
                    if (debugUi.SliderFloat("sld_aekey", "Exposure Key",
                                            &sceneCfg.autoExposureKeyValue, 0.06f, 0.60f, "%.2f")) {
                        sceneRenderer->SetAutoExposureKey(sceneCfg.autoExposureKeyValue);
                    }
                }

                if (debugUi.Section("sec_color", "COLOR & TONE", true)) {
                    const int tmDelta = debugUi.CycleSelector(
                        "cyc_tm", "ToneMap",
                        renderer::passes::ToneMapOperatorName(sceneRenderer->GetToneMapOperator()));
                    if (tmDelta != 0) {
                        constexpr uint32_t kCnt =
                            static_cast<uint32_t>(renderer::passes::ToneMapOperator::Count);
                        uint32_t cur = static_cast<uint32_t>(sceneRenderer->GetToneMapOperator());
                        cur = (cur + kCnt + static_cast<uint32_t>(tmDelta)) % kCnt;
                        sceneCfg.toneMapOperator =
                            static_cast<renderer::passes::ToneMapOperator>(cur);
                        sceneRenderer->SetToneMapOperator(sceneCfg.toneMapOperator);
                    }

                    const int lutDelta = debugUi.CycleSelector(
                        "cyc_lut", "3D LUT",
                        renderer::passes::ColorGradingPresetName(
                            sceneRenderer->GetColorGradingPreset()));
                    if (lutDelta != 0) {
                        constexpr uint32_t kCnt =
                            static_cast<uint32_t>(renderer::passes::ColorGradingPreset::Count);
                        uint32_t cur =
                            static_cast<uint32_t>(sceneRenderer->GetColorGradingPreset());
                        cur = (cur + kCnt + static_cast<uint32_t>(lutDelta)) % kCnt;
                        sceneCfg.colorGradingPreset =
                            static_cast<renderer::passes::ColorGradingPreset>(cur);
                        sceneRenderer->SetColorGradingPreset(sceneCfg.colorGradingPreset);
                    }

                    bool cgChanged = false;
                    cgChanged |= debugUi.SliderFloat("sld_temp", "Temperature",
                                                     &sceneCfg.colorTemperature, -1.0f, 1.0f,
                                                     "%.2f");
                    cgChanged |= debugUi.SliderFloat("sld_sat", "Saturation",
                                                     &sceneCfg.colorSaturation, 0.0f, 2.0f, "%.2f");
                    cgChanged |= debugUi.SliderFloat("sld_con", "Contrast",
                                                     &sceneCfg.colorContrast, 0.5f, 2.0f, "%.2f");
                    if (cgChanged) {
                        sceneRenderer->SetColorGradingParams(
                            sceneCfg.colorLutStrength, sceneCfg.colorTemperature,
                            sceneCfg.colorTint, sceneCfg.colorSaturation, sceneCfg.colorContrast);
                    }

                    bool lensChanged = false;
                    lensChanged |= debugUi.SliderFloat("sld_ca", "Chromatic Aberr",
                                                       &sceneCfg.chromaticAberration, 0.0f, 2.0f,
                                                       "%.2f");
                    lensChanged |= debugUi.SliderFloat("sld_grain", "Film Grain",
                                                       &sceneCfg.filmGrainStrength, 0.0f, 0.15f,
                                                       "%.3f");
                    if (lensChanged) {
                        sceneRenderer->SetLensEffects(sceneCfg.chromaticAberration,
                                                      sceneCfg.filmGrainStrength);
                    }
                }

                if (debugUi.Section("sec_debug", "DEBUG & PRESETS", true)) {
                    const int dvDelta = debugUi.CycleSelector(
                        "cyc_view", "Debug View",
                        renderer::DebugViewModeName(sceneRenderer->GetDebugViewMode()));
                    if (dvDelta != 0) {
                        constexpr uint32_t kCnt =
                            static_cast<uint32_t>(renderer::DebugViewMode::Count);
                        uint32_t cur = static_cast<uint32_t>(sceneRenderer->GetDebugViewMode());
                        cur = (cur + kCnt + static_cast<uint32_t>(dvDelta)) % kCnt;
                        sceneCfg.debugView = static_cast<renderer::DebugViewMode>(cur);
                        sceneRenderer->SetDebugViewMode(sceneCfg.debugView);
                    }

                    bool showProf = sceneRenderer->GetShowProfilerHud();
                    if (debugUi.Checkbox("chk_prof", "GPU Profiler HUD", &showProf)) {
                        sceneRenderer->SetShowProfilerHud(showProf);
                        sceneCfg.showProfilerHud = showProf;
                    }

                    const int presetAct =
                        debugUi.ButtonRow2("btn_save", "SAVE JSON", false, "btn_load", "LOAD JSON",
                                           false);
                    if (presetAct == 1) {
                        std::string err;
                        if (renderer::SaveRenderPresetFile(presetFilePath, sceneCfg, &err)) {
                            debugUi.ShowToast("SAVED: " + PathBasename(presetFilePath));
                            std::cout << "[WindowApp] Saved preset -> " << presetFilePath << "\n";
                        } else {
                            debugUi.ShowToast("SAVE ERR: " + err, 4.0f, true);
                        }
                    } else if (presetAct == 2) {
                        const std::string prevGltf = sceneCfg.gltfModelPath;
                        const std::string prevHdr = sceneCfg.hdrEnvironmentPath;
                        std::string err;
                        if (renderer::LoadRenderPresetFile(presetFilePath, sceneCfg, &err)) {
                            sceneRenderer->ApplyLivePresetConfig(sceneCfg);
                            if ((sceneCfg.gltfModelPath != prevGltf &&
                                 (sceneCfg.gltfModelPath.empty() ||
                                  FileExistsReadable(sceneCfg.gltfModelPath))) ||
                                (sceneCfg.hdrEnvironmentPath != prevHdr &&
                                 (sceneCfg.hdrEnvironmentPath.empty() ||
                                  FileExistsReadable(sceneCfg.hdrEnvironmentPath)))) {
                                rebuildRequested = true;
                            }
                            debugUi.ShowToast("LOADED: " + PathBasename(presetFilePath));
                            std::cout << "[WindowApp] Loaded preset <- " << presetFilePath << "\n";
                        } else {
                            debugUi.ShowToast("LOAD ERR: " + err, 4.0f, true);
                        }
                    }

                    const int utilAct = debugUi.ButtonRow2(
                        "btn_reset", "RESET DEF", false, "btn_dump", "DUMP TRACE", false);
                    if (utilAct == 1) {
                        sceneCfg = defaultSceneCfg;
                        sceneRenderer->ApplyLivePresetConfig(sceneCfg);
                        debugUi.ShowToast("RESET TO DEFAULTS");
                    } else if (utilAct == 2) {
                        inputTracker.dumpProfileArtifactsRequested = true;
                        debugUi.ShowToast("DUMPED DOT / CHROME TRACE");
                    }
                }
            }
            debugUi.EndPanel();
            debugUi.EndFrame();
            sceneRenderer->SetCustomOverlayVertices(debugUi.GetVertices());
            uiCapturedMouse = debugUi.WantsCaptureMouse();
        }

        if (uiCapturedMouse) {
            camInput.rawMouseDx = 0.0f;
            camInput.rawMouseDy = 0.0f;
            if (std::abs(inputTracker.wheelDeltaY) > 1e-4f) {
                camInput.moveForward -= inputTracker.wheelDeltaY * 2.5f;
            }
            inputTracker.hadManualCameraInput = inputTracker.hadKeyboardOrGamepadMove;
        }

        if (inputTracker.toggleOrbitRequested) {
            orbitEnabled = !orbitEnabled;
            if (orbitEnabled) {
                const auto p = sceneRenderer->GetCamera().GetPosition();
                orbitRadius = std::clamp(std::sqrt(p.x * p.x + p.z * p.z), 4.0f, 24.0f);
                orbitAngleRad = std::atan2(p.x, p.z);
            }
            std::cout << "[WindowApp] Auto-Orbit: " << (orbitEnabled ? "ON" : "OFF") << "\n";
        } else if (orbitEnabled && inputTracker.hadManualCameraInput) {
            orbitEnabled = false;
            std::cout << "[WindowApp] Auto-Orbit: OFF (manual control active; press O/Space to resume)\n";
        }
        if (inputTracker.resetDebugViewRequested) {
            sceneRenderer->SetDebugViewMode(renderer::DebugViewMode::Final);
            sceneCfg.debugView = renderer::DebugViewMode::Final;
            std::cout << "[WindowApp] DebugView: FINAL\n";
        } else if (inputTracker.cycleDebugViewRequested) {
            sceneRenderer->CycleDebugViewMode();
            sceneCfg.debugView = sceneRenderer->GetDebugViewMode();
            std::cout << "[WindowApp] DebugView: "
                      << renderer::DebugViewModeName(sceneCfg.debugView) << "\n";
        }
        if (inputTracker.toggleProfilerHudRequested) {
            const bool nextShow = !sceneRenderer->GetShowProfilerHud();
            sceneRenderer->SetShowProfilerHud(nextShow);
            sceneCfg.showProfilerHud = nextShow;
            std::cout << "[WindowApp] GPU Profiler HUD: " << (nextShow ? "ON" : "OFF") << "\n";
        }
        if (inputTracker.dumpProfileArtifactsRequested) {
            const bool okDot = WriteTextFile("render_graph.dot", sceneRenderer->ExportRenderGraphDot());
            const bool okMmd =
                WriteTextFile("render_graph.mmd", sceneRenderer->ExportRenderGraphMermaid());
            const bool okTrace =
                WriteTextFile("gpu_trace.json", sceneRenderer->ExportChromeTraceJson());
            std::cout << "[WindowApp] Dumped render_graph.dot(" << (okDot ? "ok" : "err")
                      << "), render_graph.mmd(" << (okMmd ? "ok" : "err") << "), gpu_trace.json("
                      << (okTrace ? "ok" : "err") << ")\n";
        }
        if (inputTracker.toggleAnimPauseRequested && sceneRenderer->IsAnimationActive()) {
            const bool nextPaused = !sceneRenderer->IsAnimationPaused();
            sceneRenderer->SetAnimationPaused(nextPaused);
            sceneCfg.animationPaused = nextPaused;
            std::cout << "[WindowApp] Animation: " << (nextPaused ? "PAUSED" : "PLAYING") << "\n";
        }
        if (inputTracker.cycleAnimSpeedRequested && sceneRenderer->IsAnimationActive()) {
            const float curSp = sceneRenderer->GetAnimationSpeed();
            const float nextSp = (curSp < 0.75f) ? 1.0f : ((curSp < 1.5f) ? 2.0f : 0.5f);
            sceneRenderer->SetAnimationSpeed(nextSp);
            sceneCfg.animationSpeed = nextSp;
            std::cout << "[WindowApp] Animation Speed: " << nextSp << "x\n";
        }
        if (inputTracker.toggleSsrRequested) {
            sceneCfg.enableSsr = !sceneCfg.enableSsr;
            std::cout << "[WindowApp] Hi-Z SSR: " << (sceneCfg.enableSsr ? "ON" : "OFF") << "\n";
            if (sceneRenderer->SetSsrEnabled(sceneCfg.enableSsr)) {
                inputTracker.toggleSsrRequested = false;
            }
        }
        if (inputTracker.toggleVolFogRequested) {
            sceneCfg.enableVolumetricFog = !sceneCfg.enableVolumetricFog;
            std::cout << "[WindowApp] Froxel Volumetric Fog: "
                      << (sceneCfg.enableVolumetricFog ? "ON" : "OFF") << "\n";
            if (sceneRenderer->SetVolumetricFogEnabled(sceneCfg.enableVolumetricFog)) {
                inputTracker.toggleVolFogRequested = false;
            }
        }
        if (inputTracker.toggleGiRequested) {
            sceneCfg.enableGi = !sceneCfg.enableGi;
            std::cout << "[WindowApp] Real-Time GI: " << (sceneCfg.enableGi ? "ON" : "OFF")
                      << "\n";
            if (sceneRenderer->SetGiEnabled(sceneCfg.enableGi)) {
                inputTracker.toggleGiRequested = false;
            }
        }
        if (inputTracker.toggleMotionBlurRequested) {
            sceneCfg.enableMotionBlur = !sceneCfg.enableMotionBlur;
            (void)sceneRenderer->SetMotionBlurEnabled(sceneCfg.enableMotionBlur);
            std::cout << "[WindowApp] Motion Blur: "
                      << (sceneRenderer->IsMotionBlurActive() ? "ON" : "OFF") << "\n";
        }
        if (inputTracker.toggleDofRequested) {
            sceneCfg.enableDof = !sceneCfg.enableDof;
            (void)sceneRenderer->SetDofEnabled(sceneCfg.enableDof);
            std::cout << "[WindowApp] Bokeh DOF: "
                      << (sceneRenderer->IsDofActive() ? "ON" : "OFF") << "\n";
        }
        if (inputTracker.cycleToneMapRequested) {
            sceneRenderer->CycleToneMapOperator();
            sceneCfg.toneMapOperator = sceneRenderer->GetToneMapOperator();
            std::cout << "[WindowApp] ToneMap: "
                      << renderer::passes::ToneMapOperatorName(sceneCfg.toneMapOperator) << "\n";
        }
        if (inputTracker.cycleLutRequested) {
            sceneRenderer->CycleColorGradingPreset();
            sceneCfg.colorGradingPreset = sceneRenderer->GetColorGradingPreset();
            std::cout << "[WindowApp] 3D LUT Preset: "
                      << renderer::passes::ColorGradingPresetName(sceneCfg.colorGradingPreset)
                      << "\n";
        }
        if (inputTracker.cycleRenderScaleRequested) {
            const float curRs = sceneRenderer->GetRenderScale();
            const float nextRs = (curRs > 0.90f) ? 0.75f
                                 : (curRs > 0.70f ? 0.67f : (curRs > 0.58f ? 0.50f : 1.0f));
            sceneRenderer->SetRenderScale(nextRs);
            sceneCfg.renderScale = nextRs;
            std::cout << "[WindowApp] TAAU Render Scale: "
                      << static_cast<int>(nextRs * 100.0f + 0.5f) << "%\n";
        }
        if (inputTracker.toggleRtReflRequested) {
            sceneCfg.enableRtReflections = !sceneCfg.enableRtReflections;
            (void)sceneRenderer->SetRtReflectionsEnabled(sceneCfg.enableRtReflections);
            std::cout << "[WindowApp] Hybrid RT Reflections: "
                      << (sceneRenderer->IsRtReflectionsActive() ? "ON" : "OFF") << "\n";
        }
        if (inputTracker.toggleLocalShadowRequested) {
            sceneCfg.enableLocalLightShadows = !sceneCfg.enableLocalLightShadows;
            (void)sceneRenderer->SetLocalLightShadowsEnabled(sceneCfg.enableLocalLightShadows);
            std::cout << "[WindowApp] Local Light Shadows: "
                      << (sceneRenderer->IsLocalLightShadowsActive() ? "ON" : "OFF") << "\n";
        }
        if (inputTracker.toggleSvgfRequested) {
            sceneCfg.enableSvgf = !sceneCfg.enableSvgf;
            sceneRenderer->SetSvgfEnabled(sceneCfg.enableSvgf);
            debugUi.ShowToast(sceneCfg.enableSvgf ? "SVGF DENOISER: ON" : "SVGF DENOISER: OFF");
            std::cout << "[WindowApp] SVGF Denoiser: "
                      << (sceneRenderer->IsSvgfActive() ? "ON" : "OFF") << "\n";
        }
        if (rebuildRequested || inputTracker.toggleBindlessRequested ||
            inputTracker.toggleRtShadowRequested || inputTracker.toggleMeshletRequested ||
            inputTracker.toggleGtaoRequested || inputTracker.toggleAutoExposureRequested ||
            inputTracker.toggleCsmModeRequested || inputTracker.toggleSsrRequested ||
            inputTracker.toggleClusteredRequested || inputTracker.toggleVolFogRequested ||
            inputTracker.toggleGiRequested) {
            if (inputTracker.toggleBindlessRequested) {
                sceneCfg.enableBindlessMaterials = !sceneCfg.enableBindlessMaterials;
            }
            if (inputTracker.toggleRtShadowRequested) {
                sceneCfg.enableRayTracedShadows = !sceneCfg.enableRayTracedShadows;
            }
            if (inputTracker.toggleMeshletRequested) {
                sceneCfg.enableMeshletPipeline = !sceneCfg.enableMeshletPipeline;
            }
            if (inputTracker.toggleGtaoRequested) {
                sceneCfg.enableGtao = !sceneCfg.enableGtao;
            }
            if (inputTracker.toggleAutoExposureRequested) {
                sceneCfg.enableAutoExposure = !sceneCfg.enableAutoExposure;
            }
            if (inputTracker.toggleCsmModeRequested) {
                sceneCfg.enableCsmShadows = true;
                sceneCfg.preferCsmOverRayQuery = !sceneCfg.preferCsmOverRayQuery;
                std::cout << "[WindowApp] Shadow Source: "
                          << (sceneCfg.preferCsmOverRayQuery ? "CSM (3-Cascade PCF)" : "RayQuery")
                          << "\n";
            }
            if (inputTracker.toggleClusteredRequested) {
                sceneCfg.enableClusteredLighting = !sceneCfg.enableClusteredLighting;
                std::cout << "[WindowApp] Clustered Forward+: "
                          << (sceneCfg.enableClusteredLighting ? "ON" : "OFF") << "\n";
            }
            if (!rebuildRendererPreservingCamera()) break;
            if (uiVisible) {
                sceneRenderer->SetCustomOverlayVertices(debugUi.GetVertices());
            }
        }
        if (orbitEnabled) {
            orbitAngleRad += kOrbitSpeedRadPerSec * dtSeconds;
            const float cx = std::sin(orbitAngleRad) * orbitRadius;
            const float cz = std::cos(orbitAngleRad) * orbitRadius;
            const float cy = 3.2f + 0.55f * std::sin(orbitAngleRad * 0.5f);
            const float dx = -cx;
            const float dy = kOrbitTargetY - cy;
            const float dz = -cz;
            const float yaw = std::atan2(dx, -dz);
            const float pitch = std::atan2(dy, std::max(0.001f, orbitRadius));
            sceneRenderer->GetCamera().SetPosition(cx, cy, cz);
            sceneRenderer->GetCamera().SetAngles(yaw, pitch);
        } else {
            sceneRenderer->UpdateCamera(camInput, dtSeconds);
        }

        renderer::SceneFrameTextState textOverlay{};
        textOverlay.imeActive = textSvc->IsTextInputActive();
        const auto comp = textSvc->GetCurrentComposition();
        if (comp.preeditUtf8) textOverlay.imePreedit = comp.preeditUtf8;
        textOverlay.imeCursorOffset = comp.cursorByteOffset;
        textOverlay.imeSelectionLength = comp.selectionLength;
        textOverlay.committedText = textSvc->GetLastCommittedText();
        textOverlay.droppedFileCount = static_cast<uint32_t>(textSvc->GetDroppedFiles().size());
        sceneRenderer->SetTextOverlayState(textOverlay);

        r = sceneRenderer->RenderFrame(frameIndex, dtSeconds);
        if (r.code == rhi::ErrorCode::Timeout || r.code == rhi::ErrorCode::NotReady) {
            continue;
        }
        if (r.code == rhi::ErrorCode::SwapChainOutOfDate) {
            const rhi::Extent2D sz = host->GetFramebufferSize();
            (void)sc->Resize(sz.width, sz.height);
            sceneRenderer->OnResize(sz.width, sz.height);
            continue;
        }
        if (r.code == rhi::ErrorCode::DeviceLost) {
            std::cerr << "[WindowApp] Device lost detected (see spec 5.15 recovery protocol)\n";
            break;
        }
        if (!r.ok()) {
            std::cerr << "[WindowApp] RenderFrame error: " << r.message << "\n";
            break;
        }
        ++frameIndex;
    }

    if (!dumpGraphPath.empty()) {
        if (WriteTextFile(dumpGraphPath, sceneRenderer->ExportRenderGraphDot())) {
            std::cout << "[WindowApp] Exported RenderGraph DOT -> " << dumpGraphPath << "\n";
        }
    }
    if (!dumpTracePath.empty()) {
        if (WriteTextFile(dumpTracePath, sceneRenderer->ExportChromeTraceJson())) {
            std::cout << "[WindowApp] Exported Chrome Trace JSON -> " << dumpTracePath << "\n";
        }
    }

    const auto st = sceneRenderer->GetLastFrameStats();
    const auto camPos = sceneRenderer->GetCamera().GetPosition();
    std::cout << "[WindowApp] Rendered " << frameIndex << " frames cleanly | "
              << "LivePasses=" << st.graph.livePasses
              << " (Culled=" << st.graph.culledPasses << ")"
              << ", Batches=" << st.graph.submissionBatches
              << ", AsyncOverlapPasses=" << st.graph.asyncOverlapPasses
              << ", Features=[BL:" << (st.bindlessActive ? "ON" : "OFF")
              << ",RT:" << (st.rayTracedShadowsActive ? "ON" : "OFF")
              << ",MESH:" << (st.meshletActive ? "ON" : "OFF")
              << ",SKY:" << (st.skyboxActive ? "ON" : "OFF")
              << ",GTAO:" << (st.gtaoActive ? "ON" : "OFF")
              << ",AE:" << (st.autoExposureActive ? "ON" : "OFF")
              << ",SRGB:" << (st.srgbTexturesActive ? "ON" : "OFF")
              << ",HDR:" << (st.externalHdrEnvActive ? "ON" : "OFF")
              << ",CSM:" << (st.csmShadowsActive ? "ON" : "OFF")
              << ",SSR:" << (st.ssrActive ? (st.rtReflectionsActive ? "RT" : "ON") : "OFF")
              << ",CL:" << st.activeClusterLightCount
              << ",LSHD:" << (st.localLightShadowsActive
                                  ? (st.localLightShadowRayQueryActive ? "RT" : "ATLAS")
                                  : "OFF")
              << ",FOG:" << (st.volumetricFogActive ? (st.volumetricRayQueryActive ? "RT" : "CSM") : "OFF")
              << ",GI:" << (st.giActive ? (st.giRayQueryActive ? "RT" : "SSGI") : "OFF")
              << ",SVGF:" << (st.svgfActive ? "ON" : "OFF")
              << ",ADVMAT:" << st.advancedPbrMaterialCount
              << ",MB:" << (st.motionBlurActive ? "ON" : "OFF")
              << ",DOF:" << (st.dofActive ? "ON" : "OFF")
              << ",TM:" << renderer::passes::ToneMapOperatorName(st.toneMapOperator)
              << ",LUT:" << renderer::passes::ColorGradingPresetName(st.colorGradingPreset)
              << ",RS:" << static_cast<int>(st.activeRenderScale * 100.0f + 0.5f) << "%"
              << ",MV:" << (st.motionVectorsActive ? "ON" : "OFF")
              << ",ANIM:" << (st.animationActive ? (st.gpuSkinningActive ? "SKIN" : "ON") : "OFF")
              << ",GLTF:" << (st.gltfLoaded ? "ON" : "OFF")
              << ",PROF:" << (st.gpuProfilerActive ? "ON" : "OFF") << "]"
              << ", View=" << renderer::DebugViewModeName(st.debugView)
              << ", GpuMs=" << st.gpuTotalMs
              << ", TLAS(Build=" << st.tlasBuildCount << ",Update=" << st.tlasUpdateCount
              << ",DynBLAS=" << st.dynamicBlasRebuildCount << ")"
              << ", Visible=" << st.visibleInstances << "/" << st.totalInstances
              << " (Mask=" << st.alphaMaskedInstanceCount
              << ",DS=" << st.doubleSidedInstanceCount
              << ",Blend=" << st.transparentInstanceCount << ")"
              << ", Meshlets=" << st.totalMeshlets
              << ", CamPos=(" << camPos.x << "," << camPos.y << "," << camPos.z << ")"
              << ", CommittedText=\"" << textSvc->GetLastCommittedText() << "\"\n";

    // 6. 显式退出协议（释放电源抑制 -> 销毁渲染器资源 -> WaitIdle -> Shutdown）
    powerSvc.reset();
    sceneRenderer->ShutdownResources();
    sceneRenderer.reset();
    (void)device->WaitIdle();
    (void)device->Shutdown();
    device.reset();
    textSvc.reset();
    gamepadSub.reset();
    inputCtrl.reset();
    displayMgr.reset();
    host.reset();
    return 0;
}
