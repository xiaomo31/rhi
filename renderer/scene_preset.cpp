#include "renderer/scene_preset.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>

namespace renderer {
namespace {

std::string EscapeJsonString(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 4);
    for (char c : s) {
        if (c == '\\') out += "\\\\";
        else if (c == '"') out += "\\\"";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else out.push_back(c);
    }
    return out;
}

const char* ToneMapToJsonName(passes::ToneMapOperator op) noexcept {
    switch (op) {
        case passes::ToneMapOperator::AgX: return "agx";
        case passes::ToneMapOperator::AgXPunchy: return "agx-punchy";
        case passes::ToneMapOperator::Aces:
        case passes::ToneMapOperator::Count: break;
    }
    return "aces";
}

passes::ToneMapOperator ToneMapFromJsonName(const std::string& s) noexcept {
    if (s == "agx" || s == "AGX") return passes::ToneMapOperator::AgX;
    if (s == "agx-punchy" || s == "AGX-P" || s == "punchy") {
        return passes::ToneMapOperator::AgXPunchy;
    }
    return passes::ToneMapOperator::Aces;
}

const char* LutToJsonName(passes::ColorGradingPreset p) noexcept {
    switch (p) {
        case passes::ColorGradingPreset::FilmicWarm: return "warm";
        case passes::ColorGradingPreset::CyberTealOrange: return "teal-orange";
        case passes::ColorGradingPreset::NoirMonochrome: return "noir";
        case passes::ColorGradingPreset::Neutral:
        case passes::ColorGradingPreset::Count: break;
    }
    return "neutral";
}

passes::ColorGradingPreset LutFromJsonName(const std::string& s) noexcept {
    if (s == "warm" || s == "WARM" || s == "filmic-warm") {
        return passes::ColorGradingPreset::FilmicWarm;
    }
    if (s == "teal-orange" || s == "TEAL-ORG" || s == "cyber") {
        return passes::ColorGradingPreset::CyberTealOrange;
    }
    if (s == "noir" || s == "NOIR" || s == "mono") {
        return passes::ColorGradingPreset::NoirMonochrome;
    }
    return passes::ColorGradingPreset::Neutral;
}

const char* DebugViewToJsonName(DebugViewMode m) noexcept {
    switch (m) {
        case DebugViewMode::Depth: return "depth";
        case DebugViewMode::WorldNormal: return "normal";
        case DebugViewMode::Albedo: return "albedo";
        case DebugViewMode::RoughnessMetal: return "rm";
        case DebugViewMode::Shadow: return "shadow";
        case DebugViewMode::AmbientOcclusion: return "ao";
        case DebugViewMode::MeshletCluster: return "meshlet";
        case DebugViewMode::Ssr: return "ssr";
        case DebugViewMode::LightClusterHeatmap: return "clusters";
        case DebugViewMode::Velocity: return "velocity";
        case DebugViewMode::Volumetric: return "volumetric";
        case DebugViewMode::GlobalIllumination: return "gi";
        case DebugViewMode::DepthOfField: return "dof";
        case DebugViewMode::RtReflections: return "rt-refl";
        case DebugViewMode::SvgfVariance: return "variance";
        case DebugViewMode::Final:
        case DebugViewMode::Count: break;
    }
    return "final";
}

DebugViewMode DebugViewFromJsonName(const std::string& s) noexcept {
    if (s == "depth") return DebugViewMode::Depth;
    if (s == "normal") return DebugViewMode::WorldNormal;
    if (s == "albedo") return DebugViewMode::Albedo;
    if (s == "rm") return DebugViewMode::RoughnessMetal;
    if (s == "shadow") return DebugViewMode::Shadow;
    if (s == "ao") return DebugViewMode::AmbientOcclusion;
    if (s == "meshlet") return DebugViewMode::MeshletCluster;
    if (s == "ssr") return DebugViewMode::Ssr;
    if (s == "clusters") return DebugViewMode::LightClusterHeatmap;
    if (s == "velocity") return DebugViewMode::Velocity;
    if (s == "volumetric") return DebugViewMode::Volumetric;
    if (s == "gi") return DebugViewMode::GlobalIllumination;
    if (s == "dof") return DebugViewMode::DepthOfField;
    if (s == "rt-refl") return DebugViewMode::RtReflections;
    if (s == "variance") return DebugViewMode::SvgfVariance;
    return DebugViewMode::Final;
}

struct JsonCursor {
    std::string_view src;
    size_t pos = 0;

    void SkipWs() {
        while (pos < src.size() &&
               (src[pos] == ' ' || src[pos] == '\t' || src[pos] == '\r' || src[pos] == '\n')) {
            ++pos;
        }
    }

    bool Consume(char ch) {
        SkipWs();
        if (pos < src.size() && src[pos] == ch) {
            ++pos;
            return true;
        }
        return false;
    }

    bool ParseString(std::string& out) {
        SkipWs();
        if (pos >= src.size() || src[pos] != '"') return false;
        ++pos;
        out.clear();
        while (pos < src.size()) {
            char c = src[pos++];
            if (c == '"') return true;
            if (c == '\\' && pos < src.size()) {
                char esc = src[pos++];
                if (esc == '"' || esc == '\\' || esc == '/') out.push_back(esc);
                else if (esc == 'n') out.push_back('\n');
                else if (esc == 'r') out.push_back('\r');
                else if (esc == 't') out.push_back('\t');
                else out.push_back(esc);
            } else {
                out.push_back(c);
            }
        }
        return false;
    }

    bool ParseBool(bool& out) {
        SkipWs();
        if (src.substr(pos, 4) == "true") {
            pos += 4;
            out = true;
            return true;
        }
        if (src.substr(pos, 5) == "false") {
            pos += 5;
            out = false;
            return true;
        }
        return false;
    }

    bool ParseNumber(double& out) {
        SkipWs();
        size_t start = pos;
        if (pos < src.size() && (src[pos] == '-' || src[pos] == '+')) ++pos;
        bool hasDigit = false;
        while (pos < src.size() && std::isdigit(static_cast<unsigned char>(src[pos]))) {
            hasDigit = true;
            ++pos;
        }
        if (pos < src.size() && src[pos] == '.') {
            ++pos;
            while (pos < src.size() && std::isdigit(static_cast<unsigned char>(src[pos]))) {
                hasDigit = true;
                ++pos;
            }
        }
        if (hasDigit && pos < src.size() && (src[pos] == 'e' || src[pos] == 'E')) {
            ++pos;
            if (pos < src.size() && (src[pos] == '-' || src[pos] == '+')) ++pos;
            while (pos < src.size() && std::isdigit(static_cast<unsigned char>(src[pos]))) {
                ++pos;
            }
        }
        if (!hasDigit) {
            pos = start;
            return false;
        }
        std::string token(src.substr(start, pos - start));
        char* endPtr = nullptr;
        out = std::strtod(token.c_str(), &endPtr);
        return endPtr != token.c_str() && std::isfinite(out);
    }

    bool SkipValue() {
        SkipWs();
        if (pos >= src.size()) return false;
        char c = src[pos];
        if (c == '"') {
            std::string dummy;
            return ParseString(dummy);
        }
        if (c == '{' || c == '[') {
            const char open = c;
            const char close = (c == '{') ? '}' : ']';
            int depth = 0;
            while (pos < src.size()) {
                char ch = src[pos++];
                if (ch == '"') {
                    --pos;
                    std::string dummy;
                    if (!ParseString(dummy)) return false;
                } else if (ch == open) {
                    ++depth;
                } else if (ch == close) {
                    --depth;
                    if (depth == 0) return true;
                }
            }
            return false;
        }
        if (src.substr(pos, 4) == "true") {
            pos += 4;
            return true;
        }
        if (src.substr(pos, 5) == "false") {
            pos += 5;
            return true;
        }
        if (src.substr(pos, 4) == "null") {
            pos += 4;
            return true;
        }
        double num = 0.0;
        return ParseNumber(num);
    }
};

}  // namespace

std::string SerializeRenderPresetJson(const SceneRendererConfig& cfg) {
    std::ostringstream os;
    auto fmtFloat = [](float v) {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%.4f", v);
        return std::string(buf);
    };
    auto bstr = [](bool b) { return b ? "true" : "false"; };

    os << "{\n";
    os << "  \"version\": 1,\n";
    os << "  \"gltfModelPath\": \"" << EscapeJsonString(cfg.gltfModelPath) << "\",\n";
    os << "  \"hdrEnvironmentPath\": \"" << EscapeJsonString(cfg.hdrEnvironmentPath) << "\",\n";
    os << "  \"sunAzimuthDeg\": " << fmtFloat(cfg.sunAzimuthDeg) << ",\n";
    os << "  \"sunElevationDeg\": " << fmtFloat(cfg.sunElevationDeg) << ",\n";
    os << "  \"iblIntensity\": " << fmtFloat(cfg.iblIntensity) << ",\n";
    os << "  \"gtaoStrength\": " << fmtFloat(cfg.gtaoStrength) << ",\n";
    os << "  \"autoExposureKeyValue\": " << fmtFloat(cfg.autoExposureKeyValue) << ",\n";
    os << "  \"bloomIntensity\": " << fmtFloat(cfg.bloomIntensity) << ",\n";
    os << "  \"bloomThreshold\": " << fmtFloat(cfg.bloomThreshold) << ",\n";
    os << "  \"enableSsr\": " << bstr(cfg.enableSsr) << ",\n";
    os << "  \"ssrIntensity\": " << fmtFloat(cfg.ssrIntensity) << ",\n";
    os << "  \"enableRtReflections\": " << bstr(cfg.enableRtReflections) << ",\n";
    os << "  \"enableLocalLightShadows\": " << bstr(cfg.enableLocalLightShadows) << ",\n";
    os << "  \"enableGi\": " << bstr(cfg.enableGi) << ",\n";
    os << "  \"giIntensity\": " << fmtFloat(cfg.giIntensity) << ",\n";
    os << "  \"enableSvgf\": " << bstr(cfg.enableSvgf) << ",\n";
    os << "  \"enableVolumetricFog\": " << bstr(cfg.enableVolumetricFog) << ",\n";
    os << "  \"volumetricFogDensity\": " << fmtFloat(cfg.volumetricFogDensity) << ",\n";
    os << "  \"volumetricFogAnisotropy\": " << fmtFloat(cfg.volumetricFogAnisotropy) << ",\n";
    os << "  \"volumetricFogStrength\": " << fmtFloat(cfg.volumetricFogStrength) << ",\n";
    os << "  \"enableMotionBlur\": " << bstr(cfg.enableMotionBlur) << ",\n";
    os << "  \"motionBlurShutter\": " << fmtFloat(cfg.motionBlurShutter) << ",\n";
    os << "  \"enableDof\": " << bstr(cfg.enableDof) << ",\n";
    os << "  \"dofFocusDistance\": " << fmtFloat(cfg.dofFocusDistance) << ",\n";
    os << "  \"dofFocusRange\": " << fmtFloat(cfg.dofFocusRange) << ",\n";
    os << "  \"dofStrength\": " << fmtFloat(cfg.dofStrength) << ",\n";
    os << "  \"renderScale\": " << fmtFloat(cfg.renderScale) << ",\n";
    os << "  \"enableDynamicResolution\": " << bstr(cfg.enableDynamicResolution) << ",\n";
    os << "  \"toneMapOperator\": \"" << ToneMapToJsonName(cfg.toneMapOperator) << "\",\n";
    os << "  \"colorGradingPreset\": \"" << LutToJsonName(cfg.colorGradingPreset) << "\",\n";
    os << "  \"colorLutStrength\": " << fmtFloat(cfg.colorLutStrength) << ",\n";
    os << "  \"colorTemperature\": " << fmtFloat(cfg.colorTemperature) << ",\n";
    os << "  \"colorTint\": " << fmtFloat(cfg.colorTint) << ",\n";
    os << "  \"colorSaturation\": " << fmtFloat(cfg.colorSaturation) << ",\n";
    os << "  \"colorContrast\": " << fmtFloat(cfg.colorContrast) << ",\n";
    os << "  \"chromaticAberration\": " << fmtFloat(cfg.chromaticAberration) << ",\n";
    os << "  \"filmGrainStrength\": " << fmtFloat(cfg.filmGrainStrength) << ",\n";
    os << "  \"animationPaused\": " << bstr(cfg.animationPaused) << ",\n";
    os << "  \"animationSpeed\": " << fmtFloat(cfg.animationSpeed) << ",\n";
    os << "  \"debugView\": \"" << DebugViewToJsonName(cfg.debugView) << "\",\n";
    os << "  \"showProfilerHud\": " << bstr(cfg.showProfilerHud) << "\n";
    os << "}\n";
    return os.str();
}

bool DeserializeRenderPresetJson(std::string_view jsonText, SceneRendererConfig& inOutCfg,
                                 std::string* outError) {
    JsonCursor cur{jsonText, 0};
    if (!cur.Consume('{')) {
        if (outError) *outError = "Preset JSON must start with '{'";
        return false;
    }

    SceneRendererConfig tmp = inOutCfg;
    bool first = true;
    while (true) {
        cur.SkipWs();
        if (cur.Consume('}')) break;
        if (!first && !cur.Consume(',')) {
            if (outError) *outError = "Expected ',' or '}' in preset JSON";
            return false;
        }
        first = false;

        std::string key;
        if (!cur.ParseString(key)) {
            if (outError) *outError = "Expected string key in preset JSON";
            return false;
        }
        if (!cur.Consume(':')) {
            if (outError) *outError = "Expected ':' after key '" + key + "'";
            return false;
        }

        auto readFloat = [&](float& dst, float lo, float hi) -> bool {
            double v = 0.0;
            if (!cur.ParseNumber(v)) return false;
            dst = std::clamp(static_cast<float>(v), lo, hi);
            return true;
        };
        auto readBool = [&](bool& dst) -> bool { return cur.ParseBool(dst); };
        auto readString = [&](std::string& dst) -> bool { return cur.ParseString(dst); };

        bool ok = true;
        if (key == "gltfModelPath") ok = readString(tmp.gltfModelPath);
        else if (key == "hdrEnvironmentPath") ok = readString(tmp.hdrEnvironmentPath);
        else if (key == "sunAzimuthDeg") ok = readFloat(tmp.sunAzimuthDeg, 0.0f, 360.0f);
        else if (key == "sunElevationDeg") ok = readFloat(tmp.sunElevationDeg, 5.0f, 85.0f);
        else if (key == "iblIntensity") ok = readFloat(tmp.iblIntensity, 0.0f, 4.0f);
        else if (key == "gtaoStrength") ok = readFloat(tmp.gtaoStrength, 0.0f, 1.0f);
        else if (key == "autoExposureKeyValue") ok = readFloat(tmp.autoExposureKeyValue, 0.04f, 1.0f);
        else if (key == "bloomIntensity") ok = readFloat(tmp.bloomIntensity, 0.0f, 2.0f);
        else if (key == "bloomThreshold") ok = readFloat(tmp.bloomThreshold, 0.1f, 8.0f);
        else if (key == "enableSsr") ok = readBool(tmp.enableSsr);
        else if (key == "ssrIntensity") ok = readFloat(tmp.ssrIntensity, 0.0f, 2.5f);
        else if (key == "enableRtReflections") ok = readBool(tmp.enableRtReflections);
        else if (key == "enableLocalLightShadows") ok = readBool(tmp.enableLocalLightShadows);
        else if (key == "enableGi") ok = readBool(tmp.enableGi);
        else if (key == "giIntensity") ok = readFloat(tmp.giIntensity, 0.0f, 4.0f);
        else if (key == "enableSvgf") ok = readBool(tmp.enableSvgf);
        else if (key == "enableVolumetricFog") ok = readBool(tmp.enableVolumetricFog);
        else if (key == "volumetricFogDensity") ok = readFloat(tmp.volumetricFogDensity, 0.0f, 0.25f);
        else if (key == "volumetricFogAnisotropy") ok = readFloat(tmp.volumetricFogAnisotropy, -0.85f, 0.85f);
        else if (key == "volumetricFogStrength") ok = readFloat(tmp.volumetricFogStrength, 0.0f, 3.0f);
        else if (key == "enableMotionBlur") ok = readBool(tmp.enableMotionBlur);
        else if (key == "motionBlurShutter") ok = readFloat(tmp.motionBlurShutter, 0.0f, 2.0f);
        else if (key == "enableDof") ok = readBool(tmp.enableDof);
        else if (key == "dofFocusDistance") ok = readFloat(tmp.dofFocusDistance, 0.25f, 200.0f);
        else if (key == "dofFocusRange") ok = readFloat(tmp.dofFocusRange, 0.15f, 100.0f);
        else if (key == "dofStrength") ok = readFloat(tmp.dofStrength, 0.0f, 1.0f);
        else if (key == "renderScale") ok = readFloat(tmp.renderScale, 0.5f, 1.0f);
        else if (key == "enableDynamicResolution") ok = readBool(tmp.enableDynamicResolution);
        else if (key == "toneMapOperator") {
            std::string s;
            ok = readString(s);
            if (ok) tmp.toneMapOperator = ToneMapFromJsonName(s);
        } else if (key == "colorGradingPreset") {
            std::string s;
            ok = readString(s);
            if (ok) tmp.colorGradingPreset = LutFromJsonName(s);
        } else if (key == "colorLutStrength") ok = readFloat(tmp.colorLutStrength, 0.0f, 1.0f);
        else if (key == "colorTemperature") ok = readFloat(tmp.colorTemperature, -1.0f, 1.0f);
        else if (key == "colorTint") ok = readFloat(tmp.colorTint, -1.0f, 1.0f);
        else if (key == "colorSaturation") ok = readFloat(tmp.colorSaturation, 0.0f, 2.0f);
        else if (key == "colorContrast") ok = readFloat(tmp.colorContrast, 0.5f, 2.0f);
        else if (key == "chromaticAberration") ok = readFloat(tmp.chromaticAberration, 0.0f, 2.0f);
        else if (key == "filmGrainStrength") ok = readFloat(tmp.filmGrainStrength, 0.0f, 0.25f);
        else if (key == "animationPaused") ok = readBool(tmp.animationPaused);
        else if (key == "animationSpeed") ok = readFloat(tmp.animationSpeed, 0.1f, 5.0f);
        else if (key == "debugView") {
            std::string s;
            ok = readString(s);
            if (ok) tmp.debugView = DebugViewFromJsonName(s);
        } else if (key == "showProfilerHud") ok = readBool(tmp.showProfilerHud);
        else ok = cur.SkipValue();

        if (!ok) {
            if (outError) *outError = "Invalid value for key '" + key + "'";
            return false;
        }
    }

    inOutCfg = tmp;
    return true;
}

bool SaveRenderPresetFile(const std::string& filePath, const SceneRendererConfig& cfg,
                          std::string* outError) {
    std::ofstream ofs(filePath, std::ios::out | std::ios::trunc);
    if (!ofs.is_open()) {
        if (outError) *outError = "Failed to open file for writing: " + filePath;
        return false;
    }
    ofs << SerializeRenderPresetJson(cfg);
    if (!ofs.good()) {
        if (outError) *outError = "Failed writing preset file: " + filePath;
        return false;
    }
    return true;
}

bool LoadRenderPresetFile(const std::string& filePath, SceneRendererConfig& inOutCfg,
                          std::string* outError) {
    std::ifstream ifs(filePath, std::ios::in);
    if (!ifs.is_open()) {
        if (outError) *outError = "Failed to open preset file: " + filePath;
        return false;
    }
    std::ostringstream ss;
    ss << ifs.rdbuf();
    return DeserializeRenderPresetJson(ss.str(), inOutCfg, outError);
}

}  // namespace renderer
