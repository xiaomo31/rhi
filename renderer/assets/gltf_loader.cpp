#include "renderer/assets/gltf_loader.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <variant>

namespace renderer::assets {
namespace {

// ============================================================================
// 1. 轻量级递归下降 JSON 解析器（RFC 8259 子集，零第三方依赖）
// ============================================================================
struct JsonValue;
using JsonObject = std::map<std::string, JsonValue>;
using JsonArray = std::vector<JsonValue>;

struct JsonValue {
    std::variant<std::nullptr_t, bool, double, std::string, JsonArray, JsonObject> data{nullptr};

    bool IsNull() const { return std::holds_alternative<std::nullptr_t>(data); }
    bool IsBool() const { return std::holds_alternative<bool>(data); }
    bool IsNumber() const { return std::holds_alternative<double>(data); }
    bool IsString() const { return std::holds_alternative<std::string>(data); }
    bool IsArray() const { return std::holds_alternative<JsonArray>(data); }
    bool IsObject() const { return std::holds_alternative<JsonObject>(data); }

    bool AsBool(bool def = false) const { return IsBool() ? std::get<bool>(data) : def; }
    double AsNumber(double def = 0.0) const { return IsNumber() ? std::get<double>(data) : def; }
    int64_t AsInt(int64_t def = 0) const {
        return IsNumber() ? static_cast<int64_t>(std::llround(std::get<double>(data))) : def;
    }
    const std::string& AsString() const {
        static const std::string kEmpty;
        return IsString() ? std::get<std::string>(data) : kEmpty;
    }
    const JsonArray& AsArray() const {
        static const JsonArray kEmpty;
        return IsArray() ? std::get<JsonArray>(data) : kEmpty;
    }
    const JsonObject& AsObject() const {
        static const JsonObject kEmpty;
        return IsObject() ? std::get<JsonObject>(data) : kEmpty;
    }
    const JsonValue* Find(const std::string& key) const {
        if (!IsObject()) return nullptr;
        const auto& obj = std::get<JsonObject>(data);
        auto it = obj.find(key);
        return (it != obj.end()) ? &it->second : nullptr;
    }
};

class JsonParser {
public:
    JsonParser(const char* ptr, size_t len) : ptr_(ptr), len_(len) {}

    bool Parse(JsonValue& out, std::string& err) {
        SkipWs();
        if (!ParseValue(out, err)) return false;
        SkipWs();
        if (pos_ != len_) {
            err = "Unexpected trailing characters in JSON";
            return false;
        }
        return true;
    }

private:
    void SkipWs() {
        while (pos_ < len_ &&
               (ptr_[pos_] == ' ' || ptr_[pos_] == '\t' || ptr_[pos_] == '\r' ||
                ptr_[pos_] == '\n')) {
            ++pos_;
        }
    }

    bool ParseValue(JsonValue& out, std::string& err) {
        SkipWs();
        if (pos_ >= len_) {
            err = "Unexpected end of JSON";
            return false;
        }
        const char c = ptr_[pos_];
        if (c == '{') return ParseObject(out, err);
        if (c == '[') return ParseArray(out, err);
        if (c == '"') {
            std::string s;
            if (!ParseString(s, err)) return false;
            out.data = std::move(s);
            return true;
        }
        if (c == 't' && pos_ + 4 <= len_ && std::memcmp(ptr_ + pos_, "true", 4) == 0) {
            pos_ += 4;
            out.data = true;
            return true;
        }
        if (c == 'f' && pos_ + 5 <= len_ && std::memcmp(ptr_ + pos_, "false", 5) == 0) {
            pos_ += 5;
            out.data = false;
            return true;
        }
        if (c == 'n' && pos_ + 4 <= len_ && std::memcmp(ptr_ + pos_, "null", 4) == 0) {
            pos_ += 4;
            out.data = nullptr;
            return true;
        }
        if (c == '-' || (c >= '0' && c <= '9')) return ParseNumber(out, err);
        err = std::string("Unexpected JSON token '") + c + "'";
        return false;
    }

    bool ParseString(std::string& out, std::string& err) {
        if (pos_ >= len_ || ptr_[pos_] != '"') {
            err = "Expected '\"'";
            return false;
        }
        ++pos_;
        out.clear();
        while (pos_ < len_) {
            const char c = ptr_[pos_++];
            if (c == '"') return true;
            if (c == '\\') {
                if (pos_ >= len_) {
                    err = "Unterminated escape in JSON string";
                    return false;
                }
                const char e = ptr_[pos_++];
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        if (pos_ + 4 > len_) {
                            err = "Invalid \\u escape";
                            return false;
                        }
                        uint32_t cp = 0;
                        for (int k = 0; k < 4; ++k) {
                            const char h = ptr_[pos_++];
                            cp <<= 4;
                            if (h >= '0' && h <= '9') cp |= static_cast<uint32_t>(h - '0');
                            else if (h >= 'a' && h <= 'f') cp |= static_cast<uint32_t>(h - 'a' + 10);
                            else if (h >= 'A' && h <= 'F') cp |= static_cast<uint32_t>(h - 'A' + 10);
                            else {
                                err = "Invalid hex digit in \\u escape";
                                return false;
                            }
                        }
                        if (cp < 0x80u) {
                            out.push_back(static_cast<char>(cp));
                        } else if (cp < 0x800u) {
                            out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
                            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                        } else {
                            out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
                            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
                            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                        }
                        break;
                    }
                    default:
                        err = "Invalid escape sequence in JSON string";
                        return false;
                }
            } else {
                out.push_back(c);
            }
        }
        err = "Unterminated JSON string";
        return false;
    }

    bool ParseNumber(JsonValue& out, std::string& err) {
        const size_t start = pos_;
        if (ptr_[pos_] == '-') ++pos_;
        while (pos_ < len_ && std::isdigit(static_cast<unsigned char>(ptr_[pos_]))) ++pos_;
        if (pos_ < len_ && ptr_[pos_] == '.') {
            ++pos_;
            while (pos_ < len_ && std::isdigit(static_cast<unsigned char>(ptr_[pos_]))) ++pos_;
        }
        if (pos_ < len_ && (ptr_[pos_] == 'e' || ptr_[pos_] == 'E')) {
            ++pos_;
            if (pos_ < len_ && (ptr_[pos_] == '+' || ptr_[pos_] == '-')) ++pos_;
            while (pos_ < len_ && std::isdigit(static_cast<unsigned char>(ptr_[pos_]))) ++pos_;
        }
        std::string numStr(ptr_ + start, pos_ - start);
        char* endp = nullptr;
        const double val = std::strtod(numStr.c_str(), &endp);
        if (!endp || endp != numStr.c_str() + numStr.size()) {
            err = "Invalid JSON number: " + numStr;
            return false;
        }
        out.data = val;
        return true;
    }

    bool ParseArray(JsonValue& out, std::string& err) {
        ++pos_;  // '['
        JsonArray arr;
        SkipWs();
        if (pos_ < len_ && ptr_[pos_] == ']') {
            ++pos_;
            out.data = std::move(arr);
            return true;
        }
        while (pos_ < len_) {
            JsonValue elem;
            if (!ParseValue(elem, err)) return false;
            arr.push_back(std::move(elem));
            SkipWs();
            if (pos_ < len_ && ptr_[pos_] == ',') {
                ++pos_;
                continue;
            }
            if (pos_ < len_ && ptr_[pos_] == ']') {
                ++pos_;
                out.data = std::move(arr);
                return true;
            }
            err = "Expected ',' or ']' in JSON array";
            return false;
        }
        err = "Unterminated JSON array";
        return false;
    }

    bool ParseObject(JsonValue& out, std::string& err) {
        ++pos_;  // '{'
        JsonObject obj;
        SkipWs();
        if (pos_ < len_ && ptr_[pos_] == '}') {
            ++pos_;
            out.data = std::move(obj);
            return true;
        }
        while (pos_ < len_) {
            SkipWs();
            std::string key;
            if (!ParseString(key, err)) return false;
            SkipWs();
            if (pos_ >= len_ || ptr_[pos_] != ':') {
                err = "Expected ':' in JSON object";
                return false;
            }
            ++pos_;
            JsonValue val;
            if (!ParseValue(val, err)) return false;
            obj.emplace(std::move(key), std::move(val));
            SkipWs();
            if (pos_ < len_ && ptr_[pos_] == ',') {
                ++pos_;
                continue;
            }
            if (pos_ < len_ && ptr_[pos_] == '}') {
                ++pos_;
                out.data = std::move(obj);
                return true;
            }
            err = "Expected ',' or '}' in JSON object";
            return false;
        }
        err = "Unterminated JSON object";
        return false;
    }

    const char* ptr_ = nullptr;
    size_t len_ = 0;
    size_t pos_ = 0;
};

// ============================================================================
// 2. Base64 解码 + 磁盘文件读取
// ============================================================================
bool DecodeBase64(const std::string& in, std::vector<uint8_t>& out) {
    static constexpr int8_t kLut[128] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
        52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-1,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
        15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
        41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
    };
    out.clear();
    out.reserve((in.size() * 3u) / 4u);
    uint32_t val = 0;
    int valb = -8;
    for (unsigned char c : in) {
        if (std::isspace(c) || c == '=') continue;
        if (c >= 128 || kLut[c] < 0) return false;
        val = (val << 6) | static_cast<uint32_t>(kLut[c]);
        valb += 6;
        if (valb >= 0) {
            out.push_back(static_cast<uint8_t>((val >> valb) & 0xFFu));
            valb -= 8;
        }
    }
    return true;
}

bool ReadFileBytes(const std::string& path, std::vector<uint8_t>& out) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) return false;
    const std::streamsize sz = ifs.tellg();
    if (sz < 0) return false;
    ifs.seekg(0, std::ios::beg);
    out.resize(static_cast<size_t>(sz));
    if (sz > 0 && !ifs.read(reinterpret_cast<char*>(out.data()), sz)) {
        return false;
    }
    return true;
}

std::string JoinPath(const std::string& baseDir, const std::string& rel) {
    if (baseDir.empty() || (!rel.empty() && rel[0] == '/')) return rel;
    if (baseDir.back() == '/' || baseDir.back() == '\\') return baseDir + rel;
    return baseDir + "/" + rel;
}

std::string DirName(const std::string& path) {
    const size_t pos = path.find_last_of("/\\");
    return (pos == std::string::npos) ? std::string{} : path.substr(0, pos);
}

// ============================================================================
// 3. 轻量级图像解码器（PNG 含完整 RFC 1951 Inflate + BMP + TGA + PPM）
// ============================================================================
uint32_t ReadBE32(const uint8_t* p) {
    return (static_cast<uint32_t>(p[0]) << 24) | (static_cast<uint32_t>(p[1]) << 16) |
           (static_cast<uint32_t>(p[2]) << 8) | static_cast<uint32_t>(p[3]);
}

uint16_t ReadLE16(const uint8_t* p) {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

uint32_t ReadLE32(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

struct BitReader {
    const uint8_t* data = nullptr;
    size_t size = 0;
    size_t bytePos = 0;
    uint32_t bitBuf = 0;
    int bitCount = 0;

    bool EnsureBits(int n) {
        while (bitCount < n) {
            if (bytePos >= size) return false;
            bitBuf |= static_cast<uint32_t>(data[bytePos++]) << bitCount;
            bitCount += 8;
        }
        return true;
    }

    uint32_t ReadBits(int n, bool& ok) {
        if (n == 0) return 0;
        if (!EnsureBits(n)) {
            ok = false;
            return 0;
        }
        const uint32_t v = bitBuf & ((1u << n) - 1u);
        bitBuf >>= n;
        bitCount -= n;
        return v;
    }

    void AlignByte() {
        bitBuf = 0;
        bitCount = 0;
    }
};

struct HuffmanTree {
    static constexpr int kMaxBits = 15;
    std::array<int, kMaxBits + 1> count{};
    std::array<int, kMaxBits + 1> firstCode{};
    std::array<int, kMaxBits + 1> firstSym{};
    std::vector<uint16_t> symbols;

    bool Build(std::span<const uint8_t> lengths) {
        count.fill(0);
        for (uint8_t l : lengths) {
            if (l > kMaxBits) return false;
            if (l > 0) ++count[l];
        }
        int code = 0;
        int total = 0;
        std::array<int, kMaxBits + 1> offsets{};
        for (int bits = 1; bits <= kMaxBits; ++bits) {
            code = (code + count[bits - 1]) << 1;
            firstCode[bits] = code;
            firstSym[bits] = total;
            offsets[bits] = total;
            total += count[bits];
        }
        symbols.assign(static_cast<size_t>(total), 0u);
        for (size_t sym = 0; sym < lengths.size(); ++sym) {
            const uint8_t l = lengths[sym];
            if (l > 0) {
                symbols[static_cast<size_t>(offsets[l]++)] = static_cast<uint16_t>(sym);
            }
        }
        return true;
    }

    int Decode(BitReader& br, bool& ok) const {
        int code = 0;
        for (int bits = 1; bits <= kMaxBits; ++bits) {
            const uint32_t b = br.ReadBits(1, ok);
            if (!ok) return -1;
            code = (code << 1) | static_cast<int>(b);
            const int idx = code - firstCode[bits];
            if (idx >= 0 && idx < count[bits]) {
                return symbols[static_cast<size_t>(firstSym[bits] + idx)];
            }
        }
        ok = false;
        return -1;
    }
};

bool ZlibInflate(std::span<const uint8_t> zdata, std::vector<uint8_t>& out) {
    if (zdata.size() < 6) return false;
    const uint8_t cmf = zdata[0];
    const uint8_t flg = zdata[1];
    if ((cmf & 0x0Fu) != 8u) return false;
    if (((static_cast<uint32_t>(cmf) << 8) + flg) % 31u != 0u) return false;
    size_t hdrLen = 2;
    if (flg & 0x20u) hdrLen += 4;  // FDICT
    if (zdata.size() < hdrLen + 4) return false;

    BitReader br{zdata.data() + hdrLen, zdata.size() - hdrLen - 4, 0, 0, 0};
    out.clear();

    static constexpr uint16_t kLenBase[29] = {
        3,4,5,6,7,8,9,10,11,13,15,17,19,23,27,31,
        35,43,51,59,67,83,99,115,131,163,195,227,258};
    static constexpr uint8_t kLenExtra[29] = {
        0,0,0,0,0,0,0,0,1,1,1,1,2,2,2,2,
        3,3,3,3,4,4,4,4,5,5,5,5,0};
    static constexpr uint16_t kDistBase[30] = {
        1,2,3,4,5,7,9,13,17,25,33,49,65,97,129,193,
        257,385,513,769,1025,1537,2049,3073,4097,6145,8193,12289,16385,24577};
    static constexpr uint8_t kDistExtra[30] = {
        0,0,0,0,1,1,2,2,3,3,4,4,5,5,6,6,
        7,7,8,8,9,9,10,10,11,11,12,12,13,13};

    bool ok = true;
    uint32_t bfinal = 0;
    while (!bfinal && ok) {
        bfinal = br.ReadBits(1, ok);
        const uint32_t btype = br.ReadBits(2, ok);
        if (!ok) return false;

        if (btype == 0u) {
            br.AlignByte();
            if (br.bytePos + 4 > br.size) return false;
            const uint16_t len = ReadLE16(br.data + br.bytePos);
            const uint16_t nlen = ReadLE16(br.data + br.bytePos + 2);
            br.bytePos += 4;
            if (static_cast<uint16_t>(~len) != nlen) return false;
            if (br.bytePos + len > br.size) return false;
            out.insert(out.end(), br.data + br.bytePos, br.data + br.bytePos + len);
            br.bytePos += len;
        } else if (btype == 1u || btype == 2u) {
            HuffmanTree litTree{}, distTree{};
            if (btype == 1u) {
                std::array<uint8_t, 288> litLens{};
                for (int i = 0; i <= 143; ++i) litLens[i] = 8;
                for (int i = 144; i <= 255; ++i) litLens[i] = 9;
                for (int i = 256; i <= 279; ++i) litLens[i] = 7;
                for (int i = 280; i <= 287; ++i) litLens[i] = 8;
                std::array<uint8_t, 32> distLens{};
                distLens.fill(5);
                if (!litTree.Build(litLens) || !distTree.Build(distLens)) return false;
            } else {
                const uint32_t hlit = br.ReadBits(5, ok) + 257u;
                const uint32_t hdist = br.ReadBits(5, ok) + 1u;
                const uint32_t hclen = br.ReadBits(4, ok) + 4u;
                if (!ok || hlit > 286u || hdist > 30u) return false;
                static constexpr uint8_t kCodeOrder[19] = {
                    16,17,18,0,8,7,9,6,10,5,11,4,12,3,13,2,14,1,15};
                std::array<uint8_t, 19> clLens{};
                for (uint32_t i = 0; i < hclen; ++i) {
                    clLens[kCodeOrder[i]] = static_cast<uint8_t>(br.ReadBits(3, ok));
                }
                if (!ok) return false;
                HuffmanTree clTree{};
                if (!clTree.Build(clLens)) return false;

                std::vector<uint8_t> allLens;
                allLens.reserve(hlit + hdist);
                while (allLens.size() < hlit + hdist && ok) {
                    const int sym = clTree.Decode(br, ok);
                    if (!ok || sym < 0) return false;
                    if (sym < 16) {
                        allLens.push_back(static_cast<uint8_t>(sym));
                    } else if (sym == 16) {
                        if (allLens.empty()) return false;
                        const uint32_t rep = br.ReadBits(2, ok) + 3u;
                        const uint8_t prev = allLens.back();
                        for (uint32_t r = 0; r < rep; ++r) allLens.push_back(prev);
                    } else if (sym == 17) {
                        const uint32_t rep = br.ReadBits(3, ok) + 3u;
                        for (uint32_t r = 0; r < rep; ++r) allLens.push_back(0u);
                    } else if (sym == 18) {
                        const uint32_t rep = br.ReadBits(7, ok) + 11u;
                        for (uint32_t r = 0; r < rep; ++r) allLens.push_back(0u);
                    } else {
                        return false;
                    }
                }
                if (!ok || allLens.size() != hlit + hdist) return false;
                if (!litTree.Build(std::span<const uint8_t>(allLens.data(), hlit)) ||
                    !distTree.Build(std::span<const uint8_t>(allLens.data() + hlit, hdist))) {
                    return false;
                }
            }

            while (ok) {
                const int sym = litTree.Decode(br, ok);
                if (!ok || sym < 0) return false;
                if (sym < 256) {
                    out.push_back(static_cast<uint8_t>(sym));
                } else if (sym == 256) {
                    break;
                } else {
                    const int lenIdx = sym - 257;
                    if (lenIdx < 0 || lenIdx >= 29) return false;
                    const uint32_t length = kLenBase[lenIdx] + br.ReadBits(kLenExtra[lenIdx], ok);
                    const int distSym = distTree.Decode(br, ok);
                    if (!ok || distSym < 0 || distSym >= 30) return false;
                    const uint32_t dist = kDistBase[distSym] + br.ReadBits(kDistExtra[distSym], ok);
                    if (!ok || dist == 0 || dist > out.size()) return false;
                    for (uint32_t k = 0; k < length; ++k) {
                        out.push_back(out[out.size() - dist]);
                    }
                }
            }
        } else {
            return false;
        }
    }
    return ok;
}

uint8_t PaethPredictor(uint8_t a, uint8_t b, uint8_t c) {
    const int p = static_cast<int>(a) + static_cast<int>(b) - static_cast<int>(c);
    const int pa = std::abs(p - static_cast<int>(a));
    const int pb = std::abs(p - static_cast<int>(b));
    const int pc = std::abs(p - static_cast<int>(c));
    if (pa <= pb && pa <= pc) return a;
    if (pb <= pc) return b;
    return c;
}

rhi::Result DecodePng(std::span<const uint8_t> bytes, LoadedTexture& out) {
    static constexpr uint8_t kSig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
    if (bytes.size() < 33 || std::memcmp(bytes.data(), kSig, 8) != 0) {
        return rhi::Result::Failure(rhi::ErrorCode::InvalidArgument, "Not a valid PNG signature");
    }

    uint32_t w = 0, h = 0;
    uint8_t bitDepth = 0, colorType = 0, interlace = 0;
    std::vector<uint8_t> idat;
    std::vector<uint8_t> plte;

    size_t pos = 8;
    while (pos + 12 <= bytes.size()) {
        const uint32_t chunkLen = ReadBE32(bytes.data() + pos);
        const char* type = reinterpret_cast<const char*>(bytes.data() + pos + 4);
        pos += 8;
        if (pos + chunkLen + 4 > bytes.size()) {
            return rhi::Result::Failure(rhi::ErrorCode::InvalidArgument, "Truncated PNG chunk");
        }
        const uint8_t* chunkData = bytes.data() + pos;
        if (std::memcmp(type, "IHDR", 4) == 0 && chunkLen >= 13) {
            w = ReadBE32(chunkData + 0);
            h = ReadBE32(chunkData + 4);
            bitDepth = chunkData[8];
            colorType = chunkData[9];
            interlace = chunkData[12];
        } else if (std::memcmp(type, "PLTE", 4) == 0) {
            plte.assign(chunkData, chunkData + chunkLen);
        } else if (std::memcmp(type, "IDAT", 4) == 0) {
            idat.insert(idat.end(), chunkData, chunkData + chunkLen);
        } else if (std::memcmp(type, "IEND", 4) == 0) {
            break;
        }
        pos += chunkLen + 4;
    }

    if (w == 0 || h == 0 || bitDepth != 8 || interlace != 0) {
        return rhi::Result::Failure(rhi::ErrorCode::Unsupported,
                                    "Unsupported PNG format (requires 8-bit non-interlaced)");
    }

    uint32_t bpp = 0;
    switch (colorType) {
        case 0: bpp = 1; break;  // Grayscale
        case 2: bpp = 3; break;  // RGB
        case 3: bpp = 1; break;  // Indexed
        case 4: bpp = 2; break;  // Gray+Alpha
        case 6: bpp = 4; break;  // RGBA
        default:
            return rhi::Result::Failure(rhi::ErrorCode::Unsupported, "Unsupported PNG colorType");
    }

    std::vector<uint8_t> inflated;
    if (!ZlibInflate(idat, inflated)) {
        return rhi::Result::Failure(rhi::ErrorCode::InvalidArgument, "PNG zlib inflate failed");
    }

    const size_t stride = static_cast<size_t>(w) * bpp;
    if (inflated.size() < static_cast<size_t>(h) * (stride + 1)) {
        return rhi::Result::Failure(rhi::ErrorCode::InvalidArgument, "PNG scanline data truncated");
    }

    std::vector<uint8_t> raw(static_cast<size_t>(h) * stride, 0u);
    for (uint32_t y = 0; y < h; ++y) {
        const uint8_t filter = inflated[static_cast<size_t>(y) * (stride + 1)];
        const uint8_t* src = inflated.data() + static_cast<size_t>(y) * (stride + 1) + 1;
        uint8_t* dst = raw.data() + static_cast<size_t>(y) * stride;
        const uint8_t* prev = (y > 0) ? (raw.data() + static_cast<size_t>(y - 1) * stride) : nullptr;

        for (size_t x = 0; x < stride; ++x) {
            const uint8_t a = (x >= bpp) ? dst[x - bpp] : 0u;
            const uint8_t b = prev ? prev[x] : 0u;
            const uint8_t c = (prev && x >= bpp) ? prev[x - bpp] : 0u;
            uint8_t val = src[x];
            switch (filter) {
                case 0: break;
                case 1: val = static_cast<uint8_t>(val + a); break;
                case 2: val = static_cast<uint8_t>(val + b); break;
                case 3: val = static_cast<uint8_t>(val + ((static_cast<int>(a) + b) >> 1)); break;
                case 4: val = static_cast<uint8_t>(val + PaethPredictor(a, b, c)); break;
                default:
                    return rhi::Result::Failure(rhi::ErrorCode::InvalidArgument,
                                                "Invalid PNG scanline filter");
            }
            dst[x] = val;
        }
    }

    out.width = w;
    out.height = h;
    out.rgba8.resize(static_cast<size_t>(w) * h * 4u);
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            const uint8_t* s = raw.data() + static_cast<size_t>(y) * stride + static_cast<size_t>(x) * bpp;
            uint8_t* d = out.rgba8.data() + (static_cast<size_t>(y) * w + x) * 4u;
            if (colorType == 6) {
                std::memcpy(d, s, 4);
            } else if (colorType == 2) {
                d[0] = s[0]; d[1] = s[1]; d[2] = s[2]; d[3] = 255u;
            } else if (colorType == 0) {
                d[0] = d[1] = d[2] = s[0]; d[3] = 255u;
            } else if (colorType == 4) {
                d[0] = d[1] = d[2] = s[0]; d[3] = s[1];
            } else if (colorType == 3) {
                const size_t pi = static_cast<size_t>(s[0]) * 3u;
                if (pi + 2 < plte.size()) {
                    d[0] = plte[pi]; d[1] = plte[pi + 1]; d[2] = plte[pi + 2]; d[3] = 255u;
                } else {
                    d[0] = d[1] = d[2] = d[3] = 255u;
                }
            }
        }
    }
    return rhi::Result::Success();
}

rhi::Result DecodeBmp(std::span<const uint8_t> bytes, LoadedTexture& out) {
    if (bytes.size() < 54 || bytes[0] != 'B' || bytes[1] != 'M') {
        return rhi::Result::Failure(rhi::ErrorCode::InvalidArgument, "Invalid BMP header");
    }
    const uint32_t pixelOffset = ReadLE32(bytes.data() + 10);
    const int32_t w = static_cast<int32_t>(ReadLE32(bytes.data() + 18));
    const int32_t hRaw = static_cast<int32_t>(ReadLE32(bytes.data() + 22));
    const uint16_t bpp = ReadLE16(bytes.data() + 28);
    const uint32_t comp = ReadLE32(bytes.data() + 30);
    if (w <= 0 || hRaw == 0 || (bpp != 24 && bpp != 32) || comp != 0) {
        return rhi::Result::Failure(rhi::ErrorCode::Unsupported, "Unsupported BMP format");
    }
    const uint32_t h = static_cast<uint32_t>(std::abs(hRaw));
    const bool bottomUp = (hRaw > 0);
    const size_t rowStride = ((static_cast<size_t>(w) * (bpp / 8u) + 3u) & ~size_t(3u));
    if (pixelOffset + rowStride * h > bytes.size()) {
        return rhi::Result::Failure(rhi::ErrorCode::InvalidArgument, "Truncated BMP pixel data");
    }
    out.width = static_cast<uint32_t>(w);
    out.height = h;
    out.rgba8.resize(static_cast<size_t>(w) * h * 4u);
    for (uint32_t y = 0; y < h; ++y) {
        const uint32_t srcY = bottomUp ? (h - 1u - y) : y;
        const uint8_t* srcRow = bytes.data() + pixelOffset + srcY * rowStride;
        for (int32_t x = 0; x < w; ++x) {
            const uint8_t* s = srcRow + static_cast<size_t>(x) * (bpp / 8u);
            uint8_t* d = out.rgba8.data() + (static_cast<size_t>(y) * w + x) * 4u;
            d[0] = s[2]; d[1] = s[1]; d[2] = s[0];
            d[3] = (bpp == 32) ? s[3] : 255u;
        }
    }
    return rhi::Result::Success();
}

rhi::Result DecodePpm(std::span<const uint8_t> bytes, LoadedTexture& out) {
    if (bytes.size() < 11 || bytes[0] != 'P' || bytes[1] != '6') {
        return rhi::Result::Failure(rhi::ErrorCode::InvalidArgument, "Invalid PPM header");
    }
    size_t pos = 2;
    auto readInt = [&](uint32_t& val) -> bool {
        while (pos < bytes.size()) {
            if (bytes[pos] == '#') {
                while (pos < bytes.size() && bytes[pos] != '\n') ++pos;
            } else if (std::isspace(bytes[pos])) {
                ++pos;
            } else {
                break;
            }
        }
        if (pos >= bytes.size() || !std::isdigit(bytes[pos])) return false;
        val = 0;
        while (pos < bytes.size() && std::isdigit(bytes[pos])) {
            val = val * 10u + static_cast<uint32_t>(bytes[pos++] - '0');
        }
        return true;
    };
    uint32_t w = 0, h = 0, maxv = 0;
    if (!readInt(w) || !readInt(h) || !readInt(maxv) || maxv != 255 || w == 0 || h == 0) {
        return rhi::Result::Failure(rhi::ErrorCode::InvalidArgument, "Malformed PPM metadata");
    }
    if (pos < bytes.size() && std::isspace(bytes[pos])) ++pos;
    if (pos + static_cast<size_t>(w) * h * 3u > bytes.size()) {
        return rhi::Result::Failure(rhi::ErrorCode::InvalidArgument, "Truncated PPM payload");
    }
    out.width = w;
    out.height = h;
    out.rgba8.resize(static_cast<size_t>(w) * h * 4u);
    for (size_t i = 0; i < static_cast<size_t>(w) * h; ++i) {
        out.rgba8[i * 4 + 0] = bytes[pos + i * 3 + 0];
        out.rgba8[i * 4 + 1] = bytes[pos + i * 3 + 1];
        out.rgba8[i * 4 + 2] = bytes[pos + i * 3 + 2];
        out.rgba8[i * 4 + 3] = 255u;
    }
    return rhi::Result::Success();
}

// ============================================================================
// 4. 4x4 矩阵与四元数（列主序，对齐 glTF 2.0 规范）
// ============================================================================
struct Mat4f {
    float m[16] = {
        1, 0, 0, 0,
        0, 1, 0, 0,
        0, 0, 1, 0,
        0, 0, 0, 1,
    };
};

Mat4f Mul(const Mat4f& a, const Mat4f& b) {
    Mat4f r{};
    for (int c = 0; c < 4; ++c) {
        for (int row = 0; row < 4; ++row) {
            float sum = 0.0f;
            for (int k = 0; k < 4; ++k) {
                sum += a.m[k * 4 + row] * b.m[c * 4 + k];
            }
            r.m[c * 4 + row] = sum;
        }
    }
    return r;
}

Mat4f FromTrs(const float t[3], const float q[4], const float s[3]) {
    const float x = q[0], y = q[1], z = q[2], w = q[3];
    const float xx = x * x, yy = y * y, zz = z * z;
    const float xy = x * y, xz = x * z, yz = y * z;
    const float wx = w * x, wy = w * y, wz = w * z;

    Mat4f r{};
    r.m[0] = (1.0f - 2.0f * (yy + zz)) * s[0];
    r.m[1] = (2.0f * (xy + wz)) * s[0];
    r.m[2] = (2.0f * (xz - wy)) * s[0];
    r.m[3] = 0.0f;

    r.m[4] = (2.0f * (xy - wz)) * s[1];
    r.m[5] = (1.0f - 2.0f * (xx + zz)) * s[1];
    r.m[6] = (2.0f * (yz + wx)) * s[1];
    r.m[7] = 0.0f;

    r.m[8] = (2.0f * (xz + wy)) * s[2];
    r.m[9] = (2.0f * (yz - wx)) * s[2];
    r.m[10] = (1.0f - 2.0f * (xx + yy)) * s[2];
    r.m[11] = 0.0f;

    r.m[12] = t[0];
    r.m[13] = t[1];
    r.m[14] = t[2];
    r.m[15] = 1.0f;
    return r;
}

void TransformPoint(const Mat4f& m, float x, float y, float z, float& ox, float& oy, float& oz) {
    ox = m.m[0] * x + m.m[4] * y + m.m[8] * z + m.m[12];
    oy = m.m[1] * x + m.m[5] * y + m.m[9] * z + m.m[13];
    oz = m.m[2] * x + m.m[6] * y + m.m[10] * z + m.m[14];
}

void TransformNormal(const Mat4f& m, float nx, float ny, float nz, float& ox, float& oy, float& oz) {
    // 计算左上 3x3 逆转置（伴随矩阵即可，归一化消去行列式标量）
    const float a00 = m.m[0], a01 = m.m[4], a02 = m.m[8];
    const float a10 = m.m[1], a11 = m.m[5], a12 = m.m[9];
    const float a20 = m.m[2], a21 = m.m[6], a22 = m.m[10];

    const float c00 = a11 * a22 - a12 * a21;
    const float c01 = -(a10 * a22 - a12 * a20);
    const float c02 = a10 * a21 - a11 * a20;
    const float c10 = -(a01 * a22 - a02 * a21);
    const float c11 = a00 * a22 - a02 * a20;
    const float c12 = -(a00 * a21 - a01 * a20);
    const float c20 = a01 * a12 - a02 * a11;
    const float c21 = -(a00 * a12 - a02 * a10);
    const float c22 = a00 * a11 - a01 * a10;

    float rx = c00 * nx + c01 * ny + c02 * nz;
    float ry = c10 * nx + c11 * ny + c12 * nz;
    float rz = c20 * nx + c21 * ny + c22 * nz;
    const float len = std::sqrt(rx * rx + ry * ry + rz * rz);
    if (len > 1e-7f) {
        ox = rx / len;
        oy = ry / len;
        oz = rz / len;
    } else {
        ox = 0.0f; oy = 1.0f; oz = 0.0f;
    }
}

uint32_t ComponentByteSize(int componentType) {
    switch (componentType) {
        case 5120: case 5121: return 1;  // BYTE / UNSIGNED_BYTE
        case 5122: case 5123: return 2;  // SHORT / UNSIGNED_SHORT
        case 5125: case 5126: return 4;  // UNSIGNED_INT / FLOAT
        default: return 0;
    }
}

uint32_t TypeComponentCount(const std::string& typeStr) {
    if (typeStr == "SCALAR") return 1;
    if (typeStr == "VEC2") return 2;
    if (typeStr == "VEC3") return 3;
    if (typeStr == "VEC4") return 4;
    if (typeStr == "MAT4") return 16;
    return 0;
}

float ReadFloatComponent(const uint8_t* ptr, int componentType, bool normalized) {
    switch (componentType) {
        case 5126: {
            float v = 0.0f;
            std::memcpy(&v, ptr, 4);
            return v;
        }
        case 5121: return normalized ? (static_cast<float>(ptr[0]) / 255.0f) : static_cast<float>(ptr[0]);
        case 5123: {
            const uint16_t v = ReadLE16(ptr);
            return normalized ? (static_cast<float>(v) / 65535.0f) : static_cast<float>(v);
        }
        default: return 0.0f;
    }
}

uint32_t ReadUintComponent(const uint8_t* ptr, int componentType) {
    switch (componentType) {
        case 5121: return ptr[0];
        case 5123: return ReadLE16(ptr);
        case 5125: return ReadLE32(ptr);
        default: return 0u;
    }
}

}  // namespace

rhi::Result DecodeImageBytes(std::span<const uint8_t> bytes, LoadedTexture& outTexture) {
    if (bytes.size() < 4) {
        return rhi::Result::Failure(rhi::ErrorCode::InvalidArgument, "Empty or truncated image");
    }
    if (bytes.size() >= 8 && bytes[0] == 137 && bytes[1] == 'P' && bytes[2] == 'N' &&
        bytes[3] == 'G') {
        return DecodePng(bytes, outTexture);
    }
    if (bytes[0] == 'B' && bytes[1] == 'M') {
        return DecodeBmp(bytes, outTexture);
    }
    if (bytes[0] == 'P' && bytes[1] == '6') {
        return DecodePpm(bytes, outTexture);
    }
    return rhi::Result::Failure(rhi::ErrorCode::Unsupported,
                                "Unsupported image encoding (supported: PNG, BMP, PPM)");
}

rhi::Result LoadGltfFromMemory(std::span<const uint8_t> bytes, const std::string& baseDir,
                               LoadedSceneAsset& outAsset) {
    outAsset = {};
    if (bytes.size() < 2) {
        return rhi::Result::Failure(rhi::ErrorCode::InvalidArgument, "Empty glTF input");
    }

    const char* jsonPtr = reinterpret_cast<const char*>(bytes.data());
    size_t jsonLen = bytes.size();
    std::span<const uint8_t> glbBinChunk{};

    // 检测 GLB 二进制容器（magic = "glTF" = 0x46546C67）
    if (bytes.size() >= 12 && ReadLE32(bytes.data()) == 0x46546C67u) {
        const uint32_t version = ReadLE32(bytes.data() + 4);
        const uint32_t totalLen = ReadLE32(bytes.data() + 8);
        if (version != 2u || totalLen > bytes.size()) {
            return rhi::Result::Failure(rhi::ErrorCode::InvalidArgument, "Invalid GLB v2 header");
        }
        size_t pos = 12;
        bool foundJson = false;
        while (pos + 8 <= totalLen) {
            const uint32_t chunkLen = ReadLE32(bytes.data() + pos);
            const uint32_t chunkType = ReadLE32(bytes.data() + pos + 4);
            pos += 8;
            if (pos + chunkLen > totalLen) {
                return rhi::Result::Failure(rhi::ErrorCode::InvalidArgument, "Truncated GLB chunk");
            }
            if (chunkType == 0x4E4F534Au) {  // "JSON"
                jsonPtr = reinterpret_cast<const char*>(bytes.data() + pos);
                jsonLen = chunkLen;
                foundJson = true;
            } else if (chunkType == 0x004E4942u) {  // "BIN\0"
                glbBinChunk = bytes.subspan(pos, chunkLen);
            }
            pos += chunkLen;
        }
        if (!foundJson) {
            return rhi::Result::Failure(rhi::ErrorCode::InvalidArgument, "GLB missing JSON chunk");
        }
    }

    JsonValue root;
    std::string parseErr;
    JsonParser parser(jsonPtr, jsonLen);
    if (!parser.Parse(root, parseErr) || !root.IsObject()) {
        return rhi::Result::Failure(rhi::ErrorCode::InvalidArgument,
                                    "glTF JSON parse error: " + parseErr);
    }

    const JsonValue* assetObj = root.Find("asset");
    if (!assetObj || !assetObj->IsObject()) {
        return rhi::Result::Failure(rhi::ErrorCode::InvalidArgument, "glTF missing 'asset' block");
    }

    // 1. 加载 buffers
    std::vector<std::vector<uint8_t>> buffers;
    if (const JsonValue* bufsVal = root.Find("buffers"); bufsVal && bufsVal->IsArray()) {
        const auto& arr = bufsVal->AsArray();
        buffers.resize(arr.size());
        for (size_t i = 0; i < arr.size(); ++i) {
            const JsonValue* uriVal = arr[i].Find("uri");
            if (!uriVal || !uriVal->IsString() || uriVal->AsString().empty()) {
                if (i == 0 && !glbBinChunk.empty()) {
                    buffers[i].assign(glbBinChunk.begin(), glbBinChunk.end());
                } else {
                    return rhi::Result::Failure(rhi::ErrorCode::InvalidArgument,
                                                "glTF buffer missing URI and GLB BIN chunk");
                }
            } else {
                const std::string& uri = uriVal->AsString();
                if (uri.rfind("data:", 0) == 0) {
                    const size_t comma = uri.find(',');
                    if (comma == std::string::npos || !DecodeBase64(uri.substr(comma + 1), buffers[i])) {
                        return rhi::Result::Failure(rhi::ErrorCode::InvalidArgument,
                                                    "Invalid Base64 buffer URI in glTF");
                    }
                } else {
                    const std::string fullPath = JoinPath(baseDir, uri);
                    if (!ReadFileBytes(fullPath, buffers[i])) {
                        return rhi::Result::Failure(rhi::ErrorCode::InvalidArgument,
                                                    "Failed to read external glTF buffer: " + fullPath);
                    }
                }
            }
        }
    }

    // 2. 解析 bufferViews
    struct BufferViewInfo {
        uint32_t bufferIdx = 0;
        size_t byteOffset = 0;
        size_t byteLength = 0;
        size_t byteStride = 0;
    };
    std::vector<BufferViewInfo> bufferViews;
    if (const JsonValue* bvVal = root.Find("bufferViews"); bvVal && bvVal->IsArray()) {
        for (const auto& bv : bvVal->AsArray()) {
            BufferViewInfo info{};
            info.bufferIdx = static_cast<uint32_t>(bv.Find("buffer") ? bv.Find("buffer")->AsInt() : 0);
            info.byteOffset = static_cast<size_t>(bv.Find("byteOffset") ? bv.Find("byteOffset")->AsInt() : 0);
            info.byteLength = static_cast<size_t>(bv.Find("byteLength") ? bv.Find("byteLength")->AsInt() : 0);
            info.byteStride = static_cast<size_t>(bv.Find("byteStride") ? bv.Find("byteStride")->AsInt() : 0);
            if (info.bufferIdx >= buffers.size() ||
                info.byteOffset + info.byteLength > buffers[info.bufferIdx].size()) {
                return rhi::Result::Failure(rhi::ErrorCode::InvalidArgument,
                                            "glTF bufferView out of range");
            }
            bufferViews.push_back(info);
        }
    }

    // 3. 解析 accessors
    struct AccessorInfo {
        int32_t bufferView = -1;
        size_t byteOffset = 0;
        int componentType = 0;
        uint32_t count = 0;
        std::string type;
        bool normalized = false;
    };
    std::vector<AccessorInfo> accessors;
    if (const JsonValue* accVal = root.Find("accessors"); accVal && accVal->IsArray()) {
        for (const auto& a : accVal->AsArray()) {
            AccessorInfo info{};
            info.bufferView = static_cast<int32_t>(a.Find("bufferView") ? a.Find("bufferView")->AsInt(-1) : -1);
            info.byteOffset = static_cast<size_t>(a.Find("byteOffset") ? a.Find("byteOffset")->AsInt(0) : 0);
            info.componentType = static_cast<int>(a.Find("componentType") ? a.Find("componentType")->AsInt(0) : 0);
            info.count = static_cast<uint32_t>(a.Find("count") ? a.Find("count")->AsInt(0) : 0);
            info.type = a.Find("type") ? a.Find("type")->AsString() : "";
            info.normalized = a.Find("normalized") && a.Find("normalized")->IsBool() &&
                              std::get<bool>(a.Find("normalized")->data);
            accessors.push_back(info);
        }
    }

    auto getAccessorElem = [&](uint32_t accIdx, uint32_t elemIdx, size_t& outStride) -> const uint8_t* {
        if (accIdx >= accessors.size()) return nullptr;
        const auto& acc = accessors[accIdx];
        if (acc.bufferView < 0 || static_cast<size_t>(acc.bufferView) >= bufferViews.size()) return nullptr;
        const auto& bv = bufferViews[static_cast<size_t>(acc.bufferView)];
        const uint32_t compSz = ComponentByteSize(acc.componentType);
        const uint32_t compCnt = TypeComponentCount(acc.type);
        const size_t elemBytes = static_cast<size_t>(compSz) * compCnt;
        if (elemBytes == 0 || elemIdx >= acc.count) return nullptr;
        outStride = (bv.byteStride != 0) ? bv.byteStride : elemBytes;
        const size_t off = bv.byteOffset + acc.byteOffset + static_cast<size_t>(elemIdx) * outStride;
        if (off + elemBytes > buffers[bv.bufferIdx].size()) return nullptr;
        return buffers[bv.bufferIdx].data() + off;
    };

    // 4. 加载 images 与 textures
    std::vector<LoadedTexture> decodedImages;
    if (const JsonValue* imgsVal = root.Find("images"); imgsVal && imgsVal->IsArray()) {
        for (const auto& img : imgsVal->AsArray()) {
            std::vector<uint8_t> imgBytes;
            if (const JsonValue* bvIdxVal = img.Find("bufferView"); bvIdxVal && bvIdxVal->IsNumber()) {
                const size_t bvi = static_cast<size_t>(bvIdxVal->AsInt());
                if (bvi >= bufferViews.size()) {
                    return rhi::Result::Failure(rhi::ErrorCode::InvalidArgument,
                                                "glTF image bufferView out of range");
                }
                const auto& bv = bufferViews[bvi];
                imgBytes.assign(buffers[bv.bufferIdx].begin() + static_cast<ptrdiff_t>(bv.byteOffset),
                                buffers[bv.bufferIdx].begin() +
                                    static_cast<ptrdiff_t>(bv.byteOffset + bv.byteLength));
            } else if (const JsonValue* uriVal = img.Find("uri"); uriVal && uriVal->IsString()) {
                const std::string& uri = uriVal->AsString();
                if (uri.rfind("data:", 0) == 0) {
                    const size_t comma = uri.find(',');
                    if (comma == std::string::npos || !DecodeBase64(uri.substr(comma + 1), imgBytes)) {
                        return rhi::Result::Failure(rhi::ErrorCode::InvalidArgument,
                                                    "Invalid Base64 image URI in glTF");
                    }
                } else {
                    const std::string fullPath = JoinPath(baseDir, uri);
                    if (!ReadFileBytes(fullPath, imgBytes)) {
                        return rhi::Result::Failure(rhi::ErrorCode::InvalidArgument,
                                                    "Failed to read glTF image: " + fullPath);
                    }
                }
            }
            LoadedTexture tex{};
            if (!imgBytes.empty()) {
                rhi::Result r = DecodeImageBytes(imgBytes, tex);
                if (!r.ok()) return r;
            }
            decodedImages.push_back(std::move(tex));
        }
    }

    if (const JsonValue* texsVal = root.Find("textures"); texsVal && texsVal->IsArray()) {
        for (const auto& t : texsVal->AsArray()) {
            const int32_t srcIdx = static_cast<int32_t>(t.Find("source") ? t.Find("source")->AsInt(-1) : -1);
            if (srcIdx >= 0 && static_cast<size_t>(srcIdx) < decodedImages.size()) {
                outAsset.textures.push_back(decodedImages[static_cast<size_t>(srcIdx)]);
            } else {
                outAsset.textures.push_back({});
            }
        }
    }

    // 5. 解析 materials（完整 glTF 2.0 PBR Metallic-Roughness + normalScale / occlusion / emissive /
    //    alphaMode / alphaCutoff / doubleSided / KHR_materials_emissive_strength / KHR_materials_unlit）
    if (const JsonValue* matsVal = root.Find("materials"); matsVal && matsVal->IsArray()) {
        for (const auto& m : matsVal->AsArray()) {
            LoadedMaterial mat{};
            // glTF 2.0 规范：显式声明材质但省略因子时，metallicFactor 与 roughnessFactor 默认为 1.0
            mat.metallicFactor = 1.0f;
            mat.roughnessFactor = 1.0f;
            if (const JsonValue* n = m.Find("name"); n && n->IsString()) mat.name = n->AsString();
            if (const JsonValue* pbr = m.Find("pbrMetallicRoughness"); pbr && pbr->IsObject()) {
                if (const JsonValue* bcf = pbr->Find("baseColorFactor");
                    bcf && bcf->IsArray() && bcf->AsArray().size() >= 4) {
                    for (int k = 0; k < 4; ++k) {
                        mat.baseColorFactor[k] = static_cast<float>(bcf->AsArray()[k].AsNumber(1.0));
                    }
                }
                if (const JsonValue* mf = pbr->Find("metallicFactor")) {
                    mat.metallicFactor = static_cast<float>(mf->AsNumber(1.0));
                }
                if (const JsonValue* rf = pbr->Find("roughnessFactor")) {
                    mat.roughnessFactor = static_cast<float>(rf->AsNumber(1.0));
                }
                if (const JsonValue* bct = pbr->Find("baseColorTexture"); bct && bct->IsObject()) {
                    if (const JsonValue* idx = bct->Find("index")) {
                        mat.baseColorTextureIndex = static_cast<int32_t>(idx->AsInt(-1));
                    }
                }
                if (const JsonValue* mrt = pbr->Find("metallicRoughnessTexture"); mrt && mrt->IsObject()) {
                    if (const JsonValue* idx = mrt->Find("index")) {
                        mat.metallicRoughnessTextureIndex = static_cast<int32_t>(idx->AsInt(-1));
                    }
                }
            }
            if (const JsonValue* nt = m.Find("normalTexture"); nt && nt->IsObject()) {
                if (const JsonValue* idx = nt->Find("index")) {
                    mat.normalTextureIndex = static_cast<int32_t>(idx->AsInt(-1));
                }
                if (const JsonValue* sc = nt->Find("scale")) {
                    mat.normalScale = static_cast<float>(sc->AsNumber(1.0));
                }
            }
            if (const JsonValue* ot = m.Find("occlusionTexture"); ot && ot->IsObject()) {
                if (const JsonValue* idx = ot->Find("index")) {
                    mat.occlusionTextureIndex = static_cast<int32_t>(idx->AsInt(-1));
                }
                if (const JsonValue* str = ot->Find("strength")) {
                    mat.occlusionStrength =
                        std::clamp(static_cast<float>(str->AsNumber(1.0)), 0.0f, 1.0f);
                }
            }
            if (const JsonValue* et = m.Find("emissiveTexture"); et && et->IsObject()) {
                if (const JsonValue* idx = et->Find("index")) {
                    mat.emissiveTextureIndex = static_cast<int32_t>(idx->AsInt(-1));
                }
            }
            if (const JsonValue* ef = m.Find("emissiveFactor");
                ef && ef->IsArray() && ef->AsArray().size() >= 3) {
                for (int k = 0; k < 3; ++k) {
                    mat.emissiveFactor[k] = static_cast<float>(ef->AsArray()[k].AsNumber(0.0));
                }
            }
            if (const JsonValue* am = m.Find("alphaMode"); am && am->IsString()) {
                const std::string& modeStr = am->AsString();
                if (modeStr == "MASK") {
                    mat.alphaMode = AlphaMode::Mask;
                } else if (modeStr == "BLEND") {
                    mat.alphaMode = AlphaMode::Blend;
                } else {
                    mat.alphaMode = AlphaMode::Opaque;
                }
            }
            if (const JsonValue* ac = m.Find("alphaCutoff")) {
                mat.alphaCutoff = std::clamp(static_cast<float>(ac->AsNumber(0.5)), 0.0f, 1.0f);
            }
            if (const JsonValue* ds = m.Find("doubleSided")) {
                mat.doubleSided = ds->AsBool(false);
            }
            if (const JsonValue* exts = m.Find("extensions"); exts && exts->IsObject()) {
                if (const JsonValue* es = exts->Find("KHR_materials_emissive_strength");
                    es && es->IsObject()) {
                    if (const JsonValue* val = es->Find("emissiveStrength")) {
                        mat.emissiveStrength = std::max(0.0f, static_cast<float>(val->AsNumber(1.0)));
                    }
                }
                if (exts->Find("KHR_materials_unlit") != nullptr) {
                    mat.unlit = true;
                }
                if (const JsonValue* cc = exts->Find("KHR_materials_clearcoat");
                    cc && cc->IsObject()) {
                    if (const JsonValue* cf = cc->Find("clearcoatFactor")) {
                        mat.clearcoatFactor =
                            std::clamp(static_cast<float>(cf->AsNumber(0.0)), 0.0f, 1.0f);
                    }
                    if (const JsonValue* cr = cc->Find("clearcoatRoughnessFactor")) {
                        mat.clearcoatRoughness =
                            std::clamp(static_cast<float>(cr->AsNumber(0.0)), 0.0f, 1.0f);
                    }
                }
                if (const JsonValue* tr = exts->Find("KHR_materials_transmission");
                    tr && tr->IsObject()) {
                    if (const JsonValue* tf = tr->Find("transmissionFactor")) {
                        mat.transmissionFactor =
                            std::clamp(static_cast<float>(tf->AsNumber(0.0)), 0.0f, 1.0f);
                    }
                }
                if (const JsonValue* iorExt = exts->Find("KHR_materials_ior");
                    iorExt && iorExt->IsObject()) {
                    if (const JsonValue* iv = iorExt->Find("ior")) {
                        mat.ior = std::clamp(static_cast<float>(iv->AsNumber(1.5)), 1.0f, 2.5f);
                    }
                }
                if (const JsonValue* vol = exts->Find("KHR_materials_volume");
                    vol && vol->IsObject()) {
                    if (const JsonValue* th = vol->Find("thicknessFactor")) {
                        mat.volumeThickness =
                            std::max(0.0f, static_cast<float>(th->AsNumber(0.0)));
                    }
                    if (const JsonValue* ad = vol->Find("attenuationDistance")) {
                        mat.volumeAttenuationDistance =
                            std::max(1e-3f, static_cast<float>(ad->AsNumber(1e6)));
                    }
                    if (const JsonValue* ac = vol->Find("attenuationColor");
                        ac && ac->IsArray() && ac->AsArray().size() >= 3) {
                        for (size_t c = 0; c < 3; ++c) {
                            mat.volumeAttenuationColor[c] = std::clamp(
                                static_cast<float>(ac->AsArray()[c].AsNumber(1.0)), 0.0f, 1.0f);
                        }
                    }
                }
                if (const JsonValue* sh = exts->Find("KHR_materials_sheen");
                    sh && sh->IsObject()) {
                    if (const JsonValue* sc = sh->Find("sheenColorFactor");
                        sc && sc->IsArray() && sc->AsArray().size() >= 3) {
                        for (size_t c = 0; c < 3; ++c) {
                            mat.sheenColorFactor[c] = std::clamp(
                                static_cast<float>(sc->AsArray()[c].AsNumber(0.0)), 0.0f, 1.0f);
                        }
                    }
                    if (const JsonValue* sr = sh->Find("sheenRoughnessFactor")) {
                        mat.sheenRoughnessFactor =
                            std::clamp(static_cast<float>(sr->AsNumber(0.0)), 0.0f, 1.0f);
                    }
                }
                if (const JsonValue* an = exts->Find("KHR_materials_anisotropy");
                    an && an->IsObject()) {
                    if (const JsonValue* ast = an->Find("anisotropyStrength")) {
                        mat.anisotropyStrength =
                            std::clamp(static_cast<float>(ast->AsNumber(0.0)), 0.0f, 1.0f);
                    }
                    if (const JsonValue* arot = an->Find("anisotropyRotation")) {
                        mat.anisotropyRotation = static_cast<float>(arot->AsNumber(0.0));
                    }
                }
                if (const JsonValue* ir = exts->Find("KHR_materials_iridescence");
                    ir && ir->IsObject()) {
                    if (const JsonValue* irf = ir->Find("iridescenceFactor")) {
                        mat.iridescenceFactor =
                            std::clamp(static_cast<float>(irf->AsNumber(0.0)), 0.0f, 1.0f);
                    }
                    if (const JsonValue* iri = ir->Find("iridescenceIor")) {
                        mat.iridescenceIor =
                            std::clamp(static_cast<float>(iri->AsNumber(1.3)), 1.0f, 2.5f);
                    }
                    if (const JsonValue* tmin = ir->Find("iridescenceThicknessMinimum")) {
                        mat.iridescenceThicknessMin =
                            std::clamp(static_cast<float>(tmin->AsNumber(100.0)), 0.0f, 1200.0f);
                    }
                    if (const JsonValue* tmax = ir->Find("iridescenceThicknessMaximum")) {
                        mat.iridescenceThicknessMax =
                            std::clamp(static_cast<float>(tmax->AsNumber(400.0)), 0.0f, 1200.0f);
                    }
                }
            }
            outAsset.materials.push_back(std::move(mat));
        }
    }
    if (outAsset.materials.empty()) {
        LoadedMaterial defMat{};
        defMat.name = "DefaultMaterial";
        outAsset.materials.push_back(defMat);
    }

    // 6. 遍历场景节点层级并实例化全部 Mesh Primitives
    const JsonValue* meshesVal = root.Find("meshes");
    const JsonValue* nodesVal = root.Find("nodes");
    const JsonValue* skinsVal = root.Find("skins");
    const JsonValue* animsVal = root.Find("animations");
    if (!meshesVal || !meshesVal->IsArray() || meshesVal->AsArray().empty()) {
        return rhi::Result::Failure(rhi::ErrorCode::InvalidArgument, "glTF contains no meshes");
    }

    // 6.5 解析完整节点层级、骨骼皮肤 (skins) 与关键帧动画 (animations)（M13）
    const bool hasSkins = skinsVal && skinsVal->IsArray() && !skinsVal->AsArray().empty();
    const bool hasAnims = animsVal && animsVal->IsArray() && !animsVal->AsArray().empty();
    const bool hasAnimOrSkin = hasSkins || hasAnims;

    if (nodesVal && nodesVal->IsArray() && !nodesVal->AsArray().empty()) {
        const auto& jNodes = nodesVal->AsArray();
        outAsset.nodes.resize(jNodes.size());
        for (size_t ni = 0; ni < jNodes.size(); ++ni) {
            const JsonValue& jn = jNodes[ni];
            LoadedNode& ln = outAsset.nodes[ni];
            ln.name = jn.Find("name") ? jn.Find("name")->AsString()
                                      : ("Node_" + std::to_string(ni));
            if (const JsonValue* mv = jn.Find("matrix");
                mv && mv->IsArray() && mv->AsArray().size() == 16) {
                ln.hasMatrix = true;
                for (int k = 0; k < 16; ++k) {
                    ln.matrix[k] = static_cast<float>(mv->AsArray()[k].AsNumber(0.0));
                }
            } else {
                if (const JsonValue* tv = jn.Find("translation");
                    tv && tv->IsArray() && tv->AsArray().size() >= 3) {
                    for (int k = 0; k < 3; ++k) {
                        ln.translation[k] = static_cast<float>(tv->AsArray()[k].AsNumber(0.0));
                    }
                }
                if (const JsonValue* rv = jn.Find("rotation");
                    rv && rv->IsArray() && rv->AsArray().size() >= 4) {
                    for (int k = 0; k < 4; ++k) {
                        ln.rotation[k] =
                            static_cast<float>(rv->AsArray()[k].AsNumber(k == 3 ? 1.0 : 0.0));
                    }
                }
                if (const JsonValue* sv = jn.Find("scale");
                    sv && sv->IsArray() && sv->AsArray().size() >= 3) {
                    for (int k = 0; k < 3; ++k) {
                        ln.scale[k] = static_cast<float>(sv->AsArray()[k].AsNumber(1.0));
                    }
                }
            }
            if (const JsonValue* meshV = jn.Find("mesh"); meshV && meshV->IsNumber()) {
                ln.meshIndex = static_cast<int32_t>(meshV->AsInt(-1));
            }
            if (const JsonValue* skinV = jn.Find("skin"); skinV && skinV->IsNumber()) {
                ln.skinIndex = static_cast<int32_t>(skinV->AsInt(-1));
            }
            if (const JsonValue* chV = jn.Find("children"); chV && chV->IsArray()) {
                for (const auto& ch : chV->AsArray()) {
                    const uint32_t cIdx = static_cast<uint32_t>(ch.AsInt(0));
                    if (cIdx < jNodes.size()) {
                        ln.children.push_back(cIdx);
                    }
                }
            }
        }
        for (size_t ni = 0; ni < outAsset.nodes.size(); ++ni) {
            for (uint32_t cIdx : outAsset.nodes[ni].children) {
                outAsset.nodes[cIdx].parentIndex = static_cast<int32_t>(ni);
            }
        }
    }

    std::vector<uint32_t> skinPaletteBase;
    uint32_t nextBoneSlot = static_cast<uint32_t>(outAsset.nodes.size());
    if (hasSkins) {
        const auto& jSkins = skinsVal->AsArray();
        outAsset.skins.resize(jSkins.size());
        skinPaletteBase.resize(jSkins.size(), 0u);
        for (size_t si = 0; si < jSkins.size(); ++si) {
            const JsonValue& js = jSkins[si];
            LoadedSkin& ls = outAsset.skins[si];
            ls.name = js.Find("name") ? js.Find("name")->AsString()
                                      : ("Skin_" + std::to_string(si));
            if (const JsonValue* jv = js.Find("joints"); jv && jv->IsArray()) {
                for (const auto& jn : jv->AsArray()) {
                    ls.jointNodeIndices.push_back(static_cast<uint32_t>(jn.AsInt(0)));
                }
            }
            const size_t jCount = ls.jointNodeIndices.size();
            ls.inverseBindMatrices.resize(jCount);
            for (size_t ji = 0; ji < jCount; ++ji) {
                ls.inverseBindMatrices[ji] = {
                    1.0f, 0.0f, 0.0f, 0.0f,
                    0.0f, 1.0f, 0.0f, 0.0f,
                    0.0f, 0.0f, 1.0f, 0.0f,
                    0.0f, 0.0f, 0.0f, 1.0f,
                };
            }
            if (const JsonValue* ibmV = js.Find("inverseBindMatrices");
                ibmV && ibmV->IsNumber()) {
                const uint32_t ibmAccIdx = static_cast<uint32_t>(ibmV->AsInt(0));
                if (ibmAccIdx < accessors.size()) {
                    const auto& acc = accessors[ibmAccIdx];
                    const uint32_t cSz = ComponentByteSize(acc.componentType);
                    size_t dummyStride = 0;
                    const size_t nRead = std::min<size_t>(jCount, acc.count);
                    for (size_t ji = 0; ji < nRead; ++ji) {
                        const uint8_t* ptr =
                            getAccessorElem(ibmAccIdx, static_cast<uint32_t>(ji), dummyStride);
                        if (!ptr) continue;
                        for (int k = 0; k < 16; ++k) {
                            ls.inverseBindMatrices[ji][k] =
                                ReadFloatComponent(ptr + k * cSz, acc.componentType, false);
                        }
                    }
                }
            }
            skinPaletteBase[si] = nextBoneSlot;
            nextBoneSlot += static_cast<uint32_t>(jCount);
        }
    }

    std::vector<uint8_t> nodeAnimated(outAsset.nodes.size(), 0u);
    if (hasAnims) {
        const auto& jAnims = animsVal->AsArray();
        outAsset.animations.reserve(jAnims.size());
        for (size_t ai = 0; ai < jAnims.size(); ++ai) {
            const JsonValue& ja = jAnims[ai];
            LoadedAnimationClip clip{};
            clip.name = ja.Find("name") ? ja.Find("name")->AsString()
                                        : ("Anim_" + std::to_string(ai));
            if (const JsonValue* sArr = ja.Find("samplers"); sArr && sArr->IsArray()) {
                clip.samplers.reserve(sArr->AsArray().size());
                for (const auto& js : sArr->AsArray()) {
                    AnimationSampler samp{};
                    const std::string interp =
                        js.Find("interpolation") ? js.Find("interpolation")->AsString() : "LINEAR";
                    if (interp == "STEP") {
                        samp.interpolation = AnimationInterpolation::Step;
                    } else if (interp == "CUBICSPLINE") {
                        samp.interpolation = AnimationInterpolation::CubicSpline;
                    } else {
                        samp.interpolation = AnimationInterpolation::Linear;
                    }

                    const uint32_t inAcc = static_cast<uint32_t>(
                        js.Find("input") ? js.Find("input")->AsInt(0) : 0);
                    const uint32_t outAcc = static_cast<uint32_t>(
                        js.Find("output") ? js.Find("output")->AsInt(0) : 0);
                    size_t dummyStride = 0;
                    if (inAcc < accessors.size()) {
                        const auto& acc = accessors[inAcc];
                        samp.timestamps.resize(acc.count);
                        for (uint32_t k = 0; k < acc.count; ++k) {
                            const uint8_t* ptr = getAccessorElem(inAcc, k, dummyStride);
                            const float t =
                                ptr ? ReadFloatComponent(ptr, acc.componentType, false) : 0.0f;
                            samp.timestamps[k] = t;
                            clip.duration = std::max(clip.duration, t);
                        }
                    }
                    if (outAcc < accessors.size()) {
                        const auto& acc = accessors[outAcc];
                        const uint32_t comps = TypeComponentCount(acc.type);
                        const uint32_t cSz = ComponentByteSize(acc.componentType);
                        samp.values.resize(static_cast<size_t>(acc.count) * comps);
                        for (uint32_t k = 0; k < acc.count; ++k) {
                            const uint8_t* ptr = getAccessorElem(outAcc, k, dummyStride);
                            if (!ptr) continue;
                            for (uint32_t c = 0; c < comps; ++c) {
                                samp.values[static_cast<size_t>(k) * comps + c] =
                                    ReadFloatComponent(ptr + c * cSz, acc.componentType,
                                                       acc.normalized);
                            }
                        }
                    }
                    clip.samplers.push_back(std::move(samp));
                }
            }
            if (const JsonValue* cArr = ja.Find("channels"); cArr && cArr->IsArray()) {
                for (const auto& jc : cArr->AsArray()) {
                    const JsonValue* tgt = jc.Find("target");
                    if (!tgt || !tgt->IsObject() || !tgt->Find("node")) continue;
                    const uint32_t tgtNode = static_cast<uint32_t>(tgt->Find("node")->AsInt(0));
                    const std::string pathStr =
                        tgt->Find("path") ? tgt->Find("path")->AsString() : "";
                    AnimationChannel ch{};
                    ch.samplerIndex = static_cast<uint32_t>(
                        jc.Find("sampler") ? jc.Find("sampler")->AsInt(0) : 0);
                    ch.targetNode = tgtNode;
                    if (pathStr == "translation") {
                        ch.path = AnimationPath::Translation;
                    } else if (pathStr == "rotation") {
                        ch.path = AnimationPath::Rotation;
                    } else if (pathStr == "scale") {
                        ch.path = AnimationPath::Scale;
                    } else {
                        continue;
                    }
                    if (tgtNode < nodeAnimated.size()) {
                        nodeAnimated[tgtNode] = 1u;
                    }
                    clip.channels.push_back(ch);
                }
            }
            outAsset.animations.push_back(std::move(clip));
        }
        // 将动画标记向下传播至全部子节点（父节点旋转时子节点同步动态变形）
        auto markSubtreeAnimated = [&](auto& self, uint32_t nIdx) -> void {
            if (nIdx >= nodeAnimated.size()) return;
            nodeAnimated[nIdx] = 1u;
            for (uint32_t ch : outAsset.nodes[nIdx].children) {
                self(self, ch);
            }
        };
        std::vector<uint32_t> rootsAnim;
        for (uint32_t ni = 0; ni < static_cast<uint32_t>(nodeAnimated.size()); ++ni) {
            if (nodeAnimated[ni]) rootsAnim.push_back(ni);
        }
        for (uint32_t ni : rootsAnim) markSubtreeAnimated(markSubtreeAnimated, ni);
    }
    if (hasAnimOrSkin) {
        outAsset.totalBonePaletteCount = std::max<uint32_t>(1u, nextBoneSlot);
    }

    auto emitMesh = [&](uint32_t meshIdx, const Mat4f& worldMat, const std::string& nodeName,
                        int32_t nodeIdx, int32_t skinIdx) -> rhi::Result {
        const auto& meshes = meshesVal->AsArray();
        if (meshIdx >= meshes.size()) {
            return rhi::Result::Failure(rhi::ErrorCode::InvalidArgument, "glTF mesh index out of range");
        }
        const JsonValue& meshObj = meshes[meshIdx];
        const JsonValue* primsVal = meshObj.Find("primitives");
        if (!primsVal || !primsVal->IsArray()) return rhi::Result::Success();

        for (size_t pi = 0; pi < primsVal->AsArray().size(); ++pi) {
            const JsonValue& prim = primsVal->AsArray()[pi];
            const int mode = static_cast<int>(prim.Find("mode") ? prim.Find("mode")->AsInt(4) : 4);
            if (mode != 4) continue;  // 仅处理 TRIANGLES (mode == 4)

            const JsonValue* attrs = prim.Find("attributes");
            if (!attrs || !attrs->IsObject() || !attrs->Find("POSITION")) {
                return rhi::Result::Failure(rhi::ErrorCode::InvalidArgument,
                                            "glTF primitive missing POSITION attribute");
            }
            const uint32_t posAccIdx = static_cast<uint32_t>(attrs->Find("POSITION")->AsInt());
            if (posAccIdx >= accessors.size()) {
                return rhi::Result::Failure(rhi::ErrorCode::InvalidArgument,
                                            "glTF POSITION accessor out of range");
            }
            const uint32_t vCount = accessors[posAccIdx].count;
            if (vCount == 0) continue;

            const int32_t normAccIdx = attrs->Find("NORMAL")
                                           ? static_cast<int32_t>(attrs->Find("NORMAL")->AsInt(-1))
                                           : -1;
            const int32_t uvAccIdx = attrs->Find("TEXCOORD_0")
                                         ? static_cast<int32_t>(attrs->Find("TEXCOORD_0")->AsInt(-1))
                                         : -1;
            const int32_t tanAccIdx = attrs->Find("TANGENT")
                                          ? static_cast<int32_t>(attrs->Find("TANGENT")->AsInt(-1))
                                          : -1;
            const int32_t jointsAccIdx =
                attrs->Find("JOINTS_0")
                    ? static_cast<int32_t>(attrs->Find("JOINTS_0")->AsInt(-1))
                    : -1;
            const int32_t weightsAccIdx =
                attrs->Find("WEIGHTS_0")
                    ? static_cast<int32_t>(attrs->Find("WEIGHTS_0")->AsInt(-1))
                    : -1;

            const bool primSkinned =
                hasSkins && skinIdx >= 0 && static_cast<size_t>(skinIdx) < outAsset.skins.size() &&
                jointsAccIdx >= 0 && weightsAccIdx >= 0;
            const bool primAnimated =
                primSkinned ||
                (nodeIdx >= 0 && static_cast<size_t>(nodeIdx) < nodeAnimated.size() &&
                 nodeAnimated[static_cast<size_t>(nodeIdx)] != 0u);

            std::vector<SceneVertex> localVerts(vCount);
            std::vector<SceneVertex> worldVerts(vCount);
            std::vector<SkinVertexInput> primSkinInputs;
            if (hasAnimOrSkin) {
                primSkinInputs.resize(vCount);
            }
            size_t dummyStride = 0;
            for (uint32_t v = 0; v < vCount; ++v) {
                const uint8_t* pPtr = getAccessorElem(posAccIdx, v, dummyStride);
                if (!pPtr) {
                    return rhi::Result::Failure(rhi::ErrorCode::InvalidArgument,
                                                "Invalid glTF POSITION buffer data");
                }
                const int pComp = accessors[posAccIdx].componentType;
                const uint32_t pSz = ComponentByteSize(pComp);
                const float lx = ReadFloatComponent(pPtr + 0 * pSz, pComp, false);
                const float ly = ReadFloatComponent(pPtr + 1 * pSz, pComp, false);
                const float lz = ReadFloatComponent(pPtr + 2 * pSz, pComp, false);
                localVerts[v].px = lx;
                localVerts[v].py = ly;
                localVerts[v].pz = lz;
                TransformPoint(worldMat, lx, ly, lz, worldVerts[v].px, worldVerts[v].py, worldVerts[v].pz);

                if (normAccIdx >= 0) {
                    const uint8_t* nPtr = getAccessorElem(static_cast<uint32_t>(normAccIdx), v, dummyStride);
                    if (nPtr) {
                        const int nComp = accessors[static_cast<size_t>(normAccIdx)].componentType;
                        const uint32_t nSz = ComponentByteSize(nComp);
                        const float lnx = ReadFloatComponent(nPtr + 0 * nSz, nComp, false);
                        const float lny = ReadFloatComponent(nPtr + 1 * nSz, nComp, false);
                        const float lnz = ReadFloatComponent(nPtr + 2 * nSz, nComp, false);
                        localVerts[v].nx = lnx;
                        localVerts[v].ny = lny;
                        localVerts[v].nz = lnz;
                        TransformNormal(worldMat, lnx, lny, lnz, worldVerts[v].nx, worldVerts[v].ny,
                                        worldVerts[v].nz);
                    }
                }
                if (uvAccIdx >= 0) {
                    const uint8_t* uvPtr = getAccessorElem(static_cast<uint32_t>(uvAccIdx), v, dummyStride);
                    if (uvPtr) {
                        const auto& uAcc = accessors[static_cast<size_t>(uvAccIdx)];
                        const uint32_t uSz = ComponentByteSize(uAcc.componentType);
                        worldVerts[v].u = ReadFloatComponent(uvPtr + 0 * uSz, uAcc.componentType, uAcc.normalized);
                        worldVerts[v].v = ReadFloatComponent(uvPtr + 1 * uSz, uAcc.componentType, uAcc.normalized);
                    }
                } else {
                    // 无 UV 时生成安全平面投影坐标
                    worldVerts[v].u = worldVerts[v].px * 0.5f + 0.5f;
                    worldVerts[v].v = worldVerts[v].pz * 0.5f + 0.5f;
                }
                localVerts[v].u = worldVerts[v].u;
                localVerts[v].v = worldVerts[v].v;

                if (tanAccIdx >= 0) {
                    const uint8_t* tPtr = getAccessorElem(static_cast<uint32_t>(tanAccIdx), v, dummyStride);
                    if (tPtr) {
                        const int tComp = accessors[static_cast<size_t>(tanAccIdx)].componentType;
                        const uint32_t tSz = ComponentByteSize(tComp);
                        const float ltx = ReadFloatComponent(tPtr + 0 * tSz, tComp, false);
                        const float lty = ReadFloatComponent(tPtr + 1 * tSz, tComp, false);
                        const float ltz = ReadFloatComponent(tPtr + 2 * tSz, tComp, false);
                        const float ltw = ReadFloatComponent(tPtr + 3 * tSz, tComp, false);
                        localVerts[v].tx = ltx;
                        localVerts[v].ty = lty;
                        localVerts[v].tz = ltz;
                        localVerts[v].tw = (ltw < 0.0f) ? -1.0f : 1.0f;
                        TransformNormal(worldMat, ltx, lty, ltz, worldVerts[v].tx, worldVerts[v].ty,
                                        worldVerts[v].tz);
                        worldVerts[v].tw = (ltw < 0.0f) ? -1.0f : 1.0f;
                    }
                }

                if (hasAnimOrSkin) {
                    if (primSkinned) {
                        const auto& jAcc = accessors[static_cast<size_t>(jointsAccIdx)];
                        const auto& wAcc = accessors[static_cast<size_t>(weightsAccIdx)];
                        const uint8_t* jPtr =
                            getAccessorElem(static_cast<uint32_t>(jointsAccIdx), v, dummyStride);
                        const uint8_t* wPtr =
                            getAccessorElem(static_cast<uint32_t>(weightsAccIdx), v, dummyStride);
                        const uint32_t jSz = ComponentByteSize(jAcc.componentType);
                        const uint32_t wSz = ComponentByteSize(wAcc.componentType);
                        const uint32_t baseSlot = skinPaletteBase[static_cast<size_t>(skinIdx)];
                        const uint32_t maxJoint = static_cast<uint32_t>(
                            std::max<size_t>(1u, outAsset.skins[static_cast<size_t>(skinIdx)]
                                                     .jointNodeIndices.size()) -
                            1u);
                        float wSum = 0.0f;
                        for (int k = 0; k < 4; ++k) {
                            const uint32_t localJ =
                                jPtr ? std::min(ReadUintComponent(jPtr + k * jSz, jAcc.componentType),
                                                maxJoint)
                                     : 0u;
                            const float wf =
                                wPtr ? std::max(0.0f, ReadFloatComponent(wPtr + k * wSz,
                                                                         wAcc.componentType,
                                                                         wAcc.normalized))
                                     : (k == 0 ? 1.0f : 0.0f);
                            primSkinInputs[v].joints[k] = baseSlot + localJ;
                            primSkinInputs[v].weights[k] = wf;
                            wSum += wf;
                        }
                        if (wSum > 1e-5f) {
                            const float invW = 1.0f / wSum;
                            for (int k = 0; k < 4; ++k) primSkinInputs[v].weights[k] *= invW;
                        } else {
                            primSkinInputs[v].joints[0] = baseSlot;
                            primSkinInputs[v].weights[0] = 1.0f;
                            primSkinInputs[v].weights[1] = 0.0f;
                            primSkinInputs[v].weights[2] = 0.0f;
                            primSkinInputs[v].weights[3] = 0.0f;
                        }
                    } else {
                        const uint32_t rigidSlot =
                            (nodeIdx >= 0) ? static_cast<uint32_t>(nodeIdx) : 0u;
                        primSkinInputs[v].joints[0] = rigidSlot;
                        primSkinInputs[v].joints[1] = rigidSlot;
                        primSkinInputs[v].joints[2] = rigidSlot;
                        primSkinInputs[v].joints[3] = rigidSlot;
                        primSkinInputs[v].weights[0] = 1.0f;
                        primSkinInputs[v].weights[1] = 0.0f;
                        primSkinInputs[v].weights[2] = 0.0f;
                        primSkinInputs[v].weights[3] = 0.0f;
                    }
                }
            }

            std::vector<uint32_t> localIndices;
            if (const JsonValue* idxVal = prim.Find("indices"); idxVal && idxVal->IsNumber()) {
                const uint32_t idxAccIdx = static_cast<uint32_t>(idxVal->AsInt());
                if (idxAccIdx >= accessors.size()) {
                    return rhi::Result::Failure(rhi::ErrorCode::InvalidArgument,
                                                "glTF indices accessor out of range");
                }
                const auto& iAcc = accessors[idxAccIdx];
                localIndices.resize(iAcc.count);
                for (uint32_t k = 0; k < iAcc.count; ++k) {
                    const uint8_t* iPtr = getAccessorElem(idxAccIdx, k, dummyStride);
                    if (!iPtr) {
                        return rhi::Result::Failure(rhi::ErrorCode::InvalidArgument,
                                                    "Invalid glTF index buffer data");
                    }
                    localIndices[k] = ReadUintComponent(iPtr, iAcc.componentType);
                }
            } else {
                localIndices.resize(vCount);
                for (uint32_t k = 0; k < vCount; ++k) localIndices[k] = k;
            }

            if (localIndices.size() < 3) continue;

            // 若缺少 NORMAL 属性，根据三角形叉积自动生成平滑顶点法线（同步补齐 localVerts）
            auto fillMissingNormals = [&](std::vector<SceneVertex>& verts) {
                for (auto& v : verts) {
                    v.nx = 0.0f; v.ny = 0.0f; v.nz = 0.0f;
                }
                for (size_t t = 0; t + 2 < localIndices.size(); t += 3) {
                    const uint32_t i0 = localIndices[t + 0];
                    const uint32_t i1 = localIndices[t + 1];
                    const uint32_t i2 = localIndices[t + 2];
                    if (i0 >= vCount || i1 >= vCount || i2 >= vCount) continue;
                    const float e1x = verts[i1].px - verts[i0].px;
                    const float e1y = verts[i1].py - verts[i0].py;
                    const float e1z = verts[i1].pz - verts[i0].pz;
                    const float e2x = verts[i2].px - verts[i0].px;
                    const float e2y = verts[i2].py - verts[i0].py;
                    const float e2z = verts[i2].pz - verts[i0].pz;
                    const float nx = e1y * e2z - e1z * e2y;
                    const float ny = e1z * e2x - e1x * e2z;
                    const float nz = e1x * e2y - e1y * e2x;
                    for (uint32_t idx : {i0, i1, i2}) {
                        verts[idx].nx += nx;
                        verts[idx].ny += ny;
                        verts[idx].nz += nz;
                    }
                }
                for (auto& v : verts) {
                    const float len = std::sqrt(v.nx * v.nx + v.ny * v.ny + v.nz * v.nz);
                    if (len > 1e-7f) {
                        v.nx /= len; v.ny /= len; v.nz /= len;
                    } else {
                        v.nx = 0.0f; v.ny = 1.0f; v.nz = 0.0f;
                    }
                }
            };
            if (normAccIdx < 0) {
                fillMissingNormals(worldVerts);
                if (hasAnimOrSkin) fillMissingNormals(localVerts);
            }

            if (tanAccIdx < 0) {
                ComputeVertexTangents(worldVerts, localIndices);
                if (hasAnimOrSkin) ComputeVertexTangents(localVerts, localIndices);
            }

            // 计算世界包围球，并将顶点归一化到 [-1, 1] 单位球局部空间（v_norm = (v_world - c) / r）
            // 对动画/蒙皮图元适度扩大保守包围球，确保肢体摆动或旋转期间不被视锥/Hi-Z 误剔除
            BoundingSphere bs = ComputeBoundingSphere(worldVerts);
            if (bs.radius < 1e-4f) bs.radius = 1e-4f;
            if (primAnimated) {
                bs.radius = std::max(bs.radius * 3.0f, 4.5f);
            }
            const float invR = 1.0f / bs.radius;
            for (auto& v : worldVerts) {
                v.px = (v.px - bs.cx) * invR;
                v.py = (v.py - bs.cy) * invR;
                v.pz = (v.pz - bs.cz) * invR;
            }

            LoadedPrimitiveInstance inst{};
            inst.name = nodeName;
            inst.firstVertex = static_cast<uint32_t>(outAsset.vertices.size());
            inst.vertexCount = static_cast<uint32_t>(worldVerts.size());
            inst.firstIndex = static_cast<uint32_t>(outAsset.indices.size());
            inst.indexCount = static_cast<uint32_t>(localIndices.size());
            inst.nodeIndex = nodeIdx;
            inst.skinIndex = primSkinned ? skinIdx : -1;
            inst.isSkinned = primSkinned;
            inst.isAnimated = primAnimated;
            inst.worldBound = bs;
            const int32_t rawMat =
                prim.Find("material") ? static_cast<int32_t>(prim.Find("material")->AsInt(0)) : 0;
            inst.materialIndex =
                (rawMat >= 0 && static_cast<size_t>(rawMat) < outAsset.materials.size())
                    ? static_cast<uint32_t>(rawMat)
                    : 0u;

            AppendMeshlets(outAsset.meshlets, worldVerts, localIndices, inst.firstVertex,
                           inst.firstMeshlet, inst.meshletCount);

            outAsset.vertices.insert(outAsset.vertices.end(), worldVerts.begin(), worldVerts.end());
            outAsset.indices.insert(outAsset.indices.end(), localIndices.begin(), localIndices.end());
            if (hasAnimOrSkin) {
                outAsset.bindPoseVertices.insert(outAsset.bindPoseVertices.end(),
                                                 localVerts.begin(), localVerts.end());
                outAsset.skinInputs.insert(outAsset.skinInputs.end(), primSkinInputs.begin(),
                                           primSkinInputs.end());
            }
            outAsset.primitives.push_back(std::move(inst));
        }
        return rhi::Result::Success();
    };

    auto visitNode = [&](auto& self, uint32_t nodeIdx, const Mat4f& parentMat) -> rhi::Result {
        const auto& nodes = nodesVal->AsArray();
        if (nodeIdx >= nodes.size()) {
            return rhi::Result::Failure(rhi::ErrorCode::InvalidArgument, "glTF node index out of range");
        }
        const JsonValue& node = nodes[nodeIdx];
        Mat4f localMat{};
        if (const JsonValue* matVal = node.Find("matrix");
            matVal && matVal->IsArray() && matVal->AsArray().size() == 16) {
            for (int k = 0; k < 16; ++k) {
                localMat.m[k] = static_cast<float>(matVal->AsArray()[k].AsNumber(0.0));
            }
        } else {
            float t[3] = {0, 0, 0};
            float q[4] = {0, 0, 0, 1};
            float s[3] = {1, 1, 1};
            if (const JsonValue* tv = node.Find("translation"); tv && tv->IsArray() && tv->AsArray().size() >= 3) {
                for (int k = 0; k < 3; ++k) t[k] = static_cast<float>(tv->AsArray()[k].AsNumber(0.0));
            }
            if (const JsonValue* rv = node.Find("rotation"); rv && rv->IsArray() && rv->AsArray().size() >= 4) {
                for (int k = 0; k < 4; ++k) q[k] = static_cast<float>(rv->AsArray()[k].AsNumber(k == 3 ? 1.0 : 0.0));
            }
            if (const JsonValue* sv = node.Find("scale"); sv && sv->IsArray() && sv->AsArray().size() >= 3) {
                for (int k = 0; k < 3; ++k) s[k] = static_cast<float>(sv->AsArray()[k].AsNumber(1.0));
            }
            localMat = FromTrs(t, q, s);
        }

        const Mat4f worldMat = Mul(parentMat, localMat);
        const std::string nodeName = node.Find("name") ? node.Find("name")->AsString()
                                                       : ("Node_" + std::to_string(nodeIdx));
        const int32_t skinIdx =
            (node.Find("skin") && node.Find("skin")->IsNumber())
                ? static_cast<int32_t>(node.Find("skin")->AsInt(-1))
                : -1;
        if (const JsonValue* mVal = node.Find("mesh"); mVal && mVal->IsNumber()) {
            rhi::Result r = emitMesh(static_cast<uint32_t>(mVal->AsInt()), worldMat, nodeName,
                                     static_cast<int32_t>(nodeIdx), skinIdx);
            if (!r.ok()) return r;
        }
        if (const JsonValue* children = node.Find("children"); children && children->IsArray()) {
            for (const auto& ch : children->AsArray()) {
                rhi::Result r = self(self, static_cast<uint32_t>(ch.AsInt()), worldMat);
                if (!r.ok()) return r;
            }
        }
        return rhi::Result::Success();
    };

    if (nodesVal && nodesVal->IsArray() && !nodesVal->AsArray().empty()) {
        std::vector<uint32_t> rootNodes;
        if (const JsonValue* scenesVal = root.Find("scenes");
            scenesVal && scenesVal->IsArray() && !scenesVal->AsArray().empty()) {
            const uint32_t sceneIdx = static_cast<uint32_t>(
                root.Find("scene") ? root.Find("scene")->AsInt(0) : 0);
            const auto& sc = scenesVal->AsArray()[std::min<size_t>(sceneIdx, scenesVal->AsArray().size() - 1)];
            if (const JsonValue* sn = sc.Find("nodes"); sn && sn->IsArray()) {
                for (const auto& n : sn->AsArray()) {
                    rootNodes.push_back(static_cast<uint32_t>(n.AsInt()));
                }
            }
        }
        if (rootNodes.empty()) {
            for (uint32_t i = 0; i < nodesVal->AsArray().size(); ++i) rootNodes.push_back(i);
        }
        outAsset.rootNodes = rootNodes;
        Mat4f identity{};
        for (uint32_t rn : rootNodes) {
            rhi::Result r = visitNode(visitNode, rn, identity);
            if (!r.ok()) return r;
        }
    } else {
        Mat4f identity{};
        for (uint32_t mi = 0; mi < meshesVal->AsArray().size(); ++mi) {
            rhi::Result r = emitMesh(mi, identity, "Mesh_" + std::to_string(mi), -1, -1);
            if (!r.ok()) return r;
        }
    }

    if (outAsset.primitives.empty()) {
        return rhi::Result::Failure(rhi::ErrorCode::InvalidArgument,
                                    "glTF contains no renderable triangle primitives");
    }

    // 计算整体场景包围球
    float minX = std::numeric_limits<float>::max();
    float minY = std::numeric_limits<float>::max();
    float minZ = std::numeric_limits<float>::max();
    float maxX = std::numeric_limits<float>::lowest();
    float maxY = std::numeric_limits<float>::lowest();
    float maxZ = std::numeric_limits<float>::lowest();
    for (const auto& p : outAsset.primitives) {
        const auto& b = p.worldBound;
        minX = std::min(minX, b.cx - b.radius);
        minY = std::min(minY, b.cy - b.radius);
        minZ = std::min(minZ, b.cz - b.radius);
        maxX = std::max(maxX, b.cx + b.radius);
        maxY = std::max(maxY, b.cy + b.radius);
        maxZ = std::max(maxZ, b.cz + b.radius);
    }
    outAsset.sceneBound.cx = 0.5f * (minX + maxX);
    outAsset.sceneBound.cy = 0.5f * (minY + maxY);
    outAsset.sceneBound.cz = 0.5f * (minZ + maxZ);
    const float dx = 0.5f * (maxX - minX);
    const float dy = 0.5f * (maxY - minY);
    const float dz = 0.5f * (maxZ - minZ);
    outAsset.sceneBound.radius = std::sqrt(dx * dx + dy * dy + dz * dz);

    return rhi::Result::Success();
}

rhi::Result LoadGltfFromFile(const std::string& filePath, LoadedSceneAsset& outAsset) {
    std::vector<uint8_t> bytes;
    if (!ReadFileBytes(filePath, bytes)) {
        return rhi::Result::Failure(rhi::ErrorCode::InvalidArgument,
                                    "Failed to open glTF file: " + filePath);
    }
    rhi::Result r = LoadGltfFromMemory(bytes, DirName(filePath), outAsset);
    if (r.ok()) {
        outAsset.sourcePath = filePath;
    }
    return r;
}

}  // namespace renderer::assets
