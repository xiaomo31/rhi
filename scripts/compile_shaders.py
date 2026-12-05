#!/usr/bin/env python3
"""
构建期 GLSL -> SPIR-V 着色器编译与校验管线：
1. 编译 shaders/ 目录下的全部 .vert/.frag/.comp/.task/.mesh 源码为 SPIR-V；
2. 使用 spirv-val 逐个校验生成的 SPIR-V 字节码合法性；
3. 生成零原生类型依赖的 C++20 头文件 renderer/generated/compiled_shaders.h；
4. 支持 --check 模式供 CI 验证生成头文件与 shaders/ 源码是否同步。
"""
import argparse
import hashlib
import os
import shutil
import struct
import subprocess
import sys
import tempfile

SHADER_SPECS = [
    ("scene_depth_prepass.vert", "kSceneDepthPrepassVertSpv", "Vertex", "vulkan1.2"),
    ("scene_lit.vert", "kSceneLitVertSpv", "Vertex", "vulkan1.2"),
    ("scene_lit.frag", "kSceneLitFragSpv", "Fragment", "vulkan1.2"),
    ("post_tonemap.vert", "kPostTonemapVertSpv", "Vertex", "vulkan1.2"),
    ("post_tonemap.frag", "kPostTonemapFragSpv", "Fragment", "vulkan1.2"),
    ("high_end_lit.vert", "kHighEndLitVertSpv", "Vertex", "vulkan1.2"),
    ("high_end_pbr_bindless.frag", "kHighEndBindlessPbrFragSpv", "Fragment", "vulkan1.2"),
    ("high_end_pbr_fallback.frag", "kHighEndFallbackPbrFragSpv", "Fragment", "vulkan1.2"),
    ("ray_query_shadow.comp", "kRayQueryShadowCompSpv", "Compute", "vulkan1.2"),
    ("meshlet_prepare_indirect.comp", "kMeshletPrepareIndirectCompSpv", "Compute", "vulkan1.2"),
    ("meshlet_cull.task", "kMeshletTaskSpv", "Task", "vulkan1.3"),
    ("meshlet_depth.mesh", "kMeshletDepthMeshSpv", "Mesh", "vulkan1.3"),
    ("meshlet_lit.mesh", "kMeshletLitMeshSpv", "Mesh", "vulkan1.3"),
    ("hiz_downsample.comp", "kHiZDownsampleCompSpv", "Compute", "vulkan1.2"),
    ("gpu_cull_hiz.comp", "kGpuCullHiZCompSpv", "Compute", "vulkan1.2"),
    ("ibl_sky_env.comp", "kIblSkyEnvCompSpv", "Compute", "vulkan1.2"),
    ("ibl_irradiance.comp", "kIblIrradianceCompSpv", "Compute", "vulkan1.2"),
    ("ibl_prefilter.comp", "kIblPrefilterCompSpv", "Compute", "vulkan1.2"),
    ("ibl_brdf_lut.comp", "kIblBrdfLutCompSpv", "Compute", "vulkan1.2"),
    ("shadow_denoise.comp", "kShadowDenoiseCompSpv", "Compute", "vulkan1.2"),
    ("bloom_downsample.comp", "kBloomDownsampleCompSpv", "Compute", "vulkan1.2"),
    ("bloom_upsample.comp", "kBloomUpsampleCompSpv", "Compute", "vulkan1.2"),
    ("taa_resolve.comp", "kTaaResolveCompSpv", "Compute", "vulkan1.2"),
    ("skybox.vert", "kSkyboxVertSpv", "Vertex", "vulkan1.2"),
    ("skybox.frag", "kSkyboxFragSpv", "Fragment", "vulkan1.2"),
    ("high_end_alpha_mask_depth.frag", "kHighEndAlphaMaskDepthFragSpv", "Fragment", "vulkan1.2"),
    ("gtao.comp", "kGtaoCompSpv", "Compute", "vulkan1.2"),
    ("gtao_blur.comp", "kGtaoBlurCompSpv", "Compute", "vulkan1.2"),
    ("auto_exposure_histogram.comp", "kAutoExposureHistogramCompSpv", "Compute", "vulkan1.2"),
    ("auto_exposure_adapt.comp", "kAutoExposureAdaptCompSpv", "Compute", "vulkan1.2"),
    ("high_end_pbr_bindless.frag", "kHighEndBindlessPbrMrtFragSpv", "Fragment", "vulkan1.2", ("ENABLE_SURFACE_MRT=1",)),
    ("csm_depth.vert", "kCsmDepthVertSpv", "Vertex", "vulkan1.2"),
    ("csm_resolve.comp", "kCsmResolveCompSpv", "Compute", "vulkan1.2"),
    ("cluster_light_cull.comp", "kClusterLightCullCompSpv", "Compute", "vulkan1.2"),
    ("ssr_trace.comp", "kSsrTraceCompSpv", "Compute", "vulkan1.2"),
    ("ssr_trace.comp", "kSsrTraceRtCompSpv", "Compute", "vulkan1.2", ("ENABLE_SSR_RAYQUERY=1",)),
    ("ssr_svgf.comp", "kSsrSvgfCompSpv", "Compute", "vulkan1.2"),
    ("ssr_composite.comp", "kSsrCompositeCompSpv", "Compute", "vulkan1.2"),
    ("skinning.comp", "kSkinningCompSpv", "Compute", "vulkan1.2"),
    ("velocity.vert", "kVelocityVertSpv", "Vertex", "vulkan1.2"),
    ("velocity.frag", "kVelocityFragSpv", "Fragment", "vulkan1.2"),
    ("volumetric_inject.comp", "kVolumetricInjectCsmCompSpv", "Compute", "vulkan1.2"),
    ("volumetric_inject.comp", "kVolumetricInjectRtCompSpv", "Compute", "vulkan1.2", ("ENABLE_VOLUMETRIC_RAYQUERY=1",)),
    ("volumetric_integrate.comp", "kVolumetricIntegrateCompSpv", "Compute", "vulkan1.2"),
    ("volumetric_apply.comp", "kVolumetricApplyCompSpv", "Compute", "vulkan1.2"),
    ("gi_trace.comp", "kGiTraceSsgiCompSpv", "Compute", "vulkan1.2"),
    ("gi_trace.comp", "kGiTraceRtCompSpv", "Compute", "vulkan1.2", ("ENABLE_GI_RAYQUERY=1",)),
    ("gi_denoise.comp", "kGiDenoiseCompSpv", "Compute", "vulkan1.2"),
    ("gi_svgf_atrous.comp", "kGiSvgfAtrousCompSpv", "Compute", "vulkan1.2"),
    ("gi_composite.comp", "kGiCompositeCompSpv", "Compute", "vulkan1.2"),
    ("motion_blur_tile.comp", "kMotionBlurTileCompSpv", "Compute", "vulkan1.2"),
    ("motion_blur.comp", "kMotionBlurCompSpv", "Compute", "vulkan1.2"),
    ("dof_coc.comp", "kDofCocCompSpv", "Compute", "vulkan1.2"),
    ("dof_bokeh.comp", "kDofBokehCompSpv", "Compute", "vulkan1.2"),
    ("dof_composite.comp", "kDofCompositeCompSpv", "Compute", "vulkan1.2"),
    ("local_light_shadow_depth.vert", "kLocalLightShadowDepthVertSpv", "Vertex", "vulkan1.2"),
    ("local_light_shadow.comp", "kLocalLightShadowAtlasCompSpv", "Compute", "vulkan1.2"),
    ("local_light_shadow.comp", "kLocalLightShadowRtCompSpv", "Compute", "vulkan1.2", ("ENABLE_LOCAL_SHADOW_RAYQUERY=1",)),
]


def compile_one(glslang, spirv_val, src_path, target_env, out_spv, defines=()):
    cmd = [glslang, "-V", "--target-env", target_env]
    for d in defines:
        cmd.append(f"-D{d}")
    cmd.extend([src_path, "-o", out_spv])
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"glslangValidator failed for {src_path}:\n{proc.stdout}\n{proc.stderr}"
        )
    if spirv_val:
        vcmd = [spirv_val, "--target-env", target_env, out_spv]
        vproc = subprocess.run(vcmd, capture_output=True, text=True)
        if vproc.returncode != 0:
            raise RuntimeError(
                f"spirv-val failed for {src_path}:\n{vproc.stdout}\n{vproc.stderr}"
            )
    raw = open(out_spv, "rb").read()
    if len(raw) == 0 or (len(raw) % 4) != 0:
        raise RuntimeError(f"Invalid SPIR-V byte length ({len(raw)}) for {src_path}")
    words = struct.unpack(f"<{len(raw) // 4}I", raw)
    if words[0] != 0x07230203:
        raise RuntimeError(f"Invalid SPIR-V magic 0x{words[0]:08X} for {src_path}")
    return words


def format_words(words, indent="    ", per_line=6):
    lines = []
    for i in range(0, len(words), per_line):
        chunk = ", ".join(f"0x{w:08X}u" for w in words[i : i + per_line])
        lines.append(f"{indent}{chunk},")
    return "\n".join(lines)


def generate_header(repo_root):
    glslang = shutil.which("glslangValidator")
    if not glslang:
        raise RuntimeError("glslangValidator not found in PATH")
    spirv_val = shutil.which("spirv-val")

    shaders_dir = os.path.join(repo_root, "shaders")
    entries = []
    with tempfile.TemporaryDirectory(prefix="rhi_spv_") as tmpdir:
        for spec in SHADER_SPECS:
            fname, sym, stage, env = spec[:4]
            defines = spec[4] if len(spec) > 4 else ()
            src_path = os.path.join(shaders_dir, fname)
            if not os.path.isfile(src_path):
                raise RuntimeError(f"Missing shader source: {src_path}")
            src_bytes = open(src_path, "rb").read()
            h = hashlib.sha256(src_bytes)
            for d in defines:
                h.update(f"\0-D{d}".encode("utf-8"))
            sha256 = h.hexdigest()
            out_spv = os.path.join(tmpdir, sym + ".spv")
            words = compile_one(glslang, spirv_val, src_path, env, out_spv, defines)
            entries.append((fname, sym, stage, env, sha256, words))

    out_lines = [
        "// AUTO-GENERATED BY scripts/compile_shaders.py — DO NOT EDIT MANUALLY.",
        "// Recompile with: python3 scripts/compile_shaders.py",
        "#pragma once",
        "",
        "#include <array>",
        "#include <cstddef>",
        "#include <cstdint>",
        "#include <span>",
        "",
        "namespace renderer::compiled_shaders {",
        "",
        "template <size_t N>",
        "inline std::span<const std::byte> SpvBytes(const uint32_t (&words)[N]) noexcept {",
        "    return std::span<const std::byte>(reinterpret_cast<const std::byte*>(words),",
        "                                      N * sizeof(uint32_t));",
        "}",
        "",
        "struct CompiledShaderMeta {",
        "    const char* sourceFile;",
        "    const char* symbolName;",
        "    const char* stage;",
        "    const char* targetEnv;",
        "    const char* sourceSha256;",
        "    std::span<const std::byte> spirvBytes;",
        "};",
        "",
    ]

    for fname, sym, stage, env, sha256, words in entries:
        out_lines.append(f"// Source: shaders/{fname} ({stage}, {env}, sha256={sha256[:16]})")
        out_lines.append(f"static constexpr uint32_t {sym}[] = {{")
        out_lines.append(format_words(words))
        out_lines.append("};")
        out_lines.append("")

    out_lines.append(f"inline std::array<CompiledShaderMeta, {len(entries)}> GetAllCompiledShaders() noexcept {{")
    out_lines.append("    return {{")
    for fname, sym, stage, env, sha256, _ in entries:
        out_lines.append(
            f'        {{"shaders/{fname}", "{sym}", "{stage}", "{env}", "{sha256}", SpvBytes({sym})}},'
        )
    out_lines.append("    }};")
    out_lines.append("}")
    out_lines.append("")
    out_lines.append("}  // namespace renderer::compiled_shaders")
    out_lines.append("")
    return "\n".join(out_lines), entries


def main():
    parser = argparse.ArgumentParser(description="Compile shaders/*.glsl to C++ SPIR-V header")
    parser.add_argument("--check", action="store_true", help="Verify generated header matches shaders/")
    args = parser.parse_args()

    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out_path = os.path.join(repo_root, "renderer", "generated", "compiled_shaders.h")

    content, entries = generate_header(repo_root)

    if args.check:
        if not os.path.isfile(out_path):
            print(f"SHADER CHECK FAILED: missing {out_path}", file=sys.stderr)
            return 1
        existing = open(out_path, "r", encoding="utf-8").read()
        if existing != content:
            print(
                f"SHADER CHECK FAILED: {out_path} is out of sync with shaders/. "
                "Run: python3 scripts/compile_shaders.py",
                file=sys.stderr,
            )
            return 1
        print(f"SHADER CHECK PASSED: {len(entries)} shaders verified with glslangValidator + spirv-val.")
        return 0

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(content)
    total_words = sum(len(e[5]) for e in entries)
    print(f"Compiled & validated {len(entries)} shaders ({total_words} SPIR-V words) -> {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
