# RHI v1.5 与渲染/窗口平台参考实现（Null / Vulkan 1.4 / RenderGraph + GPU Profiler / 两阶段 Hi-Z / Bindless PBR+IBL+Clearcoat+Glass+Volume+Sheen+Anisotropy+Iridescence / SVGF 方差引导时空降噪 GI & 混合光追反射 / 局部聚光灯与点光源实时阴影 / glTF 骨骼动画 & GPU Compute 蒙皮 + 动态 BLAS Refit / Froxel 3D 体积雾光束 / 动态运动矢量 TAAU 超分 & DRS / 电影级运动模糊・物理散景景深 DOF・AgX & 3D LUT Color Grading / 内置零依赖交互式调试 UI & JSON 预设・拖放热重载 / RayQuery & 3 级 CSM 软阴影 / Clustered Forward+ 256 多光源 / GTAO / Compute 自动曝光 / `.hdr` IBL / 16 视图调试器 / Meshlet / Bloom / WSI 平台层）

依据 [docs/README.md](docs/README.md) 索引下的 [RHI设计文档.md](docs/RHI设计文档.md)（v1.5）、[渲染架构设计文档.md](docs/渲染架构设计文档.md)（v1.21）与 [平台与窗口设计文档.md](docs/平台与窗口设计文档.md)（v1.3）实现的现代 C++20 跨平台渲染硬件接口（RHI）、高层声明式帧图（`RenderGraph` + GPU Pass 级时间戳剖析器）、GPU 驱动两阶段 Hi-Z / Meshlet 渲染、完整 glTF 2.0（含 `KHR_materials_clearcoat` 清漆、`KHR_materials_transmission` 物理折射、`KHR_materials_volume` Beer-Lambert 有色厚玻璃吸收、`KHR_materials_sheen` 天鹅绒绒毛、`KHR_materials_anisotropy` 拉丝金属各向异性、`KHR_materials_iridescence` Airy 薄膜干涉 + 节点层级/骨骼关键帧动画与 GPU Compute 蒙皮）+ Radiance `.hdr` 资产与真实感 PBR 光照及电影级后处理链（SVGF 方差引导时空降噪实时动态 GI / 混合 SSR→RayQuery 硬件反射 / 局部聚光灯与点光源实时阴影 / Froxel 3D 体积雾光束 / 逐像素运动矢量 TAAU 时域超分 & DRS / Tile-based 运动模糊 / 物理散景景深 DOF / AgX & 3D LUT 色彩分级 / 3 级 CSM / 动态 BLAS Refit RayQuery / Clustered Forward+）、内置零依赖即时模式交互调试 UI（实时滑块调参・JSON 预设保存/加载・`.glb`/`.hdr`/`.json` 文件拖放热重载）、16 视图调试器及游戏引擎窗口/输入/显示/电源平台层套件。

## 目录结构

- `docs/`：设计文档总览（[docs/README.md](docs/README.md)）及三篇按层拆分的设计文档
- `rhi/core/`：句柄、错误码、基础枚举、`Caps` 完整性校验（含 `multiDrawIndirectCount`）、`FormatInfo`、全量描述结构（含 `ReadbackDesc` 异步缓冲回读）、纯虚接口定义（含 `DrawIndexedIndirectCount`），以及持久化命令上下文 `CommandContext`、阶段拆分描述符缓存 `DescriptorCache` 与多队列水位安全资源池 `ResourcePool`（仅依赖 C++20 标准库，零原生 API 泄漏）
- `rhi/backends/device_factory.cpp`：后端路由分发（`Null` / `Vulkan` / `Auto`）
- `rhi/backends/null/`：完整覆盖 M1～M9、v1.4 扩展（`DrawIndexedIndirectCount` 与 `ReadbackDesc::srcBuffer` 异步缓冲回读）及主/次级命令缓冲（`Primary` / `Secondary`）契约的 Null 契约验证后端（含 `NullSwapChain`）
- `rhi/backends/vulkan/`：完整覆盖 M1～M9 与 v1.4/v1.5 扩展的真实 Vulkan 1.2/1.3/1.4 后端（支持 `VK_KHR_surface` / `VK_KHR_swapchain`、`VulkanSwapChain`、Timeline Semaphore、`vkQueueSubmit2`、批合并 `vkCmdPipelineBarrier2`、Dynamic Rendering、`Secondary` 录制汇入、`vkCmdDrawIndexedIndirectCount`（Core + `*KHR` 回退）、异步 Buffer-to-Buffer `ReadbackManager`、`VkDescriptorPool` 多池轮转、M8 `VulkanBindlessHeap`（`VK_EXT_descriptor_indexing` + `VK_EXT_robustness2` `nullDescriptor`）、M9 光线追踪（`VK_KHR_acceleration_structure` 构建/在线更新/压缩、`VK_KHR_ray_tracing_pipeline` + `ShaderBindingTable` 局部记录更新、以及可独立于光追管线启用的 `VK_KHR_ray_query` 以原生适配 Adreno 等移动 GPU）、M9 `VK_EXT_mesh_shader`（Task/Mesh 阶段与间接分发）、轻量 SPIR-V 二进制反射、后台线程异步管线编译 `CreatePipelineAsync`、`VK_EXT_custom_border_color`、`VK_EXT_vertex_attribute_divisor`、`VK_KHR_depth_stencil_resolve`、多计数器 `PipelineStatistics` 查询，以及 `VK_LAYER_KHRONOS_validation` + `VK_EXT_debug_utils` 调试诊断桥接）
- `rhi/platform/`：受控平台层（`window_host` 窗口模式/HiDPI/最小化/Headless 兜底、`vulkan_wsi` 表面桥接、`display_manager` 多显示器与毫赫兹刷新率/HDR 枚举、`input_system` 单调时间戳输入/Raw Mouse/Pointer Lock/失焦解锁/独立手柄、`text_clipboard` UTF-8 剪贴板/CJK IME 隔离/文件拖放、`power_present` RAII 防屏保休眠与直出检测）
- `shaders/` & `scripts/compile_shaders.py`：58 份独立 GLSL 450/460 着色器产物（DepthPrepass、AlphaMask DepthPrepass、SceneLit、PostTonemap+Bloom+AutoExposure+AgX/ACES/3D LUT Color Grading/CA/FilmGrain、Skybox、HighEnd Bindless/MRT/Fallback PBR+IBL+TBN+AO+Emissive+DoubleSided+AlphaMask/Blend+Unlit+Clearcoat+Snell 物理玻璃折射+Clustered 多光源+局部阴影、M13 GPU Compute 线性混合骨骼蒙皮 `skinning.comp`、M14/M16 逐像素动态运动矢量 `velocity.{vert,frag}` 与 Catmull-Rom 运动矢量补偿 TAAU 时域超分 `taa_resolve.comp`、M14/M17 Froxel 3D 体积雾 `volumetric_inject.comp`（CSM/RayQuery 双变体，含局部聚光/点光阴影光束）+ `volumetric_integrate.comp` + `volumetric_apply.comp`、M15 半分辨率实时动态全局光照 `gi_trace.comp`（SSGI/RayQuery 双变体）+ `gi_denoise.comp` + `gi_composite.comp`、M16 电影级后处理 `motion_blur_tile.comp` + `motion_blur.comp` + `dof_coc.comp` + `dof_bokeh.comp` + `dof_composite.comp`、M17 混合硬件光追反射 `ssr_trace.comp`（SSR/RayQuery 双变体）与局部光源阴影 `local_light_shadow_depth.vert` + `local_light_shadow.comp`（Atlas/RayQuery 双变体）、RayQuery 4-tap 软阴影/AO 与双边降噪、M12 3 级 CSM 级联阴影与 9-tap PCF 解析、M12 16×9×24 Clustered Forward+ 光源分簇剔除、M12 Hi-Z SSR 粗糙度双边合成、屏幕空间 GTAO 与 3×3 深度双边合成、256-bin Log2 亮度直方图与时域自动曝光、Meshlet PrepareIndirect/Task(Hi-Z)/DepthMesh/LitMesh、Hi-Z 保守最大深度降采样、两阶段 Hi-Z Compute 剔除、Compute IBL 天空/辐照度/预滤波/BRDF LUT、Mip-Chain Bloom 降采样/升采样）与离线构建/校验管线（`glslangValidator` + `spirv-val` 自动生成 `renderer/generated/compiled_shaders.h`，并在 `make ci` 校验源码与产物 SHA-256 一致性）
- `assets/models/`、`assets/env/` & `scripts/generate_{sample_gltf,animated_gltf,m15_showcase,sample_hdr}.py`：内置标准 glTF 2.0 / GLB v2 展示资产（`pbr_showcase.glb`、`gltf_materials_showcase.glb`、M13 骨骼蒙皮+层级动画展示资产 `animated_robot_showcase.glb`、M15 实时全局光照+清漆+折射水晶球展示资产 `gi_clearcoat_glass_showcase.glb`）及 Radiance `.hdr`（RGBE RLE）黄金时段棚拍环境贴图 `assets/env/studio_sunset.hdr`
- `renderer/`：零原生类型、帧内零 `WaitIdle` 的高层渲染模块：
  - `renderer/minimal_renderer.{h,cpp}`：最小绘制闭环
  - `renderer/assets/meshlet_builder.{h,cpp}`：48B 含切线 `SceneVertex`、正交切线自动生成 `ComputeVertexTangents` 与贪心空间/顶点共享/法线对齐 Meshlet 切分器（≤64 顶点 / ≤64 三角形，计算每簇局部保守包围球与精确法线锥背面剔除参数）
  - `renderer/assets/gltf_loader.{h,cpp}`：零外部依赖 glTF 2.0 / GLB 资产加载器与内置图像解码器（JSON、Base64、外部 `.bin`、GLB v2、节点层级 TRS/矩阵变换、骨骼蒙皮与关键帧动画、缺失法线/UV/切线自动补齐，完整解析 `baseColor` / `metallicRoughness` / `normalTexture+scale` / `occlusionTexture+strength` / `emissiveTexture+factor` / `alphaMode`(`OPAQUE`/`MASK`/`BLEND`) / `alphaCutoff` / `doubleSided` / `KHR_materials_emissive_strength` / `KHR_materials_unlit` / `KHR_materials_clearcoat` / `KHR_materials_transmission` / `KHR_materials_ior`，以及 RFC 1951 Inflate PNG / BMP / TGA / PPM 解码）
  - `renderer/assets/hdr_loader.{h,cpp}`：零外部依赖 Radiance `.hdr`（RGBE 未压缩 / 旧 RLE / 新式自适应扫描线 RLE）解析、编码与 IEEE-754 half-float（`RGBA16Float`）打包器
  - `renderer/passes/gtao_pass.{h,cpp}`：M10 屏幕空间地平线环境光遮蔽（GTAO 4 方向×4 步长 IGN 旋转）+ 3×3 深度感知双边模糊与 ShadowAO 合成通道
  - `renderer/passes/csm_shadow_pass.{h,cpp}`：M12 3 级纹素对齐级联阴影贴图（CSM）与 9-tap IGN 旋转 PCF 软阴影解析通道（无光追硬件通用）
  - `renderer/passes/local_shadow_pass.{h,cpp}`：M17 局部聚光灯/点光源实时阴影通道（自动挑选最多 4 盏 Clustered 主光源，支持硬件 RayQuery 2-tap IGN 全向/聚光软阴影与无光追通用 2×2 `1024×1024` 透视阴影图集 4-tap PCF，并同步接入 Froxel 体积雾雕琢 3D 阴影光束）
  - `renderer/passes/clustered_light_pass.{h,cpp}`：M12 16×9×24 3D 视锥对数深度分簇 Forward+ 光源剔除通道（最多 256 盏动态点光源与聚光灯）
  - `renderer/passes/ssr_pass.{h,cpp}`：M12 + M17 Hi-Z 层级加速屏幕空间反射（SSR）+ 硬件 RayQuery TLAS 混合反射回退（屏幕外/边缘/背向相机无缝光追 + `RT-REFL` 来源诊断视图）与粗糙度感知 3×3 双边合成通道
  - `renderer/passes/skinning_pass.{h,cpp}`：M13 GPU Compute 线性混合骨骼蒙皮通道（每帧零阻塞原地形变顶点缓冲与动态 BLAS 位置缓冲）
  - `renderer/passes/velocity_pass.{h,cpp}`：M14 逐像素动态运动矢量通道（`RG16Float`，复用只读深度零过绘捕获相机运动与 GPU 骨骼蒙皮/刚体形变速度）
  - `renderer/passes/volumetric_fog_pass.{h,cpp}`：M14 `96×54×48` 3D Froxel 体积雾与实时光束通道（支持 RayQuery TLAS 与 3 级 CSM 实时阴影光束、Clustered Forward+ 彩色聚光/点光、3D 时域重投影与 Beer-Lambert 能量守恒前向积分）
  - `renderer/passes/gi_pass.{h,cpp}`：M15 半分辨率实时动态全局光照通道（6 射线黄金比例 IGN 余弦半球步进 + 可选 RayQuery TLAS 3D 遮挡验证、5×5 深度/法线边保持双边空间滤波与运动矢量时域累积、全分辨率漫反射合成）
  - `renderer/passes/cinematic_post_pass.{h,cpp}`：M16 电影级相机后处理套件（16×16 TileMax + 3×3 NeighborMax + McGuire 深度感知双向动态运动模糊、薄透镜有符号 CoC + 半分辨率 16-tap Vogel Disk 物理散景景深 DOF 与 CoC 热力图、4 套 `16×16×16` `Texture3D` 色彩分级 LUT 银行：`Neutral`/`FilmicWarm`/`CyberTealOrange`/`NoirMonochrome`）
  - `renderer/scene/gltf_animator.{h,cpp}`：M13 glTF 2.0 节点层级与骨骼关键帧动画求值器（`STEP`/`LINEAR` 最短弧 SLERP/`CUBICSPLINE` Hermite 样条、统一骨骼调色板与暂停/倍速控制）
  - `renderer/scene_renderer.{h,cpp}`：新一代高阶多通道端到端场景渲染器（支持内置程序化场景与完整材质 glTF 2.0 / GLB 模型，串联 `DepthPrepass`（含 AlphaMask 镂空深度剔除与双面管线）、两阶段 Hi-Z 深度金字塔与零闪现补绘、`RA-R-02` `DrawIndexedIndirectCount`、异步非阻塞 GPU 真实剔除统计回读、逐图元 BLAS + 动态 TLAS 构建/更新、`R-01` 异步 Compute 视锥剔除/Meshlet 间接参数生成重叠、4-tap IGN `RayQueryShadowPass` 软阴影与 `ShadowDenoisePass` 3×3 深度感知双边降噪、Bindless 多材质 GGX 微表面 PBR + Compute Split-Sum IBL + TBN 法线贴图 + 动态多点光源 `OpaqueScenePass`、`SkyboxPass`、按相机距离由远及近排序的 `TransparentPass`、`TaaResolvePass`、`BloomMipChainPass`、ACES `PostProcessToneMap` 与自绘 `DebugHudOverlay`，并支持按 `Caps` 自动优雅降级）
  - `renderer/graph/gpu_profiler.{h,cpp}`：M11 帧环零阻塞 GPU Pass 级时间戳剖析器（3 帧槽独立 `QueryPool(Timestamp)`、全队列水位安全非阻塞收割、逐 Pass EMA 平滑耗时、64 帧 CPU/GPU 耗时历史环与 Chrome Tracing / Perfetto JSON 导出）
  - `renderer/graph/render_graph.{h,cpp}`：声明式 `RenderGraph`（支持纹理/缓冲/`AccelerationStructure` 外部导入与 `BindlessHeap` 帧级注入、DAG 队列感知拓扑排序、`R-01` Async Compute 细粒度重叠与精确跨队列栅栏、WAW 强屏障、死通道剔除、外部资源/`SwapChain` 闭合、`TransientResourcePool` 内存别名、多线程并行录制、无锁时间戳注入与 Graphviz DOT / Mermaid DAG 拓扑导出）
  - `renderer/passes/gpu_driven_culler.{h,cpp}`：GPU-Driven Compute 视锥/两阶段 Hi-Z 剔除 + `DrawIndexedIndirect` / `DrawIndexedIndirectCount` 调度器（含 `Caps` 驱动的确定性 CPU 视锥剔除回退路径）
  - `renderer/passes/hiz_pyramid_pass.{h,cpp}`：乒乓双份保守 max-depth Hi-Z 金字塔构建通道（`R32Float` 最多 8 级 mip，全程在 `GENERAL` 布局内完成逐级屏障降采样）
  - `renderer/passes/ibl_baker.{h,cpp}`：启动期一次性 Compute IBL 预计算烘焙器（512×256 程序化物理天空盒 SkyEnv → 余弦加权漫反射辐照度图 → 5 级 GGX 镜面预滤波环境图 → Split-Sum BRDF LUT）
  - `renderer/passes/skybox_pass.{h,cpp}`：全屏远平面（`z=1.0`，只读深度 Early-Z 零过绘）天空盒背景渲染通道，优先采样 `IblBaker` `SkyEnv` 并在无 Compute 能力时自动回退解析大气天空
  - `renderer/passes/post_process_pass.{h,cpp}`：后处理与降噪通道集合（3×3 深度感知双边阴影降噪、5 级半分辨率 Karis + Tent Mip-Chain Bloom、深度重投影 + 3×3 AABB 钳位 TAA 解析）
  - `renderer/passes/meshlet_pass.{h,cpp}`：`R-03` 数据驱动 Task + Mesh Shader 两级 GPU-Driven 剔除与渲染一体化通道（Async Compute 粗粒度分片剔除产出 `DispatchMeshIndirect` + Task 32 线程逐实例/逐 Meshlet 视锥/法线锥/两阶段 Hi-Z 遮挡剔除 + Mesh 64 线程从 SSBO 读取 48B 顶点含切线输出几何）
  - `renderer/passes/debug_hud_pass.{h,cpp}`：程序化 5x7 ASCII/CJK 标记字库与 Alpha 混合自绘调试统计 / 高阶特性指示（`BL` / `RT` / `AO` / `AE` / `VIEW`）/ 右上角实时 GPU Pass 耗时条形图与 60 帧耗时波形（含 16.67ms 60FPS 参考线）/ IME 预编辑文本框叠加通道，并支持零拷贝合批 `DebugUiContext` 交互 UI 顶点（单 DrawCall 渲染）
  - `renderer/ui/debug_ui.{h,cpp}`：M18 内置零外部依赖即时模式交互调试 UI（可拖动/可折叠/可滚动悬浮面板、折叠分组、Checkbox、连续拖拽滑块、枚举选择器、双列按钮、操作 Toast 与鼠标/滚轮输入捕获隔离）
  - `renderer/scene_preset.{h,cpp}`：M18 零外部依赖渲染预设 JSON 序列化/反序列化与文件存取（支持全部光照/光追/体积雾/DOF/调色/资产路径参数与越界安全钳制）
  - `renderer/scene/fps_camera.{h,cpp}`：平台无关 3D FPS 漫游相机、`[0, 1]` 深度透视/逆透视矩阵、TAA Halton(2,3) 抖动投影与 Gribb-Hartmann 世界视锥平面提取
- `examples/window_app/main.cpp`：端到端高阶场景窗口主循环示例（默认启用 `SceneRendererConfig::HighEnd()`，支持 `--gltf <path>`、`--hdr <path>`、`--width <w>`、`--height <h>`、`--orbit` / `--no-orbit`、`--hiz`、`--ibl`、`--skybox`、`--normal-map`、`--point-lights`、`--soft-shadows`、`--bloom`、`--taa`、`--srgb`、`--mipmaps`、`--gtao`、`--auto-exposure`、`--csm`、`--prefer-csm`、`--clustered-lights`、`--ssr`、`--volumetric-fog`、`--fog-density <f>`、`--fog-anisotropy <f>`、`--gi`、`--gi-intensity <f>`、`--no-motion-vectors`、`--anim-speed <f>`、`--pause-anim`、`--no-anim`、`--ultra`、`--debug-view <final|depth|normal|albedo|rm|shadow|ao|meshlet|ssr|clusters|velocity|volumetric|gi>`、`--no-profiler`、`--dump-graph <dot>`、`--dump-trace <json>` 参数；真窗口模式默认开启自动环绕，支持左键/触屏拖拽旋转视角、`WASD`/`QE`/滚轮漫游、`O`/`Space` 开关自动环绕、`1`～`9` 切换 BL/RT/MESH/GTAO/AE/CSM/SSR/CLUSTER/FOG、`I` 开关实时 GI、`M`/`N` 暂停与切换动画倍速、`V`/`0` 切换/重置 13 种调试视图、`P` 开关 GPU 剖析面板、`G` 导出拓扑/Trace 与 `Esc` 退出）
- `scripts/ci_check.py`：`T-01` 原生类型与 `WaitIdle` CI 静态契约扫描脚本
- `tests/`：
  - `test_m1_core_device` / `test_m2_m3_barriers_transfer` / `test_m4_m7_pipeline_query_lost` / `test_m8_m9_bindless_transient_rt`：RHI 核心契约套件
  - `test_vulkan_backend`：真实 Vulkan 后端 M1～M9 全量端到端测试（开启 `VK_LAYER_KHRONOS_validation` 零报错验证）
  - `test_graphics_architecture`：《渲染架构设计文档》M1～M5 全契约与真实 Vulkan 多线程 Secondary / RenderGraph / GPU-Driven 端到端测试
  - `test_window_platform`：《平台与窗口设计文档》M1～M5 全契约自动化测试
  - `test_scene_renderer`：`SceneRenderer` 与 `RenderGraph` 端到端集成测试
  - `test_asset_pipeline`：着色器编译产物、Meshlet 切分完整性、glTF 2.0/GLB 与内置图像解码及真实 Vulkan glTF 端到端测试
  - `test_hiz_occlusion_culling`：`RA-R-02` `DrawIndexedIndirectCount` 与 `ReadbackManager` Buffer 异步回读契约测试，以及 Vertex + `DrawIndexedIndirectCount` 与 Meshlet Task+Mesh 双路径两阶段 Hi-Z 遮挡剔除、零闪现补绘与异步 GPU 真实统计回读像素一致验证
  - `test_lighting_postprocess`：Compute IBL、TBN 法线贴图（含 Vertex/Meshlet 一致性）、动态多点光源零阻塞切换、4-tap 软阴影 + 3×3 双边降噪、5 级 Mip-Chain Bloom、TAA 时域收敛及全栈 Resize 稳定性真实 Vulkan 端到端测试
  - `test_m10_photoreal_quality`：M10 真实感画质闭环测试（Radiance `.hdr` RLE/Raw 编解码与 `studio_sunset.hdr` 外部 IBL/Skybox、硬件 `RGBA8UnormSrgb` 与 Mipmap/各向异性过滤、GTAO 独立与叠加 RayQuery 接触遮蔽、Compute 自动曝光亮暗场景收敛及全栈 Resize 稳定性）
  - `test_m11_profiler_debug_views`：M11 GPU Pass 级时间戳剖析器（Null + Adreno 840 + Lavapipe）、Graphviz DOT / Mermaid / Chrome Tracing JSON 导出与 8 种 `DebugViewMode` 像素级往返一致性测试
  - `test_m12_ssr_csm_clustered`：M12 3 级 CSM 级联阴影（无光追硬件路径）、Clustered Forward+ 64 盏动态点光/聚光灯与分簇热力图、Hi-Z SSR 屏幕空间反射及全栈 24-Pass Resize 稳定性双端实测
  - `test_m13_animation_skinning`：M13 glTF 2.0 节点层级/蒙皮/关键帧（`STEP`/`LINEAR`/`CUBICSPLINE`）单测、GPU Compute 骨骼蒙皮形变/循环/暂停一致性、RayQuery 动态 BLAS 重建与 3 级 CSM 实时移动阴影追踪及 `--ultra` 全栈（含 Lavapipe Mesh Shader）与 Resize 验证
  - `test_m14_volumetric_motion_vectors`：M14 逐像素动态运动矢量（静止相机下捕获骨骼/陀螺环形变速度）、运动矢量补偿 TAA 抗残影验证、Froxel 3D 体积雾（RayQuery TLAS 与 3 级 CSM 双路径实时光束 + Clustered 聚光灯锥）及 30-Pass `--ultra` 双端 Resize 零验证错误实测
  - `test_m15_gi_clearcoat_transmission`：M15 glTF 2.0 清漆/折射解析单测、SSGI+RayQuery 实时动态冷暖彩色间接光渗色与动态响应、双层 Clearcoat 高光与 Snell 物理玻璃折射验证及 35-Pass `--ultra`（含 Lavapipe Mesh Shader）双端 Resize 零验证错误实测
  - `test_m16_cinematic_postprocess`：M16 AgX/AgX-Punchy/ACES 色调映射与 4 套 3D Color Grading LUT、Tile-based 逐像素动态运动模糊（含静态快路径）、物理散景景深 DOF 与 CoC 热力图、TAAU 67%/50% 时域超分与 40-Pass `--cinematic` 全栈双端 Resize 零验证错误实测
  - `test_m17_hybrid_rt_reflections_local_shadows`：M17 混合 SSR→RayQuery 硬件光追反射（含 `RT-REFL` 来源诊断视图）、RayQuery 与 2×2 透视阴影图集双路径局部光源实时阴影、Froxel 3D 体积雾局部聚光灯阴影光束及 43-Pass `--cinematic` 全栈双端 Resize 零验证错误实测
  - `test_m18_interactive_debug_ui`：M18 零依赖即时模式 `DebugUiContext` 交互/拖拽/折叠/滚动/输入捕获契约、`ScenePreset` JSON 往返序列化与文件 I/O、Vulkan 零重建实时调参（太阳角/调色/雾）与交互 UI 合批绘制像素验证及平台 FileDrop 热重载回调链路验证
  - `test_m19_svgf_advanced_materials`：M19 glTF 2.0 四大高级材质扩展（`volume`/`sheen`/`anisotropy`/`iridescence`）解析与 GPU 实机渲染像素验证、SVGF 方差引导时空降噪（GI 3 级 À-Trous Wavelet + 混合 RT 反射降噪 + `VARIANCE` 调试视图）及 45-Pass `--cinematic` 全栈双端 Resize 零验证错误实测

## 构建与运行

默认构建并运行全部 21 套契约/Vulkan 端到端测试与 `window_app`：

```bash
make test
# 在多 ICD 环境中按需指定 Lavapipe 覆盖全特性（Mesh/Task + RayTracingPipeline + RayQuery）：
VK_ICD_FILENAMES=$PREFIX/share/vulkan/icd.d/lvp_icd.aarch64.json ./build/test_vulkan_backend
```

重新编译并校验全部 `shaders/` 下的 GLSL 着色器（需安装 `glslangValidator` 与 `spirv-val`）：

```bash
make shaders
```

以自定义 glTF / GLB 模型或 `--ultra` 全特性模式运行 `window_app`（在已安装 GLFW 或 SDL2 开发库的桌面环境中可叠加 `USE_GLFW=1` 或 `USE_SDL2=1` 开启原生窗口）：

```bash
./build/window_app --gltf assets/models/gi_clearcoat_glass_showcase.glb --hdr assets/env/studio_sunset.hdr --ultra
# 开启桌面 / Termux:X11 原生窗口（真窗口默认开启自动环绕与交互式调试 UI 面板，Tab/H 显隐面板，支持拖放 .glb/.hdr/.json 热重载与一键保存/加载预设，1-9/I/R/L/B/F/T/C/U 零重建切换特性，M/N 控制动画，V 切 15 种调试视图）：
make USE_GLFW=1 build/window_app
DISPLAY=:0 ./build/window_app --gltf assets/models/gi_clearcoat_glass_showcase.glb --hdr assets/env/studio_sunset.hdr --cinematic --render-scale 0.75 --ui
```

使用 CMake（自动探测本机 GLFW / SDL2）：

```bash
cmake -B build && cmake --build build && ctest --test-dir build --output-on-failure
./build/window_app --gltf assets/models/pbr_showcase.glb --ultra
```
