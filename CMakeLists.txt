cmake_minimum_required(VERSION 3.16)
project(rhi_v1 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(rhi_core STATIC
    rhi/core/format_info.cpp
    rhi/core/caps_validator.cpp
    rhi/core/command_context.cpp
    rhi/core/descriptor_cache.cpp
    rhi/core/resource_pool.cpp
)
target_include_directories(rhi_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

add_library(rhi_backends STATIC
    rhi/backends/device_factory.cpp
    rhi/backends/null/null_device.cpp
    rhi/backends/null/null_queue.cpp
    rhi/backends/null/null_command_list.cpp
    rhi/backends/null/null_transfer.cpp
    rhi/backends/null/null_pipeline.cpp
    rhi/backends/null/null_bindless_transient.cpp
    rhi/backends/null/null_raytracing.cpp
    rhi/backends/null/null_swapchain.cpp
    rhi/backends/vulkan/vk_loader.cpp
    rhi/backends/vulkan/vk_convert.cpp
    rhi/backends/vulkan/vk_device.cpp
    rhi/backends/vulkan/vk_pipeline.cpp
    rhi/backends/vulkan/vk_bindless_rt.cpp
    rhi/backends/vulkan/vk_queue_cmd.cpp
    rhi/backends/vulkan/vk_swapchain.cpp
)
target_include_directories(rhi_backends PRIVATE third_party)
target_link_libraries(rhi_backends PUBLIC rhi_core)
find_package(Threads REQUIRED)
target_link_libraries(rhi_backends PUBLIC Threads::Threads ${CMAKE_DL_LIBS})

add_library(rhi_platform STATIC
    rhi/platform/vulkan_wsi.cpp
    rhi/platform/window_host.cpp
    rhi/platform/display_manager.cpp
    rhi/platform/input_system.cpp
    rhi/platform/text_clipboard.cpp
    rhi/platform/power_present.cpp
)
target_include_directories(rhi_platform PRIVATE third_party)
target_link_libraries(rhi_platform PUBLIC rhi_core ${CMAKE_DL_LIBS})

# 自动探测桌面 GLFW 或 SDL2 窗口库（均未安装时自动回退 Headless）
find_package(glfw3 QUIET)
if(glfw3_FOUND)
    target_compile_definitions(rhi_platform PRIVATE RHI_USE_GLFW=1)
    target_link_libraries(rhi_platform PUBLIC glfw)
else()
    find_package(SDL2 QUIET)
    if(SDL2_FOUND)
        target_compile_definitions(rhi_platform PRIVATE RHI_USE_SDL2=1)
        target_link_libraries(rhi_platform PUBLIC SDL2::SDL2)
    endif()
endif()

add_library(minimal_renderer STATIC
    renderer/minimal_renderer.cpp
    renderer/scene_renderer.cpp
    renderer/scene_preset.cpp
    renderer/ui/debug_ui.cpp
    renderer/assets/meshlet_builder.cpp
    renderer/assets/gltf_loader.cpp
    renderer/assets/hdr_loader.cpp
    renderer/graph/gpu_profiler.cpp
    renderer/graph/render_graph.cpp
    renderer/passes/gpu_driven_culler.cpp
    renderer/passes/hiz_pyramid_pass.cpp
    renderer/passes/gtao_pass.cpp
    renderer/passes/csm_shadow_pass.cpp
    renderer/passes/local_shadow_pass.cpp
    renderer/passes/clustered_light_pass.cpp
    renderer/passes/ssr_pass.cpp
    renderer/passes/ibl_baker.cpp
    renderer/passes/skybox_pass.cpp
    renderer/passes/skinning_pass.cpp
    renderer/passes/velocity_pass.cpp
    renderer/passes/volumetric_fog_pass.cpp
    renderer/passes/gi_pass.cpp
    renderer/passes/cinematic_post_pass.cpp
    renderer/passes/post_process_pass.cpp
    renderer/passes/meshlet_pass.cpp
    renderer/passes/debug_hud_pass.cpp
    renderer/scene/fps_camera.cpp
    renderer/scene/gltf_animator.cpp
)
target_link_libraries(minimal_renderer PUBLIC rhi_core Threads::Threads)

add_executable(window_app examples/window_app/main.cpp)
target_link_libraries(window_app PRIVATE rhi_backends rhi_platform minimal_renderer)

enable_testing()
foreach(test_name
    test_m1_core_device
    test_m2_m3_barriers_transfer
    test_m4_m7_pipeline_query_lost
    test_m8_m9_bindless_transient_rt
    test_graphics_architecture
    test_scene_renderer
    test_asset_pipeline
    test_hiz_occlusion_culling
    test_lighting_postprocess
    test_m10_photoreal_quality
    test_m11_profiler_debug_views
    test_m12_ssr_csm_clustered
    test_m13_animation_skinning
    test_m14_volumetric_motion_vectors
    test_m15_gi_clearcoat_transmission
    test_m16_cinematic_postprocess
    test_m17_hybrid_rt_reflections_local_shadows
    test_m19_svgf_advanced_materials)
    add_executable(${test_name} tests/${test_name}.cpp)
    target_link_libraries(${test_name} PRIVATE rhi_backends minimal_renderer)
    add_test(NAME ${test_name} COMMAND ${test_name} WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
endforeach()

foreach(plat_test_name
    test_vulkan_backend
    test_window_platform
    test_m18_interactive_debug_ui)
    add_executable(${plat_test_name} tests/${plat_test_name}.cpp)
    target_link_libraries(${plat_test_name} PRIVATE rhi_backends rhi_platform minimal_renderer)
    add_test(NAME ${plat_test_name} COMMAND ${plat_test_name} WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
endforeach()
