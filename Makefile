CXX ?= g++
CXXFLAGS ?= -std=c++20 -Wall -Wextra -Wno-missing-field-initializers -O2 -pthread -I. -Ithird_party
LDFLAGS ?= -ldl -pthread

ifeq ($(USE_GLFW),1)
CXXFLAGS += -DRHI_USE_GLFW=1
LDFLAGS += -lglfw
else ifeq ($(USE_SDL2),1)
CXXFLAGS += -DRHI_USE_SDL2=1
LDFLAGS += -lSDL2
else
CXXFLAGS += -DRHI_FORCE_HEADLESS=1
endif

CORE_SRCS := \
	rhi/core/format_info.cpp \
	rhi/core/caps_validator.cpp \
	rhi/core/command_context.cpp \
	rhi/core/descriptor_cache.cpp \
	rhi/core/resource_pool.cpp \
	rhi/backends/device_factory.cpp

NULL_SRCS := \
	rhi/backends/null/null_device.cpp \
	rhi/backends/null/null_queue.cpp \
	rhi/backends/null/null_command_list.cpp \
	rhi/backends/null/null_transfer.cpp \
	rhi/backends/null/null_pipeline.cpp \
	rhi/backends/null/null_bindless_transient.cpp \
	rhi/backends/null/null_raytracing.cpp \
	rhi/backends/null/null_swapchain.cpp

VULKAN_SRCS := \
	rhi/backends/vulkan/vk_loader.cpp \
	rhi/backends/vulkan/vk_convert.cpp \
	rhi/backends/vulkan/vk_device.cpp \
	rhi/backends/vulkan/vk_pipeline.cpp \
	rhi/backends/vulkan/vk_bindless_rt.cpp \
	rhi/backends/vulkan/vk_queue_cmd.cpp \
	rhi/backends/vulkan/vk_swapchain.cpp

PLATFORM_SRCS := \
	rhi/platform/vulkan_wsi.cpp \
	rhi/platform/window_host.cpp \
	rhi/platform/display_manager.cpp \
	rhi/platform/input_system.cpp \
	rhi/platform/text_clipboard.cpp \
	rhi/platform/power_present.cpp

RENDERER_SRCS := \
	renderer/minimal_renderer.cpp \
	renderer/scene_renderer.cpp \
	renderer/scene_preset.cpp \
	renderer/ui/debug_ui.cpp \
	renderer/assets/meshlet_builder.cpp \
	renderer/assets/gltf_loader.cpp \
	renderer/assets/hdr_loader.cpp \
	renderer/graph/gpu_profiler.cpp \
	renderer/graph/render_graph.cpp \
	renderer/passes/gpu_driven_culler.cpp \
	renderer/passes/hiz_pyramid_pass.cpp \
	renderer/passes/gtao_pass.cpp \
	renderer/passes/csm_shadow_pass.cpp \
	renderer/passes/local_shadow_pass.cpp \
	renderer/passes/clustered_light_pass.cpp \
	renderer/passes/ssr_pass.cpp \
	renderer/passes/ibl_baker.cpp \
	renderer/passes/skybox_pass.cpp \
	renderer/passes/skinning_pass.cpp \
	renderer/passes/velocity_pass.cpp \
	renderer/passes/volumetric_fog_pass.cpp \
	renderer/passes/gi_pass.cpp \
	renderer/passes/cinematic_post_pass.cpp \
	renderer/passes/post_process_pass.cpp \
	renderer/passes/meshlet_pass.cpp \
	renderer/passes/debug_hud_pass.cpp \
	renderer/scene/fps_camera.cpp \
	renderer/scene/gltf_animator.cpp

LIB_SRCS := $(CORE_SRCS) $(NULL_SRCS) $(VULKAN_SRCS) $(PLATFORM_SRCS) $(RENDERER_SRCS)
LIB_OBJS := $(patsubst %.cpp,build/%.o,$(LIB_SRCS))
LIB_DEPS := $(LIB_OBJS:.o=.d)

TEST_BINS := \
	build/test_m1_core_device \
	build/test_m2_m3_barriers_transfer \
	build/test_m4_m7_pipeline_query_lost \
	build/test_m8_m9_bindless_transient_rt \
	build/test_vulkan_backend \
	build/test_graphics_architecture \
	build/test_window_platform \
	build/test_scene_renderer \
	build/test_asset_pipeline \
	build/test_hiz_occlusion_culling \
	build/test_lighting_postprocess \
	build/test_m10_photoreal_quality \
	build/test_m11_profiler_debug_views \
	build/test_m12_ssr_csm_clustered \
	build/test_m13_animation_skinning \
	build/test_m14_volumetric_motion_vectors \
	build/test_m15_gi_clearcoat_transmission \
	build/test_m16_cinematic_postprocess \
	build/test_m17_hybrid_rt_reflections_local_shadows \
	build/test_m18_interactive_debug_ui \
	build/test_m19_svgf_advanced_materials

.PHONY: all shaders test ci clean

all: $(TEST_BINS) build/window_app

shaders:
	python3 scripts/compile_shaders.py

build/%.o: %.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -MMD -MP -c $< -o $@

build/librhi.a: $(LIB_OBJS)
	@mkdir -p $(dir $@)
	ar rcs $@ $^

build/test_%: tests/test_%.cpp build/librhi.a
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $< build/librhi.a $(LDFLAGS) -o $@

build/window_app: examples/window_app/main.cpp build/librhi.a
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $< build/librhi.a $(LDFLAGS) -o $@

-include $(LIB_DEPS)

test: all ci
	@for bin in $(TEST_BINS); do \
		echo "=== Running $$bin ==="; \
		./$$bin || exit 1; \
	done
	@echo "=== Running build/window_app ==="
	./build/window_app
	@echo "ALL RHI CONTRACT, VULKAN & WINDOW_APP TESTS PASSED!"

ci:
	python3 scripts/ci_check.py
	python3 scripts/compile_shaders.py --check

clean:
	rm -rf build
