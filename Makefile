CXX ?= g++
ARCH_FLAGS ?= -march=x86-64-v3 -mavx2 -mfma -mf16c
CXXFLAGS ?= -O3 -std=c++17 $(ARCH_FLAGS) -pthread -Wall -Wextra -Wno-missing-field-initializers
LDFLAGS ?= -lvulkan -lpthread

BUILD := build
SPVS := $(BUILD)/gemv_s4_off.spv $(BUILD)/gemv_s4_gu_act.spv $(BUILD)/gemv_s2_off.spv $(BUILD)/gemm_s2_batch.spv $(BUILD)/gemv_s3_off.spv $(BUILD)/fwht128_vec.spv $(BUILD)/gemm_s4_batch.spv $(BUILD)/gemm_s4_tiled.spv $(BUILD)/quant_x_i8.spv $(BUILD)/gemm_s4_idp.spv $(BUILD)/gemv_s4_trans_off.spv \
        $(BUILD)/bw_probe.spv $(BUILD)/router_fp32.spv $(BUILD)/lm_topk.spv \
        $(BUILD)/rmsnorm.spv $(BUILD)/rmsnorm_fused.spv $(BUILD)/attn_gqa_step.spv $(BUILD)/attn_gqa_prefill.spv $(BUILD)/attn_bidir.spv $(BUILD)/vec_ops.spv \
        $(BUILD)/deltanet_off.spv $(BUILD)/deltanet_batch.spv $(BUILD)/conv1d_batch.spv $(BUILD)/conv1d_silu.spv $(BUILD)/simhash_1b_gate.spv \
        $(BUILD)/hc_ops.spv $(BUILD)/ple_fuse.spv $(BUILD)/indexer_qsa.spv $(BUILD)/gemv_s8_off.spv $(BUILD)/gemm_s8_batch.spv $(BUILD)/gemm_s8_tiled.spv $(BUILD)/gemm_s8_idp.spv $(BUILD)/mtp_ops.spv $(BUILD)/mtp_moe_allgpu.spv \
        $(BUILD)/audio_dit_ops.spv $(BUILD)/vae_conv1d.spv $(BUILD)/dit_ops.spv $(BUILD)/vae_conv2d.spv $(BUILD)/vit_ops.spv \
        $(BUILD)/vae_qwen21.spv $(BUILD)/qwen21_dit_ops.spv \
        $(BUILD)/vae_flux2_down.spv $(BUILD)/flux3_dit_ops.spv \
        $(BUILD)/mamba2_step.spv $(BUILD)/mamba2_batch.spv $(BUILD)/relu2_moe_ops.spv \
        $(BUILD)/dory2_gdp_step.spv $(BUILD)/dory2_gdp_batch.spv $(BUILD)/dory2_loop_ops.spv \
        $(BUILD)/dory2_moe_route.spv $(BUILD)/dory2_moe_gemm_s4.spv $(BUILD)/dory2_moe_gemm_s8.spv # [v2.8-dory2-moe-batch]

all: $(BUILD)/orochi

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/%.spv: shaders/%.comp | $(BUILD)
	glslangValidator -V --target-env vulkan1.2 $< -o $@

$(BUILD)/embedded_spv.hpp: $(SPVS)
	@echo "#pragma once" > $@
	@for f in $(SPVS); do \
	  name=$$(basename $$f .spv)_spv; \
	  python3 -c "import sys; d=open('$$f','rb').read(); print('static const unsigned char $$name[] = {' + ','.join(str(b) for b in d) + '};'); print('static const unsigned int $$name' + '_len = ' + str(len(d)) + ';')" >> $@; \
	done

ENGINE_HDRS := $(wildcard src/engine/*.hpp src/engine/*.inc)
SERVER_HDRS := $(wildcard src/server/*.hpp)
CORE_HDRS   := src/chat_ui.hpp src/model_config.hpp src/lora_jit.hpp src/safetensors_jit.hpp src/gguf_jit.hpp src/gguf_iq_dequant.hpp src/bpe_tokenizer.hpp src/decision.hpp src/gemma4_draft.hpp src/vq4_lut.hpp src/vision_encoder.hpp src/third_party/stb_image.h src/vk_dense_engine.hpp src/vae_oobleck_1d.hpp src/dit_audio_engine.hpp src/vae_flux_2d.hpp src/dit_image_engine.hpp src/vae_qwen21.hpp src/dit_qwen21_engine.hpp src/vae_flux2_2d.hpp src/dit_flux3_engine.hpp $(ENGINE_HDRS) $(SERVER_HDRS) # [v2.2-flux3]

$(BUILD)/orochi: src/main.cpp $(CORE_HDRS) $(BUILD)/embedded_spv.hpp
	$(CXX) $(CXXFLAGS) -I$(BUILD) -Isrc src/main.cpp -o $@ $(LDFLAGS)
	strip --strip-unneeded $@

MINGW_CXX ?= x86_64-w64-mingw32-g++-posix
MINGW_DLLTOOL ?= x86_64-w64-mingw32-dlltool
MINGW_STRIP ?= x86_64-w64-mingw32-strip
WIN_CXXFLAGS ?= -O3 -std=c++17 -march=x86-64-v3 -mavx2 -mfma -mf16c -pthread -Wall -Wextra -Wno-missing-field-initializers
WIN_LDFLAGS ?= -static -static-libgcc -static-libstdc++ -L$(BUILD) -lvulkan-1 -lws2_32 -lpthread

$(BUILD)/libvulkan-1.a: src/vulkan-1.def | $(BUILD)
	$(MINGW_DLLTOOL) -d $< -l $@

$(BUILD)/orochi.exe: src/main.cpp $(CORE_HDRS) $(BUILD)/embedded_spv.hpp $(BUILD)/libvulkan-1.a
	mkdir -p $(BUILD)/vk_inc && cp -r /usr/include/vulkan $(BUILD)/vk_inc/ && ([ -d /usr/include/vk_video ] && cp -r /usr/include/vk_video $(BUILD)/vk_inc/ || true)
	$(MINGW_CXX) $(WIN_CXXFLAGS) -I$(BUILD) -I$(BUILD)/vk_inc -Isrc src/main.cpp -o $@ $(WIN_LDFLAGS)
	$(MINGW_STRIP) --strip-unneeded $@

windows: $(BUILD)/orochi.exe

verify:
	python3 -u scripts/regression_gate.py http://127.0.0.1:8080

TEST_ASAN_FLAGS ?= -O1 -g -std=c++17 $(ARCH_FLAGS) -pthread -Wall -Wextra -Wno-missing-field-initializers -Wno-unused-function -fsanitize=address,undefined -fno-omit-frame-pointer

test_agent_tools: tests/test_agent_tools.cpp src/bpe_tokenizer.hpp src/server/chat_format.hpp | $(BUILD)
	$(CXX) -O2 -g -std=c++17 -fsanitize=address,undefined -fno-omit-frame-pointer -Wall -Wextra -Wno-missing-field-initializers -Isrc tests/test_agent_tools.cpp -o $(BUILD)/test_agent_tools -lpthread
	./$(BUILD)/test_agent_tools

test_nemotron_chat: tests/test_nemotron_chat.cpp src/bpe_tokenizer.hpp src/gguf_jit.hpp src/server/chat_format.hpp | $(BUILD)
	$(CXX) $(TEST_ASAN_FLAGS) -Isrc tests/test_nemotron_chat.cpp -o $(BUILD)/test_nemotron_chat -lpthread
	./$(BUILD)/test_nemotron_chat

test_utf8_chat_fixes: tests/test_utf8_chat_fixes.cpp src/bpe_tokenizer.hpp src/server/chat_format.hpp | $(BUILD)
	$(CXX) $(TEST_ASAN_FLAGS) -Isrc tests/test_utf8_chat_fixes.cpp -o $(BUILD)/test_utf8_chat_fixes -lpthread
	./$(BUILD)/test_utf8_chat_fixes

test_lora_api: $(BUILD)/embedded_spv.hpp tests/test_lora_api.cpp src/server/http_server.hpp src/chat_ui.hpp src/lora_jit.hpp src/dit_flux3_engine.hpp | $(BUILD)
	$(CXX) $(TEST_ASAN_FLAGS) -I$(BUILD) -Isrc tests/test_lora_api.cpp -o $(BUILD)/test_lora_api $(LDFLAGS)
	./$(BUILD)/test_lora_api

test_qsa_256k: $(BUILD)/embedded_spv.hpp tests/test_qsa_256k.cpp src/engine/kv_vault.hpp src/server/bouncer_compat.hpp
	$(CXX) -O2 -g -std=c++17 $(ARCH_FLAGS) -pthread -Wall -Wextra -Wno-missing-field-initializers -fsanitize=address,undefined -fno-omit-frame-pointer -I$(BUILD) -Isrc tests/test_qsa_256k.cpp -o $(BUILD)/test_qsa_256k -lpthread
	./$(BUILD)/test_qsa_256k

test_attn_gqa_step: $(BUILD)/embedded_spv.hpp tests/test_attn_gqa_step.cpp | $(BUILD)
	$(CXX) $(TEST_ASAN_FLAGS) -I$(BUILD) -Isrc tests/test_attn_gqa_step.cpp -o $(BUILD)/test_attn_gqa_step $(LDFLAGS)
	ASAN_OPTIONS=detect_leaks=0 ./$(BUILD)/test_attn_gqa_step

test_all: test_attn_gqa_step
.PHONY: test_attn_gqa_step

test_flux3_dit: $(BUILD)/embedded_spv.hpp src/dit_flux3_engine.hpp src/vae_flux2_2d.hpp tests/test_flux3_dit.cpp
	$(CXX) $(TEST_ASAN_FLAGS) -I$(BUILD) -Isrc tests/test_flux3_dit.cpp -o $(BUILD)/test_flux3_dit $(LDFLAGS)
	./$(BUILD)/test_flux3_dit

test_vae_flux2: $(BUILD)/embedded_spv.hpp src/vae_flux2_2d.hpp tests/test_vae_flux2.cpp
	$(CXX) $(TEST_ASAN_FLAGS) -I$(BUILD) -Isrc tests/test_vae_flux2.cpp -o $(BUILD)/test_vae_flux2 $(LDFLAGS)
	./$(BUILD)/test_vae_flux2

test_audio_dit: $(BUILD)/embedded_spv.hpp src/dit_audio_engine.hpp tests/test_audio_dit.cpp
	$(CXX) $(TEST_ASAN_FLAGS) -I$(BUILD) -Isrc tests/test_audio_dit.cpp -o $(BUILD)/test_audio_dit $(LDFLAGS)
	./$(BUILD)/test_audio_dit

test_image_dit: $(BUILD)/embedded_spv.hpp src/dit_image_engine.hpp tests/test_image_dit.cpp
	$(CXX) $(TEST_ASAN_FLAGS) -I$(BUILD) -Isrc tests/test_image_dit.cpp -o $(BUILD)/test_image_dit $(LDFLAGS)
	./$(BUILD)/test_image_dit

test_iq_dequant: src/gguf_iq_dequant.hpp tests/test_iq_dequant.cpp | $(BUILD)
	$(CXX) $(TEST_ASAN_FLAGS) -Isrc tests/test_iq_dequant.cpp -o $(BUILD)/test_iq_dequant -lpthread
	./$(BUILD)/test_iq_dequant

test_universal_lora: src/lora_jit.hpp tests/test_universal_lora.cpp | $(BUILD)
	$(CXX) $(TEST_ASAN_FLAGS) -Isrc tests/test_universal_lora.cpp -o $(BUILD)/test_universal_lora -lpthread
	./$(BUILD)/test_universal_lora

test_platform_unlock: src/lora_jit.hpp src/safetensors_jit.hpp src/gguf_jit.hpp tests/test_platform_unlock.cpp | $(BUILD)
	$(CXX) $(TEST_ASAN_FLAGS) -Isrc tests/test_platform_unlock.cpp -o $(BUILD)/test_platform_unlock -lpthread
	./$(BUILD)/test_platform_unlock

test_qwen21_dit: $(BUILD)/embedded_spv.hpp src/dit_qwen21_engine.hpp tests/test_qwen21_dit.cpp
	$(CXX) $(TEST_ASAN_FLAGS) -I$(BUILD) -Isrc tests/test_qwen21_dit.cpp -o $(BUILD)/test_qwen21_dit $(LDFLAGS)
	./$(BUILD)/test_qwen21_dit

test_qwen4_mtp: src/safetensors_jit.hpp tests/test_qwen4_mtp.cpp | $(BUILD)
	$(CXX) $(TEST_ASAN_FLAGS) -Isrc tests/test_qwen4_mtp.cpp -o $(BUILD)/test_qwen4_mtp -lpthread
	./$(BUILD)/test_qwen4_mtp

test_vae_qwen21: $(BUILD)/embedded_spv.hpp src/vae_qwen21.hpp tests/test_vae_qwen21.cpp
	$(CXX) $(TEST_ASAN_FLAGS) -I$(BUILD) -Isrc tests/test_vae_qwen21.cpp -o $(BUILD)/test_vae_qwen21 $(LDFLAGS)
	ASAN_OPTIONS=detect_leaks=0 ./$(BUILD)/test_vae_qwen21

test_vision_mmproj: src/vision_encoder.hpp tests/test_vision_mmproj.cpp | $(BUILD)
	$(CXX) $(TEST_ASAN_FLAGS) -Isrc tests/test_vision_mmproj.cpp -o $(BUILD)/test_vision_mmproj -lpthread
	./$(BUILD)/test_vision_mmproj

test_mamba2_nemotron: $(BUILD)/embedded_spv.hpp tests/test_mamba2_nemotron.cpp | $(BUILD)
	$(CXX) $(TEST_ASAN_FLAGS) -I$(BUILD) -Isrc tests/test_mamba2_nemotron.cpp -o $(BUILD)/test_mamba2_nemotron $(LDFLAGS)
	ASAN_OPTIONS=detect_leaks=0 ./$(BUILD)/test_mamba2_nemotron

test_v231_ckpt_cache: $(BUILD)/embedded_spv.hpp tests/test_v231_ckpt_cache.cpp src/gguf_jit.hpp src/engine/kv_vault.hpp src/server/http_server.hpp | $(BUILD)
	$(CXX) $(TEST_ASAN_FLAGS) -I$(BUILD) -Isrc tests/test_v231_ckpt_cache.cpp -o $(BUILD)/test_v231_ckpt_cache $(LDFLAGS)
	./$(BUILD)/test_v231_ckpt_cache

test_disconnect_abort: $(BUILD)/embedded_spv.hpp tests/test_disconnect_abort.cpp src/server/http_server.hpp src/engine/forward_step.inc src/engine/forward_batch.inc | $(BUILD)
	$(CXX) $(TEST_ASAN_FLAGS) -I$(BUILD) -Isrc tests/test_disconnect_abort.cpp -o $(BUILD)/test_disconnect_abort $(LDFLAGS)
	./$(BUILD)/test_disconnect_abort

test_dory2_kernels: $(BUILD)/embedded_spv.hpp tests/test_dory2_kernels.cpp | $(BUILD)
	$(CXX) $(TEST_ASAN_FLAGS) -I$(BUILD) -Isrc tests/test_dory2_kernels.cpp -o $(BUILD)/test_dory2_kernels $(LDFLAGS)
	ASAN_OPTIONS=detect_leaks=0 ./$(BUILD)/test_dory2_kernels

test_dory2_engine: tests/test_dory2_engine.cpp src/model_config.hpp src/gguf_jit.hpp src/lora_jit.hpp src/server/chat_format.hpp | $(BUILD)
	$(CXX) $(TEST_ASAN_FLAGS) -Isrc tests/test_dory2_engine.cpp -o $(BUILD)/test_dory2_engine -lpthread
	./$(BUILD)/test_dory2_engine

test_dory2_steering: tests/test_dory2_steering.cpp src/server/dory2_steering.hpp | $(BUILD)
	$(CXX) $(TEST_ASAN_FLAGS) -Isrc tests/test_dory2_steering.cpp -o $(BUILD)/test_dory2_steering -lpthread
	./$(BUILD)/test_dory2_steering

test_dory2_moe_parity: $(BUILD)/embedded_spv.hpp tests/test_dory2_moe_parity.cpp $(CORE_HDRS) | $(BUILD)
	$(CXX) -O2 -g -std=c++17 $(ARCH_FLAGS) -pthread -Wall -Wextra -Wno-missing-field-initializers -Wno-unused-function -I$(BUILD) -Isrc tests/test_dory2_moe_parity.cpp -o $(BUILD)/test_dory2_moe_parity $(LDFLAGS)

test_dory2_moe_batch: $(BUILD)/embedded_spv.hpp tests/test_dory2_moe_batch.cpp $(CORE_HDRS) | $(BUILD)
	$(CXX) $(TEST_ASAN_FLAGS) -I$(BUILD) -Isrc tests/test_dory2_moe_batch.cpp -o $(BUILD)/test_dory2_moe_batch $(LDFLAGS)
	ASAN_OPTIONS=detect_leaks=0 ./$(BUILD)/test_dory2_moe_batch

test_allgpu_moe_step: $(BUILD)/embedded_spv.hpp tests/test_allgpu_moe_step.cpp $(CORE_HDRS) | $(BUILD)
	$(CXX) $(TEST_ASAN_FLAGS) -I$(BUILD) -Isrc tests/test_allgpu_moe_step.cpp -o $(BUILD)/test_allgpu_moe_step $(LDFLAGS)
	ASAN_OPTIONS=detect_leaks=0 ./$(BUILD)/test_allgpu_moe_step

test_all: test_agent_tools test_nemotron_chat test_utf8_chat_fixes test_lora_api test_qsa_256k test_flux3_dit test_vae_flux2 test_audio_dit test_image_dit test_iq_dequant test_universal_lora test_platform_unlock test_qwen21_dit test_qwen4_mtp test_vae_qwen21 test_vision_mmproj test_mamba2_nemotron test_v231_ckpt_cache test_disconnect_abort test_dory2_kernels test_dory2_engine test_dory2_steering test_dory2_moe_batch test_allgpu_moe_step

clean:
	rm -rf $(BUILD)

.PHONY: all windows verify test_agent_tools test_nemotron_chat test_utf8_chat_fixes test_lora_api test_qsa_256k test_flux3_dit test_vae_flux2 test_audio_dit test_image_dit test_iq_dequant test_universal_lora test_platform_unlock test_qwen21_dit test_qwen4_mtp test_vae_qwen21 test_vision_mmproj test_mamba2_nemotron test_v231_ckpt_cache test_disconnect_abort test_dory2_kernels test_dory2_engine test_dory2_steering test_dory2_moe_parity test_dory2_moe_batch test_allgpu_moe_step test_all clean
