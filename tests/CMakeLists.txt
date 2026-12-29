# All tests build into one program, macinfer_tests. ctest finds each TEST() in it.
# Add new test files to this list, in the folder of the code they test.
add_executable(macinfer_tests
  smoke_test.cpp
  core/file_io_test.cpp
  core/safetensors_test.cpp
  core/quant_test.cpp
  core/trace_test.cpp
  core/chip_specs_test.cpp
  core/memory_stats_test.cpp
  core/metallib_path_test.cpp
  core/system_info_test.cpp
  cpu/ops_test.cpp
  metal/metal_test.cpp
  kernels/calibrate_test.cpp
  kernels/matvec_test.cpp
  kernels/elementwise_test.cpp
  kernels/attention_test.cpp
  kernels/router_test.cpp
  kernels/matmul_test.cpp
  kernels/expert_block_test.cpp
  kernels/v4_linear_test.cpp
  kernels/v4_ops_test.cpp
  kernels/v4_attention_test.cpp
  kernels/v4_matmul_test.cpp
  kernels/v4_prompt_test.cpp
  kernels/inkling2_prompt_test.cpp
  kernels/inkling2_attention_test.cpp
  kernels/qwen4_layer_gpu_test.cpp
  kernels/qwen4_kernels_test.cpp
  kernels/qwen4_prompt_test.cpp
  tokenizer/tokenizer_test.cpp
  tokenizer/bpe_test.cpp
  tokenizer/hash_tables_test.cpp
  tokenizer/stream_decoder_test.cpp
  tokenizer/harmony_parser_test.cpp
  tokenizer/deepseek_tokenizer_test.cpp
  tokenizer/inkling2_tokenizer_test.cpp
  tokenizer/qwen4_tokenizer_test.cpp
  tokenizer/qwen4_parser_test.cpp
  tokenizer/glm5_next_chat_test.cpp
  tokenizer/gemma4_tokenizer_test.cpp
  tokenizer/tekken_test.cpp
  tokenizer/mistral5_chat_test.cpp
  tokenizer/python_json_test.cpp
  server/anthropic_test.cpp
  server/catalog_test.cpp
  server/http_client.cpp
  server/chat_completions_test.cpp
  server/control_test.cpp
  server/deepseek_v4_server_test.cpp
  server/deepseek_v4_request_test.cpp
  server/inkling2_server_test.cpp
  server/inkling2_chat_completions_test.cpp
  server/qwen4_server_test.cpp
  server/qwen4_control_test.cpp
  server/qwen4_chat_completions_test.cpp
  server/glm5_next_format_test.cpp
  server/gemma4_format_test.cpp
  server/mistral5_format_test.cpp
  server/responses_test.cpp
  server/inkling2_responses_test.cpp
  hub/fake_hub.cpp
  hub/hub_test.cpp
  hub/model_store_test.cpp
  hub/pull_test.cpp
  sampler/sampler_test.cpp
  generate/generate_test.cpp
  generate/session_test.cpp
  generate/conversation_test.cpp
  generate/inkling2_conversation_test.cpp
  generate/qwen4_conversation_test.cpp
  generate/glm5_next_conversation_test.cpp
  generate/mistral5_conversation_test.cpp
  generate/greedy_gate_test.cpp
  generate/prefix_state_test.cpp
  generate/state_slots_test.cpp
  profile/profile_test.cpp
  profile/bench_test.cpp
  experts/repack_test.cpp
  experts/reader_test.cpp
  experts/cache_policy_test.cpp
  experts/expert_store_test.cpp
  experts/memory_watch_test.cpp
  experts/cache_watch_test.cpp
  experts/routing_trace_test.cpp
  experts/cache_simulator_test.cpp
  experts/token_groups_test.cpp
  model/gpt_oss_config_test.cpp
  model/weights_test.cpp
  model/rope_test.cpp
  model/kv_cache_test.cpp
  model/plan_test.cpp
  model/runner_test.cpp
  model/cpu_runner_test.cpp
  model/gpu_runner_test.cpp
  model/gpu_streaming_test.cpp
  model/gpt_oss_layer_test.cpp
  model/family_test.cpp
  model/deepseek_v4_config_test.cpp
  model/deepseek_v4_quant_test.cpp
  model/deepseek_v4_rope_test.cpp
  model/deepseek_v4_hc_test.cpp
  model/deepseek_v4_linear_test.cpp
  model/deepseek_v4_attention_test.cpp
  model/deepseek_v4_layer_test.cpp
  model/deepseek_v4_model_test.cpp
  model/deepseek_v4_dspark_test.cpp
  model/deepseek_v4_repack_test.cpp
  model/deepseek_v4_gpu_test.cpp
  model/deepseek_v4_real_layer_test.cpp
  model/deepseek_v4_real_model_test.cpp
  model/deepseek_v4_real_gpu_test.cpp
  model/inkling2_config_test.cpp
  model/inkling2_quant_test.cpp
  model/inkling2_layer_test.cpp
  model/inkling2_model_test.cpp
  model/inkling2_repack_test.cpp
  model/inkling2_gpu_test.cpp
  model/inkling2_real_layer_test.cpp
  model/inkling2_real_gpu_test.cpp
  model/qwen4_config_test.cpp
  model/qwen4_linear_test.cpp
  model/qwen4_layer_test.cpp
  model/qwen4_model_test.cpp
  model/qwen4_repack_test.cpp
  model/qwen4_gpu_test.cpp
  model/qwen4_real_gpu_test.cpp
  model/qwen4_real_model_test.cpp
  model/qwen4_real_layer_test.cpp
  model/qwen4_runner_test.cpp
  model/glm5_next_config_test.cpp
  model/glm5_next_linear_test.cpp
  model/glm5_next_layer_test.cpp
  model/glm5_next_model_test.cpp
  model/glm5_next_repack_test.cpp
  model/glm5_next_gpu_test.cpp
  model/glm5_next_real_layer_test.cpp
  model/gemma4_config_test.cpp
  model/gemma4_layer_test.cpp
  model/gemma4_model_test.cpp
  model/gemma4_repack_test.cpp
  model/gemma4_gpu_test.cpp
  model/gemma4_real_layer_test.cpp
  model/mistral5_config_test.cpp
  model/mistral5_linear_test.cpp
  model/mistral5_model_test.cpp
  model/mistral5_repack_test.cpp
  model/mistral5_gpu_test.cpp
  end_to_end/gpt_oss_greedy_test.cpp
  end_to_end/deepseek_v4_chat_test.cpp
  end_to_end/inkling2_chat_test.cpp
)

target_include_directories(macinfer_tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")

# Tests find tests/fixtures/, tests/data/ and models/ through the source folder.
target_compile_definitions(macinfer_tests PRIVATE MACINFER_SOURCE_DIR="${CMAKE_SOURCE_DIR}")

target_link_libraries(macinfer_tests
  PRIVATE macinfer_engine macinfer_options GTest::gtest_main GTest::gmock)

# The program tests start the macinfer-repack binary. They exist only when tools/ builds.
if(TARGET macinfer-repack)
  target_sources(macinfer_tests PRIVATE tools/repack_tool_test.cpp)
  target_compile_definitions(macinfer_tests
    PRIVATE MACINFER_REPACK_PATH="$<TARGET_FILE:macinfer-repack>")
  add_dependencies(macinfer_tests macinfer-repack)
endif()

# The tests of `macinfer models`, `bench`, `rm`, `info`, `tokenize`, `generate` and the help
# start the macinfer program.
if(TARGET macinfer)
  target_sources(macinfer_tests PRIVATE cli/models_command_test.cpp cli/bench_command_test.cpp
                                        cli/rm_command_test.cpp cli/info_command_test.cpp
                                        cli/help_command_test.cpp cli/tokenize_command_test.cpp
                                        cli/generate_command_test.cpp cli/interactive_test.cpp)
  target_compile_definitions(macinfer_tests PRIVATE MACINFER_CLI_PATH="$<TARGET_FILE:macinfer>")
  add_dependencies(macinfer_tests macinfer)
endif()

# The tests of `macinfer pull` start macinfer, which starts macinfer-repack for the repack.
if(TARGET macinfer AND TARGET macinfer-repack)
  target_sources(macinfer_tests PRIVATE cli/pull_command_test.cpp)
endif()

include(GoogleTest)
# PRE_TEST: ctest lists the tests when it runs, not when the program builds.
gtest_discover_tests(macinfer_tests DISCOVERY_MODE PRE_TEST)
