# Benchmarks. Each one is its own program. Build them with the release preset: a debug
# build has sanitizers and no optimization, so its speeds mean nothing.

# SSD bandwidth through the engine's reader (day one, and the I/O path).
add_executable(bench_ssd_read ssd_read.cpp)
target_link_libraries(bench_ssd_read PRIVATE macinfer_engine macinfer_options)

# How much of a file the macOS file cache holds, and dropping it (ADR-015).
add_executable(bench_file_cache file_cache.cpp)
target_link_libraries(bench_file_cache PRIVATE macinfer_engine macinfer_options)

# Cache simulator: replays routing through the real cache policy (milestone 0).
add_executable(bench_cache_hit_rate cache_hit_rate.cpp)
target_link_libraries(bench_cache_hit_rate PRIVATE macinfer_engine macinfer_options)

# CPU time of the cache policy on the engine's path, with a checksum of its choices (ADR-050).
add_executable(bench_cache_policy cache_policy.cpp)
target_link_libraries(bench_cache_policy PRIVATE macinfer_engine macinfer_options)

# Tokenizer encode speed on one thread, with a checksum to compare with other tokenizers.
add_executable(bench_tokenizer tokenizer.cpp)
target_link_libraries(bench_tokenizer PRIVATE macinfer_engine macinfer_options)

# Speed of the CPU matrix-vector products at the gpt-oss-20b shapes (ADR-005, ADR-007).
add_executable(bench_cpu_ops cpu_ops.cpp)
target_link_libraries(bench_cpu_ops PRIVATE macinfer_engine macinfer_options)

# The real read speed of the GPU from RAM, with the calibrate_read kernel (design doc:
# Profiling, "The measured limit"). It needs engine.metallib, so the Metal compiler.
add_executable(bench_calibrate_ram calibrate_ram.cpp)
target_link_libraries(bench_calibrate_ram PRIVATE macinfer_engine macinfer_options)

# These need the Metal kernels. Remove the "#" in front of a block when its file has code.

# Decode speed of the GPU runner, with GPU busy and idle time per token (milestone 4).
add_executable(bench_decode decode.cpp)
target_link_libraries(bench_decode PRIVATE macinfer_engine macinfer_options)

# Decode speed of DeepSeek-V4-Flash on the GPU with streamed experts, next to the
# performance model (milestone 9).
add_executable(bench_v4_decode v4_decode.cpp)
target_link_libraries(bench_v4_decode PRIVATE macinfer_engine macinfer_options)
target_compile_definitions(bench_v4_decode PRIVATE MACINFER_SOURCE_DIR="${PROJECT_SOURCE_DIR}")

# The decode speed of Inkling-2-Mini on the GPU with streamed experts (milestone 10).
add_executable(bench_inkling2_decode inkling2_decode.cpp)
target_link_libraries(bench_inkling2_decode PRIVATE macinfer_engine macinfer_options)
target_compile_definitions(bench_inkling2_decode PRIVATE MACINFER_SOURCE_DIR="${PROJECT_SOURCE_DIR}")

add_executable(bench_qwen4_decode qwen4_decode.cpp)
target_link_libraries(bench_qwen4_decode PRIVATE macinfer_engine macinfer_options)
target_compile_definitions(bench_qwen4_decode PRIVATE MACINFER_SOURCE_DIR="${PROJECT_SOURCE_DIR}")

# DeepSeek-V4-Flash's replies to a quality test with right and wrong answers (ADR-059).
add_executable(bench_v4_quality v4_quality.cpp)
target_link_libraries(bench_v4_quality PRIVATE macinfer_engine macinfer_options)
target_compile_definitions(bench_v4_quality PRIVATE MACINFER_SOURCE_DIR="${PROJECT_SOURCE_DIR}")

# How often the DSpark drafter of DeepSeek-V4-Flash guesses the next tokens (ADR-063).
add_executable(bench_v4_dspark v4_dspark.cpp)
target_link_libraries(bench_v4_dspark PRIVATE macinfer_engine macinfer_options)
target_compile_definitions(bench_v4_dspark PRIVATE MACINFER_SOURCE_DIR="${PROJECT_SOURCE_DIR}")

# Read speed of the matrix-vector kernels at the gpt-oss-20b shapes (milestone 4)
# and the DeepSeek-V4-Flash shapes (milestone 9).
add_executable(bench_matvec matvec.cpp)
target_link_libraries(bench_matvec PRIVATE macinfer_engine macinfer_options)

# Speed of the prefill matmuls on TensorOps at the gpt-oss-20b shapes (milestone 7).
add_executable(bench_matmul matmul.cpp)
target_link_libraries(bench_matmul PRIVATE macinfer_engine macinfer_options)

# Prompt speed of the GPU runner, and the exit of milestone 7: MXFP4 prompt passes against
# the dequantize-to-fp16 baseline.
add_executable(bench_prefill prefill.cpp)
target_link_libraries(bench_prefill PRIVATE macinfer_engine macinfer_options)

# An app that keeps using its memory, as a video call does: the busy-Mac case of the
# shrinking expert cache (ADR-056).
add_executable(bench_memory_load memory_load.cpp)
target_link_libraries(bench_memory_load PRIVATE macinfer_engine macinfer_options)
