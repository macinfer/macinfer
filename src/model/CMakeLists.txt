# Model code: the fixed-weight loader, and one folder per model family.
target_sources(macinfer_engine PRIVATE
  family.cpp
  weights.cpp
  kv_cache.cpp
  tensor_store.cpp

  # gpt-oss-20b, the development model (milestones 2 and 3).
  gpt_oss/config.cpp
  gpt_oss/weights.cpp
  gpt_oss/rope.cpp
  gpt_oss/plan.cpp
  gpt_oss/loaded_model.cpp
  gpt_oss/runner.cpp
  gpt_oss/cpu_runner.cpp
  gpt_oss/gpu_runner.cpp
  gpt_oss/gpu_runner_prefill.cpp

  # DeepSeek-V4-Flash from its 0731 checkpoint (milestones 8 and 9, ADR-037, ADR-042).
  deepseek_v4/config.cpp
  deepseek_v4/quant.cpp
  deepseek_v4/rope.cpp
  deepseek_v4/hyper_connections.cpp
  deepseek_v4/linear.cpp
  deepseek_v4/norm.cpp
  deepseek_v4/compressor.cpp
  deepseek_v4/indexer.cpp
  deepseek_v4/attention.cpp
  deepseek_v4/moe.cpp
  deepseek_v4/layer.cpp
  deepseek_v4/weights.cpp
  deepseek_v4/model.cpp
  deepseek_v4/dspark.cpp
  deepseek_v4/gpu_runner.cpp
  deepseek_v4/gpu_runner_prompt.cpp
  deepseek_v4/runner.cpp

  # Inkling-2-Mini (milestone 10, ADR-037, ADR-066).
  inkling2/config.cpp
  inkling2/linear.cpp
  inkling2/ops.cpp
  inkling2/attention.cpp
  inkling2/moe.cpp
  inkling2/layer.cpp
  inkling2/weights.cpp
  inkling2/model.cpp
  inkling2/gpu_runner.cpp
  inkling2/gpu_runner_prompt.cpp
  inkling2/runner.cpp

  # Qwen 4 (milestone 11).
  qwen4/config.cpp
  qwen4/linear.cpp
  qwen4/ops.cpp
  qwen4/residual.cpp
  qwen4/deltanet.cpp
  qwen4/attention.cpp
  qwen4/moe.cpp
  qwen4/ple.cpp
  qwen4/layer.cpp
  qwen4/weights.cpp
  qwen4/model.cpp
  qwen4/gpu_runner.cpp
  qwen4/runner.cpp

  # GLM-5.3-Flash (`glm5_next`, issue #26 stage 2 CPU reference).
  glm5_next/config.cpp
  glm5_next/linear.cpp
  glm5_next/ops.cpp
  glm5_next/hyper_connections.cpp
  glm5_next/kda.cpp
  glm5_next/dsa.cpp
  glm5_next/moe.cpp
  glm5_next/layer.cpp
  glm5_next/weights.cpp
  glm5_next/model.cpp
  glm5_next/gpu_runner.cpp
  glm5_next/runner.cpp

  # Gemma 4 26B-A4B (ADR-099 to ADR-102).
  gemma4/config.cpp
  gemma4/linear.cpp
  gemma4/ops.cpp
  gemma4/attention.cpp
  gemma4/moe.cpp
  gemma4/layer.cpp
  gemma4/weights.cpp
  gemma4/model.cpp
  gemma4/gpu_runner.cpp
  gemma4/runner.cpp

  # Mistral 5 NemoChonk (Nano 95B-A7B and Flash 422B-A24B).
  mistral5/config.cpp
  mistral5/linear.cpp
  mistral5/ops.cpp
  mistral5/gdp.cpp
  mistral5/dsa.cpp
  mistral5/moe.cpp
  mistral5/layer.cpp
  mistral5/weights.cpp
  mistral5/model.cpp
  mistral5/gpu_runner.cpp
  mistral5/runner.cpp
)

# The DeepSeek-V4 CPU reference multiplies float32 matrices with Accelerate's sgemm.
target_link_libraries(macinfer_engine PRIVATE "-framework Accelerate")
