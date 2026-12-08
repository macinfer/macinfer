# ADR-097: Specialize Metal kernels with function constants

Date: 2026-12-08
Status: Accepted

## Context

MacInfer ships one Metal library (`engine.metallib`) for all five model families and their unit tests. Model dimensions, FP8 scale block sizes, convolution tap counts, and feature flags stay fixed for the life of a loaded model. Each GPU kernel previously read those values from runtime parameter buffers.

Reading fixed dimensions at runtime carries two costs on Apple silicon GPUs:

1. Scalar replacement of thread-local arrays fails when loop bounds are runtime values. Thread-local arrays in Qwen 4 DeltaNet (`held[32]`), GLM-5.3-Flash KDA (`held[32]`) and DSA (`q[16]`, `acc[16]`), DeepSeek-V4 prompt attention (`o[2][16]`), and GPT-OSS attention (`qv[4]`, `acc[4]`) stay in slower storage instead of scalar registers.
2. Runtime integer division and modulo stay inside inner loops. Apple GPUs lack a single-cycle 32-bit unsigned integer divide instruction. Dividing by a runtime FP8 scale block width (`q / quads_per_block`) or taking a runtime ring modulo (`position % ring`) adds instructions on every iteration.

Metal function constants (compile-time specialization values set when Metal builds a pipeline) remove both costs. Measurements ran on Apple M5 Pro (20 GPU cores, 24 GB unified RAM, macOS 27.2.1, Xcode 27.3) with `qwen4-35b-a3b-fp8`. Binding Qwen 4 dimensions as function constants cut 1,024-token prompt-pass GPU layer time from 0.90 s to 0.45 s (2.00x faster). In interleaved steady-state decode (`Qwen4RealGpu`, 56 tokens, 95.74% expert hit rate), GPU busy time dropped from 24.75 ms to 23.83 ms per token (-3.8%). Decode speed rose from 15.27 to 15.99 tokens/s (+4.7%), and all 64 greedy token IDs matched bit-for-bit.

## Decision

1. Extend `metal::PipelineCache` with typed `FunctionConstant` values (`uint32_t`, `int32_t`, and `bool`). Add a `get(function_name, constants)` overload backed by `MTL4::SpecializedFunctionDescriptor` and `MTL::FunctionConstantValues`.
2. Wrap `MTL4::LibraryFunctionDescriptor` in `MTL4::SpecializedFunctionDescriptor` inside every `PipelineCache::get` call. Pass an empty `MTL::FunctionConstantValues` when a caller passes no constants. Metal requires this descriptor for any kernel that declares `[[function_constant(N)]]`, even when tests invoke the kernel unspecialized.
3. Cache specialized pipelines by `(function_name, constants)` with a transparent `CacheKeyView` so lookups do zero heap allocations on cache hits.
4. Reserve non-overlapping function-constant index ranges inside `engine.metallib`:
   - Qwen 4: 100 to 139
   - GLM-5.3-Flash: 150 to 189
   - DeepSeek-V4: 200 to 239
   - Inkling-2: 250 to 289
   - GPT-OSS: 300 to 339
5. Guard every function constant in Metal source with `is_function_constant_defined(name)` and fall back to the runtime parameter struct when undefined. Existing unspecialized kernel tests keep working without change.
6. Keep `p.ratio` and `p.pick` runtime in `qwen4_sparse_attention_pass`. Bind `window` in `attention` only when `window == 0` or `window >= 8`. When compile-time bounds prove a softmax loop runs at most once per SIMD group, Metal fast-math folds `-INFINITY` in the online softmax rescale into NaN.

## Alternatives Considered

1. Hardcode model dimensions as `constexpr` macros in the Metal headers. Rejected because unit tests run small fixtures with non-standard dimensions, and future checkpoints in the same family can change dimensions.
2. Compile Metal source strings at runtime with preprocessor `#define` flags. Rejected because MacInfer ships a precompiled `engine.metallib` and does not require a runtime Metal source compiler or shipping `.metal` files with binaries.
3. Keep all dimensions runtime. Rejected because `qwen4-35b-a3b-fp8` measurements showed a 2.00x GPU layer speedup on prompt passes and a 3.8% GPU busy drop on decode with zero accuracy loss.

## Consequences

1. Pipeline compilation now happens per unique `(kernel, constants)` pair on first use. Each model family creates a small fixed number of specialized variants, so load latency changes by a few milliseconds.
2. Any new kernel that uses `[[function_constant(N)]]` works automatically with both specialized runners and unspecialized unit tests because `PipelineCache::get` always uses `MTL4::SpecializedFunctionDescriptor`.
3. Every family keeps its own index range in `params.h` or its family parameter header. Adding constants for one family cannot collide with another family inside `engine.metallib`.
