# ADR-019: How the host binds and orders kernel dispatches

Date: 2026-11-20
Status: Accepted

## Context

Milestone 3 needs about ten kernels: the matrix-vector products, the RMS norm, RoPE, attention, the router, SwiGLU and the residual add. The GPU runner encodes hundreds of their dispatches per token. Metal 4 changes three things that the host code must handle for every one of them:

- Buffers bind through an `MTL4ArgumentTable`: slot i holds the GPU address of `[[buffer(i)]]`.
- There is no `setBytes`, so small parameters, such as row counts and flags, must live in a buffer.
- The dispatches of one encoder can run at the same time. A dispatch that reads what an earlier one wrote needs a barrier.

The first two kernel families, the calibration kernel and the matrix-vector products, set the pattern. A test with two dependent products in one encoder checks it.

## Decision

1. One argument table serves every dispatch of an encoder. `metal::dispatch` writes the dispatch's addresses into slots 0, 1, ... and then dispatches. The encoder copies the table's bindings at each dispatch, so the next dispatch can change them.
2. Each kernel takes its parameters as one struct, bound like a buffer. `metal::ParamArena` copies the struct into a shared buffer at a 16-byte aligned place and returns its GPU address. When the GPU is done with every command buffer that read the arena, the runner can reset it.
3. `src/kernels/params.h` defines every parameter struct once. The Metal kernels and the C++ host both include it, so the two compilers lay out the same fields. It uses only 32-bit and 64-bit integer fields, with no padding between them.
4. `metal::barrier` orders dependent dispatches: from the dispatch stage to the dispatch stage of the same encoder, with device visibility. The runner puts one between steps that depend on each other, and none between independent steps such as q, k and v.
5. A kernel that reads from many allocations, such as the expert slots, gets their GPU addresses in a table in a buffer. The expert pool can span several Metal buffers, so one base address with offsets does not work. `params.h` declares such a field with `MACINFER_DEVICE_POINTER`: a device pointer in Metal, a `u64` address in C++. The allocations must be in a residency set of the queue.
6. Kernel tests use `tests/kernels/gpu_fixture.hpp`. They load `engine.metallib`, run the kernel on random data, and compare it with the CPU reference in `cpu/ops`. The GPU adds in another order, so each row gets a tolerance: 10^-5 of the sum of the absolute values of its terms. Without `engine.metallib` the kernel tests are skipped.

## Alternatives Considered

- A new argument table per dispatch. It costs an allocation per dispatch, hundreds per token, and gives nothing that the copy at each dispatch does not give.
- Parameters as function constants, compiled into each pipeline. Row counts change between products, so each shape needs its own pipeline. That suits a fast kernel for one fixed shape, a milestone 4 question, not the simple kernels.
- One encoder per step instead of barriers. Metal 4 orders encoders only with barriers or fences as well, and each encoder costs more than a barrier.
- Compare the kernels with stored NumPy results, as `tests/README.md` planned. The CPU reference already matches transformers on the whole model (ADR-014), and it computes the expected values for any shape in the test itself.

## Consequences

- A new kernel adds its parameter struct to `params.h`, its code to a header in `src/kernels/`, and a test with the GPU fixture.
- The argument table holds 16 slots, so a kernel can take at most 16 buffers, its parameters included.
- The GPU runner needs one parameter arena per command buffer in flight, or it must wait before each reset.
- `tests/README.md` names the CPU reference for the kernel level, not NumPy fixtures.
