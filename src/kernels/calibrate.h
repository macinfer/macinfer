// The calibration kernel: the real read speed of the GPU from RAM.
// Design doc: Profiling, "The measured limit". bench/calibrate_ram.cpp runs it.
// engine.metal includes this file.
#pragma once

#include <metal_stdlib>

// Reads `count` 16-byte words once and adds them up. The sum keeps the compiler from
// dropping the reads, and the host compares it with the CPU's sum, so a run that skips or
// repeats data cannot pass as fast. uint addition wraps at 2^32 on both sides, so the
// check is exact.
//
// Each thread starts at its grid index and steps by the size of the grid. At each step the
// 32 threads of a SIMD group read 512 neighboring bytes, which the memory system serves as
// a few wide requests. Many threads keep many requests in flight, and that is what reaches
// the bandwidth limit: one thread alone waits about a microsecond for each read.
//
// Each SIMD group writes one partial sum, at partial[threadgroup * simdgroups + simdgroup].
kernel void calibrate_read(device const uint4* data [[buffer(0)]],
                           device uint* partial [[buffer(1)]],
                           constant uint& count [[buffer(2)]],
                           uint index [[thread_position_in_grid]],
                           uint grid [[threads_per_grid]],
                           uint group [[threadgroup_position_in_grid]],
                           uint simdgroup [[simdgroup_index_in_threadgroup]],
                           uint simdgroups [[simdgroups_per_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
    uint4 sum = uint4(0);
    for (uint i = index; i < count; i += grid) {
        sum += data[i];
    }
    const uint total = metal::simd_sum(sum.x + sum.y + sum.z + sum.w);
    if (lane == 0) {
        partial[group * simdgroups + simdgroup] = total;
    }
}
