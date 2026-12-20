// SPDX-License-Identifier: MIT
// Adapted from llama.cpp 80ca635e and the chonk.cpp v1.2.1 patch stack.
// Copyright (c) 2023-2026 The ggml authors
// Copyright (c) 2026 V3sr
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

#ifdef __CUDACC__
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#endif

namespace chonk {
// gated delta product (ggml_gated_delta_product): NemoChonk GDP with R Householder updates per token on a
// rectangular [S_k = 128, S_v] state, without the R-fold token expansion and the S_v -> S_k padding.
//
// grid (H, n_seqs, S_v / gdp_warps), block (32, gdp_warps): warp w owns value column gdp_warps*blockIdx.z + w,
// lane l holds the four state values of rows l + 32*j of that column. Every dot product is a lane-local partial
// sum followed by a 5-stage shfl_xor all-reduce. No shared memory, no CTA barrier, no atomics. The state is read
// once at entry and written once at exit (coalesced 128 B rows of S_k).
constexpr int gdp_warps         = 4;
constexpr int gdp_s_k           = 128;
constexpr int gdp_rows_per_lane = gdp_s_k / 32;
// strides in elements; v keeps the update stride sv2 and the token stride sv3 separate
struct gdp_cuda_args {
    int64_t sq1, sq2, sq3;
    int64_t sk1, sk2, sk3;
    int64_t sv1, sv2, sv3;
    int64_t sg1, sg2, sg3;
    int64_t sb1, sb2, sb3;
    int64_t ss1, ss2, ss3;
    int     H;
    int     S_v;
    int     n_tokens;
    int     n_slots;
    float   scale;
};

#ifdef __CUDACC__
static __device__ __forceinline__ float gdp_to_f32(const float x) {
    return x;
}

static __device__ __forceinline__ float gdp_to_f32(const nv_bfloat16 x) {
    return __bfloat162float(x);
}

static __device__ __forceinline__ float gdp_warp_sum(float x) {
#pragma unroll
    for (int offset = 32/2; offset > 0; offset >>= 1) {
        x += __shfl_xor_sync(0xffffffff, x, offset, 32);
    }
    return x;
}

template <typename T, int R>
__global__ void __launch_bounds__(32*gdp_warps)
gated_delta_product_cuda(const T * __restrict__ q, const T * __restrict__ k, const T * __restrict__ v,
        const float * __restrict__ g, const float * __restrict__ beta, const float * __restrict__ state_in,
        float * __restrict__ dst, float * __restrict__ state_out, const gdp_cuda_args a) {
    const int h    = blockIdx.x;
    const int b    = blockIdx.y;
    const int col  = blockIdx.z*gdp_warps + threadIdx.y;
    const int lane = threadIdx.x;

    if (col >= a.S_v) {
        return;
    }

    const float * s_in = state_in + b*a.ss3 + h*a.ss2 + col*a.ss1;
    float s[gdp_rows_per_lane];
#pragma unroll
    for (int j = 0; j < gdp_rows_per_lane; ++j) {
        s[j] = s_in[lane + 32*j];
    }

    const T *     q_h = q    + b*a.sq3 + h*a.sq1;
    const T *     k_h = k    + b*a.sk3 + h*a.sk1;
    const T *     v_h = v    + (int64_t) b*a.n_tokens*a.sv3 + h*a.sv1 + col;
    const float * g_h = g    + b*a.sg3 + h*a.sg1;
    const float * b_h = beta + b*a.sb3 + h*a.sb1;
    float *       o_h = dst  + ((int64_t) b*a.n_tokens*a.H + h)*a.S_v + col;

    for (int t = 0; t < a.n_tokens; ++t) {
        // one decay per real token, before update 0
        const float decay = __shfl_sync(0xffffffff, lane == 0 ? expf(g_h[t*a.sg2]) : 0.0f, 0, 32);
#pragma unroll
        for (int j = 0; j < gdp_rows_per_lane; ++j) {
            s[j] *= decay;
        }

#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int64_t i   = (int64_t) R*t + r;
            const T *     k_i = k_h + i*a.sk2;

            float kr[gdp_rows_per_lane];
            float dot = 0.0f;
#pragma unroll
            for (int j = 0; j < gdp_rows_per_lane; ++j) {
                kr[j] = gdp_to_f32(k_i[lane + 32*j]);
                dot   = fmaf(s[j], kr[j], dot);
            }
            dot = gdp_warp_sum(dot);

            float vb[2] = { 0.0f, 0.0f };
            if (lane == 0) {
                vb[0] = gdp_to_f32(v_h[t*a.sv3 + r*a.sv2]);
                vb[1] = b_h[i*a.sb2];
            }
            const float v_val = __shfl_sync(0xffffffff, vb[0], 0, 32);
            const float b_val = __shfl_sync(0xffffffff, vb[1], 0, 32);

            // e = beta*(v - S^T k), S += k e^T
            const float e = b_val*(v_val - dot);
#pragma unroll
            for (int j = 0; j < gdp_rows_per_lane; ++j) {
                s[j] = fmaf(kr[j], e, s[j]);
            }
        }

        // one read per real token, after update R - 1
        const T * q_t = q_h + t*a.sq2;
        float dot = 0.0f;
#pragma unroll
        for (int j = 0; j < gdp_rows_per_lane; ++j) {
            dot = fmaf(s[j], gdp_to_f32(q_t[lane + 32*j]), dot);
        }
        dot = gdp_warp_sum(dot);
        if (lane == 0) {
            o_h[(int64_t) t*a.H*a.S_v] = dot*a.scale;
        }

        // One snapshot per real token, after all R updates. Slot 0 is the final state.
        const int slot = a.n_tokens - 1 - t;
        if (slot < a.n_slots) {
            const int64_t seq = (int64_t) slot*gridDim.y + b;
            float * s_out = state_out + ((seq*a.H + h)*a.S_v + col)*gdp_s_k;
#pragma unroll
            for (int j = 0; j < gdp_rows_per_lane; ++j) {
                s_out[lane + 32*j] = s[j];
            }
        }
    }
}

static __global__ void target_greedy_argmax(
        const float * __restrict__ x, int32_t * __restrict__ dst,
        const int32_t ncols, const int64_t s00, const int64_t s01) {
    const int64_t row = blockIdx.x;

    float maxval = -INFINITY;
    int   argmax = -1;
    const float * rowx = x + row * s01;

    for (int32_t col = threadIdx.x; col < ncols; col += blockDim.x) {
        // CPU greedy starts at column zero. A leading NaN therefore wins.
        const float xcol = rowx[col * s00];
        const float val = col == 0 && isnan(xcol) ? INFINITY : xcol;
        if (val > maxval || (argmax < 0 && val == maxval)) {
            maxval = val;
            argmax = col;
        }
    }

#pragma unroll
    for (int offset = 32/2; offset > 0; offset >>= 1) {
        const float val = __shfl_xor_sync(0xffffffffu, maxval, offset, 32);
        const int   col = __shfl_xor_sync(0xffffffffu, argmax, offset, 32);
        if (val > maxval || (val == maxval && col >= 0 && (argmax < 0 || col < argmax))) {
            maxval = val;
            argmax = col;
        }
    }

    const int n_warps = blockDim.x / 32;
    const int lane_id = threadIdx.x % 32;
    const int warp_id = threadIdx.x / 32;
    if (n_warps > 1) {
        constexpr int    max_warps = 1024 / 32;
        __shared__ float shared_maxval[max_warps];
        __shared__ int   shared_argmax[max_warps];
        if (lane_id == 0) {
            shared_maxval[warp_id] = maxval;
            shared_argmax[warp_id] = argmax;
        }

        __syncthreads();

        if (warp_id == 0) {
            if (lane_id < n_warps) {
                maxval = shared_maxval[lane_id];
                argmax = shared_argmax[lane_id];
            }
#pragma unroll
            for (int offset = 32/2; offset > 0; offset >>= 1) {
                const float val = __shfl_xor_sync(0xffffffffu, maxval, offset, 32);
                const int   col = __shfl_xor_sync(0xffffffffu, argmax, offset, 32);
                if (val > maxval || (val == maxval && col >= 0 && (argmax < 0 || col < argmax))) {
                    maxval = val;
                    argmax = col;
                }
            }
        }
    }

    if (warp_id == 0 && lane_id == 0) {
        dst[row] = argmax;
    }
}

#endif

// Contiguous strides for [128,H,T,B], [128,H,3T,B], [V,H,3,T*B],
// [1,H,T,B], [1,H,3T,B] and [128,V,H,B], respectively.
inline gdp_cuda_args compact_args(int heads, int columns, int tokens, int slots) {
    if (heads <= 0 || heads > 65535 || columns <= 0 || columns%gdp_warps ||
            columns/gdp_warps > 65535 || tokens < 1 || slots < 1 || slots > tokens) {
        throw std::invalid_argument("unsupported GDP3 dimensions");
    }
    const int64_t keys = int64_t(heads)*gdp_s_k;
    const int64_t values = int64_t(heads)*columns;
    if (values > INT64_MAX/gdp_s_k/slots || values > INT64_MAX/3/tokens) {
        throw std::overflow_error("GDP3 layout exceeds addressable storage");
    }
    const int64_t gates = heads;
    return {gdp_s_k, keys, keys*tokens,
            gdp_s_k, keys, keys*3*tokens,
            columns, values, values*3,
            1, gates, gates*tokens,
            1, gates, gates*3*tokens,
            gdp_s_k, int64_t(gdp_s_k)*columns, keys*columns,
            heads, columns, tokens, slots, 1.0f/std::sqrt(float(gdp_s_k))};
}

// Output and snapshots are adjacent in the public op. Slot zero stores the
// final state and slot d the state before the last d speculative tokens.
// This helper also validates row arithmetic before launching a CUDA grid.
struct gdp_layout {
    int sequences;
    int slots;
    size_t output_values;
    size_t state_values;
    size_t total_values;

    gdp_layout(const gdp_cuda_args & a, int batch) : sequences(batch), slots(a.n_slots) {
        if (batch <= 0 || batch > 65535 || a.H <= 0 || a.S_v <= 0 || a.n_tokens < 1 ||
                slots < 1 || slots > a.n_tokens) {
            throw std::invalid_argument("invalid GDP3 batch");
        }
        const size_t rows = size_t(batch)*a.H;
        const size_t steps = size_t(a.n_tokens) + size_t(slots)*gdp_s_k;
        if (rows > SIZE_MAX/sizeof(float)/steps/size_t(a.S_v) ||
                rows > SIZE_MAX/sizeof(float)/3/gdp_s_k/size_t(a.n_tokens) ||
                rows > SIZE_MAX/sizeof(float)/3/size_t(a.S_v)/size_t(a.n_tokens)) {
            throw std::overflow_error("GDP3 batch exceeds addressable storage");
        }
        output_values = rows*a.S_v*a.n_tokens;
        state_values = rows*a.S_v*gdp_s_k;
        total_values = output_values + state_values*slots;
    }

    size_t snapshot(int rejected, int sequence) const {
        if (rejected < 0 || rejected >= slots || sequence < 0 || sequence >= sequences) {
            throw std::out_of_range("unavailable GDP3 snapshot");
        }
        return output_values + size_t(rejected)*state_values + size_t(sequence)*(state_values/sequences);
    }

    // Standalone adapter for callers maintaining the active state in slot 0.
    // The public GDP op produces snapshots, it does not invert delta updates.
    void restore(float * buffer, int sequence, int rejected) const {
        const size_t src = snapshot(rejected, sequence);
        if (rejected) {
            std::copy_n(buffer + src, state_values/sequences, buffer + snapshot(0, sequence));
        }
    }
};

// Model the CUDA arithmetic in lane order, including the XOR reduction tree.
// Only the lower half is needed at each stage to compute lane zero.
inline float warp_dot(const float * state, const float * row) {
    float sums[32] = {};
    for (int j = 0; j < gdp_rows_per_lane; ++j) {
        for (int lane = 0; lane < 32; ++lane) {
            const int i = j*32 + lane;
            sums[lane] = std::fma(state[i], row[i], sums[lane]);
        }
    }
    for (int offset = 16; offset; offset /= 2) {
        for (int lane = 0; lane < offset; ++lane) {
            sums[lane] += sums[lane + offset];
        }
    }
    return sums[0];
}

inline void gdp3_host(const float * q, const float * k, const float * v, const float * gate,
                      const float * beta, const float * input, float * dst,
                      const gdp_cuda_args & a, int sequences) {
    const gdp_layout layout(a, sequences);
    for (int b = 0; b < sequences; ++b) {
        for (int h = 0; h < a.H; ++h) {
            for (int col = 0; col < a.S_v; ++col) {
                float state[gdp_s_k];
                std::copy_n(input + b*a.ss3 + h*a.ss2 + col*a.ss1, gdp_s_k, state);
                for (int t = 0; t < a.n_tokens; ++t) {
                    const float decay = std::exp(gate[b*a.sg3 + t*a.sg2 + h*a.sg1]);
                    for (float & x : state) {
                        x *= decay;
                    }
                    for (int r = 0; r < 3; ++r) {
                        const int64_t i = int64_t(t)*3 + r;
                        const float * key = k + b*a.sk3 + i*a.sk2 + h*a.sk1;
                        const float value = v[(int64_t(b)*a.n_tokens + t)*a.sv3 + r*a.sv2 + h*a.sv1 + col];
                        const float weight = beta[b*a.sb3 + i*a.sb2 + h*a.sb1];
                        const float delta = weight*(value - warp_dot(state, key));
                        for (int j = 0; j < gdp_s_k; ++j) {
                            state[j] = std::fma(key[j], delta, state[j]);
                        }
                    }
                    const float * query = q + b*a.sq3 + t*a.sq2 + h*a.sq1;
                    const size_t row = (size_t(b)*a.n_tokens + t)*a.H + h;
                    dst[row*a.S_v + col] = warp_dot(state, query)*a.scale;
                    const int slot = a.n_tokens - 1 - t;
                    if (slot < a.n_slots) {
                        const size_t offset = (size_t(h)*a.S_v + col)*gdp_s_k;
                        std::copy_n(state, gdp_s_k, dst + layout.snapshot(slot, b) + offset);
                    }
                }
            }
        }
    }
}

inline int argmax_threads(int columns) {
    if (columns <= 0 || columns > INT32_MAX - 1024) {
        throw std::invalid_argument("invalid logit width");
    }
    return std::min(1024, (columns + 31)/32*32);
}

// A compressed simulation of the two CUDA shuffle reductions. A missing
// lane has index -1 so it can never beat a real negative-infinity logit.
inline int greedy_host(const float * row, int columns, int64_t stride = 1) {
    const int threads = argmax_threads(columns);
    if (stride <= 0 || stride > INT64_MAX/columns) {
        throw std::invalid_argument("invalid logit stride");
    }
    struct candidate {
        float value = -std::numeric_limits<float>::infinity();
        int index = -1;
    };
    auto reduce = [](std::array<candidate, 32> & lanes) {
        for (int offset = 16; offset; offset /= 2) {
            for (int lane = 0; lane < offset; ++lane) {
                auto & a = lanes[lane];
                const auto & b = lanes[lane + offset];
                if (b.value > a.value || (b.value == a.value && b.index >= 0 &&
                                          (a.index < 0 || b.index < a.index))) {
                    a = b;
                }
            }
        }
        return lanes[0];
    };
    std::array<candidate, 32> winners{};
    for (int warp = 0; warp < threads/32; ++warp) {
        std::array<candidate, 32> lanes{};
        for (int lane = 0; lane < 32; ++lane) {
            auto & best = lanes[lane];
            for (int col = 32*warp + lane; col < columns; col += threads) {
                const float raw = row[col*stride];
                const float value = col == 0 && std::isnan(raw) ? std::numeric_limits<float>::infinity() : raw;
                if (value > best.value || (best.index < 0 && value == best.value)) {
                    best = {value, col};
                }
            }
        }
        winners[warp] = reduce(lanes);
    }
    return reduce(winners).index;
}

#ifdef __CUDACC__
// Optional standalone gather for per-sequence rejection counts. Distinct
// sequences never alias and slot zero needs no copy. Validate counts on
// the host when available. Bad device counts leave the active row intact.
static __global__ void restore_compact(float * snapshots, const int * rejected,
                                       int slots, int64_t per_sequence) {
    const int b = blockIdx.y;
    const int d = rejected[b];
    if (d <= 0 || d >= slots) {
        return;
    }
    const int64_t source = (int64_t(d)*gridDim.y + b)*per_sequence;
    const int64_t target = int64_t(b)*per_sequence;
    const int64_t stride = int64_t(gridDim.x)*blockDim.x;
    for (int64_t i = int64_t(blockIdx.x)*blockDim.x + threadIdx.x; i < per_sequence; i += stride) {
        snapshots[target + i] = snapshots[source + i];
    }
}
#endif

} // namespace chonk
