// SPDX-License-Identifier: MIT
// Compile-only CUDA entry points for the kernels in the two standalone headers.
// No context creation, allocation, model loading or executable entry point.
// All pointers are device-accessible. The caller owns buffers, dependencies
// between streams, and the lifetime of every input used by a captured graph.
#include "chonk_cuda_fill_kernels.cuh"
#include "chonk_gdp3_argmax.cuh"
#include "chonk_moe_cache_core.hpp"

namespace chonk {

// The GPU map uses -1 for a miss, while the host slot table uses n_slots.
// Packed list storage is 4*slots + 2*classes + 4 + 2*log_capacity int32s.
// Initialize it from an empty ClassLRU before the first call. The optional
// counters for early lookups require layers + 5 clock entries instead of + 2.
cache_state bind_cache(int layers, int experts, int slots, int log_capacity,
                       int32_t * map, int32_t * lists, float * frequency,
                       int64_t * last_use, int64_t * clocks, const float * tables) {
    if (layers < 1 || experts < 1 || layers > INT32_MAX/experts || slots < 1 ||
            slots > INT32_MAX/8 || log_capacity < 1 || !map || !lists ||
            !frequency || !last_use || !clocks || !tables) {
        throw std::invalid_argument("invalid cache storage");
    }
    cache_state state{};
    state.n_layer = layers;
    state.n_expert = experts;
    state.n_slots = slots;
    state.n_log = log_capacity;
    state.n_class = moe_cache_lru::n_class;
    state.n_decay = moe_cache_lru::n_decay;
    state.map = map;
    state.key_of = lists;
    state.prev = state.key_of + slots;
    state.next = state.prev + slots;
    state.list_of = state.next + slots;
    state.head = state.list_of + slots;
    state.tail = state.head + state.n_class;
    state.n_filled = state.tail + state.n_class;
    state.log = state.n_filled + 1;
    state.crf = frequency;
    state.last_use = last_use;
    state.clock = clocks;
    state.decay = tables;
    return state;
}

// ids is a contiguous token-major matrix with all IDs in [0,n_expert).
// routes has four planes, or five if carry is present. The decision log
// is consumed once by book, independently of the number of weight banks.
cudaError_t launch_assign(cudaStream_t stream, cache_state state, int layer,
                          const int32_t * ids, int tokens, int width, int32_t * routes,
                          int32_t * carry, uint32_t share_q, int zero_slots, int stats_mode) {
    if (!ids || !routes || layer < 0 || layer >= state.n_layer || tokens <= 0 || width <= 0 ||
            tokens > INT32_MAX/width || stats_mode < 0 || stats_mode > 2 ||
            (carry && (share_q > 65536 || zero_slots < 0 || zero_slots > 64 || tokens > 8))) {
        return cudaErrorInvalidValue;
    }
    const int n = tokens*width;
    const size_t scratch = (2*size_t(state.n_expert) + 4*size_t(n))*sizeof(int32_t);
    if (std::min(n, state.n_expert) > std::min(state.n_slots, state.n_log) || scratch > 32*1024) {
        return cudaErrorInvalidValue;
    }
    cache_assign<<<1, cache_block_size, scratch, stream>>>(
        ids, routes, carry, state, layer, n, tokens, share_q, zero_slots, stats_mode);
    return cudaGetLastError();
}

cudaError_t launch_book(cudaStream_t stream, cache_state state, int layer) {
    if (layer < 0 || layer >= state.n_layer) {
        return cudaErrorInvalidValue;
    }
    cache_book<<<1, cache_block_size, 0, stream>>>(state, layer);
    return cudaGetLastError();
}

// Use the mapped host address, not an arbitrary pageable CPU pointer.
// All CTAs walk the same sparse route list. Their grid-stride loops split
// each selected row, including a final scalar tail for non-vector sizes.
cudaError_t launch_fill(cudaStream_t stream, const int32_t * routes, int count,
                        const char * mapped_weights, char * bank, int64_t bytes, int blocks) {
    if (!routes || !mapped_weights || !bank || count < 1 || count > INT32_MAX/2 ||
            bytes < 1 || blocks < 2 || blocks > 64) {
        return cudaErrorInvalidValue;
    }
    cache_fill<<<blocks, cache_block_size, 0, stream>>>(routes, mapped_weights, bank, count, bytes);
    return cudaGetLastError();
}

// Instantiate both public input formats. Gating, beta, recurrent state
// and the combined output buffer stay in float for both specializations.
template<typename T>
cudaError_t launch_gdp3(cudaStream_t stream, const T * q, const T * k, const T * v,
                        const float * gate, const float * beta, const float * initial,
                        float * output, int heads, int columns, int tokens, int slots, int sequences) {
    if (!q || !k || !v || !gate || !beta || !initial || !output) {
        return cudaErrorInvalidValue;
    }
    const auto args = compact_args(heads, columns, tokens, slots);
    const gdp_layout layout(args, sequences);
    const dim3 grid(heads, sequences, columns/gdp_warps);
    const dim3 block(32, gdp_warps);
    gated_delta_product_cuda<T, 3><<<grid, block, 0, stream>>>(
        q, k, v, gate, beta, initial, output, output + layout.output_values, args);
    return cudaGetLastError();
}

template cudaError_t launch_gdp3<float>(
    cudaStream_t, const float *, const float *, const float *, const float *, const float *,
    const float *, float *, int, int, int, int, int);
template cudaError_t launch_gdp3<nv_bfloat16>(
    cudaStream_t, const nv_bfloat16 *, const nv_bfloat16 *, const nv_bfloat16 *,
    const float *, const float *, const float *, float *, int, int, int, int, int);

cudaError_t launch_restore(cudaStream_t stream, float * output, const int * rejected,
                           const gdp_layout & layout) {
    if (!output || !rejected) {
        return cudaErrorInvalidValue;
    }
    const size_t per_sequence = layout.state_values/layout.sequences;
    constexpr int threads = 256;
    const auto blocks = std::min<size_t>(65535, (per_sequence + threads - 1)/threads);
    const dim3 grid(static_cast<unsigned>(blocks), layout.sequences);
    restore_compact<<<grid, threads, 0, stream>>>(
        output + layout.output_values, rejected, layout.slots, int64_t(per_sequence));
    return cudaGetLastError();
}

// Strides count floats, not bytes. The input is the final biased logit
// matrix. Sampling chains that are not greedy must stay on their own path.
cudaError_t launch_argmax(cudaStream_t stream, const float * logits, int32_t * tokens,
                          int rows, int columns, int64_t column_stride, int64_t row_stride) {
    if (!logits || !tokens || rows < 1 || columns < 1 || column_stride < 1 || row_stride < 1 ||
            column_stride > INT64_MAX/columns || row_stride > INT64_MAX/rows ||
            (rows - 1)*row_stride > INT64_MAX - (columns - 1)*column_stride) {
        return cudaErrorInvalidValue;
    }
    target_greedy_argmax<<<rows, argmax_threads(columns), 0, stream>>>(
        logits, tokens, columns, column_stride, row_stride);
    return cudaGetLastError();
}

} // namespace chonk
