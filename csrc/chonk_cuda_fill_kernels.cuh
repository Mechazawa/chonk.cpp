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
#include <cuda_runtime.h>
#endif

namespace chonk {
constexpr int cache_block_size = 256;
constexpr int default_fill_blocks = 2;

// Accept decimal digits only. Saturate as we parse so even an arbitrarily long value cannot overflow.
inline int cache_parse_fill_ctas(const char * value) {
    if (!value) {
        return default_fill_blocks;
    }
    int count = 0;
    for (; *value; ++value) {
        if (*value < '0' || *value > '9') {
            return default_fill_blocks;
        }
        count = std::min(64, count*10 + (*value - '0'));
    }
    return std::max(2, count);
}

#ifdef __CUDACC__
// Ordinary stream dependencies replace ggml's optional programmatic launch.
// Enqueue assign before fill and book. Join book before reusing its log.
struct cache_state {
    int32_t     * map;      // [n_expert, n_layer], NULL for book
    int32_t     * key_of;   // [n_slots]
    int32_t     * prev;     // [n_slots]
    int32_t     * next;     // [n_slots]
    int32_t     * list_of;  // [n_slots]
    int32_t     * head;     // [n_class]
    int32_t     * tail;     // [n_class]
    int32_t     * n_filled;
    int32_t     * log;      // hits, misses, tokens, then (expert, slot) of each
    float       * crf;      // [n_expert, n_layer]
    int64_t     * last_use; // [n_expert, n_layer]
    int64_t     * clock;    // [n_layer + 2], or [n_layer + 5] with stats
    const float * decay;    // [n_decay + n_class]
    int32_t       n_expert;
    int32_t       n_layer;
    int32_t       n_slots;
    int32_t       n_class;
    int32_t       n_decay;
    int32_t       n_log;
};
// ggml_internal_cache_assign: give a cache slot to each selected expert of a layer
// args: ids I32 [n_used, n_tokens]: the selected experts, in [0, n_expert), then map, lru, crf, last_use, clock, decay, and carry for a share
// params: layer, n_slots, n_class, and for a share: the share of the misses in 1/65536, n_zero
// dst:  I32 [n_used*n_tokens, 4]: the slot of each selected expert, the expert to copy to that slot (-1 if none),
//       the slot if the expert was cached (else -1), the slot if the expert is copied (else -1)
// a miss takes an empty slot, else the least recently used slot of each class with the max age/2^class
// with a share, dst is [n_used*n_tokens, 5]: once all the slots are in use, the share of the misses with the lowest CRF is left to the host.
// such an expert is not cached: its slot is one of the n_zero slots after the cached ones, which no other expert of its tokens has (a miss
// that gets none is copied), it is -1 in the two planes after it, and the last plane has the expert, -1 for the others
// the CRF and the list position of the hits, the clock and the counters are left to ggml_internal_cache_book,
// which must run before the next assign on the same state
static __device__ void cache_move(const cache_state & st, const int32_t s, const int c) {
    const int from = st.list_of[s];
    if (from == c && s == st.tail[from]) {
        return;
    }
    if (st.prev[s] >= 0) {
        st.next[st.prev[s]] = st.next[s];
    } else {
        st.head[from] = st.next[s];
    }
    if (st.next[s] >= 0) {
        st.prev[st.next[s]] = st.prev[s];
    } else {
        st.tail[from] = st.prev[s];
    }
    st.prev[s] = st.tail[c];
    st.next[s] = -1;
    if (st.tail[c] >= 0) {
        st.next[st.tail[c]] = s;
    } else {
        st.head[c] = s;
    }
    st.tail[c]    = s;
    st.list_of[s] = c;
}

static __device__ void cache_use(const cache_state & st, const int il, const int32_t key) {
    const int64_t d = st.clock[il] - st.last_use[key];
    st.crf[key]      = fmaf(st.crf[key], d < st.n_decay ? st.decay[d] : 0.0f, 1.0f);
    st.last_use[key] = st.clock[il];
}

static __device__ int cache_class_of(const cache_state & st, const int32_t key) {
    const float crf = st.crf[key];
    int c = 0;
    for (int i = 1; i < st.n_class; ++i) {
        c += crf >= st.decay[st.n_decay + i];
    }
    return c;
}

// an empty slot, else the least recently used slot of each list not selected by this layer with the max age/2^class
// called by a warp, lane c searches list c
static __device__ int32_t cache_victim(const cache_state & st, const int il, const int32_t * s_slot, const int lane) {
    int32_t s     = -1;
    int64_t score = -1; // no candidate
    bool    empty = false;
    if (lane < st.n_class) {
        for (s = st.head[lane]; s >= 0; s = st.next[s]) {
            const int32_t key = st.key_of[s];
            if (key < 0 || key / st.n_expert != il || s_slot[key % st.n_expert] == -2) {
                break;
            }
        }
        if (s >= 0) {
            const int32_t key = st.key_of[s];
            empty = key < 0;
            if (!empty) {
                // age/2^class, times 2^(n_class - 1)
                score = (st.clock[key / st.n_expert] - st.last_use[key]) << (st.n_class - 1 - lane);
            }
        }
    }
    const unsigned int m = __ballot_sync(0xffffffff, empty);
    if (m != 0) {
        return __shfl_sync(0xffffffff, s, __ffs(m) - 1, 32);
    }
    // the max score, the lower class on ties
    int src = lane;
#pragma unroll
    for (int offset = 32/2; offset > 0; offset >>= 1) {
        const int64_t score_o = __shfl_xor_sync(0xffffffff, score, offset, 32);
        const int     src_o   = __shfl_xor_sync(0xffffffff, src,   offset, 32);
        if (score_o > score || (score_o == score && src_o < src)) {
            score = score_o;
            src   = src_o;
        }
    }
    s = __shfl_sync(0xffffffff, s, src, 32);
    return score < 0 ? -1 : s;
}

// one block, the list updates are serial
static __global__ void cache_assign(
        const int32_t * ids_ptr, int32_t * dst_ptr, int32_t * carry, const cache_state st,
        const int il, const int n_ids, const int n_tokens, const uint32_t share_q, const int n_zero, const int stats_mode) {
    const int32_t * __restrict__ ids = ids_ptr;
    int32_t       * __restrict__ dst = dst_ptr;

    extern __shared__ int32_t smem[];
    int32_t * s_slot  = smem;                  // [n_expert] slot of each expert, -2 if not selected, -1 if a miss without a slot yet
    int32_t * s_first = s_slot  + st.n_expert; // [n_expert] 1 + index of the expert in s_uniq, 0 if not selected
    int32_t * s_uniq  = s_first + st.n_expert; // [n_ids] selected experts in the order of their first use
    int32_t * s_pos   = s_uniq  + n_ids;       // [n_ids] index in ids of the first use
    int32_t * s_miss  = s_pos   + n_ids;       // [n_ids] misses, as indices in s_uniq
    int32_t * s_ids   = s_miss  + n_ids;       // [n_ids]
    __shared__ int n_uniq;
    __shared__ int n_miss;
    __shared__ int n_host; // the misses left to the host are the first ones of s_miss

    int32_t * map = st.map + (int64_t) il*st.n_expert;

    for (int e = threadIdx.x; e < st.n_expert; e += blockDim.x) {
        s_slot[e]  = -2;
        s_first[e] = 0;
    }
    __syncthreads();


    for (int i = threadIdx.x; i < n_ids; i += blockDim.x) {
        const int32_t e = ids[i];
        s_ids[i]       = e;
        s_slot[e]      = map[e];
        dst[n_ids + i] = -1;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        int n = 0;
        for (int i = 0; i < n_ids; ++i) {
            const int32_t e = s_ids[i];
            if (s_first[e] == 0) {
                s_uniq[n] = e;
                s_pos[n]  = i;
                s_first[e] = ++n;
            }
        }
        n_uniq = n;
    }
    __syncthreads();

    // the CRF of the misses, the hits are left to the book kernel
    for (int k = threadIdx.x; k < n_uniq; k += blockDim.x) {
        if (s_slot[s_uniq[k]] < 0) {
            cache_use(st, il, il*st.n_expert + s_uniq[k]);
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        int n     = 0;
        int n_hit = 0;
        for (int k = 0; k < n_uniq; ++k) {
            const int32_t s = s_slot[s_uniq[k]];
            if (s < 0) {
                s_miss[n++] = k;
            } else {
                st.log[3 + 2*n_hit + 0] = s_uniq[k];
                st.log[3 + 2*n_hit + 1] = s;
                n_hit++;
            }
        }

        // with a share, part of the misses is left to the host once the cache is full, the carry keeps the share right on average
        int n_keep = 0;
        if (carry != nullptr) {
            const uint64_t acc = (uint64_t) n*(*st.n_filled == st.n_slots ? share_q : 0) + (uint32_t) carry[il];
            carry[il] = (int32_t) (acc & 0xffff);
            n_keep    = (int) min(acc >> 16, (uint64_t) n);
        }
        if (n_keep > 0) {
            // the misses with the lowest CRF, all the misses are used at the same clock
            const float * crf = st.crf + (int64_t) il*st.n_expert;
            for (int i = 1; i < n; ++i) {
                const int32_t k = s_miss[i];
                const int32_t e = s_uniq[k];
                int j = i;
                for (; j > 0; --j) {
                    const int32_t e_j = s_uniq[s_miss[j - 1]];
                    if (!(crf[e_j] > crf[e] || (crf[e_j] == crf[e] && e_j > e))) {
                        break;
                    }
                    s_miss[j] = s_miss[j - 1];
                }
                s_miss[j] = k;
            }
            // each gets one of the n_zero slots after the cached ones that its tokens do not use yet, a miss that gets none is copied
            const int n_used = n_ids/n_tokens;
            uint64_t token_zero[8] = { 0 };
            for (int i = 0; i < n_keep; ) {
                const int32_t e = s_uniq[s_miss[i]];
                uint64_t used = 0;
                for (int k = 0; k < n_ids; ++k) {
                    if (s_ids[k] == e) {
                        used |= token_zero[k/n_used];
                    }
                }
                const int z = used == ~0ull ? 64 : __ffsll((long long) ~used) - 1;
                if (z >= n_zero) {
                    n_keep--;
                    const int32_t t = s_miss[i];
                    s_miss[i]      = s_miss[n_keep];
                    s_miss[n_keep] = t;
                    continue;
                }
                for (int k = 0; k < n_ids; ++k) {
                    if (s_ids[k] == e) {
                        token_zero[k/n_used] |= 1ull << z;
                    }
                }
                s_slot[e] = st.n_slots + z;
                i++;
            }
        }

        // the copied misses in expert order, so that consecutive experts often get consecutive slots
        for (int i = n_keep + 1; i < n; ++i) {
            const int32_t k = s_miss[i];
            int j = i;
            for (; j > n_keep && s_uniq[s_miss[j - 1]] > s_uniq[k]; --j) {
                s_miss[j] = s_miss[j - 1];
            }
            s_miss[j] = k;
        }
        n_miss = n;
        n_host = n_keep;
    }
    __syncthreads();

    if (threadIdx.x < 32) {
        const int lane = threadIdx.x;
        for (int i = n_host; i < n_miss; ++i) {
            const int32_t k = s_miss[i];
            const int32_t e = s_uniq[k];
            const int32_t v = cache_victim(st, il, s_slot, lane);
            if (lane == 0 && v >= 0) {
                if (st.key_of[v] >= 0) {
                    st.map[st.key_of[v]] = -1;
                } else {
                    (*st.n_filled)++;
                }
                st.key_of[v] = il*st.n_expert + e;
                map[e]       = v;
                s_slot[e]    = v;
                cache_move(st, v, cache_class_of(st, il*st.n_expert + e));
                dst[n_ids + s_pos[k]] = e;
                st.log[3 + 2*(n_uniq - n_miss + i - n_host) + 0] = e;
                st.log[3 + 2*(n_uniq - n_miss + i - n_host) + 1] = v;
            }
            __syncwarp();
        }
    }
    __syncthreads();

    for (int i = threadIdx.x; i < n_ids; i += blockDim.x) {
        const int32_t e      = s_ids[i];
        const int32_t s      = s_slot[e];
        const bool    host   = s >= st.n_slots;
        const bool    copied = dst[n_ids + s_pos[s_first[e] - 1]] >= 0;
        dst[i]           = s;
        dst[2*n_ids + i] = copied || host ? -1 : s;
        dst[3*n_ids + i] = copied ? s : -1;
        if (carry != nullptr) {
            dst[4*n_ids + i] = host ? e : -1;
        }
    }

    if (threadIdx.x == 0) {
        st.log[0] = n_uniq - n_miss;
        st.log[1] = n_miss - n_host;
        st.log[2] = n_tokens;
        // Count unique decisions here, including CPU rows served without a host callback.
        // The next assign waits for book, which owns the first two counters.
        if (stats_mode) {
            st.clock[st.n_layer + 2] += n_host;
            if (stats_mode == 2) {
                st.clock[st.n_layer + 3] += n_miss - n_host;
                st.clock[st.n_layer + 4] += n_uniq - n_miss;
            }
        }
    }
}

static __global__ void cache_book(const cache_state st, const int il) {

    const int n_hit  = st.log[0];
    const int n_miss = st.log[1];

    for (int k = threadIdx.x; k < n_hit; k += blockDim.x) {
        cache_use(st, il, il*st.n_expert + st.log[3 + 2*k]);
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        for (int k = 0; k < n_hit + n_miss; ++k) {
            cache_move(st, st.log[3 + 2*k + 1], cache_class_of(st, il*st.n_expert + st.log[3 + 2*k]));
        }
        st.clock[il]             += st.log[2];
        st.clock[st.n_layer + 0] += n_hit;
        st.clock[st.n_layer + 1] += n_miss;
        st.log[0] = 0;
        st.log[1] = 0;
        st.log[2] = 0;
    }
}
// few blocks: the source is read over the bus, more loads in flight do not make it faster
static __global__ void cache_fill(
        const int32_t * fills_ptr, const char * host_ptr, char * dst_ptr, const int n, const int64_t row_size) {
    const int32_t * __restrict__ fills = fills_ptr;
    const char    * __restrict__ host  = host_ptr;
    char          * __restrict__ dst   = dst_ptr;

    // The copy list is sparse. Vote on up to a warp of entries at once, after
    // the producer dependency. A negative first entry alone is not a hit-only layer.
    const int lane = threadIdx.x % 32;
    int first = 0;
    while (true) {
        const int k = first + lane;
        const unsigned mask = __ballot_sync(0xffffffffu, k < n && fills[n + k] >= 0);
        if (mask) {
            first += __ffs(mask) - 1;
            break;
        }
        first += 32;
        if (first >= n) {
            return;
        }
    }

    const int64_t i0 = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    const int64_t di = (int64_t) gridDim.x*blockDim.x;

    for (int k = first; k < n; ++k) {
        const int32_t src_row = fills[n + k];
        if (src_row < 0) {
            continue;
        }
        const char * s = host + src_row*row_size;
        char       * d = dst  + fills[k]*row_size;

        int64_t n_vec = 0;
        if ((((uintptr_t) s | (uintptr_t) d) & 15) == 0) {
            const uint4 * s4 = (const uint4 *) s;
            uint4       * d4 = (uint4 *) d;
            n_vec = row_size/16;
            int64_t i = i0;
            // several loads in flight
            for (; i + 3*di < n_vec; i += 4*di) {
                const uint4 a0 = __ldcs(&s4[i + 0*di]);
                const uint4 a1 = __ldcs(&s4[i + 1*di]);
                const uint4 a2 = __ldcs(&s4[i + 2*di]);
                const uint4 a3 = __ldcs(&s4[i + 3*di]);
                d4[i + 0*di] = a0;
                d4[i + 1*di] = a1;
                d4[i + 2*di] = a2;
                d4[i + 3*di] = a3;
            }
            for (; i < n_vec; i += di) {
                d4[i] = __ldcs(&s4[i]);
            }
        }
        for (int64_t i = 16*n_vec + i0; i < row_size; i += di) {
            d[i] = s[i];
        }
    }
}

#endif

// The graph key is only a candidate for reuse. Just as in graph.cuh, the
// caller must still validate tensor properties before replaying a capture.
struct graph_node {
    uint32_t op;
    std::array<int64_t, 4> ne;
};

class graph_shapes {
public:
    static constexpr size_t max_slots = 128;
    struct slot {
        const void * first = nullptr;
        size_t n_nodes = 0;
        uint64_t shape = 14695981039346656037ULL;
        uint64_t used = 0, uid = 0, epoch = 0;
        bool captured = false;
    };

    static size_t active_slots(const char * env) {
        if (!env || !*env) {
            return max_slots;
        }
        char * end = nullptr;
        const long value = std::strtol(env, &end, 10);
        return end != env && *end == '\0' && value > 0
            ? std::min(size_t(value), max_slots) : max_slots;
    }

    explicit graph_shapes(const char * limit = std::getenv("LLAMA_CUDA_GRAPH_SLOTS"))
        : capacity(active_slots(limit)) {}

    // Slot addresses are keys in the external graph registry.
    graph_shapes(const graph_shapes &) = delete;
    graph_shapes & operator=(const graph_shapes &) = delete;

    slot & select(const void * first, const graph_node * nodes, size_t count, uint64_t uid, uint64_t epoch) {
        if (!first || !nodes || !count) {
            throw std::invalid_argument("empty CUDA graph");
        }
        if (epoch != buffer_epoch) {
            for (auto & entry : slots) {
                entry.captured = false;
            }
            buffer_epoch = epoch;
        }
        if (uid) {
            for (size_t i = 0; i < capacity; ++i) {
                auto & e = slots[i];
                if (e.captured && e.uid == uid && e.epoch == epoch && e.first == first && e.n_nodes == count) {
                    e.used = ++clock;
                    return e;
                }
            }
        }
        slot key;
        key.first = first;
        key.n_nodes = count;
        for (size_t i = 0; i < count; ++i) {
            key.shape = (key.shape ^ nodes[i].op)*1099511628211ULL;
            for (int64_t dim : nodes[i].ne) {
                key.shape = (key.shape ^ uint64_t(dim))*1099511628211ULL;
            }
        }
        key.used = ++clock;
        slot * victim = nullptr;
        for (size_t i = 0; i < capacity; ++i) {
            auto & entry = slots[i];
            if (!entry.captured) {
                entry.used = entry.uid = entry.epoch = 0;
            } else if (entry.first == first && entry.n_nodes == count && entry.shape == key.shape) {
                entry.used = key.used;
                return entry;
            }
            if (!victim || entry.used < victim->used) {
                victim = &entry;
            }
        }
        if (victim->captured) {
            ++evictions;
        }
        *victim = key;
        return *victim;
    }

    // Call only after validating or recording the graph for this selection.
    void commit(slot & entry, uint64_t uid) const {
        entry.uid = uid;
        entry.epoch = buffer_epoch;
        entry.captured = true;
    }

    const size_t capacity;
    uint64_t evictions = 0;

private:
    std::array<slot, max_slots> slots{};
    uint64_t clock = 0;
    uint64_t buffer_epoch = 0;
};

// Host representation of the three side streams in internal-ops.cu.
// A consumer joins only fills it both depends on and reads from. The graph
// walker supplies the two predicates after resolving views and aliases.
class fill_streams {
    struct pending {
        int op;
        int rows;
        int stream;
    };
    std::vector<pending> open;
    int next = 0;

public:
    static constexpr int count = 3;

    int enqueue(int op, int rows) {
        std::array<bool, count> busy{};
        for (const auto & fill : open) {
            busy[fill.stream] = true;
        }
        int stream = 0;
        while (stream < count && busy[stream]) {
            ++stream;
        }
        if (stream == count) {
            stream = next;
            next = (next + 1)%count;
        }
        open.push_back({op, rows, stream});
        return stream;
    }

    template<class Depends, class Reads, class Wait>
    void join_for(Depends depends, Reads reads, Wait wait) {
        for (auto it = open.begin(); it != open.end();) {
            if (depends(it->op) && reads(it->rows)) {
                wait(it->stream);
                it = open.erase(it);
            } else {
                ++it;
            }
        }
    }

    template<class Wait>
    void drain(Wait wait) {
        std::array<bool, count> waited{};
        for (const auto & fill : open) {
            if (!waited[fill.stream]) {
                wait(fill.stream);
                waited[fill.stream] = true;
            }
        }
        open.clear();
    }
};

// CPU model of the grid-stride ownership in cache_fill. The visitor sees
// byte offsets within one row. Tests can detect holes or duplicate writes
// without requiring mapped host allocations or a CUDA device.
template<class Visit>
void visit_fill_row(size_t bytes, bool aligned, int blocks, Visit visit) {
    if (blocks < 2 || blocks > 64 || bytes > INT64_MAX) {
        throw std::invalid_argument("invalid fill geometry");
    }
    const size_t stride = size_t(blocks)*cache_block_size;
    const size_t vectors = aligned ? bytes/16 : 0;
    for (size_t thread = 0; thread < stride; ++thread) {
        size_t i = thread;
        for (; i + 3*stride < vectors; i += 4*stride) {
            for (size_t j = 0; j < 4; ++j) {
                visit(thread, 16*(i + j*stride), 16);
            }
        }
        for (; i < vectors; i += stride) {
            visit(thread, 16*i, 16);
        }
        for (size_t byte = 16*vectors + thread; byte < bytes; byte += stride) {
            visit(thread, byte, 1);
        }
    }
}

} // namespace chonk
