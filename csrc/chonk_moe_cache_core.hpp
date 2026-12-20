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

namespace chonk {

// ClassLRU: one LRU list per frequency class, over the experts of a group of layers
// slot_map[il][e] is the slot of expert e of layer il, n_slots or later if not cached, the host slot map tensor
// CRF (combined recency and frequency) = uses of an expert, decayed with a half-life of N tokens, retained across evictions
// class = floor(log2(CRF)), at most n_class - 1; each slot is in the LRU list of the class, as of its last use
// victim: an empty slot, or the least recently used slot of each list not in the current plan() with the max age/2^class
struct moe_cache_lru {
    static constexpr int   n_class  = 8; // floor(log2(1/(1 - 2^(-1/crf_half_life)))) = 7, class of CRF_max for half-life of 128
    static constexpr float crf_half_life = 128.0f; // tokens
    static constexpr int   n_decay  = 8192; // the decay of a CRF is 0 for the device from this many tokens on

    int32_t n_expert = 0;
    int32_t n_slots  = 0;
    int32_t empty    = 0; // slot of the experts that are not cached

    // [n_layer] data of the slot maps, the experts at slot n_slots or later are not cached
    // the experts computed on the CPU read zero slots after the cached ones on the device
    std::vector<std::vector<int32_t>> slot_map;
    std::vector<int32_t>   key_of;   // [n_slots] key of the expert in the slot, -1 if empty

    // one LRU list per class, the head is the least recently used end
    std::vector<int32_t> prev;    // [n_slots] -1 at the ends
    std::vector<int32_t> next;    // [n_slots]
    int32_t head[n_class];
    int32_t tail[n_class];
    std::vector<int8_t>  list_of; // [n_slots] class list of the slot
    int32_t n_filled = 0;         // slots that hold an expert

    std::vector<float>   crf;      // [n_layer*n_expert]
    std::vector<int64_t> last_use; // [n_layer*n_expert] layer clock at the last use, -1 if not used
    std::vector<int64_t> clock;    // [n_layer] tokens seen by the layer (as added by plan() for each ubatch)

    std::vector<uint32_t> seen; // [n_expert] seen[e] == seen_gen if expert e is selected by the current plan()
    uint32_t seen_gen = 0;
    std::vector<int32_t> uniq;  // the distinct selected experts
    std::vector<int32_t> misses;
    std::vector<uint64_t> token_zero; // [n_tokens] zero slots used by each token

    void init(int32_t n_layer, int32_t experts, int32_t slots) {
        if (n_layer <= 0 || experts <= 0 || n_layer > INT32_MAX/experts) {
            throw std::invalid_argument("invalid expert table dimensions");
        }
        n_expert = experts;
        slot_map.resize(n_layer);
        crf.assign((size_t) n_layer*n_expert, 0.0f);
        last_use.assign((size_t) n_layer*n_expert, -1);
        clock.assign(n_layer, 0);
        seen_gen = 0;
        seen.assign(n_expert, 0);
        reset_slots(slots);
    }

    // empty all slots, keep the use statistics of the experts
    // The standalone planner owns its slot maps instead of borrowing tensor storage.
    void reset_slots(int32_t slots) {
        if (slots <= 0 || slots > INT32_MAX/8) {
            throw std::invalid_argument("invalid cache capacity");
        }
        n_slots = slots;
        this->empty   = n_slots;
        for (auto & row : slot_map) {
            row.assign(n_expert, empty);
        }
        key_of.assign(n_slots, -1);
        prev.resize(n_slots);
        next.resize(n_slots);
        for (int32_t s = 0; s < n_slots; ++s) {
            prev[s] = s - 1;
            next[s] = s + 1 < n_slots ? s + 1 : -1;
        }
        for (int c = 0; c < n_class; ++c) {
            head[c] = -1;
            tail[c] = -1;
        }
        head[0] = 0;
        tail[0] = n_slots - 1;
        list_of.assign(n_slots, 0);
        n_filled = 0;
    }

    // Detach overwritten slots from their old classes. Empty slots must precede
    // hot entries in class zero for both victim implementations.
    void invalidate_range(int32_t first, int32_t limit) {
        if (first < 0 || first > limit || limit > n_slots) {
            throw std::out_of_range("borrowed slot range");
        }
        for (int32_t s = limit - 1; s >= first; --s) {
            const int32_t key = key_of[s];
            if (key < 0) {
                continue;
            }
            slot_map[key_layer(key)][key_expert(key)] = empty;
            key_of[s] = -1;
            --n_filled;
            const int c = list_of[s];
            if (prev[s] >= 0) { next[prev[s]] = next[s]; } else { head[c] = next[s]; }
            if (next[s] >= 0) { prev[next[s]] = prev[s]; } else { tail[c] = prev[s]; }
            list_of[s] = 0;
            next[s] = head[0];
            prev[s] = -1;
            if (head[0] >= 0) { prev[head[0]] = s; } else { tail[0] = s; }
            head[0] = s;
        }
    }

    // move slot s to the most recently used end of list c
    void move(int32_t s, int c) {
        const int from = list_of[s];
        if (from == c && s == tail[from]) {
            return;
        }
        if (prev[s] >= 0) {
            next[prev[s]] = next[s];
        } else {
            head[from] = next[s];
        }
        if (next[s] >= 0) {
            prev[next[s]] = prev[s];
        } else {
            tail[from] = prev[s];
        }

        prev[s] = tail[c];
        next[s] = -1;
        if (tail[c] >= 0) {
            next[tail[c]] = s;
        } else {
            head[c] = s;
        }
        tail[c] = s;
        list_of[s] = static_cast<int8_t>(c);
    }

    // key = index of an expert of a layer in crf and last_use
    int32_t make_key(int32_t il, int32_t e) const { return il*n_expert + e; }
    int32_t key_layer (int32_t key) const { return key / n_expert; }
    int32_t key_expert(int32_t key) const { return key % n_expert; }

    // for a CRF >= 1, as after use(): log2 is >= 0 and the cast is the floor
    static int class_of_crf(float x) {
        return std::min(n_class - 1, (int) std::log2(x));
    }

    int class_of(int32_t key) const {
        return class_of_crf(crf[key]);
    }

    // the decay of a CRF after d tokens
    static float decay(int64_t d) {
        return std::exp2(-static_cast<float>(d)/crf_half_life);
    }

    // an unused key gets 1 because crf[key] is 0 prior to first use
    // fma rounds the same on the host and on the device, a separate multiply and add may or may not be contracted
    void use(int32_t il, int32_t key) {
        crf[key]      = std::fma(crf[key], decay(clock[il] - last_use[key]), 1.0f);
        last_use[key] = clock[il];
    }

    // decay() for d < n_decay, then the least CRF of each class: the device reads them, its exp2 and log2 round differently
    static std::vector<float> device_tables() {
        std::vector<float> res(n_decay + n_class);
        for (int d = 0; d < n_decay; ++d) {
            res[d] = decay(d);
        }
        // log2 rounds up to c for some CRF below 2^c, so search for the least CRF of class c among the floats in [1, 2^n_class]
        auto bits  = [](float x)    { uint32_t u; memcpy(&u, &x, sizeof(u)); return u; };
        auto value = [](uint32_t u) { float x;    memcpy(&x, &u, sizeof(x)); return x; };
        res[n_decay] = 0.0f;
        for (int c = 1; c < n_class; ++c) {
            uint32_t lo = bits(1.0f); // class < c
            uint32_t hi = bits(std::ldexp(1.0f, n_class)); // class >= c
            while (hi - lo > 1) {
                const uint32_t mid = lo + (hi - lo)/2;
                (class_of_crf(value(mid)) >= c ? hi : lo) = mid;
            }
            res[n_decay + c] = value(hi);
        }
        return res;
    }

    // the experts selected by this plan() must not be evicted, nor the slots this plan() filled already
    bool is_selected(int32_t il, int32_t key) const {
        if (key < 0) {
            return false; // unused slot
        }
        if (key_layer(key) != il) {
            return false; // seen is per expert index, an expert of another layer can have the same index
        }
        return seen[key_expert(key)] == seen_gen;
    }

    // the least recently used slot of list c that this plan() does not select, -1 if none
    int32_t candidate(int c, int32_t il) const {
        for (int32_t s = head[c]; s >= 0; s = next[s]) {
            if (!is_selected(il, key_of[s])) {
                return s;
            }
        }
        return -1;
    }

    int32_t victim(int32_t il) const {
        int32_t res = -1;
        double res_score = -1.0;
        for (int c = 0; c < n_class; ++c) {
            const int32_t s = candidate(c, il);
            if (s < 0) {
                continue;
            }
            const int32_t key = key_of[s];
            if (key < 0) {
                return s; // unused slot
            }
            const int64_t age   = clock[key_layer(key)] - last_use[key];
            const double  score = std::ldexp((double) age, -c); // age/2^class
            if (score > res_score) {
                res       = s;
                res_score = score;
            }
        }
        if (res < 0) {
            throw std::logic_error("no MoE cache victim");
        }
        return res;
    }

    struct fill {
        int32_t expert;
        int32_t slot;
    };

    // give a slot to each expert selected by ids (n_tokens tokens) in layer il
    // n_cpu(n) of the n misses are left to the CPU and read a zero slot on the device, they are not cached
    // a zero slot is used at most once per token, a miss that does not get one is cached instead
    // returns false if the ids select more distinct experts than there are slots
    template <typename F>
    bool plan(int32_t il, const int32_t * ids, size_t n_ids, int64_t n_tokens, int32_t n_used, int32_t n_zero, F && n_cpu,
            std::vector<fill> & fills, std::vector<fill> & cpu, size_t & n_hit) {
        if (il < 0 || size_t(il) >= clock.size() || !ids || n_tokens <= 0 || n_used <= 0 ||
                n_zero < 0 || n_zero > 64 || n_ids / n_used != size_t(n_tokens) || n_ids % n_used ||
                n_tokens > INT64_MAX - clock[il]) {
            throw std::invalid_argument("invalid router batch");
        }
        fills.clear();
        cpu.clear();
        n_hit = 0;

        if (++seen_gen == 0) {
            std::fill(seen.begin(), seen.end(), 0);
            seen_gen = 1;
        }
        uniq.clear();
        for (size_t i = 0; i < n_ids; ++i) {
            if (ids[i] < 0 || ids[i] >= n_expert) {
                throw std::out_of_range("expert id");
            }
            if (seen[ids[i]] != seen_gen) {
                seen[ids[i]] = seen_gen;
                uniq.push_back(ids[i]);
            }
        }
        if (uniq.size() > (size_t) n_slots) {
            return false;
        }

        int32_t * slots = slot_map[il].data();

        // update the CRF of all selected experts and promote hits before choosing victims for misses
        misses.clear();
        for (int32_t e : uniq) {
            const int32_t key = make_key(il, e);
            use(il, key);
            if (slots[e] < n_slots) {
                move(slots[e], class_of(key));
                n_hit++;
            } else {
                misses.push_back(e);
            }
        }

        // the misses with the lowest CRF are left to the CPU, a miss that keeps being used gains CRF and enters the cache
        // all misses are used at the same clock, so their CRF compare without decay
        const size_t n_c = std::min(n_cpu(misses.size()), misses.size());
        if (n_c > 0) {
            std::sort(misses.begin(), misses.end(), [&](int32_t a, int32_t b) {
                const float crf_a = crf[make_key(il, a)];
                const float crf_b = crf[make_key(il, b)];
                return crf_a != crf_b ? crf_a < crf_b : a < b;
            });
            token_zero.assign(n_tokens, 0);
            size_t n_keep = n_c;
            for (size_t i = 0; i < n_keep; ) {
                const int32_t e = misses[i];
                uint64_t used = 0;
                for (int64_t it = 0; it < n_tokens; ++it) {
                    for (int32_t k = 0; k < n_used; ++k) {
                        if (ids[it*n_used + k] == e) {
                            used |= token_zero[it];
                        }
                    }
                }
                int32_t z = 0;
                while (z < 64 && (used >> z & 1)) {
                    z++;
                }
                if (z >= n_zero) {
                    std::swap(misses[i], misses[--n_keep]);
                    continue;
                }
                for (int64_t it = 0; it < n_tokens; ++it) {
                    for (int32_t k = 0; k < n_used; ++k) {
                        if (ids[it*n_used + k] == e) {
                            token_zero[it] |= 1ull << z;
                        }
                    }
                }
                slots[e] = n_slots + z;
                cpu.push_back({ e, n_slots + z });
                i++;
            }
            misses.erase(misses.begin(), misses.begin() + n_keep);
        }

        // fill the misses in expert order: victim() takes unused slots, and slots filled by one plan(), in list order,
        // so consecutive experts often get consecutive slots and one upload
        std::sort(misses.begin(), misses.end());
        for (int32_t e : misses) {
            const int32_t s = victim(il);
            if (key_of[s] >= 0) {
                slot_map[key_layer(key_of[s])][key_expert(key_of[s])] = empty;
            } else {
                n_filled++;
            }
            const int32_t key = make_key(il, e);
            key_of[s] = key;
            slots[e]  = s;
            move(s, class_of(key));
            fills.push_back({ e, s });
        }
        clock[il] += n_tokens;
        return true;
    }
};

struct decode_plan {
    size_t hits = 0;
    size_t h2d_bytes = 0;
    std::vector<moe_cache_lru::fill> fills;
    std::vector<moe_cache_lru::fill> cpu;
    // Five planes from cache_assign, including the optional CPU plane.
    std::vector<int32_t> routes;
};

// Each layer carries its own fraction of a CPU miss. The caller owns the
// accumulation across batches and supplies the total bytes of weights and scales.
inline decode_plan plan_decode(moe_cache_lru & cache, int layer, const std::vector<int32_t> & ids,
                               int width, size_t bytes_per_expert, uint32_t & carry,
                               uint32_t share_q = 0, int zero_slots = 0) {
    if (width <= 0 || ids.empty() || ids.size() > INT32_MAX || share_q > 65536 || carry >= 65536 ||
            bytes_per_expert > SIZE_MAX/ids.size()) {
        throw std::invalid_argument("invalid decode parameters");
    }
    decode_plan out;
    const auto quota = [&](size_t misses) {
        const uint32_t share = cache.n_filled == cache.n_slots ? share_q : 0;
        const uint64_t acc = uint64_t(misses)*share + carry;
        carry = static_cast<uint32_t>(acc & 0xffff);
        return size_t(acc >> 16);
    };
    const size_t n = ids.size();
    out.routes.assign(5*n, -1);
    std::vector<uint8_t> copying(cache.n_expert, 0);
    if (!cache.plan(layer, ids.data(), n, int64_t(n/width), width, zero_slots,
                    quota, out.fills, out.cpu, out.hits)) {
        throw std::length_error("too many unique experts for one cache assignment");
    }
    out.h2d_bytes = bytes_per_expert*out.fills.size();
    for (const auto & fill : out.fills) {
        copying[fill.expert] = 1;
    }
    for (size_t i = 0; i < n; ++i) {
        const int e = ids[i];
        const int s = cache.slot_map[layer][e];
        out.routes[i] = s;
        if (s >= cache.n_slots) {
            out.routes[4*n + i] = e;
        } else if (copying[e]) {
            if (copying[e] == 1) {
                out.routes[n + i] = e;
                copying[e] = 2;
            }
            out.routes[3*n + i] = s;
        } else {
            out.routes[2*n + i] = s;
        }
    }
    return out;
}

// Two borrowed banks hold one expert row per ID plus a guard each. Only
// the unborrowed prefix remains available for device-to-device prefetch.
inline int prefill_head(int slots, int experts, size_t pair_bytes) {
    const int64_t head = int64_t(slots) - 2*(int64_t(experts) + 1);
    return head > 0 && pair_bytes >= ((size_t(1) << 30) + size_t(head) - 1)/size_t(head)
        ? int(head) : -1;
}

struct prefill_copy {
    enum class kind { host, device, zero };
    kind source;
    int weight;            // 0 = up, 1 = down
    int source_row;
    int destination_row;   // absolute slot in the borrowed pool
    size_t bytes;
};

struct prefill_traffic {
    size_t h2d = 0, d2d = 0;
    size_t misses = 0, reused = 0;
    size_t selected = 0, prestaged = 0, prestage_hits = 0;
};

// Host planning half of prestage_layer / stage_layer. Each returned queue
// is ordered. The caller submits it before consuming or reusing that bank.
// Do not run decode against the pool between construction and finish().
class prefill_queue {
    using mask = std::vector<uint8_t>;
    struct bank {
        int64_t ordinal = -1;
        int layer = -1;
        mask prestaged;
        bool guard_zeroed = false;
    };

    moe_cache_lru & pool;
    const std::array<size_t, 2> row_bytes;
    const int head;
    const int stride;
    std::array<bank, 2> banks;
    std::vector<uint32_t> history;
    prefill_traffic totals;

    int resident(int layer, int e) const {
        const int s = pool.slot_map[layer][e];
        return s >= 0 && s < head && pool.key_of[s] == pool.make_key(layer, e) ? s : -1;
    }

    bank & select(int64_t ordinal, int layer) {
        if (ordinal < 0 || layer < 0 || size_t(layer) >= pool.clock.size()) {
            throw std::out_of_range("prefill route");
        }
        return banks[ordinal & 1];
    }

    mask predict(int layer, uint32_t tokens, int override_k) const {
        const int count = pool.n_expert;
        mask pre(count, 0);
        std::vector<int> local, remote;
        for (int e = 0; e < count; ++e) {
            (resident(layer, e) >= 0 ? local : remote).push_back(e);
        }
        auto score = [&](int e) {
            const int key = pool.make_key(layer, e);
            return pool.crf[key] + float(history[key]);
        };
        auto choose = [&](std::vector<int> & experts, size_t k) {
            k = std::min(k, experts.size());
            if (k < experts.size()) {
                std::partial_sort(experts.begin(), experts.begin() + k, experts.end(),
                    [&](int a, int b) {
                        const float sa = score(a), sb = score(b);
                        return sa != sb ? sa > sb : a < b;
                    });
            }
            for (size_t i = 0; i < k; ++i) {
                pre[experts[i]] = 1;
            }
        };

        // Resident rows have priority. On a cold layer the score tie-break
        // gives a contiguous prefix, so even a small budget coalesces well.
        if (override_k >= 0) {
            const size_t k = std::min(count, override_k);
            choose(local, k);
            choose(remote, k - std::min(k, local.size()));
        } else {
            const size_t max_k = std::max<size_t>(1, size_t(count)/2);
            const size_t min_k = std::min<size_t>(32, max_k);
            const size_t k_tok = std::clamp(size_t(tokens)*count/8192, min_k, max_k);
            const size_t half_k = std::max(min_k/2, k_tok/2);
            const size_t reduced = k_tok > local.size()/2 ? k_tok - local.size()/2 : 0;
            choose(local, local.size());
            choose(remote, std::min(k_tok, std::max(half_k, reduced)));
        }
        return pre;
    }

    std::vector<prefill_copy> enqueue(int64_t ordinal, int layer, const mask & copy, const mask & used) {
        using kind = prefill_copy::kind;
        auto & b = select(ordinal, layer);
        const int base = head + int(ordinal & 1)*stride;
        std::vector<prefill_copy> work;
        for (int ip = 0; ip < 2; ++ip) {
            const size_t bytes = row_bytes[ip];
            for (int first = 0, last; first < pool.n_expert; first = last) {
                last = first + 1;
                if (!copy[first]) {
                    continue;
                }
                const int s = resident(layer, first);
                while (last < pool.n_expert && copy[last] &&
                       resident(layer, last) == (s < 0 ? -1 : s + (last - first))) {
                    ++last;
                }
                // A selected row may already be staged. Padding into it would
                // silently overwrite valid data even though copy[last] is false.
                const size_t pad = last < pool.n_expert && !used[last] ? std::min<size_t>(bytes, 512) : 0;
                const size_t n = size_t(last - first);
                const size_t transfer = n*bytes + (s < 0 ? pad : 0);
                work.push_back({s < 0 ? kind::host : kind::device, ip,
                                s < 0 ? first : s, base + first, transfer});
                if (s >= 0 && pad) {
                    work.push_back({kind::zero, ip, -1, base + last, pad});
                }
                (s < 0 ? totals.h2d : totals.d2d) += transfer;
                if (ip == 1) {
                    (s < 0 ? totals.misses : totals.reused) += n;
                }
            }
            if (!b.guard_zeroed) {
                work.push_back({kind::zero, ip, -1, base + pool.n_expert, bytes});
            }
        }
        b.guard_zeroed = true;
        return work;
    }

public:
    prefill_queue(moe_cache_lru & cache, size_t up, size_t down)
        : pool(cache), row_bytes{up, down}, head(prefill_head(cache.n_slots, cache.n_expert, up + down)),
          stride(head > 0 ? cache.n_expert + 1 : 0), history(cache.crf.size()) {
        if (head < 0 || !up || !down || up > SIZE_MAX - down || up + down > SIZE_MAX/stride) {
            throw std::invalid_argument("insufficient room for borrowed prefill banks");
        }
    }

    std::vector<prefill_copy> prestage(int64_t ordinal, int layer, uint32_t tokens, int override_k = -1) {
        auto & b = select(ordinal, layer);
        b.prestaged = predict(layer, tokens, override_k);
        const auto count = std::count(b.prestaged.begin(), b.prestaged.end(), uint8_t(1));
        b.ordinal = count ? ordinal : -1;
        b.layer = layer;
        if (!count) {
            return {};
        }
        totals.prestaged += size_t(count);
        return enqueue(ordinal, layer, b.prestaged, b.prestaged);
    }

    std::vector<prefill_copy> stage(int64_t ordinal, int layer, const std::vector<int> & ids) {
        auto & b = select(ordinal, layer);
        mask used(pool.n_expert, 0);
        for (int e : ids) {
            if (e < 0 || e >= pool.n_expert) {
                throw std::out_of_range("prefill id");
            }
            used[e] = 1;
        }
        mask copy = used;
        for (int e = 0; e < pool.n_expert; ++e) {
            if (used[e]) {
                ++totals.selected;
                ++history[pool.make_key(layer, e)];
                if (b.ordinal == ordinal && b.layer == layer && b.prestaged[e]) {
                    copy[e] = 0;
                    ++totals.prestage_hits;
                }
            }
        }
        b.ordinal = -1;
        return enqueue(ordinal, layer, copy, used);
    }

    const prefill_traffic & traffic() const { return totals; }

    // Run after both banks have drained. The guard write touches the final
    // slot of each used bank, so the complete range must be invalidated.
    void finish() {
        for (int i = 0; i < 2; ++i) {
            if (banks[i].guard_zeroed) {
                const int first = head + i*stride;
                pool.invalidate_range(first, first + stride);
            }
            banks[i] = {};
        }
    }
};

} // namespace chonk
