// SPDX-License-Identifier: MIT
// These host checks need neither CUDA headers nor a model. Keep the
// reference calculations independent of the device launch wrappers.
#include "chonk_moe_cache_core.hpp"
#include "chonk_cuda_fill_kernels.cuh"
#include "chonk_gdp3_argmax.cuh"

#include <iostream>
#include <numeric>
#include <random>
#include <string>

namespace {
using namespace chonk;

void check(bool result, const char * expression, int line) {
    if (!result) {
        throw std::runtime_error("line " + std::to_string(line) + ": " + expression);
    }
}
#define CHECK(expr) check(bool(expr), #expr, __LINE__)

template<class Exception, class F>
void rejects(F action) {
    try {
        action();
    } catch (const Exception &) {
        return;
    }
    throw std::runtime_error("expected rejection");
}

// Verify both directions of the slot table, every link, and the empty
// prefix of class zero. Detect a cycle before following its next pointer.
void check_cache(const moe_cache_lru & cache) {
    std::vector<bool> visited(cache.n_slots);
    int filled = 0;
    for (int c = 0; c < cache.n_class; ++c) {
        int previous = -1;
        bool occupied = false;
        for (int s = cache.head[c]; s != -1; s = cache.next[s]) {
            CHECK(s >= 0 && s < cache.n_slots && !visited[s]);
            visited[s] = true;
            CHECK(cache.prev[s] == previous);
            CHECK(cache.list_of[s] == c);
            previous = s;
            const int key = cache.key_of[s];
            if (key == -1) {
                CHECK(!occupied && c == 0);
                continue;
            }
            occupied = true;
            ++filled;
            CHECK(key >= 0 && size_t(key) < cache.crf.size());
            CHECK(cache.slot_map[cache.key_layer(key)][cache.key_expert(key)] == s);
            CHECK(cache.class_of(key) == c);
        }
        CHECK(previous == cache.tail[c]);
    }
    CHECK(std::count(visited.begin(), visited.end(), true) == cache.n_slots);
    CHECK(filled == cache.n_filled);
    for (size_t layer = 0; layer < cache.slot_map.size(); ++layer) {
        CHECK(cache.slot_map[layer].size() == size_t(cache.n_expert));
        for (int e = 0; e < cache.n_expert; ++e) {
            const int s = cache.slot_map[layer][e];
            CHECK(s >= 0);
            if (s < cache.n_slots) {
                CHECK(cache.key_of[s] == cache.make_key(int(layer), e));
            }
        }
    }
}

void test_residency() {
    moe_cache_lru cache;
    cache.init(2, 8, 3);
    uint32_t carry = 0;
    auto first = plan_decode(cache, 0, {5, 1, 3, 1}, 2, 640, carry);
    CHECK(first.hits == 0 && first.fills.size() == 3 && first.h2d_bytes == 1920);
    CHECK(cache.key_of == std::vector<int32_t>({1, 3, 5}));
    CHECK(cache.clock[0] == 2 && cache.crf[1] == 1.0f);
    CHECK(first.routes == std::vector<int32_t>({
         2,  0,  1,  0,    5,  1,  3, -1,   -1, -1, -1, -1,
         2,  0,  1,  0,   -1, -1, -1, -1}));
    // The oldest row is selected last. Protect it before assigning the miss.
    auto second = plan_decode(cache, 0, {7, 1}, 2, 640, carry);
    CHECK(second.hits == 1 && second.h2d_bytes == 640);
    CHECK(second.routes[5] == 0 && second.routes[6] == 1);
    CHECK(cache.key_of == std::vector<int32_t>({1, 7, 5}));
    CHECK(cache.slot_map[0][3] == cache.empty);
    check_cache(cache);

    // Keys include the layer. Selecting expert 5 in layer 1 must not pin
    // the older copy with the same expert number in layer 0.
    plan_decode(cache, 1, {5}, 1, 640, carry);
    CHECK(cache.slot_map[0][5] == cache.empty && cache.slot_map[1][5] == 2);
    CHECK(cache.clock[0] == 3 && cache.clock[1] == 1);
    const auto before = cache.key_of;
    rejects<std::length_error>([&] { plan_decode(cache, 1, {1, 2, 3, 4}, 4, 1, carry); });
    rejects<std::invalid_argument>([&] { plan_decode(cache, 0, {0, 1, 2}, 2, 1, carry); });
    rejects<std::out_of_range>([&] { plan_decode(cache, 0, {8}, 1, 1, carry); });
    CHECK(cache.key_of == before && cache.clock[1] == 1);
    cache.seen_gen = UINT32_MAX;
    CHECK(plan_decode(cache, 1, {5}, 1, 640, carry).hits == 1);
    CHECK(cache.seen_gen == 1);
    cache.invalidate_range(1, 3);
    CHECK(cache.n_filled == 1 && cache.head[0] == 1 && cache.next[1] == 2);
    check_cache(cache);
    const auto previous = cache.crf;
    cache.reset_slots(12);
    CHECK(cache.crf == previous && cache.n_filled == 0);
    check_cache(cache);
}

void test_frequency() {
    moe_cache_lru cache;
    cache.init(1, 6, 2);
    uint32_t carry = 0;
    for (int i = 0; i < 8; ++i) {
        plan_decode(cache, 0, {1}, 1, 128, carry);
    }
    CHECK(cache.class_of(1) == 2);
    plan_decode(cache, 0, {2}, 1, 128, carry);
    // Age two at class two scores 0.5. The younger class-zero row scores 1.
    plan_decode(cache, 0, {3}, 1, 128, carry);
    CHECK(cache.key_of == std::vector<int32_t>({1, 3}));
    CHECK(cache.crf[2] == 1.0f);
    cache.invalidate_range(0, 2);
    std::vector<int32_t> batch(128, 4);
    plan_decode(cache, 0, batch, 1, 128, carry);
    plan_decode(cache, 0, {4}, 1, 128, carry);
    CHECK(cache.crf[4] == 1.5f);
    const auto tables = cache.device_tables();
    CHECK(tables.size() == size_t(cache.n_decay + cache.n_class));
    CHECK(tables[0] == 1.0f && tables[128] == 0.5f);
    for (int c = 1; c < cache.n_class; ++c) {
        const float boundary = tables[cache.n_decay + c];
        CHECK(cache.class_of_crf(boundary) == c);
        CHECK(cache.class_of_crf(std::nextafter(boundary, 0.0f)) == c - 1);
    }
    CHECK(std::fma(std::ldexp(1.0f, cache.n_class), cache.decay(cache.n_decay), 1.0f) == 1.0f);
    check_cache(cache);

    // Tie across frequency classes. A class-one row at age two and a
    // class-zero row at age one have equal scores. The lower class loses.
    cache.init(1, 6, 2);
    for (int i = 0; i < 3; ++i) {
        plan_decode(cache, 0, {0}, 1, 128, carry);
    }
    CHECK(cache.class_of(0) == 1);
    plan_decode(cache, 0, {1}, 1, 128, carry);
    plan_decode(cache, 0, {2}, 1, 128, carry);
    CHECK(cache.key_of == std::vector<int32_t>({0, 2}));
    check_cache(cache);
}

void test_cpu_share() {
    moe_cache_lru cache;
    cache.init(1, 12, 4);
    uint32_t carry = 0;
    auto warm = plan_decode(cache, 0, {0, 1, 2, 3}, 4, 256, carry, 65536, 2);
    CHECK(warm.cpu.empty() && warm.fills.size() == 4);
    auto a = plan_decode(cache, 0, {4}, 1, 256, carry, 32768, 1);
    CHECK(a.h2d_bytes == 256 && carry == 32768);
    auto b = plan_decode(cache, 0, {5}, 1, 256, carry, 32768, 1);
    CHECK(b.routes == std::vector<int32_t>({4, -1, -1, -1, 5}));
    CHECK(b.h2d_bytes == 0 && b.cpu.size() == 1 && carry == 0);

    // A zero row may be reused by disjoint tokens. Two experts on the
    // same token may not collide, even when the requested share is 100%.
    auto separate = plan_decode(cache, 0, {6, 7}, 1, 256, carry, 65536, 1);
    CHECK(separate.cpu.size() == 2 && separate.routes[0] == separate.routes[1]);
    auto together = plan_decode(cache, 0, {8, 9}, 2, 256, carry, 65536, 1);
    CHECK(together.cpu.size() == 1 && together.cpu[0].expert == 8);
    CHECK(together.fills.size() == 1 && together.fills[0].expert == 9);
    CHECK(together.h2d_bytes == 256);
    auto hotter = plan_decode(cache, 0, {8, 10}, 2, 256, carry, 32768, 1);
    CHECK(hotter.cpu[0].expert == 10 && hotter.fills[0].expert == 8);
    check_cache(cache);

    // Exercise bit 63 of the per-token mask and the all-bits-set path.
    // With 65 simultaneous cold experts, exactly one must be copied.
    cache.init(1, 130, 65);
    std::vector<int32_t> experts(65);
    std::iota(experts.begin(), experts.end(), 0);
    plan_decode(cache, 0, experts, 65, 1024, carry);
    std::iota(experts.begin(), experts.end(), 65);
    const auto full = plan_decode(cache, 0, experts, 65, 1024, carry, 65536, 64);
    CHECK(full.cpu.size() == 64 && full.fills.size() == 1);
    CHECK(full.cpu.back().slot == 128 && full.fills.front().expert == 129);
    CHECK(full.h2d_bytes == 1024 && cache.token_zero.front() == UINT64_MAX);
    CHECK(cache.slot_map[0][129] < cache.n_slots);
    const auto saved = cache.key_of;
    rejects<std::invalid_argument>([&] {
        plan_decode(cache, 0, experts, 65, 1024, carry, 65536, 65);
    });
    CHECK(cache.key_of == saved);
    check_cache(cache);
}

// Replay router batches through a physical bank. The second plane must
// contain exactly one copy per miss, and no copy may evict a selected hit.
void test_router_trace() {
    std::mt19937 random(35028);
    moe_cache_lru cache;
    cache.init(4, 37, 17);
    std::vector<int> bank(cache.n_slots, -1);
    std::array<uint32_t, 4> carry{};
    for (int step = 0; step < 1200; ++step) {
        const int layer = step%4;
        const int width = 1 + int(random()%4);
        const int tokens = 1 + int(random()%4);
        std::vector<int32_t> ids(size_t(width)*tokens);
        for (auto & id : ids) {
            id = int(random()%37);
        }
        const auto plan = plan_decode(cache, layer, ids, width, 8192, carry[layer], 16384, 2);
        const size_t n = ids.size();
        std::vector<bool> copied(cache.n_expert);
        for (size_t i = 0; i < n; ++i) {
            const int expert = plan.routes[n + i];
            if (expert >= 0) {
                CHECK(expert == ids[i] && !copied[expert]);
                copied[expert] = true;
                bank.at(plan.routes[i]) = cache.make_key(layer, expert);
            }
        }
        CHECK(size_t(std::count(copied.begin(), copied.end(), true)) == plan.fills.size());
        CHECK(plan.h2d_bytes == 8192*plan.fills.size());
        for (size_t i = 0; i < n; ++i) {
            const int slot = plan.routes[i];
            if (slot >= cache.n_slots) {
                CHECK(plan.routes[4*n + i] == ids[i]);
                for (size_t j = (i/width)*width; j < i; ++j) {
                    CHECK(ids[j] == ids[i] || plan.routes[j] != slot);
                }
            } else {
                CHECK(bank.at(slot) == cache.make_key(layer, ids[i]));
                CHECK(plan.routes[(copied[ids[i]] ? 3 : 2)*n + i] == slot);
            }
        }
        CHECK(bank == cache.key_of);
        check_cache(cache);
    }
}

void test_prefill() {
    using kind = prefill_copy::kind;
    constexpr size_t mib = 1024*1024;
    constexpr size_t up = 80*mib, down = 48*mib;
    CHECK(prefill_head(26, 8, up + down) == 8);
    CHECK(prefill_head(26, 8, up + down - 1) == -1);
    CHECK(prefill_head(18, 8, up + down) == -1);
    moe_cache_lru cache;
    cache.init(3, 8, 26);
    uint32_t carry = 0;
    plan_decode(cache, 0, {1, 2}, 2, up + down, carry);
    plan_decode(cache, 1, {0, 1, 2, 3, 4, 5, 6, 7}, 8, up + down, carry);
    prefill_queue queue(cache, up, down);
    const auto predicted = queue.prestage(0, 0, 512, 2);
    CHECK(predicted.size() == 6);
    CHECK(predicted[0].source == kind::device && predicted[0].source_row == 0);
    CHECK(predicted[0].destination_row == 9 && predicted[0].bytes == 2*up);
    CHECK(predicted[1].source == kind::zero && predicted[1].bytes == 512);
    CHECK(predicted[2].source == kind::zero && predicted[2].destination_row == 16);
    CHECK(predicted[5].weight == 1 && predicted[5].bytes == down);
    CHECK(queue.traffic().h2d == 0 && queue.traffic().d2d == 2*(up + down));

    const auto demand = queue.stage(0, 0, {0, 1, 2, 4, 4});
    CHECK(demand.size() == 4 && demand[0].source == kind::host);
    CHECK(demand[0].bytes == up); // row 1 was already staged
    CHECK(demand[1].bytes == up + 512 && demand[1].source_row == 4);
    CHECK(queue.traffic().h2d == 2*(up + down) + 1024);
    CHECK(queue.traffic().selected == 4 && queue.traffic().prestage_hits == 2);
    CHECK(queue.traffic().reused == 2 && queue.traffic().misses == 2);

    // The last two resident keys of layer 1 lie in borrowed storage.
    // Even before invalidation they must not be used as D2D sources.
    const auto tail = queue.stage(1, 1, {6, 7});
    CHECK(tail[0].source == kind::host && tail[0].destination_row == 23);
    CHECK(tail[0].bytes == 2*up && tail[1].destination_row == 25);
    CHECK(queue.prestage(2, 2, 512, 0).empty());
    const auto cold = queue.prestage(2, 2, 512);
    CHECK(cold[0].source_row == 0 && cold[0].bytes == 4*up + 512);
    CHECK(queue.stage(2, 2, {6, 6})[0].source_row == 6);
    const auto hot = queue.prestage(4, 2, 512, 1);
    CHECK(hot[0].source_row == 6);
    // Overwriting a bank invalidates its old prediction, even when the
    // expert happens to be the same on the following use of the bank.
    CHECK(queue.stage(6, 2, {6}).size() == 2); // same bank, different ordinal
    rejects<std::out_of_range>([&] { queue.stage(7, 0, {-1}); });
    const auto resident_subset = queue.prestage(7, 0, 512, 1);
    CHECK(resident_subset.size() == 4);
    CHECK(resident_subset[0].source == kind::device);
    CHECK(resident_subset[0].source_row == 0 && resident_subset[0].bytes == up);
    CHECK(queue.stage(7, 0, {1}).empty());
    queue.finish();
    CHECK(cache.n_filled == 8 && cache.slot_map[1][6] == cache.empty);
    CHECK(cache.slot_map[0][1] == 0 && cache.slot_map[0][2] == 1);
    check_cache(cache);
}

void test_fill_geometry() {
    CHECK(cache_parse_fill_ctas(nullptr) == 2 && cache_parse_fill_ctas("") == 2);
    CHECK(cache_parse_fill_ctas("1") == 2 && cache_parse_fill_ctas("08") == 8);
    CHECK(cache_parse_fill_ctas("+5") == 2 && cache_parse_fill_ctas("19 ") == 2);
    CHECK(cache_parse_fill_ctas("999999999999999999999999") == 64);
    CHECK(cache_parse_fill_ctas("99999999999999999999999x") == 2);
    for (int blocks : {2, 7, 64}) {
        const size_t stride = size_t(blocks)*cache_block_size;
        for (size_t bytes : std::array<size_t, 7>{1, 15, 16, 17, stride*16, 64*stride - 1, 80*stride + 7}) {
            for (bool aligned : {false, true}) {
                std::vector<uint8_t> writes(bytes);
                size_t vectors = 0;
                visit_fill_row(bytes, aligned, blocks, [&](size_t thread, size_t offset, size_t width) {
                    CHECK(offset + width <= bytes && thread < stride);
                    if (width == 16) {
                        CHECK(aligned && offset%16 == 0 && (offset/16)%stride == thread);
                        ++vectors;
                    } else {
                        CHECK(width == 1);
                        CHECK((offset - (aligned ? bytes/16*16 : 0))%stride == thread);
                    }
                    for (size_t i = 0; i < width; ++i) {
                        CHECK(++writes[offset + i] == 1);
                    }
                });
                CHECK(vectors == (aligned ? bytes/16 : 0));
                CHECK(std::find(writes.begin(), writes.end(), 0) == writes.end());
            }
        }
    }
}

void test_streams() {
    fill_streams streams;
    CHECK(streams.enqueue(0, 10) == 0);
    CHECK(streams.enqueue(1, 11) == 1);
    CHECK(streams.enqueue(2, 12) == 2);
    CHECK(streams.enqueue(3, 13) == 0);
    CHECK(streams.enqueue(4, 14) == 1);
    std::vector<int> waits;
    auto wait = [&](int stream) { waits.push_back(stream); };
    streams.join_for([](int op) { return op < 3; }, [](int rows) { return rows >= 12; }, wait);
    CHECK(waits == std::vector<int>({2}));
    CHECK(streams.enqueue(5, 15) == 2);
    waits.clear();
    streams.drain(wait);
    CHECK(waits == std::vector<int>({0, 1, 2}));
    streams.drain(wait);
    CHECK(waits.size() == 3 && streams.enqueue(6, 16) == 0);
}

void test_graph_shapes() {
    CHECK(graph_shapes::active_slots(nullptr) == 128);
    CHECK(graph_shapes::active_slots("0") == 128);
    CHECK(graph_shapes::active_slots("-4") == 128);
    CHECK(graph_shapes::active_slots("2x") == 128);
    CHECK(graph_shapes::active_slots("  +9") == 9);
    CHECK(graph_shapes::active_slots("129") == 128);
    graph_shapes shapes(nullptr);
    graph_node nodes[] = {{7, {8, 1, 1, 1}}, {3, {1, 1, 1, 1}}, {8, {8, 1, 1, 1}}};
    std::array<graph_shapes::slot *, 128> entries{};
    for (int i = 0; i < 128; ++i) {
        nodes[1].ne[1] = i + 1;
        auto & entry = shapes.select(nodes, nodes, 3, i + 1, 42);
        CHECK(!entry.captured);
        shapes.commit(entry, i + 1);
        entries[i] = &entry;
    }
    CHECK(shapes.evictions == 0);
    nodes[1].ne[1] = 1;
    CHECK(&shapes.select(nodes, nodes, 3, 1, 42) == entries[0]);
    nodes[1].ne[1] = 129;
    auto & replacement = shapes.select(nodes, nodes, 3, 129, 42);
    CHECK(&replacement == entries[1] && !replacement.captured && shapes.evictions == 1);
    shapes.commit(replacement, 129);
    CHECK(&shapes.select(nodes, nodes, 3, 0, 42) == &replacement);
    CHECK(!shapes.select(nodes, nodes, 3, 129, 43).captured);
    CHECK(shapes.evictions == 1);

    graph_shapes single("1");
    auto & slot = single.select(nodes, nodes, 3, 0, 1);
    single.commit(slot, 0);
    const auto hash = slot.shape;
    nodes[1].op += 1;
    CHECK(single.select(nodes, nodes, 3, 0, 1).shape != hash);
    CHECK(single.evictions == 1);
    single.commit(slot, 1);
    CHECK(!single.select(nodes + 1, nodes, 3, 1, 1).captured);
    rejects<std::invalid_argument>([&] { single.select(nodes, nodes, 0, 0, 1); });
}

void test_argmax() {
    constexpr float inf = std::numeric_limits<float>::infinity();
    constexpr float nan = std::numeric_limits<float>::quiet_NaN();
    CHECK(argmax_threads(1) == 32 && argmax_threads(33) == 64);
    CHECK(argmax_threads(1025) == 1024);
    auto compare = [](const std::vector<float> & values, int stride) {
        std::vector<float> logits(values.size()*stride, std::numeric_limits<float>::infinity());
        int winner = 0;
        for (size_t i = 0; i < values.size(); ++i) {
            logits[i*stride] = values[i];
            if (values[i] > values[winner]) {
                winner = int(i);
            }
        }
        CHECK(greedy_host(logits.data(), int(values.size()), stride) == winner);
    };
    compare({nan, inf, 3.0f}, 1);
    compare({-inf, nan, -inf}, 3);
    compare({0.0f, -0.0f, nan}, 2);
    compare({-inf, nan, inf, inf}, 1);
    std::mt19937 random(1234);
    for (int n : {1, 31, 32, 33, 63, 64, 65, 511, 1023, 1024, 1025, 4099, 131072}) {
        std::vector<float> values(n, -inf);
        compare(values, 1);
        for (auto & value : values) {
            value = float(random()%23);
        }
        compare(values, 3);
        if (n > 1024) {
            // The smaller index is in the final lane of the second warp.
            values[63] = values[64] = values[1024] = inf;
            compare(values, 2);
        }
    }
    rejects<std::invalid_argument>([] { argmax_threads(0); });
    rejects<std::invalid_argument>([] { argmax_threads(INT32_MAX); });
}

// Independent double-precision, token-major oracle. Unlike the CUDA lane
// model this works on an entire matrix and saves every chronological state.
void test_gdp3() {
    constexpr int heads = 2, batch = 2, columns = 64, tokens = 5, slots = 3;
    constexpr int keys = 128;
    const auto args = compact_args(heads, columns, tokens, slots);
    const gdp_layout layout(args, batch);
    CHECK(layout.state_values == batch*heads*columns*keys);
    CHECK(layout.output_values == batch*tokens*heads*columns);
    const auto nemo = gdp_layout(compact_args(24, 64, 3, 3), 1);
    CHECK(32*nemo.state_values*sizeof(float) == 24*1024*1024);
    std::mt19937 random(2026);
    auto samples = [&](size_t n) {
        std::vector<float> data(n);
        for (float & value : data) {
            value = float(int(random()%257) - 128)/1024.0f;
        }
        return data;
    };
    constexpr size_t rows = batch*tokens*heads;
    const auto q = samples(rows*keys);
    const auto k = samples(3*rows*keys);
    const auto v = samples(3*rows*columns);
    const auto gate = samples(rows);
    const auto beta = samples(3*rows);
    const auto initial = samples(layout.state_values);
    std::vector<float> output(layout.total_values, std::numeric_limits<float>::quiet_NaN());
    gdp3_host(q.data(), k.data(), v.data(), gate.data(), beta.data(), initial.data(),
              output.data(), args, batch);
    // Model a view into interleaved projection outputs. In particular, the
    // distance between updates is independent of the token stride. Poison
    // all gaps so accidentally flattening either dimension propagates NaNs.
    auto padded = args;
    padded.sv1 += 5;
    padded.sv2 = heads*padded.sv1 + 11;
    padded.sv3 = 3*padded.sv2 + 13;
    padded.ss1 += 7;
    padded.ss2 = columns*padded.ss1 + 3;
    padded.ss3 = heads*padded.ss2 + 19;
    const float poison = std::numeric_limits<float>::quiet_NaN();
    std::vector<float> strided_v(batch*tokens*padded.sv3, poison);
    std::vector<float> strided_state(batch*padded.ss3, poison);
    for (int b = 0; b < batch; ++b) {
        for (int h = 0; h < heads; ++h) {
            for (int j = 0; j < columns; ++j) {
                const size_t original_row = (size_t(b)*heads + h)*columns + j;
                const auto target = b*padded.ss3 + h*padded.ss2 + j*padded.ss1;
                std::copy_n(initial.data() + original_row*keys, keys, strided_state.data() + target);
            }
            for (int t = 0; t < tokens; ++t) {
                for (int r = 0; r < 3; ++r) {
                    const size_t token = size_t(b)*tokens + t;
                    const size_t update = (token*3 + r)*heads + h;
                    const size_t target = token*padded.sv3 + r*padded.sv2 + h*padded.sv1;
                    std::copy_n(v.data() + update*columns, columns, strided_v.data() + target);
                }
            }
        }
    }
    std::vector<float> from_views(layout.total_values, poison);
    gdp3_host(q.data(), k.data(), strided_v.data(), gate.data(), beta.data(), strided_state.data(),
              from_views.data(), padded, batch);
    CHECK(from_views == output);

    std::vector<double> state(initial.begin(), initial.end());
    std::vector<std::vector<double>> history;
    for (int t = 0; t < tokens; ++t) {
        for (int b = 0; b < batch; ++b) {
            for (int h = 0; h < heads; ++h) {
                const size_t row = (b*tokens + t)*heads + h;
                double * matrix = state.data() + (b*heads + h)*columns*keys;
                for (int i = 0; i < columns*keys; ++i) {
                    matrix[i] *= std::exp(double(gate[row]));
                }
                for (int r = 0; r < 3; ++r) {
                    const size_t update = ((b*tokens + t)*3 + r)*heads + h;
                    const auto key = k.data() + update*keys;
                    for (int j = 0; j < columns; ++j) {
                        double * s = matrix + j*keys;
                        const double dot = std::inner_product(s, s + keys, key, 0.0);
                        const double delta = beta[update]*(v[update*columns + j] - dot);
                        for (int i = 0; i < keys; ++i) {
                            s[i] += delta*key[i];
                        }
                    }
                }
                for (int j = 0; j < columns; ++j) {
                    const double * s = matrix + j*keys;
                    const double dot = std::inner_product(s, s + keys, q.data() + row*keys, 0.0);
                    CHECK(std::abs(output[row*columns + j] - dot/std::sqrt(double(keys))) < 1e-6);
                }
            }
        }
        history.push_back(state);
    }
    const size_t per_sequence = layout.state_values/batch;
    const auto original = output;
    for (int d = 0; d < slots; ++d) {
        const auto & expected = history[tokens - 1 - d];
        for (size_t i = 0; i < layout.state_values; ++i) {
            CHECK(std::abs(output[layout.output_values + d*layout.state_values + i] - expected[i]) < 1e-6);
        }
    }
    // Roll back different amounts without changing the other sequence,
    // the logits, or any of the saved earlier snapshots.
    layout.restore(output.data(), 0, 0);
    CHECK(output == original);
    layout.restore(output.data(), 0, 2);
    layout.restore(output.data(), 1, 1);
    for (int b = 0; b < batch; ++b) {
        const size_t restored = layout.output_values + b*per_sequence;
        const size_t saved = restored + (2 - b)*layout.state_values;
        CHECK(std::equal(output.data() + restored, output.data() + restored + per_sequence, original.data() + saved));
    }
    CHECK(std::equal(output.begin(), output.begin() + layout.output_values, original.begin()));
    const size_t earlier = layout.output_values + layout.state_values;
    CHECK(std::equal(output.begin() + earlier, output.end(), original.begin() + earlier));
    rejects<std::out_of_range>([&] { layout.restore(output.data(), 0, slots); });
    rejects<std::out_of_range>([&] { layout.restore(output.data(), batch, 0); });
    rejects<std::invalid_argument>([] { compact_args(1, 63, 3, 3); });
    rejects<std::invalid_argument>([] { compact_args(1, 64, 2, 3); });
    rejects<std::overflow_error>([] { compact_args(65535, 262140, INT32_MAX, INT32_MAX); });
}
} // namespace

int main() {
    try {
        test_residency();
        test_frequency();
        test_cpu_share();
        test_router_trace();
        test_prefill();
        test_fill_geometry();
        test_streams();
        test_graph_shapes();
        test_argmax();
        test_gdp3();
        std::cout << "10 host tests passed\n";
        return 0;
    } catch (const std::exception & error) {
        std::cerr << "chonk_selftest: " << error.what() << '\n';
        return 1;
    }
}
