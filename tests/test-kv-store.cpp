// The KV store (src/llama-kv-store.*) on CPU tensors, no model: blocks copied and written, the file read back after an
// eviction, going back in the middle of a segment, a block written again, several sequences, cells out of order.

#include "../src/llama-kv-store.h"

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAILED: %s (line %d)\n", #c, __LINE__); return 1; } } while (0)

int main() {
    const int n_layers = 3, n_cells = 4096, k_row = 96, v_row = 160, n_strm = 2;
    ggml_init_params ip = { (size_t) n_layers*2*(n_strm + 1)*ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    std::vector<llama_kv_store::layer> layers;
    std::vector<ggml_tensor *> all;
    for (int l = 0; l < n_layers; ++l) {
        llama_kv_store::layer L;
        L.il = 3 + 4*l;
        L.k_row = k_row;
        L.v_row = v_row;
        for (int s = 0; s < n_strm; ++s) {
            ggml_tensor * k = ggml_new_tensor_2d(ctx, GGML_TYPE_I8, k_row, n_cells);
            ggml_tensor * v = ggml_new_tensor_2d(ctx, GGML_TYPE_I8, v_row, n_cells);
            L.k.push_back(k);
            L.v.push_back(v);
            all.push_back(k);
            all.push_back(v);
        }
        layers.push_back(L);
    }
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, ggml_backend_cpu_buffer_type());
    CHECK(buf != nullptr);
    // every byte of every cell different from every other
    uint32_t seed = 1;
    const auto fill = [&]() {
        for (ggml_tensor * t : all) {
            uint8_t * d = (uint8_t *) t->data;
            for (size_t i = 0; i < ggml_nbytes(t); ++i) {
                seed = seed*1664525u + 1013904223u;
                d[i] = (uint8_t) (seed >> 24);
            }
        }
    };
    fill();

    const std::string dir = (std::filesystem::temp_directory_path() / ("test-kv-store-" + std::to_string(rand()))).string();
    llama_kv_store::params p;
    p.dir        = dir;
    p.kpool      = 4;
    p.seg_blocks = 8;        // small segments: many of them
    p.n_seq      = 2;
    p.n_slots    = 3;        // fewer slots than segments: evictions and read-backs
    std::string why;
    auto st = llama_kv_store::create(p, layers, why);
    CHECK(st != nullptr);

    // sequence 0: 100 blocks in contiguous cells on stream 0; sequence 1: 30 blocks in reversed cells on stream 1
    const auto commit_range = [&](llama_seq_id seq, uint32_t b0, uint32_t b1, bool reversed) {
        for (uint32_t b = b0; b < b1; ++b) {
            uint32_t c[4];
            for (uint32_t k = 0; k < 4; ++k) {
                c[k] = reversed ? (uint32_t) (n_cells - 1 - (b*4 + k)) : 1000 + b*4 + k;
            }
            st->commit(seq, (uint32_t) seq, b, c);
        }
    };
    commit_range(0, 0, 60, false);
    commit_range(1, 0, 30, true);
    st->device_done();
    commit_range(0, 60, 100, false);
    st->device_done();
    CHECK(st->check(why));
    printf("first pass: %s\n", why.c_str());
    auto s1 = st->get_stats();
    CHECK(s1.blocks_copied == 130);
    CHECK(s1.segs_written >= 12);                // 100/8 = 12 complete segments of sequence 0, 3 of sequence 1

    // a committed block is handed over once
    commit_range(0, 10, 20, false);
    st->device_done();
    st->barrier();
    CHECK(st->get_stats().blocks_copied == 130);

    // going back to block 37 (the middle of segment 4); the cells change; blocks 37.. committed again
    st->barrier();
    st->seq_drop_from(0, 37);
    fill();                                       // every cell changed - only blocks >= 37 are committed again
    commit_range(0, 37, 70, false);
    st->device_done();
    // blocks < 37 hold the old cells: the check compares them with the new ones, so it must fail
    CHECK(!st->check(why));
    printf("old blocks against changed cells (must differ): %s\n", why.c_str());

    // the same cells as the store's blocks again: write the changed blocks (< 37) back to what the store holds
    st->barrier();
    st->seq_drop_from(0, 0);
    st->seq_drop_from(1, 0);
    commit_range(0, 0, 100, false);
    commit_range(1, 0, 30, true);
    st->device_done();
    CHECK(st->check(why));
    printf("after going back and committing again: %s\n", why.c_str());
    const auto s2 = st->get_stats();
    printf("copied %llu blocks, %llu segments written, %llu read back\n", (unsigned long long) s2.blocks_copied,
           (unsigned long long) s2.segs_written, (unsigned long long) s2.segs_read_back);

    // going back in the middle of an evicted segment, then the rest committed: the segment is read back from the file
    st->barrier();
    st->seq_drop_from(0, 5);
    commit_range(0, 5, 100, false);
    st->device_done();
    CHECK(st->check(why));
    CHECK(st->get_stats().segs_read_back > s2.segs_read_back);
    printf("after a cut inside an evicted segment: %s, %llu read back\n", why.c_str(),
           (unsigned long long) st->get_stats().segs_read_back);

    st.reset();

    // the RAM tier: slots grow until the whole chat is in RAM - every segment of 100 blocks stays in a slot
    {
        llama_kv_store::params p2 = p;
        p2.ram_tokens = 100*4;
        auto st2 = llama_kv_store::create(p2, layers, why);
        CHECK(st2 != nullptr);
        for (uint32_t b = 0; b < 100; ++b) {
            const uint32_t c[4] = { 1000 + b*4, 1001 + b*4, 1002 + b*4, 1003 + b*4 };
            st2->commit(0, 0, b, c);
        }
        st2->device_done();
        CHECK(st2->check(why));
        for (uint32_t iseg = 0; iseg < (100 + p.seg_blocks - 1)/p.seg_blocks; ++iseg) {
            CHECK(st2->segment_ram(0, iseg) != nullptr);
        }
        CHECK(st2->get_stats().segs_read_back == 0);
        printf("RAM tier: every segment in RAM (%.1f KiB of slots)\n", st2->ram_bytes()/1024.0);
    }
    std::error_code ec;
    CHECK(std::filesystem::is_empty(dir, ec));     // the files are removed with the store
    std::filesystem::remove_all(dir, ec);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    printf("all passed\n");
    return 0;
}
