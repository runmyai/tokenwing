#include "llama-memory-hybrid-idx.h"

#include "llama-impl.h"
#include "llama-batch.h"
#include "llama-io.h"
#include "llama-model.h"
#include "llama-moe-stream.h"
#include "llama-os-file.h"

#include <algorithm>
#include <cinttypes>
#include <cassert>
#include <cmath>
#include <cstring>
#include <iterator>
#include <map>
#include <stdexcept>
#include <type_traits>

//
// llama_memory_hybrid_idx
//

// The indexer's store: per sparse-attention layer, the pooled keys and the raw-key ring (see get_idx_pooled)
struct llama_memory_hybrid_idx::idx_store {
    std::map<int32_t, std::pair<ggml_tensor *, ggml_tensor *>> layers; // model layer -> (pooled, raw)

    uint32_t pool_rows = 0; // rows per sequence region of pooled
    uint32_t raw_rows  = 0; // rows per sequence region of raw
    uint32_t spare_row = 0; // the first spare row of pooled
    uint32_t zero_row  = 0; // the last row of pooled, never written

    ggml_tensor * tab = nullptr; // the block table, see get_idx_tab

    llama_memory_bufs bufs;

    explicit idx_store(bool no_alloc) : bufs(no_alloc) {}
};

llama_memory_hybrid_idx::llama_memory_hybrid_idx(
        const llama_model & model,
                     bool   no_alloc,
                            /* attn */
                ggml_type   type_k,
                ggml_type   type_v,
                     bool   v_trans,
                 uint32_t   kv_size,
                 uint32_t   n_swa,
           llama_swa_type   swa_type,
                            /* recurrent */
                ggml_type   type_r,
                ggml_type   type_s,
                 uint32_t   rs_size,
                            /* common */
                 uint32_t   n_seq_max,
                 uint32_t   n_rs_seq,
                     bool   offload,
                     bool   unified,
                 uint32_t   n_ubatch,
                            /* layer filters */
    const layer_filter_cb & filter_attn,
    const layer_filter_cb & filter_recr,
    const layer_filter_cb & filter_idx,
       const std::string & kv_store_dir,
     std::function<bool()> kv_store_io_busy,
     std::unique_ptr<llama_kvc_parts> kvc_parts) :
    llama_memory_hybrid(
        model,
        no_alloc,
        type_k, type_v, v_trans, kv_size, n_swa, swa_type,
        type_r, type_s, rs_size,
        n_seq_max, n_rs_seq, offload, unified,
        filter_attn, filter_recr),
    hparams_idx(model.hparams) {
    if (filter_idx == nullptr) {
        return;
    }

    const uint32_t kpool = hparams_idx.indexer_kpool;
    const int64_t  dim   = hparams_idx.indexer_head_size;
    // pools are cells in sequence order, which a token's rank gives (the raw ring and the store rows rely on it)
    GGML_ASSERT(kpool > 0 && hparams_idx.indexer_kpool_by_order);

    // the attention cache's cells per stream (a unified cache has one stream that every sequence can fill)
    const uint32_t n_cells = get_mem_attn()->get_size();

    store = std::make_unique<idx_store>(no_alloc);
    auto & st = *store;

    // a sequence holds at most n_cells / kpool complete pools; + 64 room for the padded scan view
    st.pool_rows = n_cells/kpool + 64;
    // the raw keys pooling can still need: a whole ubatch, the kpool - 1 tokens of the block before it, and the
    // n_rs_seq tokens a rollback can take back (its stale pools are pooled again from here)
    st.raw_rows  = GGML_PAD(n_ubatch + kpool + n_rs_seq, kpool);
    // a ubatch pads its new pools up to n_ubatch / kpool + one per sequence (kpool_build_state): each padded entry
    // writes a row of its own
    st.spare_row = st.pool_rows*n_seq_max;
    st.zero_row  = st.spare_row + n_ubatch/kpool + n_seq_max + 1;
    const int64_t n_rows_pooled = (int64_t) st.zero_row + 1;
    const int64_t n_rows_raw    = (int64_t) st.raw_rows*n_seq_max;

    struct buft_cmp {
        bool operator()(ggml_backend_buffer_type_t a, ggml_backend_buffer_type_t b) const {
            return strcmp(ggml_backend_buft_name(a), ggml_backend_buft_name(b)) < 0;
        }
    };
    std::map<ggml_backend_buffer_type_t, ggml_context_ptr, buft_cmp> ctx_map;

    for (uint32_t il = 0; il < hparams_idx.n_layer_all; ++il) {
        if (!filter_idx(il)) {
            continue;
        }
        // on the layer's device, as the attention cache's own rows
        ggml_backend_buffer_type_t buft = offload ? ggml_backend_dev_buffer_type(model.dev_layer(il)) : ggml_backend_cpu_buffer_type();
        auto it = ctx_map.find(buft);
        if (it == ctx_map.end()) {
            ggml_init_params params = { (2u*hparams_idx.n_layer_all + 1)*ggml_tensor_overhead(), nullptr, true };
            it = ctx_map.emplace(buft, ggml_context_ptr(ggml_init(params))).first;
            if (!it->second) {
                throw std::runtime_error("failed to create ggml context for the indexer store");
            }
        }
        ggml_tensor * pooled = ggml_new_tensor_2d(it->second.get(), type_k, dim, n_rows_pooled);
        ggml_tensor * raw    = ggml_new_tensor_2d(it->second.get(), type_k, dim, n_rows_raw);
        ggml_format_name(pooled, "idx_pooled_l%d", il);
        ggml_format_name(raw,    "idx_raw_l%d",    il);
        st.layers[(int32_t) il] = { pooled, raw };
        if (st.tab == nullptr) {
            st.tab = ggml_new_tensor_2d(it->second.get(), GGML_TYPE_F32, kpool, n_rows_pooled);
            ggml_set_name(st.tab, "idx_tab");
        }
    }

    // zeroed at allocation (llama_memory_bufs::emplace): the rows the scan reads but no pool wrote stay finite
    for (auto & [buft, ctx] : ctx_map) {
        ggml_backend_buffer_t buf = st.bufs.emplace(std::move(ctx), buft, "indexer store");
        LLAMA_LOG_INFO("%s: %10s indexer store size = %8.2f MiB (%zu layers, %u pooled + %u raw rows per sequence, %u seqs)\n",
                __func__, ggml_backend_buffer_name(buf), ggml_backend_buffer_get_size(buf)/1024.0/1024.0,
                st.layers.size(), st.pool_rows, st.raw_rows, n_seq_max);
    }

    // the KV store: the sparse-attention layers' K / V, block by block, in RAM and in a file per sequence
    if (!kv_store_dir.empty() && !no_alloc) {
        std::vector<llama_kv_store::layer> kl;
        std::string why;
        for (const auto & [il, t] : st.layers) {
            llama_kv_store::layer l;
            l.il = il;
            if (!get_mem_attn()->get_layer_tensors(il, l.k, l.v) || l.k.empty() || !l.k[0] || !l.v[0]) {
                continue;
            }
            l.k_row = l.k[0]->nb[1];
            l.v_row = l.v[0]->nb[1];
            kl.push_back(std::move(l));
        }
        if (kvc_parts) {
            // the card cache's slots: each block copied from the slot the device gave it (a step that moves blocks waits for the
            // store's copies first: kv_store_wait)
            kl.clear();
            for (const auto & [il, x] : kvc_parts->layers) {
                llama_kv_store::layer l;
                l.il        = il;
                l.k_row     = x.k_pool->nb[1];
                l.v_row     = x.v_pool->nb[1];
                l.where     = x.where;
                l.pool_k    = x.k_pool;
                l.pool_v    = x.v_pool;
                l.pool_row0 = st.raw_rows;
                l.ram_k     = (const uint8_t *) x.ram_k->data;
                l.ram_v     = (const uint8_t *) x.ram_v->data;
                l.stage_k   = kvc_parts->stage_k;
                l.stage_v   = kvc_parts->stage_v;
                kl.push_back(std::move(l));
            }
        }
        if (!kvc_parts) {
            // (without the card cache a saved state holds the rows itself and nothing reads the copies: the writes would be idle
            // work on the drive)
            why = "it serves the KV card cache, which is off here";
        } else {
            llama_kv_store::params kp;
            kp.dir     = kv_store_dir;
            kp.kpool   = kpool;
            kp.n_seq   = n_seq_max;
            kp.io_busy = std::move(kv_store_io_busy);
            const ggml_tensor * t0 = kl.empty() ? nullptr : kl[0].where ? kl[0].pool_k : kl[0].k[0];
            if (t0 && t0->buffer) {
                ggml_backend_dev_t dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(t0->buffer));
                if (dev && ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU) {
                    kp.host_buft = ggml_backend_dev_host_buffer_type(dev);
                }
            }
            kv_store = llama_kv_store::create(kp, std::move(kl), why);
        }
        if (kv_store) {
            LLAMA_LOG_INFO("%s: KV store in '%s': %.1f MiB segments, %.1f MiB of RAM slots\n", __func__, kv_store_dir.c_str(),
                    kv_store->seg_bytes()/1024.0/1024.0, kv_store->ram_bytes()/1024.0/1024.0);
        } else {
            if (kvc_parts) {
                LLAMA_LOG_WARN("%s: no KV store: %s\n", __func__, why.c_str());
            } else {
                LLAMA_LOG_INFO("%s: no KV store: %s\n", __func__, why.c_str());
            }
        }
    }

    if (kvc_parts) {
        // the card cache: the layers keep their attention cache K / V only for a test that compares
        for (auto & [il, x] : kvc_parts->layers) {
            std::vector<ggml_tensor *> k, v;
            if (kvc_parts->keep_full && get_mem_attn()->get_layer_tensors(il, k, v) && k.size() == 1) {
                x.k_full = k[0];
                x.v_full = v[0];
            }
        }
        kvc          = std::move(kvc_parts->layers);
        kvc_stage_k  = kvc_parts->stage_k;
        kvc_stage_v  = kvc_parts->stage_v;
        kvc_stage_have = kvc_parts->stage_have;
        kvc_ctxs     = std::move(kvc_parts->ctxs);
        kvc_bufs     = std::move(kvc_parts->bufs);
        kvc_slots    = kvc_parts->n_slots;
        kvc_ram_slots = kvc_parts->n_ram_slots;
        kvc_sync     = std::move(kvc_parts->sync);
        kvc_blocks   = kvc_parts->n_blocks;
        kvc_ram_rows = kvc_parts->n_ram;
        kvc_owns     = !kvc_parts->keep_full;
        kvc_ok.fill(true);
        GGML_ASSERT(store && kvc_parts->n_ram > 0 && "the card cache needs the indexer's store");
        if (kvc_parts->ssd) {
            if (!kv_store || !kvc_stage_k) {
                GGML_ABORT("the KV on the SSD needs the KV store (a usable --kv-store-dir) and the layer image");
            }
            kvc_ssd = true;
            // (small reads in flight: the drive answers more of them per second the more are queued - 16 readers + this thread;
            // none when the card holds every block: nothing is ever read back)
            const int n_w = kvc_blocks <= kvc_slots ? 0 :
                (int) std::max(2u, std::min(16u, std::thread::hardware_concurrency() > 4 ? std::thread::hardware_concurrency() - 4 : 2u));
            kvc_tmp.resize((size_t) n_w + 1);
            for (auto & t : kvc_tmp) {
                t.resize(3*kv_store->read_tmp_bytes(kv_store->seg_blocks()) + 4096);   // (the read's, then K + V rows)
            }
            for (int w = 1; w <= n_w; ++w) {
                kvc_rd_pool.emplace_back([this, w] { kvc_worker(w); });
            }
            if (n_w > 0) {
                kvc_rd = std::thread([this] { kvc_reader_loop(); });
            }
            LLAMA_LOG_INFO("%s: the KV on the SSD: %u card slots and %u RAM slots per layer (%u blocks of the context), %d readers\n",
                    __func__, kvc_slots, kvc_ram_slots, kvc_blocks, n_w + 1);
        }
    }
}

llama_memory_context_ptr llama_memory_hybrid_idx::init_batch(llama_batch_allocr & balloc, uint32_t n_ubatch, bool embd_all) {
    // (the KV on the SSD: a block that leaves the card is read from the drive again, so one that cannot be written may not be made)
    no_drive_room = kvc_ssd && kv_store && !kv_store->has_room(balloc.get_n_tokens());
    if (no_drive_room) {
        LLAMA_LOG_ERROR("%s: the drive with the saved chats is almost full: no room for the KV of %u tokens more\n", __func__, balloc.get_n_tokens());
        return std::make_unique<llama_memory_hybrid_idx_context>(LLAMA_MEMORY_STATUS_FAILED_COMPUTE);
    }

    // note: repeats llama_memory_hybrid::init_batch, as the indexer needs the attention slot infos that the base context hides
    do {
        balloc.split_reset();

        // follow the recurrent pattern for creating the ubatch splits
        std::vector<llama_ubatch> ubatches;

        while (true) {
            llama_ubatch ubatch;

            if (embd_all) {
                // if all tokens are output, split by sequence
                ubatch = balloc.split_seq(n_ubatch);
            } else {
                // Use non-sequential split when KV cache is unified (needed for hellaswag/winogrande/multiple-choice)
                const bool unified = (get_mem_attn()->get_n_stream() == 1);

                // [TAG_RECURRENT_ROLLBACK_SPLITS]
                // the trailing (1 + n_rs_seq) tokens of each seq must stay in the same ubatch
                //   so that the rollback snapshots remain valid
                const uint32_t n_rs_seq = get_mem_recr()->n_rs_seq;

                ubatch = balloc.split_equal(n_ubatch, !unified, n_rs_seq > 0 ? n_rs_seq + 1 : 0);
            }

            if (ubatch.n_tokens == 0) {
                break;
            }

            ubatches.push_back(std::move(ubatch)); // NOLINT
        }

        if (balloc.get_n_used() < balloc.get_n_tokens()) {
            // failed to find a suitable split
            break;
        }

        // prepare the recurrent batches first
        if (!get_mem_recr()->prepare(ubatches)) {
            // TODO: will the recurrent cache be in an undefined context at this point?
            LLAMA_LOG_ERROR("%s: failed to prepare recurrent ubatches\n", __func__);
            return std::make_unique<llama_memory_hybrid_idx_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
        }

        // prepare the attention cache
        auto heads_attn = get_mem_attn()->prepare(ubatches);
        if (heads_attn.empty()) {
            LLAMA_LOG_ERROR("%s: failed to prepare attention ubatches\n", __func__);
            return std::make_unique<llama_memory_hybrid_idx_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
        }

        // the indexer's pools follow the attention cache's cells
        llama_kv_cache::slot_info_vec_t heads_idx;
        if (store) {
            heads_idx = heads_attn;
        }

        return std::make_unique<llama_memory_hybrid_idx_context>(
                this, std::move(heads_attn), std::move(heads_idx), std::move(ubatches));
    } while(false);

    return std::make_unique<llama_memory_hybrid_idx_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
}

llama_memory_context_ptr llama_memory_hybrid_idx::init_full() {
    return std::make_unique<llama_memory_hybrid_idx_context>(this);
}

llama_memory_context_ptr llama_memory_hybrid_idx::init_update(llama_context * lctx, bool optimize) {
    return std::make_unique<llama_memory_hybrid_idx_context>(this, lctx, optimize);
}

void llama_memory_hybrid_idx::clear(bool data) {
    kv_store_edit(-1, 0, false);
    kvc_edit(-1, 0, 1);
    llama_memory_hybrid::clear(data);

    if (store) {
        // no pool is left; rows are written again as blocks complete
        mem_idx_stale_set(-1, 0);
        kpool_tab_ok_n.fill(0);
    }
}

// A pooled key is only valid while the grouping that produced it holds. Grouping is sequence relative,
// so an edit at p0 leaves every pool that ends before p0 alone.
void llama_memory_hybrid_idx::mem_idx_stale_set(llama_seq_id seq_id, llama_pos p0) {
    p0 = std::max<llama_pos>(p0, 0);

    if (seq_id < 0) {
        for (auto & p : mem_idx_stale) {
            p = std::min(p, p0);
        }

        return;
    }

    GGML_ASSERT(seq_id < (llama_seq_id) LLAMA_MAX_SEQ);

    mem_idx_stale[seq_id] = std::min(mem_idx_stale[seq_id], p0);
}

// An edit at or below the first position moves pos_min, which regroups the whole sequence.
llama_pos llama_memory_hybrid_idx::mem_idx_stale_pos(llama_seq_id seq_id, llama_pos p0) const {
    if (seq_id < 0 || p0 <= get_mem_attn()->seq_pos_min(seq_id)) {
        return 0;
    }

    return p0;
}

bool llama_memory_hybrid_idx::seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    // same order as llama_memory_hybrid::seq_rm: the recurrent cache can refuse, so try it first. For this model it refuses
    // everything but the last n_rs_seq tokens, so the pools to pool again have their raw keys in the ring
    if (!get_mem_recr()->seq_rm(seq_id, p0, p1)) {
        return false;
    }

    if (store) {
        // before the attention cache drops the cells: the stale position depends on the sequence's first one
        mem_idx_stale_set(seq_id, mem_idx_stale_pos(seq_id, p0));
    }
    // the KV store forgets the blocks from p0 on before their cells change
    kv_store_edit(seq_id, p0, false);
    // a cut of the end keeps the earlier ranks' rows; one in the middle moves the later tokens to other ranks
    kvc_edit(seq_id, p0, p1 >= 0 && p1 != std::numeric_limits<llama_pos>::max() ? -1 : (p0 <= 0 ? 1 : 0));

    return get_mem_attn()->seq_rm(seq_id, p0, p1);
}

void llama_memory_hybrid_idx::seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) {
    // only whole sequences are copied: the recurrent state ignores the range
    GGML_ASSERT(p0 <= 0 && p1 < 0 && "partial seq_cp is not supported");

    if (seq_id_src != seq_id_dst) {
        kv_store_edit(seq_id_dst, 0, true);   // the destination's blocks come back all at once, from its new cells
        kvc_edit(seq_id_dst, 0, -1);
    }
    llama_memory_hybrid::seq_cp(seq_id_src, seq_id_dst, p0, p1);

    if (store && seq_id_src != seq_id_dst) {
        // the destination gets the source's cells in the same order, so the same pools: its region of rows becomes a copy
        // of the source's (the older raw keys are gone, so nothing could be pooled again)
        // shortcut: through host memory; a device copy if whole-sequence copies ever become frequent (the app never makes them)
        const auto & st = *store;
        std::vector<uint8_t> buf;
        for (const auto & [il, t] : st.layers) {
            for (ggml_tensor * x : { t.first, t.second }) {
                const uint32_t rows = x == t.first ? st.pool_rows : st.raw_rows;
                const size_t   n    = (size_t) rows*x->nb[1];
                buf.resize(n);
                ggml_backend_tensor_get(x, buf.data(), (size_t) seq_id_src*n, n);
                ggml_backend_tensor_set(x, buf.data(), (size_t) seq_id_dst*n, n);
            }
        }
        // the destination's table rows are written at its next ubatch
        kpool_tab_ok_n[seq_id_dst] = 0;
    }
}

void llama_memory_hybrid_idx::seq_keep(llama_seq_id seq_id) {
    // the other sequences lose their cells, so their layouts empty at the next update; the kept one is untouched
    for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ && kv_store; ++s) {
        if (s != seq_id) {
            kv_store_edit(s, 0, false);
        }
    }
    for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
        if (s != seq_id) {
            kvc_edit(s, 0, 1);
        }
    }
    llama_memory_hybrid::seq_keep(seq_id);

    for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
        if (s != seq_id) {
            kpool_tab_ok_n[s] = 0;
        }
    }
}

void llama_memory_hybrid_idx::seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos shift) {
    // a negative shift moves the cells below p0, so they regroup as well (pooled again from the ring, see set_input_kpool)
    const llama_pos stale = store ? mem_idx_stale_pos(seq_id, shift < 0 ? p0 + shift : p0) : 0;

    kv_store_edit(seq_id, stale, false);   // the shifted cells' K changes (rotated again)
    GGML_ASSERT(!kvc_owns && "the KV card cache holds the sparse-attention K / V: a position shift cannot rotate them (get_can_shift)");
    kvc_edit(seq_id, stale, -1);
    llama_memory_hybrid::seq_add(seq_id, p0, p1, shift);

    if (store) {
        mem_idx_stale_set(seq_id, stale);
    }
}

void llama_memory_hybrid_idx::seq_div(llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d) {
    kv_store_edit(seq_id, 0, false);
    GGML_ASSERT(!kvc_owns && "the KV card cache holds the sparse-attention K / V: a position shift cannot rotate them (get_can_shift)");
    kvc_edit(seq_id, 0, -1);
    llama_memory_hybrid::seq_div(seq_id, p0, p1, d);

    if (store) {
        mem_idx_stale_set(seq_id, 0);
    }
}

std::map<ggml_backend_buffer_type_t, size_t> llama_memory_hybrid_idx::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> mb = llama_memory_hybrid::memory_breakdown();

    if (store) {
        for (const auto & buft_size : store->bufs.memory_breakdown()) {
            mb[buft_size.first] += buft_size.second;
        }
    }

    return mb;
}

// The indexer section of a saved state starts with this tag: the per-block store. Any other value (a per-token cache
// saved by an older build) is refused before the rest of the section is read.
static constexpr uint32_t LLAMA_IDX_STATE_TAG = 0x31425049; // "IPB1"
static constexpr uint32_t LLAMA_KVC_STATE_TAG = 0x3143564b; // "KVC1"
// with the KV store: the complete segments by the names of their files in the store's directory, the rest's rows as in KVC1
// (was "KVC2": segments written before may hold a short prompt's blocks with another layer's rows, so states that name
// them are not restored)
static constexpr uint32_t LLAMA_KVC_STATE_TAG2 = 0x3443564b; // "KVC4"
static std::vector<int32_t> llama_kvc_state_empty(const llama_kvc_layout & lay);

// complete pools of sequence s in the attention cache: its cells in sequence order, kpool at a time
static uint32_t llama_idx_n_pools(const llama_kv_cache * attn, llama_seq_id s, uint32_t kpool) {
    if (attn->seq_pos_max(s) < 0) {
        return 0;
    }
    return (uint32_t) (attn->get_cells(s).seq_pos_get(s).size() / kpool);
}

void llama_memory_hybrid_idx::state_write(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) const {
    llama_memory_hybrid::state_write(io, seq_id, flags);

    // [TAG_HYBRID_IDX_STATE] the indexer section goes last, so it is a pure suffix: an old reader stops early instead of misparsing it
    if (!store) {
        return;
    }
    const auto & st = *store;
    const auto * attn = get_mem_attn();
    const ggml_tensor * t0 = st.layers.begin()->second.first;

    // a partial state (a checkpoint the recurrent part cannot roll back to) keeps the raw ring only: the pools before the
    // checkpoint stay in memory, and the block a later restore cuts in half is pooled again from these raw keys
    const uint32_t partial = (flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) ? 1 : 0;
    const uint32_t head[6] = { LLAMA_IDX_STATE_TAG, (uint32_t) st.layers.size(), (uint32_t) t0->ne[0], (uint32_t) t0->type, st.raw_rows, partial };
    io.write(head, sizeof(head));

    std::vector<llama_seq_id> seqs;
    for (llama_seq_id s = 0; s < (llama_seq_id) attn->get_n_seq_max(); ++s) {
        if ((seq_id < 0 || s == seq_id) && attn->seq_pos_max(s) >= 0) {
            seqs.push_back(s);
        }
    }
    const uint32_t n_seq = (uint32_t) seqs.size();
    io.write(&n_seq, sizeof(n_seq));

    for (llama_seq_id s : seqs) {
        // the sequence's pooled rows (block order) and its whole raw ring (the incomplete block's raw keys are in it)
        const uint32_t n_pools = partial ? 0 : llama_idx_n_pools(attn, s, get_kpool());
        io.write(&s,       sizeof(s));
        io.write(&n_pools, sizeof(n_pools));
        for (const auto & [il, t] : st.layers) {
            io.write_tensor(t.first,  (size_t) s*st.pool_rows*t.first->nb[1], (size_t) n_pools*t.first->nb[1]);
            io.write_tensor(t.second, (size_t) s*st.raw_rows*t.second->nb[1], (size_t) st.raw_rows*t.second->nb[1]);
        }
    }

    // the card cache: each sequence's K / V rows in rank order, gathered from the card, RAM and the ring (a restore puts them
    // back); the state call has waited for the device
    if (!kvc.empty() && !partial) {
        const bool named = kv_store && kv_store->card() && (flags & LLAMA_STATE_SEQ_FLAGS_KV_FILES);
        if (named) {
            kv_store->barrier();   // (every block handed over is in its segment; complete segments are in their files)
        }
        const uint32_t kh[5] = { named ? LLAMA_KVC_STATE_TAG2 : LLAMA_KVC_STATE_TAG, (uint32_t) kvc.size(), kvc_ram_rows,
                                 named ? kv_store->seg_blocks() : 0, named ? (uint32_t) kv_store->seg_bytes() : 0 };
        io.write(kh, named ? sizeof(kh) : 3*sizeof(uint32_t));
        for (llama_seq_id s : seqs) {
            const uint32_t n = (uint32_t) attn->get_cells(s).seq_pos_get(s).size();
            io.write(&n, sizeof(n));
            uint32_t r0 = 0;
            if (named) {
                const auto names = kv_store->named_prefix(s, n/get_kpool()/kv_store->seg_blocks());
                const uint32_t n_names = (uint32_t) names.size();
                io.write(&n_names, sizeof(n_names));
                io.write(names.data(), names.size()*sizeof(names[0]));
                r0 = n_names*kv_store->seg_blocks()*get_kpool();
            }
            for (const auto & [il, x] : kvc) {
                if (io.counts_only()) {
                    io.write(nullptr, (size_t) (n - r0)*(x.ram_k->nb[1] + x.ram_v->nb[1]));
                    continue;
                }
                kvc_rows(x, s, n, [&](const void * p, size_t sz) { io.write(p, sz); }, r0, named);
            }
        }
    }
}

void llama_memory_hybrid_idx::state_read(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    // note: repeats llama_memory_hybrid::state_read, and a half-failed restore must leave all the caches alike
    // the KV store: a restore brings the sequence's cells from elsewhere (a partial state touches no attention cells)
    if (!(flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY)) {
        kv_store_edit(seq_id, 0, true);
        kvc_edit(seq_id, 0, -1);   // the restored cells' K / V are not in RAM (yet)
    }
    try {
        get_mem_attn()->state_read(io, seq_id, flags);
        get_mem_recr()->state_read(io, seq_id, flags);

        // [TAG_HYBRID_IDX_STATE] must mirror the write order in state_write
        if (store) {
            const auto & st = *store;
            const ggml_tensor * t0 = st.layers.begin()->second.first;

            uint32_t head[6] = {};
            io.read(&head[0], sizeof(head[0]));
            if (head[0] != LLAMA_IDX_STATE_TAG) {
                throw std::runtime_error("the indexer state is from an older layout");
            }
            io.read(&head[1], sizeof(head) - sizeof(head[0]));
            const uint32_t partial = (flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) ? 1 : 0;
            if (head[1] != st.layers.size() || head[2] != (uint32_t) t0->ne[0] || head[3] != (uint32_t) t0->type ||
                    head[4] != st.raw_rows || head[5] != partial) {
                throw std::runtime_error("the indexer state has another shape");
            }

            uint32_t n_seq = 0;
            io.read(&n_seq, sizeof(n_seq));
            if (seq_id >= 0 && n_seq > 1) {
                throw std::runtime_error("the indexer state holds several sequences for a one-sequence restore");
            }
            for (uint32_t i = 0; i < n_seq; ++i) {
                llama_seq_id s_saved = 0;
                uint32_t     n_pools = 0;
                io.read(&s_saved, sizeof(s_saved));
                io.read(&n_pools, sizeof(n_pools));
                const llama_seq_id s = seq_id >= 0 ? seq_id : s_saved;
                // the attention cache restored the same cells, so the same complete pools (a partial state carries none)
                if (s < 0 || s >= (llama_seq_id) get_mem_attn()->get_n_seq_max() ||
                        (!partial && n_pools != llama_idx_n_pools(get_mem_attn(), s, get_kpool())) || (partial && n_pools != 0)) {
                    throw std::runtime_error("the indexer state does not match the restored cells");
                }
                for (const auto & [il, t] : st.layers) {
                    io.read_tensor(t.first,  (size_t) s*st.pool_rows*t.first->nb[1], (size_t) n_pools*t.first->nb[1]);
                    io.read_tensor(t.second, (size_t) s*st.raw_rows*t.second->nb[1], (size_t) st.raw_rows*t.second->nb[1]);
                }
            }
            if (!kvc.empty() && !partial) {
                uint32_t kh[5] = {};
                io.read(kh, 3*sizeof(uint32_t));
                const bool named = kh[0] == LLAMA_KVC_STATE_TAG2;
                if (named) {
                    io.read(kh + 3, 2*sizeof(uint32_t));
                }
                if ((kh[0] != LLAMA_KVC_STATE_TAG && !named) || kh[1] != kvc.size() ||   // (kh[2], the saved context's length, may differ)
                        (named && (!kv_store || !kv_store->card() || kh[3] != kv_store->seg_blocks() || kh[4] != kv_store->seg_bytes()))) {
                    throw std::runtime_error("the state has no card cache rows of this shape");
                }
                for (uint32_t i = 0; i < n_seq; ++i) {
                    const llama_seq_id s = seq_id >= 0 ? seq_id : (llama_seq_id) i;   // (one sequence: the card cache runs with -np 1)
                    uint32_t n = 0;
                    io.read(&n, sizeof(n));
                    if (n != (uint32_t) get_mem_attn()->get_cells(s).seq_pos_get(s).size() || n > kvc_ram_rows) {
                        throw std::runtime_error("the card cache rows do not match the restored cells");
                    }
                    if (!named) {
                        if (kvc_ssd) {   // (its rows would all need a place in memory: read the chat again)
                            throw std::runtime_error("a state with the KV's rows does not fit the KV on the SSD");
                        }
                        for (auto & [il, x] : kvc) {
                            kvc_put(x, s, n, io);
                        }
                        kvc_ok[s] = true;
                        continue;
                    }
                    // the complete segments from their files (each read once, put into every layer), then the rest's rows
                    uint32_t n_names = 0;
                    io.read(&n_names, sizeof(n_names));
                    const uint32_t kp = get_kpool(), seg_rows = kv_store->seg_blocks()*kp;
                    if ((uint64_t) n_names*seg_rows > n) {
                        throw std::runtime_error("the state names more segments than its cells hold");
                    }
                    std::vector<llama_kv_store::name_t> names(n_names);
                    io.read(names.data(), names.size()*sizeof(names[0]));
                    kvc_ssd_card_from = n_names*kv_store->seg_blocks();   // (the KV on the SSD: the named blocks stay on the drive)
                    std::vector<std::array<std::vector<uint8_t>, 2>> rings(kvc.size());
                    std::vector<uint8_t> seg(kv_store->seg_bytes() + 4096), unpacked;
                    uint8_t * sp = (uint8_t *) GGML_PAD((uintptr_t) seg.data(), 4096);
                    const int64_t t_r0 = ggml_time_us();
                    int64_t t_read = 0;
                    for (uint32_t g = 0; g < n_names; ++g) {
                        const int64_t t_g = ggml_time_us();
                        if (kvc_ssd && (uint64_t) (g + 1)*seg_rows + store->raw_rows <= n) {
                            // (the KV on the SSD: it stays on the drive, nothing to read; its file must be there)
                            if (!kv_store->named_exists(names[g])) {
                                throw std::runtime_error("a saved KV segment is missing");
                            }
                            continue;
                        }
                        if (!kv_store->read_named(names[g], sp)) {
                            throw std::runtime_error("a saved KV segment is missing or damaged");
                        }
                        t_read += ggml_time_us() - t_g;
                        size_t li = 0;
                        for (auto & [il, x] : kvc) {
                            const size_t kb = (size_t) seg_rows*x.ram_k->nb[1];
                            unpacked.resize(kb + (size_t) seg_rows*x.ram_v->nb[1]);
                            kv_store->unpack_layer(sp, li, unpacked.data(), unpacked.data() + kb);
                            for (int kv = 0; kv < 2; ++kv) {
                                kvc_place(x, kv, n, g*seg_rows, seg_rows, unpacked.data() + (kv ? kb : 0), rings[li][kv]);
                            }
                            li++;
                        }
                    }
                    const uint32_t r0 = n_names*seg_rows;
                    std::vector<uint8_t> buf;
                    size_t li = 0;
                    for (auto & [il, x] : kvc) {
                        for (int kv = 0; kv < 2; ++kv) {
                            const size_t row = (kv == 0 ? x.ram_k : x.ram_v)->nb[1];
                            const uint32_t step = (uint32_t) std::max<size_t>(1, ((size_t) 4 << 20)/row);
                            for (uint32_t r = r0; r < n; r += step) {
                                const uint32_t c = std::min(step, n - r);
                                buf.resize((size_t) c*row);
                                io.read(buf.data(), buf.size());
                                kvc_place(x, kv, n, r, c, buf.data(), rings[li][kv]);
                            }
                        }
                        kvc_put_end(x, n, rings[li].data());
                        li++;
                    }
                    kv_store->set_named(s, names);
                    kv_store_from[s] = n_names*kv_store->seg_blocks();
                    LLAMA_LOG_INFO("%s: KV restored from %u named segments (%.1f MiB: %.1f ms reading and checking them, %.1f ms in all) + "
                            "%u rows\n", __func__, n_names, n_names*kv_store->seg_bytes()/1048576.0, t_read/1000.0,
                            (ggml_time_us() - t_r0)/1000.0, n - r0);
                    kvc_ok[s] = true;
                }
            }
            // the restored rows are the pools' own, so nothing is pooled again; but the layout must group the restored cells:
            // a sequence it already knew could keep cell numbers that the restore has replaced
            kpool_layout_forget(seq_id);
            // and an edit before the restore (a seq_rm that emptied the sequence) must not pool the restored pools again
            for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
                if (seq_id < 0 || s == seq_id) {
                    mem_idx_stale[s] = POS_CLEAN;
                }
            }
            // the store copies the restored blocks from the card now: the next step may give their card slots to new blocks
            if (kv_store && !kvc.empty() && !partial) {
                kpool_layout_update();
                kv_store_commit({});
                kv_store->device_done();
                kv_store->barrier();
            }
        }

    } catch (...) {
        // a half-restored context: drop what was being restored from all of them, which is a state they do agree on
        io.discard();
        state_drop(seq_id);

        throw;
    }
}

void llama_memory_hybrid_idx::kvc_rows(const kvc_layer & x, llama_seq_id s, uint32_t n,
        const std::function<void(const void *, size_t)> & emit, uint32_t r0, bool from_store) const {
    GGML_ASSERT(s == 0);   // (one sequence)
    const uint32_t kp = get_kpool(), R = store->raw_rows, nb = n/kp;
    const llama_kvc_layout lay(kvc_blocks, kvc_slots, kvc_ram_slots);
    std::vector<int32_t> st(lay.n);
    ggml_backend_tensor_get(x.state, st.data(), 0, st.size()*sizeof(int32_t));
    // the card's slots are read whole (at a long context gigabytes): only when a block is not in the store
    bool need_card = !from_store;
    for (uint32_t b = r0/kp; b < nb && !need_card; ++b) {
        need_card = !kv_store->holds(b);
    }
    for (int kv = 0; kv < 2; ++kv) {
        const ggml_tensor * ram  = kv == 0 ? x.ram_k  : x.ram_v;
        const ggml_tensor * pool = kv == 0 ? x.k_pool : x.v_pool;
        const size_t row = ram->nb[1], blk = kp*row;
        // the card's slots and the ring in two reads (a block at a time would be one device copy each)
        std::vector<uint8_t> card(need_card ? (size_t) lay.n_slots*blk : 0), ring((size_t) R*row);
        if (need_card) {
            ggml_backend_tensor_get(pool, card.data(), (size_t) R*row, card.size());
        }
        ggml_backend_tensor_get(pool, ring.data(), 0, ring.size());
        std::vector<uint8_t> out, drv;
        out.reserve(4u << 20);
        for (uint32_t b = r0/kp; b < nb; ++b) {
            const int32_t c = st[lay.page + b], r = st[lay.ram_page + b];
            const uint8_t * src = !need_card ? nullptr : c >= 0 && st[lay.slot_block + c] == (int32_t) b ? card.data() + (size_t) c*blk :
                                  r >= 0 ? (const uint8_t *) ram->data + (size_t) r*blk : nullptr;
            if (!src && (kvc_ssd || !need_card)) {   // the store's copy (the KV on the SSD: a block on the drive only)
                drv.resize(blk + kv_store->read_tmp_bytes(1) + 4096);
                uint8_t * tmp = (uint8_t *) GGML_PAD((uintptr_t) drv.data() + blk, 4096);
                if (kv_store->read_blocks(kvc_li_of(x), b, 1, kv == 0 ? drv.data() : nullptr, kv == 0 ? nullptr : drv.data(), tmp)) {
                    src = drv.data();
                }
            }
            GGML_ASSERT(src != nullptr && "the card cache lost a block");
            out.insert(out.end(), src, src + blk);
            if (out.size() >= (4u << 20)) {
                emit(out.data(), out.size());
                out.clear();
            }
        }
        for (uint32_t rk = nb*kp; rk < n; ++rk) {   // the incomplete block: the ring
            const uint8_t * src = ring.data() + (size_t) (rk % R)*row;
            out.insert(out.end(), src, src + row);
        }
        if (!out.empty()) {
            emit(out.data(), out.size());
        }
    }
}

// a restore puts the ranks of a sequence of n ranks where the cache keeps them: complete blocks in RAM slots 0.. first, then card
// slots 0..; the newest R ranks (with the incomplete block's) also into ring, which kvc_put_end uploads with the tables
void llama_memory_hybrid_idx::kvc_place(const kvc_layer & x, int kv, uint32_t n, uint32_t r0, uint32_t cnt, const uint8_t * src,
        std::vector<uint8_t> & ring) const {
    const uint32_t kp = get_kpool(), R = store->raw_rows, nb = n/kp;
    const llama_kvc_layout lay(kvc_blocks, kvc_slots, kvc_ram_slots);
    // (the KV on the SSD: no RAM; the blocks from kvc_ssd_card_from on into card slots 0.., the ones before stay on the drive)
    const uint32_t ram_end = kvc_ssd ? std::min(nb, kvc_ssd_card_from)*kp : std::min(nb, lay.n_ram_slots)*kp, full_end = nb*kp, e = r0 + cnt;
    if ((full_end - ram_end)/kp > lay.n_slots) {
        throw std::runtime_error("the card cache cannot hold the restored blocks");
    }
    ggml_tensor * ram  = kv == 0 ? x.ram_k  : x.ram_v;
    ggml_tensor * pool = kv == 0 ? x.k_pool : x.v_pool;
    const size_t row = ram->nb[1];
    if (ring.empty()) {
        ring.assign((size_t) R*row, 0);
    }
    if (r0 < ram_end && !kvc_ssd) {
        const uint32_t re = std::min(e, ram_end);
        memcpy((uint8_t *) ram->data + (size_t) r0*row, src, (size_t) (re - r0)*row);
    }
    const uint32_t ca = std::max(r0, ram_end), ce = std::min(e, full_end);
    if (ca < ce) {
        ggml_backend_tensor_set(pool, src + (size_t) (ca - r0)*row, (size_t) (R + ca - ram_end)*row, (size_t) (ce - ca)*row);
    }
    for (uint32_t rk = std::max(r0, n > R ? n - R : 0); rk < e; ++rk) {
        memcpy(ring.data() + (size_t) (rk % R)*row, src + (size_t) (rk - r0)*row, row);
    }
}

void llama_memory_hybrid_idx::kvc_put(const kvc_layer & x, llama_seq_id s, uint32_t n, llama_io_read_i & io) {
    GGML_ASSERT(s == 0);   // (one sequence)
    std::vector<uint8_t> ring[2], buf;
    for (int kv = 0; kv < 2; ++kv) {   // (the state holds a layer's K rows of every rank, then its V rows)
        const size_t row = (kv == 0 ? x.ram_k : x.ram_v)->nb[1];
        const uint32_t step = (uint32_t) std::max<size_t>(1, ((size_t) 4 << 20)/row);
        for (uint32_t r = 0; r < n; r += step) {
            const uint32_t c = std::min(step, n - r);
            buf.resize((size_t) c*row);
            io.read(buf.data(), buf.size());
            kvc_place(x, kv, n, r, c, buf.data(), ring[kv]);
        }
    }
    kvc_put_end(x, n, ring);
}

void llama_memory_hybrid_idx::kvc_put_end(const kvc_layer & x, uint32_t n, std::vector<uint8_t> * ring) {
    const uint32_t kp = get_kpool(), nb = n/kp;
    const llama_kvc_layout lay(kvc_blocks, kvc_slots, kvc_ram_slots);
    // (the KV on the SSD: "in RAM" = the blocks left on the drive, their tables say neither place; every RAM slot is free)
    const uint32_t n_in_ram = kvc_ssd ? std::min(nb, kvc_ssd_card_from) : std::min(nb, lay.n_ram_slots), n_in_card = nb - n_in_ram;
    for (int kv = 0; kv < 2; ++kv) {
        if (ring[kv].empty()) {
            ring[kv].assign((size_t) store->raw_rows*(kv == 0 ? x.ram_k : x.ram_v)->nb[1], 0);
        }
        ggml_backend_tensor_set(kv == 0 ? x.k_pool : x.v_pool, ring[kv].data(), 0, ring[kv].size());
    }
    // the tables: blocks [0, n_in_ram) in RAM slots 0.., the rest in card slots 0..; the other RAM slots free (the counters kept)
    std::vector<int32_t> st = llama_kvc_state_empty(lay);
    int32_t ctl[16];
    ggml_backend_tensor_get(x.state, ctl, 0, sizeof(ctl));
    memcpy(st.data() + 4, ctl + 4, 6*sizeof(int32_t));
    st[0] = ctl[0];
    const uint32_t ram_used = kvc_ssd ? 0 : n_in_ram;
    for (uint32_t b = 0; b < ram_used; ++b) {
        st[lay.ram_page + b]  = (int32_t) b;
        st[lay.ram_block + b] = (int32_t) b;
    }
    for (uint32_t i = 0; i < lay.n_ram_slots - ram_used; ++i) {
        st[lay.ram_free + i] = (int32_t) (ram_used + i);
    }
    st[13] = (int32_t) (lay.n_ram_slots - ram_used);
    for (uint32_t c = 0; c < n_in_card; ++c) {
        st[lay.page + n_in_ram + c] = (int32_t) c;
        st[lay.slot_block + c]      = (int32_t) (n_in_ram + c);
    }
    st[1] = n_in_card < lay.n_slots ? (int32_t) n_in_card : 0;
    st[15] = st[1];   // (the new blocks' sweep starts at the free slots too)
    ggml_backend_tensor_set(x.state, st.data(), 0, st.size()*sizeof(int32_t));
    // the KV store copies the restored blocks from these slots (they are committed again all at once)
    for (uint32_t b = 0; b < lay.n_blk; ++b) {
        x.where[b] = b < n_in_ram ? (kvc_ssd ? INT32_MIN : -1 - (int32_t) b) : b < nb ? (int32_t) (b - n_in_ram) : INT32_MIN;
    }
}

void llama_memory_hybrid_idx::state_drop(llama_seq_id seq_id) {
    // dropped directly, not via seq_rm: the recurrent cache may refuse it and then only the other two get cleared
    if (seq_id < 0) {
        clear(true);

        return;
    }

    get_mem_attn()->state_clear(seq_id);
    get_mem_recr()->seq_rm(seq_id, -1, -1);
    kvc_edit(seq_id, 0, 1);   // (emptied)

    if (store) {
        mem_idx_stale_set(seq_id, 0);
    }
}

ggml_tensor * llama_memory_hybrid_idx::get_idx_pooled(int32_t il) const { return store->layers.at(il).first; }
ggml_tensor * llama_memory_hybrid_idx::get_idx_raw   (int32_t il) const { return store->layers.at(il).second; }
uint32_t      llama_memory_hybrid_idx::get_idx_pool_rows() const { return store->pool_rows; }
uint32_t      llama_memory_hybrid_idx::get_idx_raw_rows () const { return store->raw_rows; }
uint32_t      llama_memory_hybrid_idx::get_idx_spare_row() const { return store->spare_row; }
uint32_t      llama_memory_hybrid_idx::get_idx_zero_row () const { return store->zero_row; }
ggml_tensor * llama_memory_hybrid_idx::get_idx_tab      () const { return store->tab; }

//
// llama_memory_hybrid_idx_context
//

// streams in each ubatch's slot info, matching get_k/get_v's `ns`
static std::vector<uint32_t> llama_memory_hybrid_idx_ns(const llama_kv_cache::slot_info_vec_t & sinfos) {
    std::vector<uint32_t> res;
    res.reserve(sinfos.size());

    for (const auto & sinfo : sinfos) {
        res.push_back(sinfo.s1 - sinfo.s0 + 1);
    }

    return res;
}

// Which cells of a sequence make up which pool, for the whole cache.
struct llama_memory_hybrid_idx::kpool_layout {
    struct seq {
        llama_pos pos_min = 0;
        uint32_t  strm    = 0; // Stream holding this sequence's cells
        std::vector<std::pair<llama_pos, uint32_t>> cells; // Position and stream local cell pairs, sorted by position.
        std::vector<uint32_t> pools;

        // Where the pool scan stopped, so an append resumes instead of starting over.
        size_t j_next = 0;
    };

    std::array<seq, LLAMA_MAX_SEQ> seqs;

    uint32_t n_pool_real = 0;
};

// Which pools of the layout the current ubatch must re-pool, in the layout's pool order.
struct llama_memory_hybrid_idx_context::kpool_state {
    std::vector<uint32_t> is_new;
    uint32_t generation = 0;

    uint32_t n_pool_real = 0;
    uint32_t n_pool_ub   = 0; // pools of the ubatch's sequences, the only ones the indexer scores
    uint32_t n_new       = 0;
    uint32_t n_new_g     = 1; // graph size of the new pool list, stable across decode steps

    std::vector<std::pair<llama_seq_id, uint32_t>> new_list; // the new pools as (sequence, pool), in that order

    // a one-sequence ubatch writes the table rows of pools [tab_from, tab_to) of tab_seq (-1: several sequences)
    llama_seq_id tab_seq  = -1;
    uint32_t     tab_from = 0;
    uint32_t     tab_to   = 0;
    uint32_t     n_tab_g  = 1; // graph size of the table writes, stable across decode steps
};

struct llama_memory_hybrid_idx_context::kpool_snap {
    struct seq_prefix {
        llama_seq_id s         = 0;
        llama_pos    pos_min   = 0;
        uint32_t     strm      = 0;
        size_t       cells_len = 0;
        size_t       pools_len = 0;
        size_t       j_next    = 0;
        uint64_t     hash      = 0;
    };

    std::vector<seq_prefix> seqs;
    uint32_t n_pool_real = 0;

    llama_memory_hybrid_idx_context::kpool_state st; // the ubatch's pool state, replayed as it was built
};

static uint64_t kpool_prefix_hash(const llama_memory_hybrid_idx::kpool_layout::seq & sq, size_t cells_len, size_t pools_len) {
    uint64_t h = 14695981039346656037ull;
    const auto mix = [&](uint64_t v) {
        h ^= v;
        h *= 1099511628211ull;
    };
    for (size_t i = 0; i < cells_len; ++i) {
        mix((uint64_t) (uint32_t) sq.cells[i].first);
        mix((uint64_t) sq.cells[i].second);
    }
    for (size_t i = 0; i < pools_len; ++i) {
        mix((uint64_t) sq.pools[i]);
    }
    return h;
}

namespace {

// The last padded pool is always unused.
uint32_t kpool_pad(uint32_t n_pool) {
    return std::max<uint32_t>(64u, GGML_PAD(n_pool + 1, 64u));
}

// Rank of (pos, cell) in a sequence's cells sorted by position then cell, or -1 when absent.
// In order mode the rank alone places a token: cells sharing a position (M-RoPE images) have distinct ranks.
int64_t kpool_rank(const std::vector<std::pair<llama_pos, uint32_t>> & cells, llama_pos pos, uint32_t cell) {
    auto it = std::lower_bound(cells.begin(), cells.end(), std::make_pair(pos, cell));
    return it != cells.end() && it->second == cell && it->first == pos ? it - cells.begin() : -1;
}

}

llama_memory_hybrid_idx::~llama_memory_hybrid_idx() {
    if (kvc_ssd) {
        kvc_rd_stop = true;
        {
            std::lock_guard<std::mutex> lk(kvc_rd_m);
        }
        kvc_rd_cv.notify_all();
        {
            std::lock_guard<std::mutex> lk(kvc_job_m);
            kvc_job_gen++;
        }
        kvc_job_cv.notify_all();
        if (kvc_rd.joinable()) {
            kvc_rd.join();
        }
        for (auto & t : kvc_rd_pool) {
            t.join();
        }
        fprintf(stderr, "llama_kvc: the KV on the SSD: the reader answered %" PRIu64 " lists of %" PRIu64 " blocks (%.1f per list) in %.1f ms "
                "(%.3f ms per list, the longest %.3f ms)\n", kvc_rd_lists, kvc_rd_blocks, kvc_rd_lists ? (double) kvc_rd_blocks/kvc_rd_lists : 0.0,
                kvc_rd_us/1000.0, kvc_rd_lists ? kvc_rd_us/1000.0/kvc_rd_lists : 0.0, kvc_rd_max_us/1000.0);
        int64_t waited = 0, wait_us = 0;
        for (const auto & [il, x] : kvc) {
            if (x.mail) {
                waited  += x.mail[12];
                wait_us += x.mail[13];
            }
        }
        fprintf(stderr, "llama_kvc: the KV on the SSD: the card waited for %" PRId64 " blocks still on their way, %.1f ms in all\n",
                waited, wait_us/1000.0);
        fprintf(stderr, "llama_kvc: the KV on the SSD: the reader thread %" PRIu64 " loops (%" PRIu64 " with nothing to do), %.1f ms of CPU; "
                "its workers %.1f ms of CPU; reply steps %" PRId64 ": waiting for the store %.1f ms, waking the reader %.1f ms, the input "
                "set-up %.1f ms\n", kvc_rd_loops, kvc_rd_idle, kvc_rd_cpu_us/1000.0, kvc_w_cpu_us.load()/1000.0, kvc_n_steps.load(),
                kvc_t_store_us.load()/1000.0, kvc_t_wake_us.load()/1000.0, kvc_t_input_us.load()/1000.0);
    }
    if (!kvc.empty()) {
        // the card cache's counters, summed over the layers (control words 3: a call had more misses than slots, 4-9: misses,
        // lookups, calls)
        uint64_t miss = 0, look = 0, calls = 0;
        uint32_t bad = 0;   // MOE_STREAM_TEST_KVC_CHECK: rows of the pool that differ from the cells they stand for
        uint32_t lost = 0;  // picks found neither on the card nor in RAM, blocks that found no home (never)
        bool over = false;
        for (const auto & [il, x] : kvc) {
            int32_t c[16];
            ggml_backend_tensor_get(x.state, c, 0, sizeof(c));
            uint64_t u[3];
            memcpy(u, c + 4, sizeof(u));
            miss += u[0]; look += u[1]; calls += u[2];
            over = over || c[3] != 0;
            bad += (uint32_t) c[14];
            lost += (uint32_t) c[11];
        }
        fprintf(stderr, "llama_kvc: %" PRIu64 " picked blocks looked up in %" PRIu64 " layer calls, %" PRIu64 " fetched from RAM "
                "(%.2f %%); graphs reading the cells / the cache / a layer image: %" PRIu64 " / %" PRIu64 " / %" PRIu64 "%s%s%s\n",
                look, calls, miss, look ? 100.0*miss/look : 0.0, kvc_graphs[0], kvc_graphs[1], kvc_graphs[2],
                lost ? format("; %u blocks found nowhere (FAILED)", lost).c_str() : "", over ? "; a call had more misses than slots (FAILED)" : "",
                getenv("MOE_STREAM_TEST_KVC_CHECK") ? format("; check: %u rows differ from their cells (%s)", bad, bad ? "FAILED" : "passed").c_str() : "");
    }
    if (!kv_store) {
        return;
    }
    // MOE_STREAM_TEST_KV_STORE_CHECK=1 (test only): every block held compared with its cells on the device
    static const bool test_check = getenv("MOE_STREAM_TEST_KV_STORE_CHECK") && atoi(getenv("MOE_STREAM_TEST_KV_STORE_CHECK")) != 0;
    if (test_check) {
        std::string why;
        // the card cache: each layer's K and V rows of sequence 0's complete blocks where they are now
        const uint32_t kp = get_kpool();
        const uint32_t n_full = kvc.empty() ? 0 : (uint32_t) get_mem_attn()->get_cells(0).seq_pos_get(0).size()/kp*kp;
        const auto truth = [&](size_t i, std::vector<uint8_t> & k, std::vector<uint8_t> & v) {
            if (i >= kvc.size()) {
                return false;
            }
            auto it = kvc.begin();
            std::advance(it, i);
            const size_t kb = (size_t) n_full*it->second.ram_k->nb[1];
            k.clear();
            v.clear();
            kvc_rows(it->second, 0, n_full, [&](const void * p, size_t sz) {
                auto & d = k.size() < kb ? k : v;
                d.insert(d.end(), (const uint8_t *) p, (const uint8_t *) p + sz);
            });
            return true;
        };
        const bool ok = kvc.empty() ? kv_store->check(why) : kv_store->check(why, truth);
        fprintf(stderr, "llama_kv_store: check %s: %s\n", ok ? "passed" : "FAILED", why.c_str());
    }
    kv_store->barrier();
    const auto s = kv_store->get_stats();
    fprintf(stderr, "llama_kv_store: %" PRIu64 " blocks copied (%.1f MiB, %.1f ms), %" PRIu64 " segments written (%.1f MiB, %.1f ms; "
            "%.1f ms waiting for the expert reader), %" PRIu64 " read back; the engine waited for its copies %" PRIu64 " times, %.1f ms; "
            "the store thread's CPU %.1f ms\n",
            s.blocks_copied, s.bytes_copied/1024.0/1024.0, s.t_copy_us/1000.0, s.segs_written, s.bytes_written/1024.0/1024.0,
            s.t_write_us/1000.0, s.t_wait_io_us/1000.0, s.segs_read_back, s.n_barrier, s.t_barrier_us/1000.0, s.t_cpu_us/1000.0);
    kv_store.reset();
}

void llama_memory_hybrid_idx::device_done() {
    if (kv_store) {
        kv_store->device_done();
    }
    if (kvc_ssd) {
        kvc_step(false);
    }
}

uint8_t * llama_memory_hybrid_idx::kvc_buf(int w, int which) const {
    const auto & t = kvc_tmp[(size_t) w];
    uint8_t * a = (uint8_t *) GGML_PAD((uintptr_t) t.data(), 4096);
    return which == 0 ? a : a + GGML_PAD(kv_store->read_tmp_bytes(kv_store->seg_blocks()), 4096);
}

size_t llama_memory_hybrid_idx::kvc_li_of(const kvc_layer & x) const {
    size_t li = 0;
    for (const auto & [l, y] : kvc) {
        if (&y == &x) {
            return li;
        }
        li++;
    }
    return SIZE_MAX;
}

size_t llama_memory_hybrid_idx::kvc_li(int32_t il) const {
    size_t li = 0;
    for (const auto & [l, x] : kvc) {
        if (l == il) {
            return li;
        }
        li++;
    }
    return SIZE_MAX;
}

// fn(i, w) for i in [0, n) on the workers and the caller (w: who runs it, 0 = the caller); returns when all have run
void llama_memory_hybrid_idx::kvc_par(int n, const std::function<void(int, int)> & fn) {
    if (n <= 0) {
        return;
    }
    if (n == 1 || kvc_rd_pool.empty()) {
        for (int i = 0; i < n; ++i) {
            fn(i, 0);
        }
        return;
    }
    uint64_t gen;
    {
        std::lock_guard<std::mutex> lk(kvc_job_m);
        gen          = ++kvc_job_gen;
        kvc_job_fn   = fn;
        kvc_job_n    = n;
        kvc_job_left = n;
        kvc_job_ctr  = gen << 32;
    }
    kvc_job_cv.notify_all();
    for (;;) {
        uint64_t c = kvc_job_ctr.load();
        if ((c >> 32) != (gen & 0xffffffffu) || (uint32_t) c >= (uint32_t) n) {
            break;
        }
        if (kvc_job_ctr.compare_exchange_weak(c, c + 1)) {
            fn((int) (uint32_t) c, 0);
            kvc_job_left--;
        }
    }
    while (kvc_job_left.load() > 0) {
        std::this_thread::yield();
    }
}

void llama_memory_hybrid_idx::kvc_worker(int w) {
    uint64_t seen = 0;
    for (;;) {
        std::function<void(int, int)> fn;
        uint64_t gen = 0;
        int n = 0;
        {
            std::unique_lock<std::mutex> lk(kvc_job_m);
            kvc_job_cv.wait(lk, [&] { return kvc_rd_stop.load() || kvc_job_gen != seen; });
            if (kvc_rd_stop) {
                kvc_w_cpu_us += llama_os_thread_cpu_us();
                return;
            }
            seen = gen = kvc_job_gen;
            fn = kvc_job_fn;
            n  = kvc_job_n;
        }
        for (;;) {   // (an index of this generation only: a late worker never runs a newer job's index with this function)
            uint64_t c = kvc_job_ctr.load();
            if ((c >> 32) != (gen & 0xffffffffu) || (uint32_t) c >= (uint32_t) n) {
                break;
            }
            if (kvc_job_ctr.compare_exchange_weak(c, c + 1)) {
                fn((int) (uint32_t) c, w);
                kvc_job_left--;
            }
        }
    }
}

void llama_memory_hybrid_idx::kvc_step(bool on) {
    if (on && !kvc_rd_on.exchange(true)) {
        {
            std::lock_guard<std::mutex> lk(kvc_rd_m);
        }
        kvc_rd_cv.notify_one();
    } else if (!on) {
        kvc_rd_on = false;
    }
}

// Before the store's blocks change: the reader first finishes the lists the last step left it (a guess's blocks no lookup waited for)
void llama_memory_hybrid_idx::kvc_reader_drain() {
    if (!kvc_ssd || kvc_rd_pool.empty()) {
        return;
    }
    if (kvc_sync) {
        kvc_sync();
    }
    // (two rounds with nothing to do: the first may have begun before the device's last list came)
    const uint64_t seen = kvc_rd_quiet.load();
    kvc_step(true);
    while (kvc_rd_quiet.load() < seen + 2 && !kvc_rd_stop) {
        std::this_thread::yield();
    }
    kvc_step(false);
}

// While a reply step runs: every layer's mailbox - a lookup's list of blocks it found nowhere (the card waits on it) first, then a
// read-ahead list (read while the card works on); each list's blocks read into their RAM slots, then its answer
void llama_memory_hybrid_idx::kvc_reader_loop() {
    const uint32_t kp = get_kpool();
    const uint32_t n_miss = std::min(kvc_slots, LLAMA_KVC_MISS_CAP);
    std::vector<int32_t> seen(kvc.size(), 0), seen_pre(2*kvc.size(), 0);
    std::vector<const kvc_layer *> lays;
    std::vector<int32_t> ils;
    for (const auto & [il, x] : kvc) {
        lays.push_back(&x);
        ils.push_back(il);
    }
    std::vector<std::pair<int32_t, int32_t>> todo;   // (block, RAM slot)
    // a list's blocks sorted, neighbouring ones of one segment read in one read (a prompt that picks most of the context reads
    // in long runs, a reply step's scattered picks one by one), each block then copied into its RAM slot
    const uint32_t B = kv_store->seg_blocks();
    std::vector<std::pair<uint32_t, uint32_t>> runs;   // (first index into todo, count)
    const auto answer = [&](size_t li, const char * what) {
        const kvc_layer & L = *lays[li];
        const int64_t t_rd = ggml_time_us();
        std::sort(todo.begin(), todo.end());
        runs.clear();
        for (uint32_t i = 0; i < todo.size(); ++i) {
            const int32_t b = todo[i].first;
            if (!runs.empty() && todo[i - 1].first + 1 == b && (uint32_t) b % B != 0 && runs.back().second < B) {
                runs.back().second++;
            } else {
                runs.push_back({ i, 1 });
            }
        }
        const size_t kr = L.ram_k->nb[1], vr = L.ram_v->nb[1];
        volatile int32_t * arr = (volatile int32_t *) L.mail + LLAMA_KVC_MAIL_HDR + 2*n_miss + 4*LLAMA_KVC_PRE_CAP;
        kvc_par((int) runs.size(), [&](int ir, int w) {
            const uint32_t i0 = runs[(size_t) ir].first, n = runs[(size_t) ir].second;
            const int32_t  b0 = todo[i0].first;
            uint8_t * bk = kvc_buf(w, 1), * bv = bk + (size_t) B*kp*kr;
            if (n == 1) {   // (straight into the slot)
                bk = (uint8_t *) L.ram_k->data + (size_t) todo[i0].second*kp*kr;
                bv = (uint8_t *) L.ram_v->data + (size_t) todo[i0].second*kp*vr;
            }
            if (!kv_store->read_blocks(li, (uint32_t) b0, n, bk, bv, kvc_buf(w, 0))) {
                GGML_ABORT("the KV on the SSD: blocks %d-%d of layer %d (%s) cannot be read from the drive", b0, b0 + (int) n - 1,
                        ils[li], what);
            }
            for (uint32_t k = 0; k < n; ++k) {
                const int32_t r = todo[i0 + k].second;
                if (n > 1) {
                    memcpy((uint8_t *) L.ram_k->data + (size_t) r*kp*kr, bk + (size_t) k*kp*kr, (size_t) kp*kr);
                    memcpy((uint8_t *) L.ram_v->data + (size_t) r*kp*vr, bv + (size_t) k*kp*vr, (size_t) kp*vr);
                }
                std::atomic_thread_fence(std::memory_order_release);
                arr[r] = 1;   // (the card waits on it)
            }
        });
        std::atomic_thread_fence(std::memory_order_release);
        if (!todo.empty()) {
            const int64_t dt = ggml_time_us() - t_rd;
            kvc_rd_lists++;
            kvc_rd_blocks += todo.size();
            kvc_rd_us += dt;
            kvc_rd_max_us = std::max(kvc_rd_max_us, dt);
        }
    };
    std::vector<std::pair<int32_t, int32_t>> pre_todo;
    // the card's waits: every lookup list not answered yet (true: one was)
    const auto serve_waits = [&]() {
        bool any = false;
        for (size_t li = 0; li < lays.size(); ++li) {
            volatile int32_t * vm = lays[li]->mail;
            const int32_t seq = vm[0];
            if (seq == seen[li]) {
                continue;
            }
            std::atomic_thread_fence(std::memory_order_acquire);
            const int n = vm[1];
            todo.clear();
            for (int k = 0; k < n; ++k) {
                if (vm[LLAMA_KVC_MAIL_HDR + 2*k] >= 0) {
                    todo.push_back({ vm[LLAMA_KVC_MAIL_HDR + 2*k], vm[LLAMA_KVC_MAIL_HDR + 2*k + 1] });
                }
            }
            answer(li, "found nowhere");
            vm[2] = seq;
            seen[li] = seq;
            any = true;
        }
        return any;
    };
    while (!kvc_rd_stop) {
        if (!kvc_rd_on.load()) {
            std::unique_lock<std::mutex> lk(kvc_rd_m);
            kvc_rd_cv.wait_for(lk, std::chrono::milliseconds(2), [&] { return kvc_rd_stop.load() || kvc_rd_on.load(); });
            continue;
        }
        kvc_rd_loops++;
        bool any = serve_waits();
        // then the read-ahead lists, the earlier guess first, in chunks: a wait that comes meanwhile is served between them
        for (int s = 0; s < 2; ++s) {
            for (size_t li = 0; li < lays.size(); ++li) {
                volatile int32_t * vm = lays[li]->mail;
                const int32_t seq = vm[5 + 3*s];
                if (seq == seen_pre[2*li + s]) {
                    continue;
                }
                std::atomic_thread_fence(std::memory_order_acquire);
                const int n = std::min<int>((int) vm[7 + 3*s], (int) LLAMA_KVC_PRE_CAP);
                const volatile int32_t * pre = vm + LLAMA_KVC_MAIL_HDR + 2*n_miss + 2*LLAMA_KVC_PRE_CAP*s;
                pre_todo.clear();
                for (int k = 0; k < n; ++k) {
                    if (pre[2*k] >= 0) {
                        pre_todo.push_back({ pre[2*k], pre[2*k + 1] });
                    }
                }
                for (size_t c = 0; c < pre_todo.size(); c += 32) {
                    todo.assign(pre_todo.begin() + c, pre_todo.begin() + std::min(pre_todo.size(), c + 32));
                    answer(li, "read-ahead");
                    serve_waits();
                }
                vm[6 + 3*s] = seq;
                seen_pre[2*li + s] = seq;
                any = true;
            }
        }
        if (!any) {
            kvc_rd_idle++;
            kvc_rd_quiet++;
            llama_os_short_sleep();   // (not a spin: a core spinning through every reply takes CPU from the expert threads)
        }
    }
    kvc_rd_cpu_us = llama_os_thread_cpu_us();
}

// A prompt's layer image of layer il: ranks [0, n_ranks) of the complete blocks, read from the drive a segment's strip at a time
// (the store's copies of earlier layers are done first: the image is shared by the layers)
void llama_memory_hybrid_idx::device_layers_done(int32_t il_from, int32_t il_to, const std::vector<ggml_backend_event_t> & evs) {
    if (kv_store) {
        const uint64_t m = kv_store->layer_mask(il_from, il_to);
        if (m != 0) {
            kv_store->layers_done(m, std::vector<ggml_backend_event *>(evs.begin(), evs.end()));
        }
    }
}

void llama_memory_hybrid_idx::kv_store_edit(llama_seq_id seq, llama_pos p0, bool full) {
    if (!kv_store) {
        return;
    }
    kvc_reader_drain();
    kv_store->barrier();
    const uint32_t kpool = get_kpool();
    for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
        if (seq >= 0 && s != seq) {
            continue;
        }
        uint32_t block = 0;
        if (p0 > 0) {
            // the first block holding a cell at or after p0: the blocks before it keep their cells. The ranks are the cells in
            // position order - the layout's, or (a layout a restore has just forgotten) the attention cache's own
            size_t rank = 0;
            if (kpool_lay && !kpool_lay->seqs[s].cells.empty()) {
                const auto & cells = kpool_lay->seqs[s].cells;
                rank = std::lower_bound(cells.begin(), cells.end(), std::make_pair(p0, 0u)) - cells.begin();
            } else if ((uint32_t) s < get_mem_attn()->get_n_seq_max()) {
                const auto & sp = get_mem_attn()->get_cells(s).seq_pos_get(s);
                rank = (size_t) std::distance(sp.begin(), sp.lower_bound(std::make_pair(p0, 0u)));
            }
            block = (uint32_t) (rank / kpool);
        }
        kv_store->seq_drop_from(s, block);
        if (full) {
            kv_store_full[s] = true;
            kv_store_from[s] = 0;
        }
    }
}

void llama_memory_hybrid_idx::kv_store_commit(const std::vector<std::pair<llama_seq_id, uint32_t>> & new_list) {
    if (!kv_store || !kpool_lay) {
        return;
    }
    const uint32_t kpool = get_kpool();
    const auto & lay = *kpool_lay;
    uint32_t cells[4] = { 0, 0, 0, 0 };
    const auto put = [&](llama_seq_id s, uint32_t pi) {
        const auto & sq = lay.seqs[s];
        if (pi >= sq.pools.size()) {
            return;
        }
        const uint32_t j = sq.pools[pi];
        for (uint32_t k = 0; k < kpool; ++k) {
            cells[k] = sq.cells[j + k].second;
        }
        kv_store->commit(s, sq.strm, pi, cells);
    };
    for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
        if (kv_store_full[s] && !lay.seqs[s].pools.empty()) {
            kv_store_full[s] = false;
            for (uint32_t pi = kv_store_from[s]; pi < (uint32_t) lay.seqs[s].pools.size(); ++pi) {
                put(s, pi);
            }
        }
    }
    for (const auto & [s, pi] : new_list) {
        put(s, pi);
    }
}

void llama_memory_hybrid_idx::kpool_layout_forget(llama_seq_id seq_id) {
    if (!kpool_lay) {
        return;
    }
    for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
        if (seq_id < 0 || s == seq_id) {
            kpool_lay->seqs[s] = kpool_layout::seq();
            kpool_tab_ok_n[s] = 0;
        }
    }
}

const llama_memory_hybrid_idx::kpool_layout & llama_memory_hybrid_idx::kpool_layout_get() const {
    GGML_ASSERT(kpool_lay != nullptr);

    return *kpool_lay;
}

llama_memory_hybrid_idx::kpool_layout & llama_memory_hybrid_idx::kpool_layout_mut() {
    GGML_ASSERT(kpool_lay != nullptr);

    return *kpool_lay;
}

// Pools are fixed by the positions relative to the sequence's first one, so the layout survives a plain
// append. A sequence edit can regroup them, and mem_idx_stale tells us it happened.
const llama_memory_hybrid_idx::kpool_layout & llama_memory_hybrid_idx::kpool_layout_update() {
    GGML_ASSERT(store != nullptr);

    if (!kpool_lay) {
        kpool_lay = std::make_unique<kpool_layout>();
    }

    auto & lay = *kpool_lay;

    const uint32_t kpool       = get_kpool();
    const auto *   attn        = get_mem_attn();
    const uint32_t n_stream_kv = attn->get_n_stream();
    const bool     unified     = n_stream_kv == 1;

    lay.n_pool_real = 0;

    for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
        auto & sq = lay.seqs[s];

        // a non unified cache gives each sequence its own stream, with stream local cell indices
        if (!unified && s >= (llama_seq_id) n_stream_kv) {
            sq = kpool_layout::seq();
            continue;
        }

        const auto & cells = attn->get_cells(unified ? 0 : s);
        const auto & sp    = cells.seq_pos_get(s);

        sq.strm = unified ? 0 : attn->get_stream(s);

        // an append (POS_CLEAN) or an edit after pos_min keeps every cell and pool before the stale position
        // speculative decoding edits the end of the sequence on each rejected draft, a full rebuild there costs O(n_ctx) per step
        const llama_pos stale = mem_idx_stale[s];
        bool keep = !sq.cells.empty() && !sp.empty() && sq.pos_min == sp.begin()->first && stale > sq.pos_min;
        if (keep) {
            if (stale != POS_CLEAN) {
                const auto cut = std::lower_bound(sq.cells.begin(), sq.cells.end(), std::make_pair(stale, uint32_t(0)));
                sq.cells.erase(cut, sq.cells.end());
                while (!sq.pools.empty() && sq.pools.back() + kpool > sq.cells.size()) {
                    sq.pools.pop_back();
                }
                sq.j_next = sq.pools.empty() ? 0 : sq.pools.back() + kpool;
            }
            auto it = stale == POS_CLEAN ? sp.upper_bound(sq.cells.back()) : sp.lower_bound(std::make_pair(stale, uint32_t(0)));
            for (; it != sp.end(); ++it) {
                sq.cells.push_back(*it);
            }
            keep = sq.cells.size() == sp.size();
        }

        // a new sequence, an edit at or before pos_min, or cells that do not match: group the whole sequence again
        if (!keep) {
            sq.cells.assign(sp.begin(), sp.end());
            sq.pools.clear();
            sq.j_next  = 0;
            sq.pos_min = sp.empty() ? 0 : sp.begin()->first;
        }

        // Pools start at the first valid token
        size_t j = sq.j_next;
        if (hparams_idx.indexer_kpool_by_order) {
            // consecutive cells in sequence order, whatever their positions
            for (; j + kpool <= sq.cells.size(); j += kpool) {
                sq.pools.push_back((uint32_t) j);
            }
        } else {
            while (j + kpool <= sq.cells.size()) {
                const llama_pos p0 = sq.cells[j].first;
                if ((p0 - sq.pos_min) % (llama_pos) kpool != 0) {
                    ++j;
                    continue;
                }
                bool ok = true;
                for (uint32_t k = 1; k < kpool; ++k) {
                    if (sq.cells[j + k].first != p0 + (llama_pos) k) {
                        ok = false;
                        break;
                    }
                }
                if (ok) {
                    sq.pools.push_back((uint32_t) j);
                    j += kpool;
                } else {
                    ++j;
                }
            }
        }
        sq.j_next = j;

        lay.n_pool_real += (uint32_t) sq.pools.size();
    }

    return lay;
}

llama_memory_hybrid_idx_context::llama_memory_hybrid_idx_context(llama_memory_status status) :
    llama_memory_hybrid_context(status) {}

llama_memory_hybrid_idx_context::llama_memory_hybrid_idx_context(llama_memory_hybrid_idx * mem) :
    llama_memory_hybrid_context(mem),
    mem(mem),
    // graph reservation walks a full context, and qwen4exp builds the sparse attention only when this is set
    // without it the reserved worst case is the dense graph, so ggml-alloc must grow the buffer on the first decode
    ns_ubatch(!mem->has_idx() ?
        std::vector<uint32_t>() : std::vector<uint32_t>{ mem->get_mem_attn()->get_n_stream() }) {
    if (kpool_track()) {
        mem->kpool_layout_update();
        auto st = kpool_build_sizes();
        const auto * attn = mem->get_mem_attn();
        const uint64_t n_pool_max = uint64_t(attn->get_size() / mem->get_kpool()) * attn->get_n_seq_max();
        GGML_ASSERT(n_pool_max <= UINT32_MAX - 64);
        st.n_pool_real = std::max(st.n_pool_real, uint32_t(n_pool_max));
        st.n_pool_ub   = st.n_pool_real;
        st.n_new   = st.n_pool_real;
        st.n_new_g = std::max(st.n_new, 1u);
        kpool_st = std::make_unique<kpool_state>(std::move(st));
        i_kpool  = 0;
    }
}

llama_memory_hybrid_idx_context::llama_memory_hybrid_idx_context(
        llama_memory_hybrid_idx * mem,
                  llama_context * lctx,
                           bool   optimize) :
    llama_memory_hybrid_context(mem, lctx, optimize),
    mem(mem) {}

llama_memory_hybrid_idx_context::llama_memory_hybrid_idx_context(
        llama_memory_hybrid_idx * mem,
                slot_info_vec_t   sinfos_attn,
                slot_info_vec_t   sinfos_idx,
      std::vector<llama_ubatch>   ubatches) :
    llama_memory_hybrid_context(mem, std::move(sinfos_attn), ubatches),
    mem(mem),
    ns_ubatch(llama_memory_hybrid_idx_ns(sinfos_idx)),
    sinfos_kpool(mem->has_idx() && mem->get_kpool() > 0 && mem->get_kpool_by_order() ? std::move(sinfos_idx) : slot_info_vec_t()) {
    // Sequence edits force the touched positions to re-pool.
    mem_idx_stale_batch = mem->mem_idx_stale_get();
}

llama_memory_hybrid_idx_context::~llama_memory_hybrid_idx_context() = default;

bool llama_memory_hybrid_idx_context::next() {
    // Clear only after a successful ubatch.
    if (i_cur == 0 && mem != nullptr) {
        mem->mem_idx_stale_clear();
    }
    // the table rows this ubatch wrote are current now (a failed ubatch is not committed, so its retry writes them again)
    if (kpool_st && i_kpool == i_cur && kpool_st->tab_seq >= 0) {
        mem->kpool_tab_set_ok(kpool_st->tab_seq, kpool_st->tab_to);
    }
    // and the blocks it completed or regrouped go to the KV store (copied once the device is done with this step)
    if (kpool_st && i_kpool == i_cur && mem != nullptr) {
        mem->kv_store_commit(kpool_st->new_list);
    }

    ++i_cur;

    return llama_memory_hybrid_context::next();
}

bool llama_memory_hybrid_idx_context::apply() {
    bool res = llama_memory_hybrid_context::apply();

    // Extend the pool layout with this ubatch's cells, then pick what it must re-pool.
    if (res && kpool_track()) {
        const auto & lay = mem->kpool_layout_update();
        if (!kpool_st) {
            kpool_st = std::make_unique<kpool_state>();
        }
        kpool_build_state(get_ubatch());
        i_kpool  = i_cur;

        // (the KV on the SSD runs every call of several tokens layer by layer, one ubatch too: it must be able to go back)
        if (ns_ubatch.size() > 1 || (mem->kv_ssd() && get_ubatch().n_tokens > 1)) {
            if (i_cur != kpool_snaps.size()) {
                kpool_replay_ok = false;
            } else if (kpool_replay_ok) {
                kpool_snap snap;
                snap.n_pool_real  = lay.n_pool_real;
                snap.st           = *kpool_st;
                for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
                    const auto & sq = lay.seqs[s];
                    if (sq.cells.empty() && sq.pools.empty()) {
                        continue;
                    }
                    snap.seqs.push_back({
                        s,
                        sq.pos_min,
                        sq.strm,
                        sq.cells.size(),
                        sq.pools.size(),
                        sq.j_next,
                        kpool_prefix_hash(sq, sq.cells.size(), sq.pools.size()),
                    });
                }
                kpool_snaps.push_back(std::move(snap));
            }
        }
    }

    return res;
}

bool llama_memory_hybrid_idx_context::rewind() {
    if (!llama_memory_hybrid_context::rewind()) {
        return false;
    }
    if (kpool_track()) {
        if (!kpool_replay_ok || kpool_snaps.size() != ns_ubatch.size()) {
            return false;
        }
        if (!kpool_lay_full) {
            kpool_lay_full = std::make_unique<llama_memory_hybrid_idx::kpool_layout>(mem->kpool_layout_get());
            for (const auto & snap : kpool_snaps) {
                for (const auto & sp : snap.seqs) {
                    const auto & full = kpool_lay_full->seqs[sp.s];
                    if (full.pos_min != sp.pos_min || full.strm != sp.strm ||
                            full.cells.size() < sp.cells_len || full.pools.size() < sp.pools_len ||
                            kpool_prefix_hash(full, sp.cells_len, sp.pools_len) != sp.hash) {
                        kpool_replay_ok = false;
                        return false;
                    }
                }
            }
        }
    }
    i_cur   = 0;
    i_kpool = SIZE_MAX;
    return true;
}

bool llama_memory_hybrid_idx_context::reapply() {
    const bool res = llama_memory_hybrid_context::reapply();
    if (!res) {
        return false;
    }
    if (kpool_track()) {
        static const bool test_no_kpool = getenv("MOE_STREAM_TEST_NO_KPOOL_REPLAY") &&
                                          atoi(getenv("MOE_STREAM_TEST_NO_KPOOL_REPLAY")) != 0;   // TEST ONLY
        if (!kpool_replay_ok || !kpool_lay_full || !kpool_st || i_cur >= kpool_snaps.size()) {
            return false;
        }
        if (!test_no_kpool) {
            const auto & snap = kpool_snaps[i_cur];
            auto & lay = mem->kpool_layout_mut();
            lay.n_pool_real = snap.n_pool_real;
            std::array<bool, LLAMA_MAX_SEQ> seen = {};
            for (const auto & sp : snap.seqs) {
                seen[sp.s] = true;
                auto & dst       = lay.seqs[sp.s];
                const auto & src = kpool_lay_full->seqs[sp.s];
                dst.pos_min = sp.pos_min;
                dst.strm    = sp.strm;
                dst.j_next  = sp.j_next;
                if (dst.cells.size() > sp.cells_len) {
                    dst.cells.resize(sp.cells_len);
                } else if (dst.cells.size() < sp.cells_len) {
                    dst.cells.insert(dst.cells.end(), src.cells.begin() + dst.cells.size(), src.cells.begin() + sp.cells_len);
                }
                if (dst.pools.size() > sp.pools_len) {
                    dst.pools.resize(sp.pools_len);
                } else if (dst.pools.size() < sp.pools_len) {
                    dst.pools.insert(dst.pools.end(), src.pools.begin() + dst.pools.size(), src.pools.begin() + sp.pools_len);
                }
            }
            for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
                if (!seen[s] && (!lay.seqs[s].cells.empty() || !lay.seqs[s].pools.empty())) {
                    lay.seqs[s] = llama_memory_hybrid_idx::kpool_layout::seq();
                }
            }
            *kpool_st = snap.st;
        }
        i_kpool = i_cur;
    }
    return true;
}

size_t llama_memory_hybrid_idx_context::replay_keep_bytes(size_t mask_elt) const {
    // the store needs no replay: a layer's pass writes only that layer's rows
    return llama_memory_hybrid_context::replay_keep_bytes(mask_elt);
}

bool llama_memory_hybrid_idx_context::kpool_track() const {
    // Derived from mem instead of being cached.
    return mem != nullptr && mem->has_idx() && mem->get_kpool() > 0 && !ns_ubatch.empty();
}

uint32_t llama_memory_hybrid_idx_context::get_n_stream() const {
    GGML_ASSERT(i_cur < ns_ubatch.size());

    return ns_ubatch[i_cur];
}

ggml_tensor * llama_memory_hybrid_idx_context::kpool_access::write_raw(ggml_tensor * values, ggml_tensor * rows) const {
    return ggml_set_rows(ctx, raw, values, rows);
}

ggml_tensor * llama_memory_hybrid_idx_context::kpool_access::gather_raw(ggml_tensor * rows) const {
    return ggml_get_rows(ctx, raw, rows);
}

ggml_tensor * llama_memory_hybrid_idx_context::kpool_access::scatter_pooled(ggml_tensor * values, ggml_tensor * rows) const {
    return ggml_set_rows(ctx, pooled, values, rows);
}

ggml_tensor * llama_memory_hybrid_idx_context::kpool_access::gather_pooled(ggml_tensor * rows) const {
    return ggml_get_rows(ctx, pooled, rows);
}

ggml_tensor * llama_memory_hybrid_idx_context::kpool_access::region_pooled(ggml_tensor * stored, llama_seq_id s, int64_t n) const {
    // a region holds pool_rows >= kpool_pad(its blocks) rows: the padded blocks read rows of the region itself, each a
    // pooled key written earlier or still zero (finite either way; the mask drops them)
    GGML_ASSERT(stored->ne[1] == pooled->ne[1] && n <= (int64_t) pool_rows);
    return ggml_view_3d(ctx, stored, stored->ne[0], 1, n, stored->nb[1], stored->nb[1], (size_t) s*pool_rows*stored->nb[1]);
}

llama_memory_hybrid_idx_context::kpool_access llama_memory_hybrid_idx_context::get_kpool_access(ggml_context * ctx, int32_t il) const {
    GGML_ASSERT(mem != nullptr && mem->has_idx());

    return kpool_access(ctx, mem->get_idx_raw(il), mem->get_idx_pooled(il), mem->get_idx_pool_rows());
}

uint32_t llama_memory_hybrid_idx_context::get_n_raw(const llama_ubatch & ubatch) const {
    uint32_t n = 0;
    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        n += (uint32_t) ubatch.n_seq_id[i];
    }
    return n;
}

void llama_memory_hybrid_idx_context::set_input_raw(ggml_tensor * raw_src, ggml_tensor * raw_rows, const llama_ubatch * ubatch) const {
    GGML_ASSERT(mem != nullptr && mem->has_idx());
    GGML_ASSERT(ggml_backend_buffer_is_host(raw_src->buffer) && ggml_backend_buffer_is_host(raw_rows->buffer));
    GGML_ASSERT(raw_src->ne[0] == (int64_t) get_n_raw(*ubatch) && raw_rows->ne[0] == raw_src->ne[0]);

    const auto &   lay   = mem->kpool_layout_get();
    const auto &   sinfo = sinfos_kpool[i_cur];
    const uint32_t n_tps = (uint32_t) sinfo.size();
    const uint32_t R     = mem->get_idx_raw_rows();
    // the ring holds a whole ubatch and the block before it: a bigger ubatch would overwrite raw keys it still pools
    GGML_ASSERT(ubatch->n_tokens + mem->get_kpool() <= R && "a ubatch larger than the raw-key ring");

    int32_t * src  = (int32_t *) raw_src->data;
    int64_t * rows = (int64_t *) raw_rows->data;

    // a token's raw key goes to the ring of each of its sequences, at its rank there
    uint32_t n = 0;
    for (uint32_t i = 0; i < ubatch->n_tokens; ++i) {
        for (int32_t k = 0; k < ubatch->n_seq_id[i]; ++k) {
            const llama_seq_id s = ubatch->seq_id[i][k];
            const int64_t r = kpool_rank(lay.seqs[s].cells, ubatch->pos[i], sinfo.idxs[i / n_tps][i % n_tps]);
            GGML_ASSERT(r >= 0);
            src[n]  = (int32_t) i;
            rows[n] = (int64_t) s*R + r % R;
            ++n;
        }
    }
}

// k-pool DSA indexer (glm5-next, qwen4exp QSA)

// Sizes only, used by the full cache context so get_n_kpool() works during graph reserve.
llama_memory_hybrid_idx_context::kpool_state llama_memory_hybrid_idx_context::kpool_build_sizes() const {
    const auto & lay = mem->kpool_layout_get();

    kpool_state st;
    st.n_pool_real = lay.n_pool_real;

    return st;
}

// Which pools this ubatch must re-pool.
// Store lifecycle:
// 1. The graph writes each token's raw key into the ring of its sequence, at its rank (set_input_raw).
// 2. This marks the pools the ubatch touches or completes as new, during decode that's one pool every kpool tokens, zero elsewise.
// 3. The graph pools only the new pools, from their members' ring rows, and writes each into the row of its block.
// 4. The scan reads the pools of the ubatch's sequences by row, fresh ones just written, older ones from earlier batches.
// A seq_* edit regroups the pools from the edited position on, so it stales them and the first ubatch of the next batch
// pools them again from the ring (for this model only the last n_rs_seq tokens can be edited, so their raw keys are there).
void llama_memory_hybrid_idx_context::kpool_build_state(const llama_ubatch & ubatch) {
    const auto & lay = mem->kpool_layout_get();
    auto & st = *kpool_st;

    const auto *   attn    = mem->get_mem_attn();
    const uint32_t kv_size = attn->get_size();
    const uint32_t kpool   = mem->get_kpool();

    st.n_pool_real = lay.n_pool_real;
    st.n_new       = 0;
    if (++st.generation == 0) {
        std::fill(st.is_new.begin(), st.is_new.end(), 0);
        st.generation = 1;
    }
    st.is_new.resize(lay.n_pool_real, 0);

    std::array<uint32_t, LLAMA_MAX_SEQ> pool_start;

    // a pool is marked once per sequence: sequences sharing cells (a seq_cp, or tokens decoded for several sequences)
    // each keep the pool in a row of their own region
    st.new_list.clear();
    auto mark = [&](llama_seq_id s, size_t k) {
        if (st.is_new[pool_start[s] + k] != st.generation) {
            st.is_new[pool_start[s] + k] = st.generation;
            ++st.n_new;
            st.new_list.emplace_back(s, (uint32_t) k);
        }
    };

    uint32_t ip = 0;
    for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
        const auto & sq = lay.seqs[s];
        pool_start[s] = ip;
        ip += (uint32_t) sq.pools.size();

        // A sequence edit invalidates only pools ending after the edited position.
        const llama_pos stale_from = i_cur == 0 ?
            mem_idx_stale_batch[s] : llama_memory_hybrid_idx::POS_CLEAN;
        if (stale_from == llama_memory_hybrid_idx::POS_CLEAN) {
            continue;
        }

        auto first = std::lower_bound(sq.pools.begin(), sq.pools.end(), stale_from,
                [&](uint32_t j, llama_pos p) { return sq.cells[j + kpool - 1].first < p; });
        for (auto it = first; it != sq.pools.end(); ++it) {
            mark(s, it - sq.pools.begin());
        }
    }
    GGML_ASSERT(ip == st.is_new.size());

    // the indexer scores only the pools of the ubatch's sequences
    st.n_pool_ub = 0;
    for (uint32_t i = 0; i < ubatch.n_seqs_unq; ++i) {
        st.n_pool_ub += (uint32_t) lay.seqs[ubatch.seq_id_unq[i]].pools.size();
    }

    // in order mode a token's cell gives its rank, and the rank its pool: positions cannot, as an image shares one
    const bool by_order = mem->get_kpool_by_order();
    const auto *   sinfo = by_order ? &sinfos_kpool[i_cur] : nullptr;
    const uint32_t n_tps = by_order ? (uint32_t) sinfo->size() : 0;

    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        const llama_pos p = ubatch.pos[i];
        for (int32_t k = 0; k < ubatch.n_seq_id[i]; ++k) {
            const llama_seq_id s = ubatch.seq_id[i][k];
            const auto & sq = lay.seqs[s];
            if (by_order) {
                const int64_t r = kpool_rank(sq.cells, p, sinfo->idxs[i / n_tps][i % n_tps]);
                GGML_ASSERT(r >= 0);
                if ((size_t) r / kpool < sq.pools.size()) {
                    mark(s, (size_t) r / kpool);
                }
                continue;
            }
            auto it = std::upper_bound(sq.pools.begin(), sq.pools.end(), p,
                    [&](llama_pos pos, uint32_t j) { return pos < sq.cells[j].first; });
            if (it == sq.pools.begin()) {
                continue;
            }
            --it;
            if (p <= sq.cells[*it + kpool - 1].first) {
                mark(s, it - sq.pools.begin());
            }
        }
    }

    // a ubatch touches at most t_s/kpool + 1 pools per sequence, pad to that bound so the graph keeps its shape
    // as the count moves; reserve sizes the list for every pool the cache can hold, so never pad past n_pool_max
    const uint32_t n_pool_max = kv_size / kpool * attn->get_n_seq_max();
    const uint32_t bound = ubatch.n_tokens/kpool + ubatch.n_seqs_unq;
    st.n_new_g = std::max({st.n_new, 1u, std::min({bound, kpool_pad(st.n_pool_real) - 1, n_pool_max})});

    std::sort(st.new_list.begin(), st.new_list.end());

    // one sequence: its table rows from the first that is not current (a pool to pool again, or past the committed ones) on
    st.tab_seq = -1;
    st.tab_from = st.tab_to = 0;
    if (ubatch.n_seqs_unq == 1 && kpool_pad(st.n_pool_ub) <= mem->get_idx_pool_rows()) {   // see get_kpool_seq
        const llama_seq_id s = ubatch.seq_id_unq[0];
        st.tab_seq = s;
        st.tab_to  = (uint32_t) lay.seqs[s].pools.size();
        st.tab_from = std::min(mem->kpool_tab_ok(s), st.tab_to);
        auto it = std::lower_bound(st.new_list.begin(), st.new_list.end(), std::make_pair(s, 0u));
        if (it != st.new_list.end() && it->first == s) {
            st.tab_from = std::min(st.tab_from, it->second);
        }
    }
    // padded like the new pool list, into the same spare rows (of the table)
    st.n_tab_g = std::max(st.tab_to - st.tab_from, st.n_new_g);
}

uint32_t llama_memory_hybrid_idx_context::get_n_kpool_tab() const {
    return kpool_cur().n_tab_g;
}

llama_seq_id llama_memory_hybrid_idx_context::get_kpool_seq(const llama_ubatch & ubatch) const {
    // the same rule as kpool_build_state's tab_seq
    return ubatch.n_seqs_unq == 1 && get_n_kpool() <= mem->get_idx_pool_rows() ? ubatch.seq_id_unq[0] : -1;
}

ggml_tensor * llama_memory_hybrid_idx_context::build_kpool_tab(ggml_context * ctx, ggml_tensor * tab_vals, ggml_tensor * tab_rows,
        llama_seq_id s, int64_t n_pool) const {
    ggml_tensor *  tab = mem->get_idx_tab();
    const uint32_t P   = mem->get_idx_pool_rows();
    GGML_ASSERT(n_pool <= (int64_t) P);

    ggml_tensor * w = ggml_set_rows(ctx, tab, tab_vals, tab_rows);
    // the sequence's region; the padded pools read rows of the region itself (cells of earlier pools, or 0): the pick
    // kernels never use them, their score is -inf
    ggml_tensor * v = ggml_view_2d(ctx, w, tab->ne[0], n_pool, w->nb[1], (size_t) s*P*w->nb[1]);
    return ggml_cast(ctx, v, GGML_TYPE_I32);
}

const llama_memory_hybrid_idx_context::kpool_state & llama_memory_hybrid_idx_context::kpool_cur() const {
    GGML_ASSERT(kpool_st != nullptr && i_kpool == i_cur && "k-pool state read before apply()");

    return *kpool_st;
}

uint32_t llama_memory_hybrid_idx_context::get_n_kpool() const {
    return kpool_pad(kpool_cur().n_pool_ub);
}

uint32_t llama_memory_hybrid_idx_context::get_n_kpool_new() const {
    return kpool_cur().n_new_g;
}

void llama_memory_hybrid_idx_context::set_input_kpool(ggml_tensor * pool_cells, ggml_tensor * pool_idxs, ggml_tensor * pool_mask, ggml_tensor * tail_idxs,
        ggml_tensor * sel_mask, ggml_tensor * new_pool_idxs, ggml_tensor * new_pool_rep,
        const llama_ubatch * ubatch, ggml_tensor * new_pool_pos, ggml_tensor * tab_vals, ggml_tensor * tab_rows, int tail_ring) const {
    GGML_ASSERT(mem != nullptr && mem->has_idx());

    const auto & st  = kpool_cur();
    const auto & lay = mem->kpool_layout_get();

    // a one-sequence ubatch reads the block table on the device, the others get the pools' rows and cells uploaded
    const bool host_pools = st.tab_seq < 0;
    GGML_ASSERT(host_pools ? pool_cells != nullptr && pool_idxs != nullptr : tab_vals != nullptr && tab_rows != nullptr);
    GGML_ASSERT(!host_pools || (ggml_backend_buffer_is_host(pool_cells->buffer) && ggml_backend_buffer_is_host(pool_idxs->buffer)));
    GGML_ASSERT( host_pools || (ggml_backend_buffer_is_host(tab_vals->buffer) && ggml_backend_buffer_is_host(tab_rows->buffer)));
    GGML_ASSERT(ggml_backend_buffer_is_host(pool_mask->buffer));
    GGML_ASSERT(ggml_backend_buffer_is_host(tail_idxs->buffer));

    const uint32_t kpool = mem->get_kpool();
    const uint32_t n_kv  = get_attn()->get_n_kv();

    const uint32_t n_tokens = ubatch->n_tokens;
    const uint32_t n_pool   = kpool_pad(st.n_pool_ub);
    const uint32_t n_new    = st.n_new;
    // the graph always pools at least one entry, padded to a stable bound, see kpool_build_state
    const uint32_t n_new_g  = st.n_new_g;

    const bool by_order = mem->get_kpool_by_order();

    GGML_ASSERT(st.is_new.size() == st.n_pool_real && st.new_list.size() == n_new);
    GGML_ASSERT(pool_mask->ne[0] == (pool_mask->type == GGML_TYPE_I32 ? 2 : (int64_t) n_pool) && pool_mask->ne[1] == (int64_t) n_tokens);
    GGML_ASSERT(tail_idxs->ne[0] == (int64_t) kpool - 1 && tail_idxs->ne[1] == (int64_t) n_tokens);
    GGML_ASSERT(!host_pools || (pool_cells->ne[0] == (int64_t) n_pool && pool_idxs->ne[0] == (int64_t) kpool && pool_idxs->ne[1] == (int64_t) n_pool));
    GGML_ASSERT( host_pools || (tab_rows->ne[0] == (int64_t) st.n_tab_g && tab_vals->ne[0] == (int64_t) kpool && tab_vals->ne[1] == (int64_t) st.n_tab_g));
    GGML_ASSERT(ggml_backend_buffer_is_host(new_pool_idxs->buffer));
    GGML_ASSERT(ggml_nelements(new_pool_idxs) == (int64_t) kpool*n_new_g);
    // the graph always scatters the fresh pooled keys back into the cache, see build_qsa_sel
    GGML_ASSERT(new_pool_rep != nullptr && ggml_backend_buffer_is_host(new_pool_rep->buffer));
    GGML_ASSERT(new_pool_rep->ne[0] == (int64_t) n_new_g);
    if (new_pool_pos != nullptr) {
        GGML_ASSERT(ggml_backend_buffer_is_host(new_pool_pos->buffer));
        GGML_ASSERT(new_pool_pos->ne[0] == 4*(int64_t) n_new_g);
    }

    // store rows: block k of sequence s in pooled row s*P + k, the raw key of rank r in ring row s*R + r % R
    const uint32_t P = mem->get_idx_pool_rows();
    const uint32_t R = mem->get_idx_raw_rows();

    // in order mode a token sees the pools and the tail up to its own rank in the sequence, which its cell pins down
    std::vector<int64_t> rank;
    if (by_order) {
        const auto &   sinfo = sinfos_kpool[i_cur];
        const uint32_t n_tps = (uint32_t) sinfo.size();

        rank.resize(n_tokens);
        for (uint32_t i = 0; i < n_tokens; ++i) {
            rank[i] = kpool_rank(lay.seqs[ubatch->seq_id[i][0]].cells, ubatch->pos[i], sinfo.idxs[i / n_tps][i % n_tps]);
            GGML_ASSERT(rank[i] >= 0);
        }
    }

    // padding and absent cells point at the n_kv sentinel row, one past the live cells
    const int32_t sentinel = (int32_t) n_kv;

    float *  gm    = nullptr;
    uint32_t n_sel = 0;
    uint32_t n_top = 0; // Pools per token in the selection.
    if (sel_mask != nullptr) {
        GGML_ASSERT(ggml_backend_buffer_is_host(sel_mask->buffer));
        GGML_ASSERT(sel_mask->type == GGML_TYPE_F32);
        GGML_ASSERT(sel_mask->ne[3] == (int64_t) n_tokens && sel_mask->ne[1] == 1 && sel_mask->ne[2] == 1);
        n_sel = (uint32_t) sel_mask->ne[0];
        // The tail slots, when selected, are the n_sel % kpool != 0 remainder.
        n_top = n_sel / kpool;
        GGML_ASSERT(n_sel % kpool == 0 || n_sel % kpool == kpool - 1);
        gm = (float *) sel_mask->data;
    }

    // the pools this ubatch pools (again): their members' ring rows, their store row and first member's position
    int32_t * nidx = (int32_t *) new_pool_idxs->data;
    int64_t * nrep = (int64_t *) new_pool_rep->data;
    int32_t * npos = new_pool_pos != nullptr ? (int32_t *) new_pool_pos->data : nullptr;

    if (npos != nullptr) {
        std::fill(npos, npos + 4*n_new_g, 0);
    }

    for (uint32_t i_new = 0; i_new < n_new; ++i_new) {
        const auto [s, pi] = st.new_list[i_new];
        const auto &   sq  = lay.seqs[s];
        const uint32_t j   = sq.pools[pi];
        for (uint32_t k = 0; k < kpool; ++k) {
            // a member's rank is its place in the sequence's cells; only the last R ranks still hold their raw key
            const size_t r = (size_t) j + k;
            GGML_ASSERT(r + R >= sq.cells.size() &&
                    "a pool to pool again reaches back further than the raw-key ring: only the last n_rs_seq tokens can be edited");
            nidx[(size_t) i_new*kpool + k] = (int32_t) ((size_t) s*R + r % R);
        }
        // The pooled key lives in the row of its block.
        nrep[i_new] = (int64_t) s*P + (int64_t) pi;
        if (npos != nullptr) {
            // a pooled key is rotated to the M-RoPE position of its first member
            const uint32_t c = sq.cells[j].second;
            const auto &   e = mem->get_mem_attn()->get_cells(s).ext_get(c);
            npos[0*n_new_g + i_new] = sq.cells[j].first;
            npos[1*n_new_g + i_new] = e.y;
            npos[2*n_new_g + i_new] = e.x;
            npos[3*n_new_g + i_new] = sq.cells[j].first;
        }
    }

    // Padded entries pool ring row 0 into spare rows that are never read, each its own: entries sharing a row would write it
    // from several threads in the scatter
    GGML_ASSERT(n_new_g - n_new <= mem->get_idx_zero_row() - mem->get_idx_spare_row());
    for (uint32_t i = n_new; i < n_new_g; ++i) {
        for (uint32_t k = 0; k < kpool; ++k) {
            nidx[(size_t) i*kpool + k] = 0;
        }
        nrep[i] = (int64_t) mem->get_idx_spare_row() + (i - n_new);
    }

    // the scored pools are laid out per sequence: the ubatch's sequences' pools, in sequence order
    std::vector<uint32_t> seq_pool_start(LLAMA_MAX_SEQ, 0);
    if (host_pools) {
        int32_t * pcell = (int32_t *) pool_cells->data;
        int32_t * pidx  = (int32_t *) pool_idxs->data;

        std::vector<uint8_t> seq_in_ub(LLAMA_MAX_SEQ, 0);
        for (uint32_t i = 0; i < n_tokens; ++i) {
            for (int32_t k = 0; k < ubatch->n_seq_id[i]; ++k) {
                seq_in_ub[ubatch->seq_id[i][k]] = 1;
            }
        }

        uint32_t ip = 0;
        for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
            seq_pool_start[s] = ip;
            if (!seq_in_ub[s]) {
                continue;
            }
            const auto & sq = lay.seqs[s];
            for (size_t pi = 0; pi < sq.pools.size(); ++pi, ++ip) {
                GGML_ASSERT(ip + 1 < n_pool);
                pcell[ip] = (int32_t) ((int64_t) s*P + (int64_t) pi);
                for (uint32_t k = 0; k < kpool; ++k) {
                    pidx[(size_t) ip*kpool + k] = (int32_t) sq.cells[sq.pools[pi] + k].second;
                }
            }
        }
        GGML_ASSERT(ip == st.n_pool_ub);

        for (; ip < n_pool; ++ip) {
            pcell[ip] = (int32_t) mem->get_idx_zero_row(); // a padded pool reads the zero row (masked, but never NaN)
            for (uint32_t k = 0; k < kpool; ++k) {
                pidx[(size_t) ip*kpool + k] = sentinel;
            }
        }
    } else {
        // the table rows that are not current yet, then padded writes into spare rows of their own
        const llama_seq_id s  = st.tab_seq;
        const auto &       sq = lay.seqs[s];
        float *   tv = (float *)   tab_vals->data;
        int64_t * tr = (int64_t *) tab_rows->data;
        const uint32_t n_tab = st.tab_to - st.tab_from;
        GGML_ASSERT(st.n_tab_g - n_tab <= mem->get_idx_zero_row() - mem->get_idx_spare_row());
        for (uint32_t i = 0; i < st.n_tab_g; ++i) {
            const bool real = i < n_tab;
            const uint32_t pi = st.tab_from + i;
            for (uint32_t k = 0; k < kpool; ++k) {
                const uint32_t c = real ? sq.cells[sq.pools[pi] + k].second : 0;
                GGML_ASSERT(c < (1u << 24) && "a cell number past what an F32 holds exactly");
                tv[(size_t) i*kpool + k] = (float) c;
            }
            tr[i] = real ? (int64_t) s*P + (int64_t) pi : (int64_t) mem->get_idx_spare_row() + (i - n_tab);
        }
    }

    // the pools of sequence s that end at or before position p (they are in position order)
    auto n_pools_by = [&](llama_seq_id s, llama_pos p) {
        const auto & sq = lay.seqs[s];
        return (uint32_t) (std::upper_bound(sq.pools.begin(), sq.pools.end(), p,
                [&](llama_pos pos, uint32_t j) { return pos < sq.cells[j + kpool - 1].first; }) - sq.pools.begin());
    };

    // a pool is visible when it belongs to the token's sequence and ends at or before it: the run [p0, p0 + nv) of the
    // scored pools, given as that pair (an i32 mask) or as a full row (f16 / f32)
    auto fill_mask = [&](auto * data) {
        using T = std::remove_pointer_t<decltype(data)>;
        constexpr bool range = std::is_same_v<T, int32_t>;

        for (uint32_t i = 0; i < n_tokens; ++i) {
            const llama_seq_id s = ubatch->seq_id[i][0];
            const llama_pos    p = ubatch->pos[i];

            const uint32_t p0 = seq_pool_start[s];
            const uint32_t np = (uint32_t) lay.seqs[s].pools.size();
            const uint32_t nv = by_order ? std::min(np, (uint32_t) ((rank[i] + 1)/kpool)) : n_pools_by(s, p);
            if constexpr (range) {
                data[2*i + 0] = (int32_t) p0;
                data[2*i + 1] = (int32_t) nv;
            } else {
                T * row = data + (size_t) i*n_pool;
                std::fill(row, row + n_pool, llama_cast<T>(-INFINITY));
                std::fill(row + p0, row + p0 + nv, llama_cast<T>(0.0f));
            }

            // Finite visible pools occupy the first min(nv, n_top) ranked slots.
            if (gm != nullptr) {
                const uint32_t nvc = std::min(nv, n_top);
                float * grow = gm + (size_t) i*n_sel;
                std::fill(grow,                        grow + (size_t) nvc*kpool,  0.0f);
                std::fill(grow + (size_t) nvc*kpool,   grow + (size_t) n_top*kpool, -INFINITY);
            }
        }
    };
    if (pool_mask->type == GGML_TYPE_I32) {
        fill_mask((int32_t *) pool_mask->data);
    } else if (pool_mask->type == GGML_TYPE_F16) {
        fill_mask((ggml_fp16_t *) pool_mask->data);
    } else {
        fill_mask((float *) pool_mask->data);
    }

    int32_t * tidx = (int32_t *) tail_idxs->data;
    GGML_ASSERT(!tail_ring || by_order);
    for (uint32_t i = 0; i < n_tokens; ++i) {
        const llama_seq_id s = ubatch->seq_id[i][0];
        const llama_pos    p = ubatch->pos[i];
        const auto & sq = lay.seqs[s];
        (void) p;

        const uint32_t n_tail = by_order ?
            (uint32_t) ((rank[i] + 1) % kpool) :
            (uint32_t) ((p - sq.pos_min + 1) % (llama_pos) kpool);

        for (uint32_t k = 0; k < kpool - 1; ++k) {
            int32_t cell = sentinel;
            bool    real = false;
            if (k < n_tail && by_order) {
                const uint32_t c = sq.cells[rank[i] - k].second;
                cell = tail_ring == 1 ? (int32_t) ((int64_t) s*R + (rank[i] - k) % R) : tail_ring == 2 ? (int32_t) (rank[i] - k) : (int32_t) c;
                real = true;
            } else if (tail_ring) {
                cell = INT32_MAX;
            } else if (k < n_tail) {
                const llama_pos pt = p - (llama_pos) k;
                auto it = std::lower_bound(sq.cells.begin(), sq.cells.end(), std::make_pair(pt, 0u));
                if (it != sq.cells.end() && it->first == pt) {
                    cell = (int32_t) it->second;
                    real = true;
                }
            }
            tidx[(size_t) i*(kpool - 1) + k] = cell;

            if (gm != nullptr && n_sel % kpool != 0) {
                gm[(size_t) i*n_sel + (size_t) n_top*kpool + k] = real ? 0.0f : -INFINITY;
            }
        }
    }
}

llama_kvc_layout::llama_kvc_layout(uint32_t n_blk, uint32_t n_slots, uint32_t n_ram_slots) :
        n_blk(n_blk), n_slots(n_slots), n_ram_slots(n_ram_slots), n_miss(std::min(n_slots, LLAMA_KVC_MISS_CAP)) {
    page        = 16;
    slot_block  = page       + n_blk;
    slot_stamp  = slot_block + n_slots;
    slot_ref    = slot_stamp + n_slots;
    ram_page    = slot_ref   + n_slots;
    ram_block   = ram_page   + n_blk;
    ram_free    = ram_block  + n_ram_slots;
    miss_block  = ram_free   + n_ram_slots;
    miss_slot   = miss_block + n_miss;
    miss_ram    = miss_slot  + n_miss;
    miss_victim = miss_ram   + n_miss;
    pre         = miss_victim + n_miss;   // (the KV on the SSD: the read-ahead lists' card-side copy - 2 lengths, then 2 lists)
    n           = pre + 2 + 4*(int64_t) LLAMA_KVC_PRE_CAP;
}

uint32_t llama_kvc_card_slots(uint32_t n_blk) {
    static const double share = getenv("MOE_STREAM_TEST_KV_CARD_SHARE") ? atof(getenv("MOE_STREAM_TEST_KV_CARD_SHARE")) : 0.5;
    return std::min<uint32_t>(n_blk, std::max<uint32_t>(1024, (uint32_t) (share*n_blk)));
}

// an empty context: no block anywhere, every RAM slot free (the stack holds them, top in control word 13)
static std::vector<int32_t> llama_kvc_state_empty(const llama_kvc_layout & lay) {
    std::vector<int32_t> s(lay.n, -1);
    std::fill(s.begin(), s.begin() + 16, 0);
    std::fill(s.begin() + lay.slot_ref, s.begin() + lay.slot_ref + lay.n_slots, 0);
    for (uint32_t i = 0; i < lay.n_ram_slots; ++i) {
        s[lay.ram_free + i] = (int32_t) i;
    }
    s[13] = (int32_t) lay.n_ram_slots;
    return s;
}

std::unique_ptr<llama_kvc_parts> llama_kvc_prepare(const llama_model & model, ggml_type type_k, ggml_type type_v, uint32_t kv_size,
        uint32_t n_seq_max, uint32_t n_ubatch, uint32_t n_rs_seq, bool offload, bool flash_attn, bool no_alloc,
        std::function<void()> sync, int32_t card_share) {
    static const bool test_off = getenv("MOE_STREAM_TEST_NO_KV_CACHE") && atoi(getenv("MOE_STREAM_TEST_NO_KV_CACHE")) != 0;
    const auto & hp = model.hparams;
    if (test_off || no_alloc || !offload || !flash_attn || n_seq_max != 1 || !sync || model.arch != LLM_ARCH_QWEN4EXP ||
        hp.indexer_head_size == 0 || hp.indexer_kpool == 0 || !hp.indexer_kpool_by_order) {
        return nullptr;
    }
    const uint32_t kpool = hp.indexer_kpool;
    // the ring of the newest ranks: the indexer's raw ring (llama_memory_hybrid_idx's constructor), the same rows
    const uint32_t R     = GGML_PAD(n_ubatch + kpool + n_rs_seq, kpool);

    // the sparse-attention layers, all on one GPU whose backend can make a device buffer over host memory
    std::vector<int32_t> ls;
    ggml_backend_dev_t dev = nullptr;
    for (uint32_t il = 0; il < hp.n_layer(); ++il) {
        if (hp.is_recr(il) || !hp.has_kv(il) || hp.dsv4_compress_ratios[il] == 0) {
            continue;
        }
        ggml_backend_dev_t d = model.dev_layer(il);
        if (!d || ggml_backend_dev_type(d) == GGML_BACKEND_DEVICE_TYPE_CPU || (dev && d != dev)) {
            return nullptr;
        }
        dev = d;
        ls.push_back((int32_t) il);
    }
    if (ls.empty()) {
        return nullptr;
    }
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    auto from_ptr = reg ? (ggml_backend_buffer_t (*)(ggml_backend_buffer_type_t, void *, size_t))
            ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_buffer_from_ptr") : nullptr;
    ggml_backend_buffer_type_t host_buft = ggml_backend_dev_host_buffer_type(dev);
    ggml_backend_buffer_type_t dev_buft  = ggml_backend_dev_buffer_type(dev);
    if (!from_ptr || !host_buft) {
        LLAMA_LOG_WARN("%s: no KV card cache: %s cannot read host memory directly\n", __func__, ggml_backend_dev_name(dev));
        return nullptr;
    }

    auto p = std::make_unique<llama_kvc_parts>();
    p->keep_full = getenv("MOE_STREAM_TEST_KVC_KEEP_FULL") && atoi(getenv("MOE_STREAM_TEST_KVC_KEEP_FULL")) != 0;
    p->sync      = std::move(sync);
    const uint32_t n_ram = kv_size;                                   // the cells of the one sequence's stream
    const uint32_t n_blk = (n_ram + kpool - 1)/kpool;
    // the card's blocks: the streaming engine's split (decided with the pools: where the blocks cost the experts least), else - no
    // streaming engine, or the test switch - a share of them
    const auto * ms = model.moe_stream();
    uint32_t n_slots = ms && ms->kvc_card_blocks > 0 && !getenv("MOE_STREAM_TEST_KV_CARD_SHARE") ? std::min(n_blk, ms->kvc_card_blocks)
                                                                                                  : llama_kvc_card_slots(n_blk);
    if (const char * e = getenv("MOE_STREAM_TEST_KV_SLOTS")) {
        n_slots = std::min<uint32_t>(n_blk, std::max(1, atoi(e)));
    }
    // every block lives in one place: the card holds n_slots of them, RAM the rest. The KV on the SSD (card_share 10-99, with the
    // KV store, which keeps every block on the drive): the card holds that share of them, RAM slots only carry the blocks on
    // their way in, the rest is on the drive. TEST ONLY: MOE_STREAM_TEST_KV_SSD_SLOTS=<card slots per layer> (with the store)
    static const int ssd_slots = getenv("MOE_STREAM_TEST_KV_SSD_SLOTS") ? atoi(getenv("MOE_STREAM_TEST_KV_SSD_SLOTS")) : 0;
    const bool ssd = card_share >= 0 && (ssd_slots > 0 || (card_share >= 10 && card_share < 100));
    if (ssd) {
        // (the streaming engine's plan holds the share down to the card's room)
        n_slots = ssd_slots > 0 ? std::min<uint32_t>(n_blk, std::max(2048, ssd_slots)) :
                  ms && ms->kvc_ssd ? std::min(n_blk, ms->kvc_card_blocks) : llama_kvc_ssd_blocks(n_blk, card_share);
        fprintf(stderr, "llama_kvc: the KV on the SSD: %u of %u blocks per sparse layer on the card (%.0f %%), the rest read from the "
                "KV store's drive when a step picks them\n", n_slots, n_blk, 100.0*n_slots/std::max<uint32_t>(1, n_blk));
    }
    // (the KV on the SSD: RAM slots carry only blocks off the card on their way in - never more than the blocks the card cannot
    // hold, none when it holds them all. A call of several tokens runs through the cache only when the card holds every block)
    const uint32_t n_ram_slots = ssd ? std::min<uint32_t>(n_blk - n_slots, llama_kvc_ssd_ram_slots(hp.indexer_top_k, kpool)) : n_blk - n_slots;
    p->ssd = ssd;
    const llama_kvc_layout lay(n_blk, n_slots, n_ram_slots);

    // the RAM: one page-locked buffer for every layer's K and V block slots
    const auto row_k = [&](int32_t il) { return ggml_row_size(type_k, hp.n_embd_k_gqa(il)); };
    const auto row_v = [&](int32_t il) { return ggml_row_size(type_v, hp.n_embd_v_gqa(il)); };
    size_t ram_bytes = 0;
    for (int32_t il : ls) {
        const size_t rows = std::max<size_t>(1, (size_t) n_ram_slots*kpool);
        ram_bytes += GGML_PAD(rows*row_k(il), 256) + GGML_PAD(rows*row_v(il), 256) + GGML_PAD((size_t) n_blk*sizeof(int32_t), 256) +
                     (ssd ? GGML_PAD((LLAMA_KVC_MAIL_HDR + 2*(size_t) lay.n_miss + 4*(size_t) LLAMA_KVC_PRE_CAP + n_ram_slots)*sizeof(int32_t), 256) : 0);
    }
    ggml_backend_buffer_ptr host(ggml_backend_buft_alloc_buffer(host_buft, ram_bytes));
    if (!host || ggml_backend_buffer_get_type(host.get()) != host_buft) {
        LLAMA_LOG_WARN("%s: no KV card cache: %.1f MiB of page-locked RAM could not be allocated\n", __func__, ram_bytes/1024.0/1024.0);
        return nullptr;
    }
    uint8_t * base = (uint8_t *) ggml_backend_buffer_get_base(host.get());
    ggml_backend_buffer_ptr view(from_ptr(dev_buft, base, ram_bytes));
    if (!view) {
        return nullptr;
    }

    ggml_init_params ip = { 8*ls.size()*ggml_tensor_overhead(), nullptr, true };
    ggml_context_ptr ctx_ram(ggml_init(ip));
    ggml_context_ptr ctx_dev(ggml_init(ip));
    size_t off = 0;
    for (int32_t il : ls) {
        llama_kvc_layer x;
        const int64_t ek = hp.n_embd_k_gqa(il), ev = hp.n_embd_v_gqa(il);
        x.ram_k  = ggml_new_tensor_2d(ctx_ram.get(), type_k, ek, std::max<int64_t>(1, (int64_t) n_ram_slots*kpool));
        x.ram_v  = ggml_new_tensor_2d(ctx_ram.get(), type_v, ev, std::max<int64_t>(1, (int64_t) n_ram_slots*kpool));
        x.k_pool = ggml_new_tensor_2d(ctx_dev.get(), type_k, ek, (int64_t) R + (int64_t) n_slots*kpool);
        x.v_pool = ggml_new_tensor_2d(ctx_dev.get(), type_v, ev, (int64_t) R + (int64_t) n_slots*kpool);
        x.state  = ggml_new_tensor_1d(ctx_dev.get(), GGML_TYPE_I32, lay.n);
        ggml_format_name(x.ram_k,  "kvc_ram_k_l%d", il);
        ggml_format_name(x.ram_v,  "kvc_ram_v_l%d", il);
        ggml_format_name(x.k_pool, "kvc_k_l%d", il);
        ggml_format_name(x.v_pool, "kvc_v_l%d", il);
        ggml_format_name(x.state,  "kvc_state_l%d", il);
        ggml_backend_tensor_alloc(view.get(), x.ram_k, base + off);
        off += GGML_PAD(ggml_nbytes(x.ram_k), 256);
        ggml_backend_tensor_alloc(view.get(), x.ram_v, base + off);
        off += GGML_PAD(ggml_nbytes(x.ram_v), 256);
        x.where = (int32_t *) (base + off);   // (the device writes it through the same address: the buffer is mapped)
        std::fill(x.where, x.where + n_blk, INT32_MIN);
        off += GGML_PAD((size_t) n_blk*sizeof(int32_t), 256);
        if (ssd) {
            const size_t n_lists = LLAMA_KVC_MAIL_HDR + 2*(size_t) lay.n_miss + 4*(size_t) LLAMA_KVC_PRE_CAP;
            const size_t n_mail  = n_lists + n_ram_slots;   // (then one arrival mark per RAM slot: 1 = its data is there)
            x.mail = (int32_t *) (base + off);
            std::fill(x.mail, x.mail + n_lists, 0);
            std::fill(x.mail + n_lists, x.mail + n_mail, 1);
            off += GGML_PAD(n_mail*sizeof(int32_t), 256);
        }
        p->layers[il] = x;
    }
    // one layer image for a long prompt's layer-by-layer call (the layers' rows alike, as Qwen4's are)
    bool same = true;
    for (int32_t il : ls) {
        same = same && hp.n_embd_k_gqa(il) == hp.n_embd_k_gqa(ls[0]) && hp.n_embd_v_gqa(il) == hp.n_embd_v_gqa(ls[0]);
    }
    if (same) {
        p->stage_k = ggml_new_tensor_2d(ctx_dev.get(), type_k, hp.n_embd_k_gqa(ls[0]), n_ram);
        p->stage_v = ggml_new_tensor_2d(ctx_dev.get(), type_v, hp.n_embd_v_gqa(ls[0]), n_ram);
        ggml_set_name(p->stage_k, "kvc_stage_k");
        ggml_set_name(p->stage_v, "kvc_stage_v");
        if (ssd) {   // (which blocks the image holds, and the blocks complete before the call at [n_blk])
            p->stage_have = ggml_new_tensor_1d(ctx_dev.get(), GGML_TYPE_I32, (int64_t) n_blk + 1);
            ggml_set_name(p->stage_have, "kvc_stage_have");
        }
    } else if (!p->keep_full) {
        return nullptr;   // a prompt would have nothing but the cache to read: keep the attention cache
    }
    ggml_backend_buffer_ptr pool(ggml_backend_alloc_ctx_tensors_from_buft(ctx_dev.get(), dev_buft));
    if (!pool) {
        LLAMA_LOG_WARN("%s: no KV card cache: no room on %s for its pool\n", __func__, ggml_backend_dev_name(dev));
        return nullptr;
    }
    ggml_backend_buffer_clear(pool.get(), 0);
    const std::vector<int32_t> init = llama_kvc_state_empty(lay);
    for (auto & [il, x] : p->layers) {
        ggml_backend_tensor_set(x.state, init.data(), 0, init.size()*sizeof(int32_t));
    }
    p->n_slots     = n_slots;
    p->n_blocks    = n_blk;
    p->n_ram       = n_ram;
    p->n_ram_slots = n_ram_slots;
    LLAMA_LOG_INFO("%s: KV card cache: %u of %u blocks per layer on %s, the other %u in page-locked RAM (%.1f MiB), %s (%.1f MiB on "
            "the card for %zu layers)%s\n", __func__, n_slots, n_blk, ggml_backend_dev_name(dev), n_ram_slots, ram_bytes/1024.0/1024.0,
            p->stage_k ? "one layer image" : "no layer image", ggml_backend_buffer_get_size(pool.get())/1024.0/1024.0, p->layers.size(),
            p->keep_full ? "; the attention cache keeps its own K / V too (test)" : "");
    p->ctxs.push_back(std::move(ctx_ram));
    p->ctxs.push_back(std::move(ctx_dev));
    p->bufs.push_back(std::move(view));
    p->bufs.push_back(std::move(host));
    p->bufs.push_back(std::move(pool));
    return p;
}

const llama_memory_hybrid_idx::kvc_layer * llama_memory_hybrid_idx::get_kvc(int32_t il) const {
    auto it = kvc.find(il);
    return it == kvc.end() ? nullptr : &it->second;
}

void llama_memory_hybrid_idx::kvc_edit(llama_seq_id seq_id, llama_pos p0, int ok) {
    if (kvc.empty()) {
        return;
    }
    const uint32_t kpool = get_kpool();
    uint32_t cut = UINT32_MAX;   // the first block the edit changes (blocks the sequence has: its complete pools)
    for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
        if (seq_id >= 0 && s != seq_id) {
            continue;
        }
        if (kpool_lay) {
            const auto & cells = kpool_lay->seqs[s].cells;
            const size_t rank = p0 > 0 ? std::lower_bound(cells.begin(), cells.end(), std::make_pair(p0, 0u)) - cells.begin() : 0;
            if (rank/kpool < kpool_lay->seqs[s].pools.size()) {
                cut = std::min<uint32_t>(cut, (uint32_t) (rank/kpool));
            }
        }
        if (ok != 0) {
            kvc_ok[s] = ok > 0;
        }
    }
    if (ok != 0) {
        cut = 0;   // emptied, or its rows are no longer its own: every block goes
        kvc_ssd_card_from = 0;   // (none is left on the drive alone)
    }
    if (cut != UINT32_MAX) {
        kvc_free_from(cut);
    }
}

// every block at or after block cut leaves the card and RAM (the card cache runs with one sequence); the device first finishes
void llama_memory_hybrid_idx::kvc_free_from(uint32_t cut) {
    if (kvc_sync) {
        kvc_sync();
    }
    const llama_kvc_layout lay(kvc_blocks, kvc_slots, kvc_ram_slots);
    std::vector<int32_t> st(lay.n);
    for (auto & [il, x] : kvc) {
        ggml_backend_tensor_get(x.state, st.data(), 0, st.size()*sizeof(int32_t));
        for (uint32_t b = cut; b < lay.n_blk; ++b) {
            const int32_t c = st[lay.page + b];
            if (c >= 0 && st[lay.slot_block + c] == (int32_t) b) {
                st[lay.slot_block + c] = -1;
                st[lay.slot_stamp + c] = -1;
                st[lay.slot_ref   + c] = 0;
            }
            st[lay.page + b] = -1;
            const int32_t r = st[lay.ram_page + b];
            if (r >= 0) {
                st[lay.ram_block + r] = -1;
                st[lay.ram_free + st[13]++] = r;
                st[lay.ram_page + b] = -1;
            }
        }
        ggml_backend_tensor_set(x.state, st.data(), 0, st.size()*sizeof(int32_t));
    }
}

int llama_memory_hybrid_idx_context::kvc_mode(const llama_ubatch & ubatch, bool stage, bool layer_major) const {
    if (mem == nullptr || mem->get_kvc_slots() == 0 || !mem->get_kpool_by_order()) {
        return 0;
    }
    const llama_seq_id s = get_kpool_seq(ubatch);
    if (s < 0 || !mem->kvc_seq_ok(s)) {
        // (the card cache holding the only K / V keeps every sequence's rows its own; a worst-case reserve has no sequence)
        GGML_ASSERT((!mem->get_kvc_owns() || s < 0) && "the card cache lost a sequence's K / V");
        return mem->get_kvc_owns() ? (stage && mem->get_kvc_stage_k() ? 2 : 1) : 0;
    }
    if (!layer_major && ubatch.n_tokens <= 32) {
        return 1;
    }
    return stage && mem->get_kvc_stage_k() ? 2 : 1;
}

void llama_memory_hybrid_idx_context::set_input_kvc(ggml_tensor * stage_rows, ggml_tensor * info, const llama_ubatch * ubatch,
        bool fill_each, int32_t layer) const {
    GGML_ASSERT(ggml_backend_buffer_is_host(info->buffer) && (!stage_rows || ggml_backend_buffer_is_host(stage_rows->buffer)));
    GGML_ASSERT(!stage_rows || stage_rows->ne[0] == (int64_t) get_n_raw(*ubatch));

    const auto &   lay   = mem->kpool_layout_get();
    const auto &   sinfo = sinfos_kpool[i_cur];
    const uint32_t n_tps = (uint32_t) sinfo.size();
    const uint32_t n_ram = mem->get_kvc_ram_rows();

    int64_t * srows = stage_rows ? (int64_t *) stage_rows->data : nullptr;
    int64_t   r_end = 0;
    int64_t   r_beg = INT64_MAX;
    uint32_t  n = 0;
    for (uint32_t i = 0; i < ubatch->n_tokens; ++i) {
        for (int32_t k = 0; k < ubatch->n_seq_id[i]; ++k) {
            const llama_seq_id s = ubatch->seq_id[i][k];
            const int64_t r = kpool_rank(lay.seqs[s].cells, ubatch->pos[i], sinfo.idxs[i / n_tps][i % n_tps]);
            GGML_ASSERT(r >= 0 && r < (int64_t) n_ram);
            if (srows) {
                srows[n] = r;
            }
            ++n;
            r_end = std::max(r_end, r + 1);
            r_beg = std::min(r_beg, r);
        }
    }
    int32_t * x = (int32_t *) info->data;
    x[0] = std::max<int32_t>(0, get_kpool_seq(*ubatch));
    x[1] = (int32_t) (r_end - (int64_t) mem->get_idx_raw_rows());   // the ranks [r_end - raw_rows, r_end) are in the ring
    x[2] = 0;   // (unused)
    // a layer-by-layer call runs its ubatches again for each layer: the first one fills the layer's image with the ranks before it
    x[3] = (fill_each || i_cur == 0) && r_beg != INT64_MAX ? (int32_t) r_beg : 0;
    // the ranks this ubatch writes: [x[4], x[5]) (one sequence: consecutive); the blocks they complete get a home after the writes
    x[4] = r_beg != INT64_MAX ? (int32_t) r_beg : 0;
    x[5] = (int32_t) r_end;
    // the KV on the SSD: the image's blocks on the drive are read before the graph (the card fills those in its slots, the ring)
    GGML_UNUSED(layer);   // (the KV on the SSD: a layer image reads its picked blocks itself, TOP_K_MASK mode 8)
}

