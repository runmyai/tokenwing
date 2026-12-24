#pragma once

#include "llama-memory-hybrid.h"
#include "llama-kv-store.h"

#include <array>
#include <atomic>
#include <condition_variable>
#include <functional>
#include <limits>
#include <mutex>
#include <thread>
#include <memory>
#include <vector>

//
// llama_memory_hybrid_idx
//

// llama_memory_hybrid plus the indexer's store, for block-sparse attention (qwen4exp QSA): per sparse-attention layer, the
// pooled key of every complete block of kpool tokens (one row per block, in each sequence's block order) and a ring of the
// recent raw keys, the only raw keys pooling still reads. The blocks follow the attention cache's cells.

// The card's cache of a sparse-attention layer's K / V (see llama_memory_hybrid_idx::get_kvc)
struct llama_kvc_layer {
    ggml_tensor * k_pool = nullptr;
    ggml_tensor * v_pool = nullptr;
    ggml_tensor * state  = nullptr;
    ggml_tensor * ram_k  = nullptr;
    ggml_tensor * ram_v  = nullptr;
    ggml_tensor * k_full = nullptr;   // the attention cache's own K / V, kept only for a test that compares (else null)
    ggml_tensor * v_full = nullptr;
    int32_t *     where  = nullptr;   // per block, page-locked RAM the device writes: the slot it gave the block when it was made
                                      // (>= 0 card slot, -1 - r RAM slot r, INT32_MIN none, INT32_MIN + 1 the layer image of a
                                      // prompt) - what the KV store copies from
    int32_t *     mail   = nullptr;   // the KV on the SSD: the layer's mailbox for the host's reader (page-locked; see the CUDA
                                      // card cache's qsa_kvc_state), null = off
};
constexpr uint32_t LLAMA_KVC_MAIL_HDR = 16;
constexpr uint32_t LLAMA_KVC_PRE_CAP  = 1024;   // a layer's read-ahead list (ggml-cuda QSA_KVC_PRE_CAP)

// The card cache's memory, made before the memory is built (llama_model::create_memory): the sparse-attention layers leave the
// attention cache only when it exists
struct llama_kvc_parts {
    std::map<int32_t, llama_kvc_layer>   layers;
    ggml_tensor *                        stage_k = nullptr;
    ggml_tensor *                        stage_v = nullptr;
    ggml_tensor *                        stage_have = nullptr;   // the KV on the SSD: the image's marks (n_blk + 1 ints)
    std::vector<ggml_context_ptr>        ctxs;
    std::vector<ggml_backend_buffer_ptr> bufs;
    uint32_t                             n_slots  = 0;   // card slots
    uint32_t                             n_blocks = 0;   // blocks of the context
    uint32_t                             n_ram    = 0;   // the context's cells (ranks)
    uint32_t                             n_ram_slots = 0;   // RAM slots: the blocks the card does not hold
    bool                                 keep_full = false;   // test (MOE_STREAM_TEST_KVC_KEEP_FULL): the attention cache keeps its K / V
    bool                                 ssd = false;   // the KV on the SSD: a small card cache, RAM slots only carry blocks in
    std::function<void()>                sync;   // the context's synchronize (llama_memory_params::device_sync)
};

// The card cache's state per layer (I32, on the device): where each block of the context is - a card slot or a RAM slot,
// never both (the newest ranks are also in the ring) - and the per-call lists of the swaps. Offsets in int32 words
struct llama_kvc_layout {
    int64_t page, slot_block, slot_stamp, slot_ref, ram_page, ram_block, ram_free, miss_block, miss_slot, miss_ram, miss_victim, pre, n;
    uint32_t n_blk, n_slots, n_ram_slots, n_miss;
    llama_kvc_layout(uint32_t n_blk, uint32_t n_slots, uint32_t n_ram_slots);
};
// the misses one call can move into the card (the lists' length); more are read from RAM where they are
constexpr uint32_t LLAMA_KVC_MISS_CAP = 4096;
// the KV on the SSD: the card's slots for share % of n_blk blocks (at least four steps' picks), and the RAM slots that carry blocks on
// their way in (a reply step has at most its picks missing, and the read-ahead's lists of the same width - one, two with the test
// switch for a second guess; a list's slots go back before the next one is made)
inline uint32_t llama_kvc_ssd_blocks(uint32_t n_blk, int32_t share) {
    return std::min<uint32_t>(n_blk, std::max<uint32_t>(2048, (uint32_t) (((uint64_t) n_blk*share + 99)/100)));
}
inline uint32_t llama_kvc_ssd_ram_slots(uint32_t top_k, uint32_t kpool) { return 3*std::max<uint32_t>(1, top_k/kpool) + 512; }

// the card's slots for n_blk blocks without the streaming engine's split (llama_moe_stream::kvc_card_blocks), or with the test
// switch MOE_STREAM_TEST_KV_CARD_SHARE: that share of them (default 0.5), at least 1,024, at most all
uint32_t llama_kvc_card_slots(uint32_t n_blk);

// nullptr where it cannot run: not qwen4exp, the cache not on one GPU that reads host memory directly, flash attention off,
// several sequences, page-locked RAM or device memory not to be had (the layers then keep their attention cache)
std::unique_ptr<llama_kvc_parts> llama_kvc_prepare(const llama_model & model, ggml_type type_k, ggml_type type_v, uint32_t kv_size,
        uint32_t n_seq_max, uint32_t n_ubatch, uint32_t n_rs_seq, bool offload, bool flash_attn, bool no_alloc,
        std::function<void()> sync, int32_t card_share = -1);   // card_share: -1 no KV store; 10-99 the KV on the SSD

class llama_memory_hybrid_idx : public llama_memory_hybrid {
public:
    llama_memory_hybrid_idx(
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
                            /* the indexer cache exists only if this is given */
    const layer_filter_cb & filter_idx,
                            /* the KV store: its directory (empty = none) and the expert reader's busy check */
       const std::string & kv_store_dir = std::string(),
     std::function<bool()> kv_store_io_busy = nullptr,
                            /* the card cache (llama_kvc_prepare), or null */
     std::unique_ptr<llama_kvc_parts> kvc_parts = nullptr);

    // Defined out of line because kpool_layout is incomplete here.
    ~llama_memory_hybrid_idx();

    //
    // llama_memory_i
    //

    llama_memory_context_ptr init_batch(
            llama_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) override;

    llama_memory_context_ptr init_full() override;

    llama_memory_context_ptr init_update(llama_context * lctx, bool optimize) override;

    void clear(bool data) override;

    bool seq_rm  (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1) override;
    void seq_cp  (llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) override;
    void seq_keep(llama_seq_id seq_id)                                                          override;
    void seq_add (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, llama_pos shift) override;
    void seq_div (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, int d) override;

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const override;

    // (the card cache holding the sparse-attention K / V cannot rotate them: no shifts then)
    bool get_can_shift() const override { return !kvc_owns && llama_memory_hybrid::get_can_shift(); }

    // state write/load

    void state_write(llama_io_write_i & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) const override;
    void state_read (llama_io_read_i  & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0)       override;

    void device_done() override;
    bool wants_layer_events() const override { return kv_store != nullptr; }
    void device_wait() override { if (kv_store) { kv_store->barrier(); } }
    void device_layers_done(int32_t il_from, int32_t il_to, const std::vector<ggml_backend_event_t> & evs) override;
    bool device_pending() const override { return kv_store && kv_store->card() && kv_store->has_pending(); }
    bool kv_link(llama_seq_id seq_id, const char * dir) override {
        if (!kv_store || !kv_store->card()) { return false; }
        kv_store->barrier();
        return kv_store->link_named(seq_id, dir);
    }
    bool kv_adopt(const char * dir) override { return kv_store && kv_store->card() && kv_store->adopt(dir); }
    // before a step that may move the card cache's blocks (one that reads through the cache): the KV store's copies of the blocks
    // handed over so far are done
    void kv_store_wait() const { if (kv_store) { kv_store->barrier(); } }

    //
    // llama_memory_hybrid_idx specific API
    //

    // the KV store (llama-kv-store.h): the blocks a successful ubatch completed or regrouped, and every block of a sequence
    // whose cells came from elsewhere (a restore, a copy) - committed now, copied off the device at the next device_done()
    void kv_store_commit(const std::vector<std::pair<llama_seq_id, uint32_t>> & new_list);

    // whether the model carries an indexer
    bool has_idx() const { return store != nullptr; }

    // The store, per sparse-attention layer il:
    //   pooled: [indexer_head_size, pool_rows*n_seq_max + spare + 1] - the pooled key of block k of sequence s in row
    //           s*pool_rows + k; then the spare rows that the padded new entries of a ubatch write; the last row stays zero
    //   raw:    [indexer_head_size, raw_rows*n_seq_max] - the raw key of the token of rank r of sequence s in row
    //           s*raw_rows + r % raw_rows (rank = place in the sequence's cells, sorted by position)
    ggml_tensor * get_idx_pooled(int32_t il) const;
    ggml_tensor * get_idx_raw   (int32_t il) const;
    uint32_t get_idx_pool_rows() const;
    uint32_t get_idx_raw_rows () const;
    uint32_t get_idx_spare_row() const; // the first spare row of pooled
    uint32_t get_idx_zero_row () const; // the last row of pooled, never written
    //   tab:    [kpool, rows of pooled] F32 - the cells of block k of sequence s in row s*pool_rows + k (a cell number is
    //           exact in an F32 below 2^24); once, on the first sparse-attention layer's device, read by every such layer
    ggml_tensor * get_idx_tab() const;
    // the leading pools of seq_id whose table row is current on the device: raised after a ubatch that wrote them succeeded,
    // dropped to 0 when the sequence's cells move (restore, copy, clear)
    uint32_t kpool_tab_ok(llama_seq_id seq_id) const { return kpool_tab_ok_n[seq_id]; }
    void     kpool_tab_set_ok(llama_seq_id seq_id, uint32_t n) { kpool_tab_ok_n[seq_id] = n; }

    // The model's indexer pool size.
    uint32_t get_kpool() const { return hparams_idx.indexer_kpool; }

    // The card's cache of a sparse-attention layer's K / V (flash attention, the layer's cache on a GPU, one sequence): every
    // complete block of 4 tokens lives in one place - a card slot (kvc_slots of them, rows after the ring) or a page-locked
    // RAM slot the device reads and writes directly (kvc_ram_slots) - and the newest raw_rows ranks are also in the ring on the
    // card (row rank % raw_rows). Replies make the blocks their tokens pick card-resident (a miss and an evicted block trade
    // places); prompts read a layer image. Where each block is: the layer's state (llama_kvc_layout), changed by the device
    // during calls and by the host only between them (edits after a device sync, restores)
    using kvc_layer = llama_kvc_layer;
    const kvc_layer * get_kvc(int32_t il) const;   // nullptr: no cache for this layer (and then for none)
    // a long prompt's layer-by-layer call reads one layer at a time from a full image of it in rank order: [row, kvc_ram_rows]
    // on the device, filled from RAM at the layer's first chunk (nullptr: none - the layers' rows differ)
    ggml_tensor * get_kvc_stage_k() const { return kvc_stage_k; }
    ggml_tensor * get_kvc_stage_v() const { return kvc_stage_v; }
    ggml_tensor * get_kvc_stage_have() const { return kvc_stage_have; }
    uint32_t get_kvc_slots()    const { return kvc_slots; }
    // the card cache holds the sparse-attention layers' only K / V (their attention cache has none)
    bool get_kvc_owns() const { return kvc_owns; }
    uint32_t get_kvc_blocks()   const { return kvc_blocks; }
    uint32_t get_kvc_ram_rows() const { return kvc_ram_rows; }    // the context's ranks
    uint32_t get_kvc_ram_slots() const { return kvc_ram_slots; }  // RAM block slots
    // whether seq_id's K / V in RAM and in the ring are its cells' (false after a restore, a copy or a shift placed cells
    // there that the device did not write, until the sequence is emptied)
    bool kvc_seq_ok(llama_seq_id seq_id) const { return !kvc.empty() && kvc_ok[seq_id]; }
    // graphs built per reading mode (cells, cache, layer image), for the end-of-run line
    mutable std::array<uint64_t, 3> kvc_graphs = {};

    // Whether pools are kpool consecutive cells in sequence order (qwen4exp) instead of kpool consecutive positions.
    bool get_kpool_by_order() const { return hparams_idx.indexer_kpool_by_order; }

    // Which cells of a sequence make up which pool of kpool consecutive positions (or cells, in order mode).
    // It is kept here because it outlives the batch: pools are fixed by the positions relative to the
    // sequence's first one, so a ubatch only ever appends to it. A sequence edit drops it from the stale
    // position on, or all of it for an edit at or before the first position, see mem_idx_stale.
    struct kpool_layout;

    const kpool_layout & kpool_layout_update();
    const kpool_layout & kpool_layout_get() const;
    kpool_layout       & kpool_layout_mut();

    // The pooled keys persist in the idx cache across batches. A sequence edit can regroup the pools
    // from some position on, which stales every pooled key at or after it. POS_CLEAN means none.
    using stale_pos_t = std::array<llama_pos, LLAMA_MAX_SEQ>;

    static constexpr llama_pos POS_CLEAN = std::numeric_limits<llama_pos>::max();

    static stale_pos_t stale_pos_clean() {
        stale_pos_t res;
        res.fill(POS_CLEAN);
        return res;
    }

    const stale_pos_t & mem_idx_stale_get() const { return mem_idx_stale; }
    void mem_idx_stale_clear() { mem_idx_stale.fill(POS_CLEAN); }

private:
    // forget seq_id (all of it if seq_id < 0) in every cache at once, so a failed restore cannot leave the caches out of step
    // seq_id < 0 drops the whole context, as the caches themselves do on a failed restore
    void state_drop(llama_seq_id seq_id);

    llama_hparams hparams_idx;

    // the indexer's store, see get_idx_pooled; null without an indexer
    struct idx_store;
    std::unique_ptr<idx_store> store;

    // unique_ptr because kpool_layout is incomplete here
    std::unique_ptr<kpool_layout> kpool_lay;

    std::array<uint32_t, LLAMA_MAX_SEQ> kpool_tab_ok_n = {}; // see kpool_tab_ok

    // the card's cache, see get_kvc
    std::map<int32_t, kvc_layer>        kvc;
    std::vector<ggml_context_ptr>       kvc_ctxs;
    std::vector<ggml_backend_buffer_ptr> kvc_bufs;   // the device pools and states, the RAM (pinned) and its device views
    bool                                kvc_owns = false;   // the sparse-attention layers have no attention cache K / V
    ggml_tensor *                       kvc_stage_k  = nullptr;
    ggml_tensor *                       kvc_stage_v  = nullptr;
    ggml_tensor *                       kvc_stage_have = nullptr;
    uint32_t                            kvc_ram_slots = 0;
    std::function<void()>               kvc_sync;   // waits for the device (the context's synchronize): edits change its tables
    uint32_t                            kvc_slots    = 0;
    uint32_t                            kvc_blocks   = 0;
    uint32_t                            kvc_ram_rows = 0;
    std::array<bool, LLAMA_MAX_SEQ>     kvc_ok = {};
    // an edit of seq_id (every sequence: < 0) from position p0 on; ok: 1 the sequence is emptied, -1 its K / V in RAM no
    // longer match its cells (a restore, a copy, a shift, a removal in the middle), 0 unchanged (a cut of its end)
    void kvc_edit(llama_seq_id seq_id, llama_pos p0, int ok);
    void kvc_free_from(uint32_t cut);
    // a sequence's n K / V rows of one layer in rank order (K, then V), from the card, RAM and the ring: emit(ptr, bytes) in
    // pieces; and the other way (a restore: the first blocks into RAM slots, the rest into card slots, the ring refilled)
    // (ranks [r0, n): r0 a whole number of blocks)
    void kvc_rows(const kvc_layer & x, llama_seq_id s, uint32_t n, const std::function<void(const void *, size_t)> & emit, uint32_t r0 = 0,
                     bool from_store = false) const;   // from_store: the KV store's copy of a block where it holds it
    void kvc_put(const kvc_layer & x, llama_seq_id s, uint32_t n, llama_io_read_i & io);
    void kvc_place(const kvc_layer & x, int kv, uint32_t n, uint32_t r0, uint32_t cnt, const uint8_t * src, std::vector<uint8_t> & ring) const;
    void kvc_put_end(const kvc_layer & x, uint32_t n, std::vector<uint8_t> * ring);   // (ring[2]: K, V)

    // the KV store, null without a directory or where it cannot run; declared after the caches' members so it is
    // destroyed (its thread joined) first
    std::unique_ptr<llama_kv_store> kv_store;
    std::array<bool, LLAMA_MAX_SEQ> kv_store_full = {};   // the sequence's blocks are all to be committed again
    std::array<uint32_t, LLAMA_MAX_SEQ> kv_store_from = {};   // (from this block on: a restore's named segments are held already)
    // the store must not read cells about to change: wait for its copies, then forget the blocks of seq from position p0
    // on (seq < 0: every sequence); full = they come back all at once (a restore, a copy)
    void kv_store_edit(llama_seq_id seq, llama_pos p0, bool full);

    // The KV on the SSD (kvc_ssd): every complete block is on the drive (the store), the card holds a small cache, RAM slots
    // only carry blocks on their way in. A reply step's lookup lists the blocks it found on neither (the layer's mailbox,
    // llama_kvc_layer::mail) and waits on the card; the reader thread reads them into their RAM slots (worker threads in
    // parallel) and answers. A prompt's layer image reads the blocks its layer picked through the same mailboxes
    bool                     kvc_ssd = false;
    uint32_t                 kvc_ssd_card_from = 0;   // a restore: the first block placed in the card (the ones before stay on the drive)
    std::atomic<bool>        kvc_rd_on   { false };   // a reply step is running: the reader watches the mailboxes
    std::atomic<bool>        kvc_rd_stop { false };
    std::atomic<uint64_t>    kvc_rd_quiet { 0 };      // the reader's rounds that found nothing to read
    std::thread              kvc_rd;
    std::vector<std::thread> kvc_rd_pool;
    std::mutex               kvc_rd_m;
    std::condition_variable  kvc_rd_cv;
    std::mutex               kvc_job_m;            // a parallel job (kvc_par): its function, size and generation
    std::condition_variable  kvc_job_cv;
    std::function<void(int, int)> kvc_job_fn;
    int                      kvc_job_n = 0;
    uint64_t                 kvc_job_gen = 0;
    std::atomic<uint64_t>    kvc_job_ctr { 0 };    // (generation << 32) | the next index
    std::atomic<int>         kvc_job_left { 0 };
    std::vector<std::vector<uint8_t>> kvc_tmp;     // per worker (0 = the caller): two aligned buffers in one
    uint64_t kvc_rd_lists = 0, kvc_rd_blocks = 0;  // the reader's lists with blocks to read, the blocks, the time answering them
    int64_t  kvc_rd_us = 0, kvc_rd_max_us = 0;
    // where a reply step's time goes in this mode (the log line at the end): the reader's loops and CPU, its workers' CPU, the
    // main thread's input steps
    uint64_t kvc_rd_loops = 0, kvc_rd_idle = 0;
    int64_t  kvc_rd_cpu_us = 0;
    std::atomic<int64_t> kvc_w_cpu_us { 0 };
  public:
    mutable std::atomic<int64_t> kvc_t_store_us { 0 }, kvc_t_wake_us { 0 }, kvc_t_input_us { 0 }, kvc_n_steps { 0 };
  private:
    void kvc_par(int n, const std::function<void(int i, int w)> & fn);
    void kvc_worker(int w);
    void kvc_reader_loop();
    uint8_t * kvc_buf(int w, int which) const;     // worker w's aligned buffer (0 the read's, 1 the rows')
    size_t    kvc_li(int32_t il) const;            // the layer's index among the card cache's (= the store's)
    size_t    kvc_li_of(const kvc_layer & x) const;
public:
    bool kv_ssd() const override { return kvc_ssd; }
    bool drive_full() const override { return no_drive_room; }
    bool no_drive_room = false;   // the last batch was refused: its blocks have no room on the KV store's drive
    bool kv_ssd_drive(uint32_t n_new) const override {
        if (!kvc_ssd) {
            return false;
        }
        if (kvc_ssd_card_from > 0) {
            return true;   // (a restored chat: its named blocks stayed on the drive, however empty the card is)
        }
        llama_pos n = 0;   // (the longest sequence's tokens after the call; a block leaves the card only once the card is full)
        for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
            n = std::max(n, seq_pos_max(s) + 1);
        }
        return (uint64_t) (n + n_new) / get_kpool() > kvc_slots;
    }
    void kvc_reader_drain();                                 // waits until the reader has read every list it was given
    void kvc_step(bool on);                                  // a reply step starts (true) / the device is done (false)
private:

    // drop seq_id's grouping (every sequence's if seq_id < 0), so the next update groups its cells from scratch without
    // pooling anything again: after a restore placed the sequence in other cells
    void kpool_layout_forget(llama_seq_id seq_id);

    // seq_id < 0 stales every sequence, p0 < 0 stales the sequence from its first position
    void mem_idx_stale_set(llama_seq_id seq_id, llama_pos p0);

    // the position an edit at p0 stales the sequence from
    llama_pos mem_idx_stale_pos(llama_seq_id seq_id, llama_pos p0) const;

    stale_pos_t mem_idx_stale = stale_pos_clean();
};

class llama_memory_hybrid_idx_context : public llama_memory_hybrid_context {
public:
    // one sparse-attention layer's store, as graph ops
    class kpool_access {
    public:
        ggml_tensor * write_raw(ggml_tensor * values, ggml_tensor * rows) const; // raw keys into the ring
        ggml_tensor * gather_raw(ggml_tensor * rows) const;                      // raw keys of the given ring rows (F32)
        ggml_tensor * scatter_pooled(ggml_tensor * values, ggml_tensor * rows) const;
        ggml_tensor * gather_pooled(ggml_tensor * rows) const;                   // pooled keys of the given rows (F32)
        // the first n blocks of sequence s in place, as [dim, 1, n] in the store's type; stored = the scatter's result,
        // so the read follows this call's writes
        // the stored rows as they are now (no write of this graph before them): a read-ahead of a later layer
        ggml_tensor * stored_region(llama_seq_id s, int64_t n) const { return region_pooled(pooled, s, n); }
        ggml_tensor * region_pooled(ggml_tensor * stored, llama_seq_id s, int64_t n) const;

    private:
        friend class llama_memory_hybrid_idx_context;

        kpool_access(ggml_context * ctx, ggml_tensor * raw, ggml_tensor * pooled, uint32_t pool_rows) :
            ctx(ctx), raw(raw), pooled(pooled), pool_rows(pool_rows) {}

        ggml_context * ctx;
        ggml_tensor  * raw;
        ggml_tensor  * pooled;
        uint32_t       pool_rows;
    };

    using slot_info_vec_t = llama_kv_cache::slot_info_vec_t;

    // used for errors
    explicit llama_memory_hybrid_idx_context(llama_memory_status status);

    // used to create a full-cache context
    explicit llama_memory_hybrid_idx_context(llama_memory_hybrid_idx * mem);

    // used to create an update context
    llama_memory_hybrid_idx_context(
            llama_memory_hybrid_idx * mem,
                      llama_context * lctx,
                               bool   optimize);

    // used to create a batch processing context from a batch
    llama_memory_hybrid_idx_context(
            llama_memory_hybrid_idx * mem,
                    slot_info_vec_t   sinfos_attn,
                    slot_info_vec_t   sinfos_idx,
          std::vector<llama_ubatch>   ubatches);

    ~llama_memory_hybrid_idx_context(); // Defined out of line because kpool_state is incomplete here.

    //
    // llama_memory_context_i
    //

    bool next()    override;
    bool apply()   override;
    bool rewind()  override;
    bool reapply() override;

    size_t replay_keep_bytes(size_t mask_elt) const override;

    //
    // llama_memory_hybrid_idx_context specific API
    //

    // whether the model carries an indexer
    bool has_idx() const { return mem != nullptr && mem->has_idx(); }

    // streams in the current slot info, the `ns` of get_k/get_v; 1 if unified
    uint32_t get_n_stream() const;

    // glm5-next and qwen4exp, complete pools of kpool cells per sequence, scored as whole pools.
    uint32_t get_n_kpool    () const; // Padded pool count, where the last pool is always unused.
    uint32_t get_n_kpool_new() const; // Pools to re-pool this ubatch, padded to a stable bound, never below 1.
    kpool_access get_kpool_access(ggml_context * ctx, int32_t il) const;
    // the raw keys this ubatch writes: n_seq_id[i] of them for token i (one per sequence), see set_input_raw
    uint32_t get_n_raw(const llama_ubatch & ubatch) const;
    // raw_src (I32 [n_raw]): the ubatch token each written raw key is; raw_rows (I64 [n_raw]): its row in the raw ring
    void set_input_raw(ggml_tensor * raw_src, ggml_tensor * raw_rows, const llama_ubatch * ubatch) const;
    // A ubatch of one sequence reads its pools' cells from the block table on the device (llama_memory_hybrid_idx::get_idx_tab):
    // it writes the table rows that are not current (tab_vals F32 [kpool, n], tab_rows I64 [n], n = get_n_kpool_tab(), padded
    // to a stable count) and reads the region as the graph's I32 [kpool, n_pool] pool_idxs (build_kpool_tab). A ubatch of
    // several sequences uploads pool_cells / pool_idxs instead.
    uint32_t get_n_kpool_tab() const;
    // the ubatch's one sequence when its pools fit a store region (they always do outside the worst-case reserve of several
    // sequences): its pooled keys are read in place and its pools' cells from the table; else -1 (gathered, uploaded)
    llama_seq_id get_kpool_seq(const llama_ubatch & ubatch) const;
    ggml_tensor * build_kpool_tab(ggml_context * ctx, ggml_tensor * tab_vals, ggml_tensor * tab_rows, llama_seq_id s, int64_t n_pool) const;
    // sel_mask (F32 [n_sel, 1, 1, n_tokens], can be null): 0 for the live selection slots, -inf for the dead ones
    // new_pool_pos (I32 [4*n_new]): M-RoPE position of each new pool's first member, for pooled keys rotated at pooling time
    // pool_cells / pool_idxs are null for a one-sequence ubatch, tab_vals / tab_rows null for the others
    // tail_ring: the tail as rows of the card cache's ring (1: s*raw_rows + rank % raw_rows) or of a layer's image (2: rank),
    // INT32_MAX for the missing ones
    void set_input_kpool(ggml_tensor * pool_cells, ggml_tensor * pool_idxs, ggml_tensor * pool_mask, ggml_tensor * tail_idxs,
                         ggml_tensor * sel_mask, ggml_tensor * new_pool_idxs, ggml_tensor * new_pool_rep,
                         const llama_ubatch * ubatch, ggml_tensor * new_pool_pos = nullptr,
                         ggml_tensor * tab_vals = nullptr, ggml_tensor * tab_rows = nullptr, int tail_ring = 0) const;

    // the card's cache of the sparse-attention layers' K / V (llama_memory_hybrid_idx::get_kvc)
    const llama_memory_hybrid_idx::kvc_layer * get_kvc(int32_t il) const { return mem ? mem->get_kvc(il) : nullptr; }
    const llama_memory_hybrid_idx * get_mem_idx() const { return mem; }
    bool get_kvc_any() const { return mem != nullptr && mem->get_kvc_slots() > 0; }
    // how the ubatch's sparse attention reads K / V: 0 the attention cache's cells; 1 the blocks its tokens pick, made
    // resident in the card cache (the ubatch's one sequence has its K / V in RAM); 2 a layer-by-layer call's image of the
    // layer in rank order (stage: one sparse-attention layer in the graph)
    // stage: the graph can read a layer image (a layer-by-layer call's graph of one sparse-attention layer, or a graph of all
    // layers - its layers fill the image in turn); replies and short pieces (32 tokens or fewer) outside a layer-by-layer call
    // read the cache
    int kvc_mode(const llama_ubatch & ubatch, bool stage, bool layer_major) const;
    // stage_rows (I64 [n_raw], one per raw key as in set_input_raw, may be null): each written K / V's row in the layer image
    // (its rank); info (I32 [8]): the ubatch's one sequence, the first rank still
    // in the ring, the generation, the rows to fill the image with from RAM (the ranks before the call, at its first ubatch),
    // the first rank the ubatch writes and one past its last (info is I32 [8])
    // (fill_each: every ubatch fills the image - a graph of all layers, whose layers share it - not only a layer-by-layer
    // call's first one)
    void set_input_kvc(ggml_tensor * stage_rows, ggml_tensor * info, const llama_ubatch * ubatch, bool fill_each, int32_t layer = -1) const;
    void kv_store_wait() const { mem->kv_store_wait(); }
    void kvc_step_begin() const { if (mem->kv_ssd()) { mem->kvc_step(true); } }

private:
    llama_memory_hybrid_idx * mem = nullptr;

    // streams per ubatch, read from the slot infos
    // declared first, so it is initialised while sinfos_idx is still intact
    const std::vector<uint32_t> ns_ubatch;

    // the indexer cells of each ubatch, kept for pools in cache order (qwen4exp): token s*n + i of ubatch u
    // sits in cell idxs[s][i] of stream strm[s] of sinfos_kpool[u], and several cells can share a position
    const slot_info_vec_t sinfos_kpool;

    // mirrors the base class's ubatch cursor, which is private there
    size_t i_cur = 0;

    // Which pools of the layout this ubatch must re-pool. The layout itself belongs to the memory.
    struct kpool_state;
    kpool_state kpool_build_sizes() const;
    void kpool_build_state(const llama_ubatch & ubatch);
    const kpool_state & kpool_cur() const;

    // unique_ptr because kpool_state is incomplete here.
    std::unique_ptr<kpool_state> kpool_st;

    // The ubatch kpool_st was built for, guards against reads before apply.
    size_t i_kpool = SIZE_MAX;

    // Whether this context tracks k-pool states.
    bool kpool_track() const;

    // Per-ubatch k-pool layout prefix and state recorded on the first pass for rewind()/reapply()
    struct kpool_snap;
    std::vector<kpool_snap>                       kpool_snaps;
    std::unique_ptr<llama_memory_hybrid_idx::kpool_layout> kpool_lay_full;
    bool                                          kpool_replay_ok = true;

    // Positions each sequence must re-pool from, cleared only after the first ubatch succeeds
    llama_memory_hybrid_idx::stale_pos_t mem_idx_stale_batch = llama_memory_hybrid_idx::stale_pos_clean();
};
