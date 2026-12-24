#pragma once

#include "llama.h"

#include <algorithm>
#include <array>
#include <condition_variable>
#include <map>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <thread>
#include <vector>

struct ggml_tensor;
struct ggml_backend_buffer;
struct ggml_backend_event;

// A copy of the sparse-attention layers' KV cache off the device: every finished block of kpool cells of every such layer
// is copied once into RAM and written once to a file per sequence. The copies are taken by the store's own thread after
// the device finished the step that wrote them (device_done), so nothing waits on the token's path.
//
// File and RAM layout: segments of seg_blocks blocks; a segment holds, for each layer, its blocks one after another, each
// block's K rows then its V rows (one read fetches a block), the layer's region padded to the direct-I/O alignment. RAM holds whole segments in slots (page-locked
// where the backend offers it): a sequence's newest segment stays in a slot until it is complete; a complete segment is
// written in the background (only while the expert reader has nothing in flight) and stays in its slot until a slot is
// needed (least recently used first).
//
// Files: a complete segment is one file in the directory, named by a hash of its contents (seg-<name>.kvs), written once and
// never changed; segments alike (chats that share a start) are one file. A saved chat names its segments and keeps them by
// hard links in a folder of its own (link_named); the store's own names go when no sequence of it uses them, so a file lives as
// long as a saved chat or a sequence holds it. A segment still being written by a long prompt is a .part file. The store's files
// are in a folder of its own in the directory (<pid>-<n>), removed with the store.
class llama_kv_store {
public:
    struct layer {
        int32_t                    il = -1;   // model layer
        std::vector<ggml_tensor *> k;         // per stream: [row size, cells]
        std::vector<ggml_tensor *> v;
        size_t                     k_row = 0; // bytes per cell
        size_t                     v_row = 0;
        // the KV card cache instead of cells (k / v empty): a block's rows live in a slot - on the card (pool_k / pool_v, slot c
        // at row pool_row0 + c*kpool) or in RAM (ram_k / ram_v, host memory, slot r at row r*kpool). where[block] is the home the
        // device gave the block when it was made: >= 0 a card slot, -1 - r RAM slot r, INT32_MIN none
        const int32_t *            where  = nullptr;
        ggml_tensor *              pool_k = nullptr;
        ggml_tensor *              pool_v = nullptr;
        size_t                     pool_row0 = 0;
        const uint8_t *            ram_k  = nullptr;
        const uint8_t *            ram_v  = nullptr;
        ggml_tensor *              stage_k = nullptr;   // a prompt's layer image (rows = ranks): where[] INT32_MIN + 1
        ggml_tensor *              stage_v = nullptr;
    };

    struct params {
        std::string                dir;            // the files' directory
        uint32_t                   kpool       = 4;
        uint32_t                   seg_blocks  = 256;
        uint32_t                   n_seq       = 1;
        uint32_t                   n_slots     = 0;  // RAM segment slots (0: two per sequence + one)
        ggml_backend_buffer_type * host_buft   = nullptr; // page-locked host memory when the backend has it, else plain RAM
        std::function<bool()>      io_busy;            // true while the expert reader has reads in flight
    };

    // nullptr with the reason when it cannot run here (the engine then runs without it)
    static std::unique_ptr<llama_kv_store> create(const params & p, std::vector<layer> layers, std::string & why);

    ~llama_kv_store();

    // main thread. commit: a block whose cells the current step wrote (or re-wrote); device_done: every block committed so
    // far is final on the device - hand them to the store's thread
    void commit(llama_seq_id seq, uint32_t strm, uint32_t block, const uint32_t * cells);
    void device_done();
    // inside a call: the layers in lmask (bit i = layers[i]) are final for every block committed so far once the events
    // (none: already) have completed - a layer-by-layer prompt hands its blocks over layer group by layer group, so the
    // copies and writes spread over the prompt instead of following it
    void layers_done(uint64_t lmask, const std::vector<ggml_backend_event *> & evs);
    uint64_t layer_mask(int32_t il_from, int32_t il_to) const;

    // the blocks live in the KV card cache's slots (not in cells); main thread: blocks committed and not handed over yet
    bool card() const { return !layers_.empty() && layers_[0].where != nullptr; }
    bool has_pending() const { return !pending_.empty(); }

    // main thread: wait until every block handed over is copied (before cells change: an edit, a restore); blocks committed
    // and not handed over stay pending
    void barrier();
    // after barrier(): forget blocks >= block_from of seq, pending ones too (they are committed again when they come back)
    void seq_drop_from(llama_seq_id seq, uint32_t block_from);

    // test: every block held compared with its cells on the device (RAM slot or file); false with the first difference. With the
    // card cache, truth(i, k, v) gives layers[i]'s K and V rows of sequence 0 in block order (where they are now)
    bool check(std::string & why, const std::function<bool(size_t, std::vector<uint8_t> &, std::vector<uint8_t> &)> & truth = nullptr);

    using name_t = std::array<uint64_t, 2>;

    // after barrier(): the names of seq's first segments that are complete and in their files (at most the first n_max)
    std::vector<name_t> named_prefix(llama_seq_id seq, uint32_t n_max = UINT32_MAX) const;
    // the named prefix's files hard-linked (else copied) into dir, made if needed; false when one could not be
    bool link_named(llama_seq_id seq, const std::string & dir) const;
    // before a restore: the segment files in dir linked (else copied) into the store's directory where it has none of that name
    bool adopt(const std::string & dir);
    // a segment's bytes by name into dst (seg_bytes(), aligned to 4096), its contents checked against the name
    bool read_named(const name_t & name, uint8_t * dst) const;
    bool named_exists(const name_t & name) const;
    // the KV on the SSD (sequence 0, the store idle: after barrier() or inside a reply step): the K rows (into dk) and V rows
    // (into dv, either may be null) of blocks [b, b + n) of layers[li], one segment, from its RAM slot or its file in one read;
    // tmp: scratch aligned to 4096 of at least read_tmp_bytes(n) bytes. False: not held (never for a committed block after barrier())
    bool read_blocks(size_t li, uint32_t b, uint32_t n, uint8_t * dk, uint8_t * dv, uint8_t * tmp) const;
    size_t read_tmp_bytes(uint32_t n_blocks) const;
    // block b of sequence 0 is held whole (every layer copied; after barrier())
    bool holds(uint32_t b) const {
        const auto & segs = seqs_[0].segs;
        const uint32_t i = b/p_.seg_blocks, j = b % p_.seg_blocks;
        return i < segs.size() && j < segs[i].present.size() && segs[i].present[j];
    }
    // a segment's bytes (seg_bytes()): layers[li]'s K rows and V rows of all its blocks, each in rank order
    void unpack_layer(const uint8_t * seg, size_t li, uint8_t * dk, uint8_t * dv) const { unpack(seg + lay_off_[li], li, 0, p_.seg_blocks, dk, dv); }
    // after a restore placed seq's first names.size() segments' blocks: they are held, named and committed (nothing copied again)
    void set_named(llama_seq_id seq, const std::vector<name_t> & names);
    uint32_t seg_blocks() const { return p_.seg_blocks; }

    struct stats {
        uint64_t blocks_copied  = 0;
        uint64_t bytes_copied   = 0;
        uint64_t segs_written   = 0;
        uint64_t bytes_written  = 0;
        uint64_t segs_read_back = 0;   // segments read from the file into a slot (a re-written block in an evicted segment)
        int64_t  t_copy_us      = 0;
        int64_t  t_write_us     = 0;
        int64_t  t_wait_io_us   = 0;   // waiting for the expert reader to have nothing in flight
        uint64_t n_barrier      = 0;   // the main thread waited for the copies (barrier) - how often and how long
        int64_t  t_barrier_us   = 0;
        int64_t  t_cpu_us       = 0;   // the store thread's CPU time
    };
    stats get_stats() const;

    size_t seg_bytes() const { return seg_bytes_; }
    bool   has_room(uint32_t n_tokens) const;   // whether the drive has room for the segments of n_tokens more
    size_t ram_bytes() const { return (size_t) n_slots_ * seg_bytes_; }

private:
    llama_kv_store() = default;

    struct job {
        llama_seq_id seq;
        uint32_t     strm;
        uint32_t     block;
        uint32_t     cells[4];
        uint64_t     lmask;   // pending: the layers handed over so far; in a batch: the layers to copy
    };

    struct batch {
        std::vector<job>                   jobs;
        std::vector<ggml_backend_event *>  evs;   // waited for before the copies
    };

    struct segment {
        int32_t              slot    = -1;    // RAM slot holding it, -1 = none
        bool                 on_file = false; // the file holds all of its blocks as they are now
        bool                 dirty   = false; // the slot holds blocks the file does not
        std::vector<uint8_t> present;         // per block: every layer copied
        std::vector<uint64_t> lmask;          // per block: the layers copied
        uint64_t             file_lmask = 0;  // layers whose strips went straight to the .part file (a whole segment at once)
        uint32_t             n_present = 0;
        uint64_t             last_use  = 0;
        intptr_t             part      = -1;      // the .part file a long prompt's layer groups write, until it is complete
        std::vector<uint64_t> strip_h;            // per layer, K then V: the strips' hashes (two seeds each) as they were written
        name_t               name {};             // the named file holding its bytes as they were when it was complete
        bool                 has_name = false;    // (still readable after a later edit: on_file then says it is stale)
    };

    struct seq_state {
        std::deque<segment>   segs;
        std::vector<uint32_t> cells;            // per block: its cells and stream (for the check), 4 + 1 each
    };

    void worker();
    void process(batch & b);
    void copy_rows(size_t il, const job & a, size_t n, bool run, uint8_t * dk, uint8_t * dv);   // n blocks of layers_[il] from a on
    int32_t slot_for(llama_seq_id seq, uint32_t iseg);     // a slot holding the segment (read back from the file if needed)
    bool write_segment(llama_seq_id seq, uint32_t iseg);    // a complete slot to its named file (if none of that name yet)
    bool write_bytes(intptr_t fh, const uint8_t * src, size_t n, uint64_t off);   // in 1 MiB pieces, while the reader is idle
    bool read_segment(llama_seq_id seq, uint32_t iseg, uint8_t * dst) const;
    bool open_part(llama_seq_id seq, uint32_t iseg);
    void strip_hash(segment & sg, size_t il, const uint8_t * region);   // a layer region's hashes from its meaningful bytes
    // a layer region: block j's K rows at rel(li, j, 0), its V rows at rel(li, j, 1); pack / unpack n blocks from j0 between it and
    // contiguous K / V rows (null: skipped)
    size_t rel(size_t li, uint32_t j, int kv) const { return (size_t) j*blk_[li] + (kv ? (size_t) p_.kpool*layers_[li].k_row : 0); }
    void pack  (uint8_t * region, size_t li, uint32_t j0, uint32_t n, const uint8_t * k, const uint8_t * v) const;
    void unpack(const uint8_t * region, size_t li, uint32_t j0, uint32_t n, uint8_t * k, uint8_t * v) const;
    name_t name_of(const segment & sg) const;
    bool finish_named(llama_seq_id seq, uint32_t iseg, const uint8_t * slot);   // a complete segment gets its name and file
    void release(segment & sg);                             // the segment's name and .part let go of
    std::string pool_path(const name_t & n) const;
    std::string part_path(llama_seq_id seq, uint32_t iseg) const;
    uint8_t * slot_ptr(int32_t slot) const { return base_ + (size_t) slot*seg_bytes_; }


    params             p_;
    std::vector<layer> layers_;
    std::vector<size_t> lay_off_, reg_, blk_;   // per layer: its region's offset in a segment, the region's bytes, a block's bytes
    std::vector<uint8_t> scr_k_, scr_v_;        // (the worker's K / V rows of a run of blocks before they are packed)
    size_t             seg_bytes_ = 0;
    size_t             align_     = 4096;
    uint32_t           n_slots_   = 0;
    ggml_backend_buffer * buf_    = nullptr;   // the slots (a backend host buffer), or
    uint8_t *          own_       = nullptr;   // plain aligned RAM
    uint8_t *          base_      = nullptr;
    std::vector<int32_t>   slot_seq_, slot_seg_;   // what each slot holds (-1 = free)
    std::vector<uint8_t>   staging_;               // one layer's region of a whole segment on its way to the file
    uint8_t *              stage_ = nullptr;
    uint64_t           use_clock_ = 0;

    std::vector<seq_state> seqs_;
    std::string            pool_;      // the store's own folder in the directory (its named files and .part files)
    // held by a read of blocks; a segment's slot, file or name changes only without one (the reader may still work on a
    // read-ahead list when the step is over and the store's thread starts)
    mutable std::shared_mutex use_mtx_;
    mutable std::mutex     fd_mtx_;    // the named files open for reads (read_rows), closed when the name goes
    mutable std::map<name_t, intptr_t> fds_;
    std::map<name_t, int>  refs_;      // the store's own named files: how many of its segments use each (0 = removed)
    std::vector<name_t>    adopted_;   // names adopt() brought for a restore that no segment took yet (what is left goes at the end)
    bool is_adopted(const name_t & nm) const { return std::find(adopted_.begin(), adopted_.end(), nm) != adopted_.end(); }

    // main thread only: blocks committed and not handed over yet, and per sequence the blocks committed since they last
    // changed (a block is handed over once: a layer-major prompt commits each block on every pass over its ubatch)
    std::vector<job>   pending_;
    std::vector<std::vector<uint8_t>> committed_;

    // shared with the worker
    mutable std::mutex      mtx_;
    std::condition_variable cv_, cv_idle_;
    std::deque<batch>       queue_;
    uint64_t                full_mask_ = 0;
    bool                    busy_ = false;
    bool                    stop_ = false;
    stats                   st_;
    std::thread             thr_;
};
