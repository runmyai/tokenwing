#pragma once

#include "llama.h"

#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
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
// File and RAM layout: segments of seg_blocks blocks; a segment holds, for each layer, the K rows of its seg_blocks*kpool
// tokens, then their V rows, each strip padded to the direct-I/O alignment. RAM holds whole segments in slots (page-locked
// where the backend offers it): a sequence's newest segment stays in a slot until it is complete; a complete segment is
// written to the file in the background (only while the expert reader has nothing in flight) and stays in its slot until
// a slot is needed (least recently used first).
class llama_kv_store {
public:
    struct layer {
        int32_t                    il = -1;   // model layer
        std::vector<ggml_tensor *> k;         // per stream: [row size, cells]
        std::vector<ggml_tensor *> v;
        size_t                     k_row = 0; // bytes per cell
        size_t                     v_row = 0;
    };

    struct params {
        std::string                dir;            // the files' directory
        uint32_t                   kpool       = 4;
        uint32_t                   seg_blocks  = 256;
        uint32_t                   n_seq       = 1;
        uint32_t                   n_slots     = 0;  // RAM segment slots at the start (0: two per sequence + one)
        uint32_t                   ram_tokens  = 0;  // the slots grow by chunks until they can hold this many tokens per
                                                     // sequence (the whole chat: the context size); 0 = never grow
        size_t                     ram_max     = 0;  // (set by create from ram_tokens: bytes)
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

    // main thread: wait until every block handed over is copied (before cells change: an edit, a restore); blocks committed
    // and not handed over stay pending
    void barrier();
    // after barrier(): forget blocks >= block_from of seq, pending ones too (they are committed again when they come back)
    void seq_drop_from(llama_seq_id seq, uint32_t block_from);

    // test: every block held compared with its cells on the device (RAM slot or file); false with the first difference
    bool check(std::string & why);

    struct stats {
        uint64_t blocks_copied  = 0;
        uint64_t bytes_copied   = 0;
        uint64_t segs_written   = 0;
        uint64_t bytes_written  = 0;
        uint64_t segs_read_back = 0;   // segments read from the file into a slot (a re-written block in an evicted segment)
        int64_t  t_copy_us      = 0;
        int64_t  t_write_us     = 0;
        int64_t  t_wait_io_us   = 0;   // waiting for the expert reader to have nothing in flight
    };
    stats get_stats() const;

    size_t seg_bytes() const { return seg_bytes_; }
    size_t ram_bytes() const { return (size_t) n_slots_ * seg_bytes_; }
    // the RAM slot of sequence seq's segment iseg (nullptr when it has none); a test / debug look, after barrier()
    const uint8_t * segment_ram(llama_seq_id seq, uint32_t iseg) const;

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
        uint64_t             file_lmask = 0;  // layers whose strips went straight to the file (a whole segment at once)
        uint32_t             n_present = 0;
        uint64_t             last_use  = 0;
    };

    struct seq_state {
        int                   fd = -1;          // the sequence's file (opened at its first write)
        std::string           path;
        std::vector<segment>  segs;
        std::vector<uint32_t> cells;            // per block: its cells and stream (for the check), 4 + 1 each
    };

    void worker();
    void process(batch & b);
    int32_t slot_for(llama_seq_id seq, uint32_t iseg);     // a slot holding the segment (read back from the file if needed)
    bool write_segment(llama_seq_id seq, uint32_t iseg);    // whole segment, in 1 MiB pieces, while the reader is idle
    bool write_bytes(llama_seq_id seq, const uint8_t * src, size_t n, uint64_t off);   // (the pieces and the wait)
    bool read_segment(llama_seq_id seq, uint32_t iseg, uint8_t * dst);
    bool open_file(seq_state & ss, llama_seq_id seq);
    uint8_t * slot_ptr(int32_t slot) const { return chunk_base_[(size_t) slot / spc_] + (size_t) (slot % spc_)*seg_bytes_; }
    bool grow();   // one more chunk of slots, inside ram_max
    size_t k_off(size_t il) const { return lay_off_[il]; }
    size_t v_off(size_t il) const { return lay_off_[il] + strip_k_[il]; }

    params             p_;
    std::vector<layer> layers_;
    std::vector<size_t> lay_off_, strip_k_, strip_v_;
    size_t             seg_bytes_ = 0;
    size_t             align_     = 4096;
    uint32_t           n_slots_   = 0;
    // the slots: chunks of spc_ segments, each a backend host buffer (page-locked, device-mapped) or plain aligned RAM
    uint32_t                            spc_ = 8;
    std::vector<ggml_backend_buffer *>  chunk_bufs_;
    std::vector<uint8_t *>              chunk_own_;
    std::vector<uint8_t *>              chunk_base_;
    std::vector<int32_t>   slot_seq_, slot_seg_;   // what each slot holds (-1 = free)
    std::vector<uint8_t>   staging_;               // one layer's strip of a whole segment on its way to the file
    uint8_t *              stage_ = nullptr;
    uint64_t           use_clock_ = 0;

    std::vector<seq_state> seqs_;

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
