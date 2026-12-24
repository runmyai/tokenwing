#pragma once

#include "llama.h"
#include "llama-graph.h"

#include <map>
#include <string>
#include <memory>
#include <functional>
#include <vector>

struct llama_ubatch;

class llama_batch_allocr;

class llama_io_write_i;
class llama_io_read_i;

struct llama_memory_params {
    // kv cache
    ggml_type type_k;
    ggml_type type_v;

    // use full-size SWA cache
    bool swa_full;

    llama_context_type ctx_type;

    llama_memory_t mem_other;

    // only simulate the memory allocations
    bool no_alloc;

    // the sparse-attention KV store's directory (llama_context_params::kv_store_dir), empty = none, and whether the expert
    // reader has reads in flight (the store's file writes wait for it), may be empty
    std::string           kv_store_dir;
    std::function<bool()> io_busy;

    // waits until the device has finished the context's work (the KV card cache's edits change its tables), may be empty
    std::function<void()> device_sync;

    // the percent of the sparse-attention KV kept on the card with the KV store (llama_context_params::kv_card_share)
    int32_t kv_card_share = 0;
};

// Whether the last failed allocation of a context's memory (KV cache, recurrent state, compute buffers) was in device memory, not host
// memory - whole GPU MoE layers can give it room (llama_moe_stream_ctx_failed_on_gpu); llama_init_from_model clears it. Per thread
// The device whose allocation failed is kept too when it is known (NULL = not known), for the choice of the whole layer to give up
void llama_memory_note_alloc_failure(bool on_device, ggml_backend_dev_t dev = nullptr);
bool llama_memory_alloc_failed_on_device();
ggml_backend_dev_t llama_memory_alloc_failed_dev();

// the tensor contexts and backend buffers of a memory instance
// with no_alloc, dummy buffers are attached instead of allocating the tensor data, so the memory use can still be measured
struct llama_memory_bufs {
    explicit llama_memory_bufs(bool no_alloc) : no_alloc(no_alloc) {}

    // allocate the tensors of ctx on buft, or attach a dummy buffer if no_alloc is set
    // returns the buffer, for logging
    ggml_backend_buffer_t emplace(ggml_context_ptr ctx, ggml_backend_buffer_type_t buft, const char * name);

    // the memory used by the tensors: the buffer sizes, or the simulated sizes if no_alloc is set
    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const;

    // allocate a single ctx buffer - for the memory instances that keep their own buffer layout
    static ggml_backend_buffer_ptr alloc_buf(ggml_context * ctx, ggml_backend_buffer_type_t buft, bool no_alloc, const char * name);

    bool empty() const { return bufs.empty(); }

    auto begin()       { return bufs.begin(); }
    auto end()         { return bufs.end();   }
    auto begin() const { return bufs.begin(); }
    auto end()   const { return bufs.end();   }

    std::vector<std::pair<ggml_context_ptr, ggml_backend_buffer_ptr>> bufs;

    const bool no_alloc;
};

enum llama_memory_status {
    LLAMA_MEMORY_STATUS_SUCCESS = 0,
    LLAMA_MEMORY_STATUS_NO_UPDATE,
    LLAMA_MEMORY_STATUS_FAILED_PREPARE,
    LLAMA_MEMORY_STATUS_FAILED_COMPUTE,
};

// helper function for combining the status of two memory contexts
// useful for implementing hybrid memory types (e.g. iSWA)
llama_memory_status llama_memory_status_combine(llama_memory_status s0, llama_memory_status s1);

// helper function for checking if a memory status indicates a failure
bool llama_memory_status_is_fail(llama_memory_status status);

// the interface for managing the memory context during batch processing
// this interface is implemented per memory type. see:
//   - llama_kv_cache_context
//   - llama_kv_cache_iswa_context
//   ...
//
// the only method that should mutate the memory and the memory context is llama_memory_i::apply()
struct llama_memory_context_i {
    virtual ~llama_memory_context_i() = default;

    // consume the current ubatch from the context and proceed to the next one
    // return false if we are done
    virtual bool next() = 0;

    // apply the memory state for the current ubatch to the memory object
    // return false on failure
    virtual bool apply() = 0;

    // get the current ubatch
    virtual const llama_ubatch & get_ubatch() const = 0;

    // get the status of the memory context - used for error handling and checking if any updates would be applied
    virtual llama_memory_status get_status() const = 0;

    // Layer-major prompt (--moe-stream-layer-major 1): rewind() goes back to the first ubatch; reapply() sets up
    // the current ubatch again without changing the memory's cells - it replays what the first apply() of that ubatch computed
    // (a second apply() would purge the ubatch's own KV cells and redo the recurrent slot search). false = not supported
    virtual bool rewind()  { return false; }
    virtual bool reapply() { return false; }

    // The host bytes this context keeps for its call's replays (cell records + masks; at most), 0 when it keeps none -
    // the expert streaming engine counts them before a prompt call starts
    virtual size_t replay_keep_bytes(size_t mask_elt) const { GGML_UNUSED(mask_elt); return 0; }
};

using llama_memory_context_ptr = std::unique_ptr<llama_memory_context_i>;

// general concept of LLM memory
// the KV cache is a type of LLM memory, but there can be other types
struct llama_memory_i {
    // this callback is used to filter out layers that should not be included in the cache
    using layer_filter_cb = std::function<bool(int32_t il)>;

    // this callback is used to specify which layers should reuse memory from other layers
    // return negative value to indicate that the layer il should not reuse memory
    using layer_reuse_cb = std::function<int32_t(int32_t il)>;

    using layer_share_cb = std::function<int32_t(int32_t il)>;

    virtual ~llama_memory_i() = default;

    // split the input batch into a set of ubatches and verify that they can fit into the cache
    // return a context object containing the ubatches and memory state required to process them
    // check the llama_memory_context_i::get_status() for the result
    virtual llama_memory_context_ptr init_batch(
            llama_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) = 0;

    // simulate full cache, used for allocating worst-case compute buffers
    virtual llama_memory_context_ptr init_full() = 0;

    // the device finished every step launched so far (llama_context::synchronize): a memory that copies data off the
    // device (the sparse-attention KV store) may take it now
    virtual void device_done() {}

    // inside a call: model layers [il_from, il_to) are final for this call once evs have completed (a layer-by-layer prompt's
    // finished layer group); wants_layer_events: whether the memory takes them at all (the caller records events only then)
    virtual bool wants_layer_events() const { return false; }
    // wait until nothing of the memory's own works on the device's data (before the caller frees the events it was given)
    virtual void device_wait() {}
    virtual void device_layers_done(int32_t il_from, int32_t il_to, const std::vector<ggml_backend_event_t> & evs) {
        GGML_UNUSED(il_from); GGML_UNUSED(il_to); GGML_UNUSED(evs);
    }
    // inside a call (not a layer-by-layer one), before a ubatch: the memory holds data of earlier ubatches that it copies off the
    // device and that a later step may move (the KV card cache's blocks) - the caller hands them over with device_layers_done
    // for every layer
    virtual bool device_pending() const { return false; }
    // the KV on the SSD (llama-memory-hybrid-idx)
    virtual bool kv_ssd() const { return false; }
    // the last batch was refused because the drive that KV goes to has no room for it
    virtual bool drive_full() const { return false; }


    // ... and a call adding n_new tokens has blocks only on the drive (more blocks than the card holds): a call of several tokens
    // then runs layer by layer, through the layer image (the reply's lookup is built for one token's picks)
    virtual bool kv_ssd_drive(uint32_t n_new) const { GGML_UNUSED(n_new); return false; }

    // the KV store's files of a saved sequence kept by links in dir / brought back from dir before a restore (llama.h)
    virtual bool kv_link(llama_seq_id seq_id, const char * dir) { GGML_UNUSED(seq_id); GGML_UNUSED(dir); return false; }
    virtual bool kv_adopt(const char * dir) { GGML_UNUSED(dir); return false; }

    // prepare for any pending memory updates, such as shifts, copies, etc.
    // status == LLAMA_MEMORY_STATUS_NO_UPDATE if there is nothing to update
    virtual llama_memory_context_ptr init_update(llama_context * lctx, bool optimize) = 0;

    // getters
    virtual bool get_can_shift() const = 0;

    //
    // ops
    //

    // if data == true, the data buffers will also be cleared together with the metadata
    virtual void clear(bool data) = 0;

    virtual bool seq_rm  (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1) = 0;
    virtual void seq_cp  (llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) = 0;
    virtual void seq_keep(llama_seq_id seq_id) = 0;
    virtual void seq_add (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, llama_pos shift) = 0;
    virtual void seq_div (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, int d) = 0;

    virtual llama_pos seq_pos_min(llama_seq_id seq_id) const = 0;
    virtual llama_pos seq_pos_max(llama_seq_id seq_id) const = 0;

    virtual std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const = 0;

    //
    // state write/read
    //

    virtual void state_write(llama_io_write_i & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) const = 0;
    virtual void state_read (llama_io_read_i  & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) = 0;
};

using llama_memory_ptr = std::unique_ptr<llama_memory_i>;
