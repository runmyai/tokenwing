#pragma once

#include "llama.h"

#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

// Decoupled QSA Tiered KV Page Table (VRAM hot LRU <-> warm Host RAM <-> unbuffered Direct-I/O NVMe).
//
// Invariants:
//   1. idx_k_cache (compressed 4-token QSA indexer keys) stays 100% contiguous in VRAM outside this table.
//   2. Only raw QSA K+V micro-blocks (grouped into --kv-page-tokens in {4, 16, 32}) are tiered here.
//   3. Minimum hot VRAM budget is strictly >= 2 * indexer_budget (default 4,096 tokens).
//   4. Cold disk spill uses unbuffered Direct-I/O (Windows FILE_FLAG_NO_BUFFERING / Linux O_DIRECT) —
//      NEVER CreateFileMapping/mmap — with append-only write-once cold pages to protect SSD TBW.
//   5. Per-QSA-layer LRU hit/miss counters feed live telemetry back to /moe-stream/stats and the autotuner.

enum llama_qsa_kv_loc : uint8_t {
    LLAMA_QSA_KV_LOC_EMPTY = 0,
    LLAMA_QSA_KV_LOC_VRAM  = 1,
    LLAMA_QSA_KV_LOC_RAM   = 2,
    LLAMA_QSA_KV_LOC_NVME  = 3,
};

struct llama_qsa_kv_page_entry {
    llama_qsa_kv_loc loc           = LLAMA_QSA_KV_LOC_EMPTY;
    uint8_t          complete      = 0;       // 1 = full immutable page (eligible for write-once NVMe spill)
    uint8_t          has_disk_copy = 0;       // 1 = already persisted at nvme_lba (never re-written: TBW guard)
    uint8_t          pinned        = 0;       // 1 = active write frontier / sink page pinned in VRAM
    int32_t          vram_slot     = -1;      // [0 .. n_vram_pages - 1] when loc == VRAM
    int32_t          ram_slot      = -1;      // [0 .. n_ram_pages - 1] when loc == RAM
    uint64_t         nvme_lba      = 0;       // 4096-aligned byte offset in Direct-I/O cold spill file
    // Intrusive O(1) LRU doubly-linked list links (valid for whichever tier currently holds this page).
    int32_t          lru_prev      = -1;
    int32_t          lru_next      = -1;
};

struct llama_qsa_kv_tier_config {
    enum llama_kv_offload_tier tier           = LLAMA_KV_OFFLOAD_NONE;
    uint32_t                   n_qsa_layers   = 0;
    uint32_t                   n_ctx_tokens   = 0;
    uint32_t                   vram_tokens    = 4096;
    uint32_t                   ram_tokens     = 0;
    uint32_t                   page_tokens    = 16;   // {4, 16, 32}
    uint32_t                   indexer_budget = 2048;
    size_t                     k_row_bytes    = 0;    // bytes per token for K on one QSA layer
    size_t                     v_row_bytes    = 0;    // bytes per token for V on one QSA layer
    std::string                disk_path;
};

struct llama_qsa_kv_layer_counters {
    uint64_t vram_hits              = 0;
    uint64_t ram_hits               = 0;
    uint64_t nvme_hits              = 0;
    uint64_t evictions_to_ram       = 0;
    uint64_t evictions_to_nvme      = 0;
    uint64_t disk_writes_skipped_tbw = 0;
    uint64_t bytes_h2d              = 0;
    uint64_t bytes_d2h              = 0;
    uint64_t bytes_nvme_read        = 0;
    uint64_t bytes_nvme_written     = 0;
    uint32_t active_vram_pages      = 0;
    uint32_t active_ram_pages       = 0;
    uint32_t active_nvme_pages      = 0;
};

// Optional device DMA hooks (when null, operates on internal host-emulated VRAM slab for unit tests / CPU fallback).
using llama_qsa_h2d_fn = std::function<void(uint32_t qsa_layer, int32_t vram_slot, const void * host_src, size_t nbytes)>;
using llama_qsa_d2h_fn = std::function<void(uint32_t qsa_layer, int32_t vram_slot, void * host_dst, size_t nbytes)>;

class llama_qsa_kv_tier {
public:
    explicit llama_qsa_kv_tier(const llama_qsa_kv_tier_config & cfg);
    ~llama_qsa_kv_tier();

    llama_qsa_kv_tier(const llama_qsa_kv_tier &) = delete;
    llama_qsa_kv_tier & operator=(const llama_qsa_kv_tier &) = delete;

    bool is_active() const { return cfg_.tier != LLAMA_KV_OFFLOAD_NONE && cfg_.n_qsa_layers > 0; }
    const llama_qsa_kv_tier_config & config() const { return cfg_; }

    size_t page_raw_bytes()     const { return page_raw_bytes_; }
    size_t page_aligned_bytes() const { return page_aligned_bytes_; }
    uint32_t n_vram_pages()     const { return n_vram_pages_; }
    uint32_t n_ram_pages()      const { return n_ram_pages_; }
    uint32_t max_logical_pages() const { return max_logical_pages_; }

    void set_dma_callbacks(llama_qsa_h2d_fn h2d, llama_qsa_d2h_fn d2h);

    // Map global model layer id -> dense QSA layer index [0 .. n_qsa_layers - 1], or -1.
    void register_layer(uint32_t model_layer_id, uint32_t qsa_layer_idx);
    int32_t qsa_index_for_layer(uint32_t model_layer_id) const;

    // Reset all page tables (keeps preallocated buffers; resets append-only disk write cursor).
    void clear();

    // Invalidate logical pages overlapping token cell range [cell_begin, cell_end).
    void invalidate_cells(uint32_t cell_begin, uint32_t cell_end);

    // Record newly written KV tokens for a QSA layer into its logical page (always lands in hot VRAM first).
    // If `page_data` is non-null (size == page_raw_bytes()), stores payload into the hot VRAM slot (or internal slab).
    // Returns the assigned VRAM slot index (>= 0), or -1 on error.
    int32_t on_page_write(uint32_t qsa_layer, uint32_t page_id, const void * page_data, bool is_complete, bool pin = false);

    // Resolve a batch of selected logical page IDs for one QSA layer into hot VRAM slots,
    // faulting missing pages from warm Host RAM (H2D) or cold unbuffered Direct-I/O NVMe,
    // evicting LRU victims down the tier hierarchy as needed, and updating per-layer LRU counters.
    // Returns number of pages promoted (RAM + NVMe misses).
    uint32_t resolve_pages(
        uint32_t         qsa_layer,
        const uint32_t * page_ids,
        uint32_t         n_pages,
        int32_t        * out_vram_slots);

    // Convenience: resolve raw selected cell IDs (e.g. QSA top-k `sel_cells`) -> deduplicated logical pages.
    uint32_t touch_selected_cells(uint32_t qsa_layer, const int32_t * cell_ids, uint32_t n_cells);

    // Inspect a page table entry (thread-safe snapshot) and read host-emulated VRAM slot payload (for unit tests).
    llama_qsa_kv_page_entry get_page_entry(uint32_t qsa_layer, uint32_t page_id) const;
    bool read_vram_slot_emulated(uint32_t qsa_layer, int32_t vram_slot, void * out_buf, size_t nbytes) const;

    // Live telemetry snapshot for GET /moe-stream/stats and autotuner feedback.
    void get_stats(llama_qsa_kv_stats * out_stats) const;
    llama_qsa_kv_layer_counters get_layer_counters(uint32_t qsa_layer) const;

    // Direct-I/O status (true when unbuffered FILE_FLAG_NO_BUFFERING / O_DIRECT file is open).
    bool disk_direct_io_active() const { return disk_open_; }

private:
    struct LruList {
        int32_t head = -1; // most recently used logical page_id
        int32_t tail = -1; // least recently used logical page_id
        uint32_t count = 0;
    };

    struct LayerState {
        std::vector<llama_qsa_kv_page_entry> table;         // [max_logical_pages]
        std::vector<int32_t>                 free_vram;     // stack of unused VRAM slots
        std::vector<int32_t>                 free_ram;      // stack of unused RAM slots
        LruList                              vram_lru;
        LruList                              ram_lru;
        llama_qsa_kv_layer_counters          stats;
        // Backing buffers (4K aligned): warm RAM slab + optional host-emulated VRAM slab (when no GPU callbacks).
        uint8_t *                            ram_slab  = nullptr;
        uint8_t *                            vram_slab = nullptr;
    };

    void lru_push_front(LayerState & ls, LruList & list, int32_t page_id);
    void lru_remove(LayerState & ls, LruList & list, int32_t page_id);
    void lru_touch(LayerState & ls, LruList & list, int32_t page_id);
    int32_t lru_find_victim(const LayerState & ls, const LruList & list, const std::vector<uint8_t> * protect_mask) const;

    int32_t acquire_vram_slot(uint32_t qsa_layer, LayerState & ls, const std::vector<uint8_t> * protect_mask);
    int32_t acquire_ram_slot(uint32_t qsa_layer, LayerState & ls);
    bool    evict_ram_page_to_nvme(uint32_t qsa_layer, LayerState & ls, int32_t page_id);

    bool    disk_open_file();
    void    disk_close_file();
    bool    disk_write_aligned(uint64_t lba, const void * aligned_buf, size_t aligned_bytes);
    bool    disk_read_aligned(uint64_t lba, void * aligned_buf, size_t aligned_bytes);

    static uint8_t * alloc_aligned_4k(size_t nbytes);
    static void      free_aligned_4k(uint8_t * ptr);

    llama_qsa_kv_tier_config cfg_;
    size_t   page_raw_bytes_     = 0;
    size_t   page_aligned_bytes_ = 4096;
    uint32_t n_vram_pages_       = 0;
    uint32_t n_ram_pages_        = 0;
    uint32_t max_logical_pages_  = 0;

    std::vector<LayerState>           layers_;
    std::unordered_map<uint32_t, int32_t> model_to_qsa_;

    llama_qsa_h2d_fn cb_h2d_;
    llama_qsa_d2h_fn cb_d2h_;

    // Unbuffered Direct-I/O cold spill state (append-only LBA cursor, 4K-aligned bounce buffer).
    bool      disk_open_      = false;
    bool      disk_temp_auto_ = false;
    uint64_t  disk_next_lba_  = 0;
    uint8_t * disk_bounce_    = nullptr;
#ifdef _WIN32
    void *    disk_handle_    = nullptr; // HANDLE
#else
    int       disk_fd_        = -1;
#endif

    mutable std::mutex mtx_;
};
