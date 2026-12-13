#include "llama-qsa-kv-tier.h"

#include "llama-impl.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace {

static constexpr size_t QSA_SECTOR_ALIGN = 4096u;

static size_t align_up_4k(size_t n) {
    return ((n + QSA_SECTOR_ALIGN - 1u) / QSA_SECTOR_ALIGN) * QSA_SECTOR_ALIGN;
}

#ifdef _WIN32
static std::wstring utf8_to_wide_qsa(const std::string & s) {
    if (s.empty()) {
        return {};
    }
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), (int) s.size(), nullptr, 0);
    if (n <= 0) {
        return std::wstring(s.begin(), s.end());
    }
    std::wstring w(n, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), (int) s.size(), w.data(), n);
    return w;
}
#endif

} // namespace

uint8_t * llama_qsa_kv_tier::alloc_aligned_4k(size_t nbytes) {
    if (nbytes == 0) {
        return nullptr;
    }
    const size_t sz = align_up_4k(nbytes);
#ifdef _WIN32
    return static_cast<uint8_t *>(VirtualAlloc(nullptr, sz, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
#else
    void * ptr = nullptr;
    if (posix_memalign(&ptr, QSA_SECTOR_ALIGN, sz) != 0) {
        return nullptr;
    }
    std::memset(ptr, 0, sz);
    return static_cast<uint8_t *>(ptr);
#endif
}

void llama_qsa_kv_tier::free_aligned_4k(uint8_t * ptr) {
    if (!ptr) {
        return;
    }
#ifdef _WIN32
    VirtualFree(ptr, 0, MEM_RELEASE);
#else
    free(ptr);
#endif
}

llama_qsa_kv_tier::llama_qsa_kv_tier(const llama_qsa_kv_tier_config & cfg) : cfg_(cfg) {
    if (cfg_.page_tokens != 4u && cfg_.page_tokens != 16u && cfg_.page_tokens != 32u) {
        cfg_.page_tokens = 16u;
    }
    if (cfg_.indexer_budget == 0) {
        cfg_.indexer_budget = 2048u;
    }

    const size_t per_tok_bytes = cfg_.k_row_bytes + cfg_.v_row_bytes;
    page_raw_bytes_     = std::max<size_t>(64u, per_tok_bytes * (size_t) cfg_.page_tokens);
    page_aligned_bytes_ = align_up_4k(page_raw_bytes_);

    const uint32_t min_vram_tok = std::max<uint32_t>(4096u, 2u * cfg_.indexer_budget);
    const uint32_t eff_ctx      = std::max<uint32_t>(cfg_.n_ctx_tokens, cfg_.page_tokens);
    max_logical_pages_          = (eff_ctx + cfg_.page_tokens - 1u) / cfg_.page_tokens;

    const uint32_t req_vram_tok = cfg_.vram_tokens > 0 ? std::max<uint32_t>(cfg_.vram_tokens, min_vram_tok) : min_vram_tok;
    const uint32_t capped_vram  = std::min<uint32_t>(eff_ctx, req_vram_tok);
    n_vram_pages_ = std::max<uint32_t>(1u, (capped_vram + cfg_.page_tokens - 1u) / cfg_.page_tokens);

    if (cfg_.tier == LLAMA_KV_OFFLOAD_RAM || cfg_.tier == LLAMA_KV_OFFLOAD_NVME) {
        const uint32_t rem_tok = eff_ctx > capped_vram ? (eff_ctx - capped_vram) : 0u;
        const uint32_t req_ram = cfg_.ram_tokens > 0 ? cfg_.ram_tokens : rem_tok;
        n_ram_pages_ = (req_ram + cfg_.page_tokens - 1u) / cfg_.page_tokens;
        if (cfg_.tier == LLAMA_KV_OFFLOAD_NVME && n_ram_pages_ == 0 && max_logical_pages_ > n_vram_pages_) {
            n_ram_pages_ = 1u; // keep at least 1 staging slot in RAM before cold NVMe spill
        }
    }

    if (cfg_.tier == LLAMA_KV_OFFLOAD_NONE || cfg_.n_qsa_layers == 0) {
        return;
    }

    layers_.resize(cfg_.n_qsa_layers);
    for (uint32_t l = 0; l < cfg_.n_qsa_layers; ++l) {
        auto & ls = layers_[l];
        ls.table.resize(max_logical_pages_);
        ls.free_vram.reserve(n_vram_pages_);
        for (int32_t s = (int32_t) n_vram_pages_ - 1; s >= 0; --s) {
            ls.free_vram.push_back(s);
        }
        ls.free_ram.reserve(n_ram_pages_);
        for (int32_t s = (int32_t) n_ram_pages_ - 1; s >= 0; --s) {
            ls.free_ram.push_back(s);
        }
        if (n_ram_pages_ > 0) {
            ls.ram_slab = alloc_aligned_4k((size_t) n_ram_pages_ * page_aligned_bytes_);
        }
        // Host-emulated VRAM slab is allocated lazily if no GPU DMA callbacks are installed.
    }

    if (cfg_.tier == LLAMA_KV_OFFLOAD_NVME) {
        disk_bounce_ = alloc_aligned_4k(page_aligned_bytes_);
        if (cfg_.disk_path.empty()) {
            cfg_.disk_path  = "tokenwing_qsa_cold.kv";
            disk_temp_auto_ = true;
        }
        if (!disk_open_file()) {
            LLAMA_LOG_WARN("%s: failed to open unbuffered Direct-I/O QSA KV disk file '%s'; falling back to RAM tier\n",
                    __func__, cfg_.disk_path.c_str());
            cfg_.tier = LLAMA_KV_OFFLOAD_RAM;
        }
    }

    LLAMA_LOG_INFO("%s: QSA tiered KV initialized: tier=%s, layers=%u, page_tokens=%u (%zu KiB aligned), "
            "vram_pages=%u (%u tok), ram_pages=%u (%u tok), direct_io_disk=%s\n",
            __func__,
            cfg_.tier == LLAMA_KV_OFFLOAD_NVME ? "nvme" : "ram",
            cfg_.n_qsa_layers, cfg_.page_tokens, page_aligned_bytes_ >> 10,
            n_vram_pages_, n_vram_pages_ * cfg_.page_tokens,
            n_ram_pages_, n_ram_pages_ * cfg_.page_tokens,
            disk_open_ ? cfg_.disk_path.c_str() : "off");
}

llama_qsa_kv_tier::~llama_qsa_kv_tier() {
    disk_close_file();
    free_aligned_4k(disk_bounce_);
    disk_bounce_ = nullptr;
    for (auto & ls : layers_) {
        free_aligned_4k(ls.ram_slab);
        free_aligned_4k(ls.vram_slab);
        ls.ram_slab  = nullptr;
        ls.vram_slab = nullptr;
    }
    if (disk_temp_auto_ && !cfg_.disk_path.empty()) {
        std::remove(cfg_.disk_path.c_str());
    }
}

void llama_qsa_kv_tier::set_dma_callbacks(llama_qsa_h2d_fn h2d, llama_qsa_d2h_fn d2h) {
    std::lock_guard<std::mutex> lk(mtx_);
    cb_h2d_ = std::move(h2d);
    cb_d2h_ = std::move(d2h);
}

void llama_qsa_kv_tier::register_layer(uint32_t model_layer_id, uint32_t qsa_layer_idx) {
    std::lock_guard<std::mutex> lk(mtx_);
    model_to_qsa_[model_layer_id] = (int32_t) qsa_layer_idx;
}

int32_t llama_qsa_kv_tier::qsa_index_for_layer(uint32_t model_layer_id) const {
    std::lock_guard<std::mutex> lk(mtx_);
    auto it = model_to_qsa_.find(model_layer_id);
    return it == model_to_qsa_.end() ? -1 : it->second;
}

bool llama_qsa_kv_tier::disk_open_file() {
    disk_close_file();
#ifdef _WIN32
    // Windows NTFS rule (Harin's f43cb48): ALWAYS unbuffered FILE_FLAG_NO_BUFFERING, NEVER CreateFileMapping/mmap.
    const std::wstring wp = utf8_to_wide_qsa(cfg_.disk_path);
    HANDLE h = CreateFileW(
        wp.c_str(),
        GENERIC_READ | GENERIC_WRITE,
        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
        nullptr,
        CREATE_ALWAYS,
        FILE_FLAG_NO_BUFFERING | FILE_FLAG_RANDOM_ACCESS,
        nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        return false;
    }
    disk_handle_ = (void *) h;
    disk_open_   = true;
    disk_next_lba_ = 0;
    return true;
#else
    int flags = O_RDWR | O_CREAT | O_TRUNC;
#if defined(O_DIRECT)
    flags |= O_DIRECT;
#endif
    int fd = open(cfg_.disk_path.c_str(), flags, 0600);
    if (fd < 0) {
        // Fallback without O_DIRECT on tmpfs/macOS (use F_NOCACHE on macOS).
        fd = open(cfg_.disk_path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0600);
        if (fd < 0) {
            return false;
        }
#ifdef __APPLE__
        fcntl(fd, F_NOCACHE, 1);
#endif
    }
    disk_fd_       = fd;
    disk_open_     = true;
    disk_next_lba_ = 0;
    return true;
#endif
}

void llama_qsa_kv_tier::disk_close_file() {
    if (!disk_open_) {
        return;
    }
#ifdef _WIN32
    if (disk_handle_ && disk_handle_ != INVALID_HANDLE_VALUE) {
        CloseHandle((HANDLE) disk_handle_);
    }
    disk_handle_ = nullptr;
#else
    if (disk_fd_ >= 0) {
        close(disk_fd_);
    }
    disk_fd_ = -1;
#endif
    disk_open_     = false;
    disk_next_lba_ = 0;
}

bool llama_qsa_kv_tier::disk_write_aligned(uint64_t lba, const void * aligned_buf, size_t aligned_bytes) {
    if (!disk_open_ || !aligned_buf || (lba % QSA_SECTOR_ALIGN) != 0 || (aligned_bytes % QSA_SECTOR_ALIGN) != 0) {
        return false;
    }
#ifdef _WIN32
    OVERLAPPED ov{};
    ov.Offset     = (DWORD) (lba & 0xffffffffu);
    ov.OffsetHigh = (DWORD) (lba >> 32);
    DWORD written = 0;
    return WriteFile((HANDLE) disk_handle_, aligned_buf, (DWORD) aligned_bytes, &written, &ov) && written == aligned_bytes;
#else
    const ssize_t n = pwrite(disk_fd_, aligned_buf, aligned_bytes, (off_t) lba);
    return n == (ssize_t) aligned_bytes;
#endif
}

bool llama_qsa_kv_tier::disk_read_aligned(uint64_t lba, void * aligned_buf, size_t aligned_bytes) {
    if (!disk_open_ || !aligned_buf || (lba % QSA_SECTOR_ALIGN) != 0 || (aligned_bytes % QSA_SECTOR_ALIGN) != 0) {
        return false;
    }
#ifdef _WIN32
    OVERLAPPED ov{};
    ov.Offset     = (DWORD) (lba & 0xffffffffu);
    ov.OffsetHigh = (DWORD) (lba >> 32);
    DWORD got = 0;
    return ReadFile((HANDLE) disk_handle_, aligned_buf, (DWORD) aligned_bytes, &got, &ov) && got == aligned_bytes;
#else
    const ssize_t n = pread(disk_fd_, aligned_buf, aligned_bytes, (off_t) lba);
    return n == (ssize_t) aligned_bytes;
#endif
}

void llama_qsa_kv_tier::lru_push_front(LayerState & ls, LruList & list, int32_t page_id) {
    auto & e = ls.table[page_id];
    e.lru_prev = -1;
    e.lru_next = list.head;
    if (list.head >= 0) {
        ls.table[list.head].lru_prev = page_id;
    } else {
        list.tail = page_id;
    }
    list.head = page_id;
    list.count++;
}

void llama_qsa_kv_tier::lru_remove(LayerState & ls, LruList & list, int32_t page_id) {
    auto & e = ls.table[page_id];
    if (e.lru_prev >= 0) {
        ls.table[e.lru_prev].lru_next = e.lru_next;
    } else if (list.head == page_id) {
        list.head = e.lru_next;
    }
    if (e.lru_next >= 0) {
        ls.table[e.lru_next].lru_prev = e.lru_prev;
    } else if (list.tail == page_id) {
        list.tail = e.lru_prev;
    }
    e.lru_prev = -1;
    e.lru_next = -1;
    if (list.count > 0) {
        list.count--;
    }
}

void llama_qsa_kv_tier::lru_touch(LayerState & ls, LruList & list, int32_t page_id) {
    if (list.head == page_id) {
        return;
    }
    lru_remove(ls, list, page_id);
    lru_push_front(ls, list, page_id);
}

int32_t llama_qsa_kv_tier::lru_find_victim(
        const LayerState & ls, const LruList & list, const std::vector<uint8_t> * protect_mask) const {
    // Prefer oldest unpinned, unprotected page first; fall back to oldest unprotected page if all are pinned.
    for (int pass = 0; pass < 2; ++pass) {
        for (int32_t p = list.tail; p >= 0; p = ls.table[p].lru_prev) {
            if (protect_mask && (size_t) p < protect_mask->size() && (*protect_mask)[p]) {
                continue;
            }
            if (pass == 0 && ls.table[p].pinned) {
                continue;
            }
            return p;
        }
    }
    return -1;
}

bool llama_qsa_kv_tier::evict_ram_page_to_nvme(uint32_t qsa_layer, LayerState & ls, int32_t page_id) {
    (void) qsa_layer;
    auto & ve = ls.table[page_id];
    const int32_t old_ram = ve.ram_slot;
    lru_remove(ls, ls.ram_lru, page_id);
    ve.ram_slot = -1;
    if (old_ram >= 0) {
        ls.free_ram.push_back(old_ram);
    }
    if (ls.stats.active_ram_pages > 0) {
        ls.stats.active_ram_pages--;
    }

    if (cfg_.tier == LLAMA_KV_OFFLOAD_NVME && disk_open_ && old_ram >= 0 && ls.ram_slab != nullptr) {
        if (ve.has_disk_copy) {
            // Append-only write-once TBW protection: immutable cold page already lives at ve.nvme_lba!
            ls.stats.disk_writes_skipped_tbw++;
            ve.loc = LLAMA_QSA_KV_LOC_NVME;
            ls.stats.evictions_to_nvme++;
            ls.stats.active_nvme_pages++;
            return true;
        }
        const uint8_t * src = ls.ram_slab + (size_t) old_ram * page_aligned_bytes_;
        const uint64_t  lba = disk_next_lba_;
        if (disk_write_aligned(lba, src, page_aligned_bytes_)) {
            disk_next_lba_ += page_aligned_bytes_;
            ve.nvme_lba      = lba;
            ve.has_disk_copy = 1;
            ve.loc           = LLAMA_QSA_KV_LOC_NVME;
            ls.stats.evictions_to_nvme++;
            ls.stats.bytes_nvme_written += page_aligned_bytes_;
            ls.stats.active_nvme_pages++;
            return true;
        }
    }

    // If NVMe is unavailable/disabled, drop page metadata cleanly.
    ve.loc = LLAMA_QSA_KV_LOC_EMPTY;
    return false;
}

int32_t llama_qsa_kv_tier::acquire_ram_slot(uint32_t qsa_layer, LayerState & ls) {
    if (n_ram_pages_ == 0) {
        return -1;
    }
    if (!ls.free_ram.empty()) {
        const int32_t s = ls.free_ram.back();
        ls.free_ram.pop_back();
        return s;
    }
    const int32_t victim = lru_find_victim(ls, ls.ram_lru, nullptr);
    if (victim < 0) {
        return -1;
    }
    evict_ram_page_to_nvme(qsa_layer, ls, victim);
    if (ls.free_ram.empty()) {
        return -1;
    }
    const int32_t s = ls.free_ram.back();
    ls.free_ram.pop_back();
    return s;
}

int32_t llama_qsa_kv_tier::acquire_vram_slot(
        uint32_t qsa_layer, LayerState & ls, const std::vector<uint8_t> * protect_mask) {
    if (!ls.free_vram.empty()) {
        const int32_t s = ls.free_vram.back();
        ls.free_vram.pop_back();
        return s;
    }
    const int32_t victim = lru_find_victim(ls, ls.vram_lru, protect_mask);
    if (victim < 0) {
        return -1;
    }
    auto & ve = ls.table[victim];
    const int32_t freed_vram = ve.vram_slot;
    lru_remove(ls, ls.vram_lru, victim);
    ve.vram_slot = -1;
    if (ls.stats.active_vram_pages > 0) {
        ls.stats.active_vram_pages--;
    }

    // Spill victim VRAM -> warm RAM (or directly mark NVMe if already persisted and RAM is absent).
    const int32_t dst_ram = acquire_ram_slot(qsa_layer, ls);
    if (dst_ram >= 0 && ls.ram_slab != nullptr) {
        uint8_t * dst_ptr = ls.ram_slab + (size_t) dst_ram * page_aligned_bytes_;
        if (cb_d2h_) {
            cb_d2h_(qsa_layer, freed_vram, dst_ptr, page_raw_bytes_);
            ls.stats.bytes_d2h += page_raw_bytes_;
        } else if (ls.vram_slab != nullptr) {
            std::memcpy(dst_ptr, ls.vram_slab + (size_t) freed_vram * page_aligned_bytes_, page_raw_bytes_);
            ls.stats.bytes_d2h += page_raw_bytes_;
        }
        ve.loc      = LLAMA_QSA_KV_LOC_RAM;
        ve.ram_slot = dst_ram;
        lru_push_front(ls, ls.ram_lru, victim);
        ls.stats.evictions_to_ram++;
        ls.stats.active_ram_pages++;
    } else if (ve.has_disk_copy && cfg_.tier == LLAMA_KV_OFFLOAD_NVME) {
        ve.loc = LLAMA_QSA_KV_LOC_NVME;
        ls.stats.disk_writes_skipped_tbw++;
        ls.stats.evictions_to_nvme++;
        ls.stats.active_nvme_pages++;
    } else if (cfg_.tier == LLAMA_KV_OFFLOAD_NVME && disk_open_ && disk_bounce_ != nullptr) {
        if (cb_d2h_) {
            cb_d2h_(qsa_layer, freed_vram, disk_bounce_, page_raw_bytes_);
            ls.stats.bytes_d2h += page_raw_bytes_;
        } else if (ls.vram_slab != nullptr) {
            std::memcpy(disk_bounce_, ls.vram_slab + (size_t) freed_vram * page_aligned_bytes_, page_raw_bytes_);
            ls.stats.bytes_d2h += page_raw_bytes_;
        }
        const uint64_t lba = disk_next_lba_;
        if (disk_write_aligned(lba, disk_bounce_, page_aligned_bytes_)) {
            disk_next_lba_ += page_aligned_bytes_;
            ve.nvme_lba      = lba;
            ve.has_disk_copy = 1;
            ve.loc           = LLAMA_QSA_KV_LOC_NVME;
            ls.stats.evictions_to_nvme++;
            ls.stats.bytes_nvme_written += page_aligned_bytes_;
            ls.stats.active_nvme_pages++;
        } else {
            ve.loc = LLAMA_QSA_KV_LOC_EMPTY;
        }
    } else {
        ve.loc = LLAMA_QSA_KV_LOC_EMPTY;
    }
    return freed_vram;
}

void llama_qsa_kv_tier::clear() {
    std::lock_guard<std::mutex> lk(mtx_);
    for (auto & ls : layers_) {
        std::fill(ls.table.begin(), ls.table.end(), llama_qsa_kv_page_entry{});
        ls.free_vram.clear();
        for (int32_t s = (int32_t) n_vram_pages_ - 1; s >= 0; --s) {
            ls.free_vram.push_back(s);
        }
        ls.free_ram.clear();
        for (int32_t s = (int32_t) n_ram_pages_ - 1; s >= 0; --s) {
            ls.free_ram.push_back(s);
        }
        ls.vram_lru = {};
        ls.ram_lru  = {};
        ls.stats.active_vram_pages = 0;
        ls.stats.active_ram_pages  = 0;
        ls.stats.active_nvme_pages = 0;
    }
    disk_next_lba_ = 0;
}

void llama_qsa_kv_tier::invalidate_cells(uint32_t cell_begin, uint32_t cell_end) {
    std::lock_guard<std::mutex> lk(mtx_);
    if (!is_active() || cell_begin >= cell_end) {
        return;
    }
    const uint32_t p0 = cell_begin / cfg_.page_tokens;
    const uint32_t p1 = std::min<uint32_t>(max_logical_pages_, (cell_end + cfg_.page_tokens - 1u) / cfg_.page_tokens);
    for (auto & ls : layers_) {
        for (uint32_t p = p0; p < p1; ++p) {
            auto & e = ls.table[p];
            if (e.loc == LLAMA_QSA_KV_LOC_VRAM) {
                lru_remove(ls, ls.vram_lru, (int32_t) p);
                if (e.vram_slot >= 0) {
                    ls.free_vram.push_back(e.vram_slot);
                }
                if (ls.stats.active_vram_pages > 0) {
                    ls.stats.active_vram_pages--;
                }
            } else if (e.loc == LLAMA_QSA_KV_LOC_RAM) {
                lru_remove(ls, ls.ram_lru, (int32_t) p);
                if (e.ram_slot >= 0) {
                    ls.free_ram.push_back(e.ram_slot);
                }
                if (ls.stats.active_ram_pages > 0) {
                    ls.stats.active_ram_pages--;
                }
            } else if (e.loc == LLAMA_QSA_KV_LOC_NVME) {
                if (ls.stats.active_nvme_pages > 0) {
                    ls.stats.active_nvme_pages--;
                }
            }
            e = llama_qsa_kv_page_entry{};
        }
    }
}

int32_t llama_qsa_kv_tier::on_page_write(
        uint32_t qsa_layer, uint32_t page_id, const void * page_data, bool is_complete, bool pin) {
    std::lock_guard<std::mutex> lk(mtx_);
    if (!is_active() || qsa_layer >= layers_.size() || page_id >= max_logical_pages_) {
        return -1;
    }
    auto & ls = layers_[qsa_layer];
    auto & e  = ls.table[page_id];

    if (e.loc == LLAMA_QSA_KV_LOC_VRAM) {
        lru_touch(ls, ls.vram_lru, (int32_t) page_id);
    } else {
        if (e.loc == LLAMA_QSA_KV_LOC_RAM) {
            lru_remove(ls, ls.ram_lru, (int32_t) page_id);
            if (e.ram_slot >= 0) {
                ls.free_ram.push_back(e.ram_slot);
            }
            e.ram_slot = -1;
            if (ls.stats.active_ram_pages > 0) {
                ls.stats.active_ram_pages--;
            }
        } else if (e.loc == LLAMA_QSA_KV_LOC_NVME) {
            if (ls.stats.active_nvme_pages > 0) {
                ls.stats.active_nvme_pages--;
            }
        }
        const int32_t vslot = acquire_vram_slot(qsa_layer, ls, nullptr);
        if (vslot < 0) {
            return -1;
        }
        e.loc       = LLAMA_QSA_KV_LOC_VRAM;
        e.vram_slot = vslot;
        lru_push_front(ls, ls.vram_lru, (int32_t) page_id);
        ls.stats.active_vram_pages++;
    }

    // Overwriting a page invalidates any old cold disk copy until it is flushed again.
    if (page_data != nullptr) {
        e.has_disk_copy = 0;
        if (cb_h2d_) {
            cb_h2d_(qsa_layer, e.vram_slot, page_data, page_raw_bytes_);
        } else {
            if (!ls.vram_slab) {
                ls.vram_slab = alloc_aligned_4k((size_t) n_vram_pages_ * page_aligned_bytes_);
            }
            if (ls.vram_slab) {
                std::memcpy(ls.vram_slab + (size_t) e.vram_slot * page_aligned_bytes_, page_data, page_raw_bytes_);
            }
        }
    }
    e.complete = is_complete ? 1 : 0;
    e.pinned   = pin ? 1 : 0;
    return e.vram_slot;
}

uint32_t llama_qsa_kv_tier::resolve_pages(
        uint32_t qsa_layer, const uint32_t * page_ids, uint32_t n_pages, int32_t * out_vram_slots) {
    std::lock_guard<std::mutex> lk(mtx_);
    if (!is_active() || qsa_layer >= layers_.size() || !page_ids || n_pages == 0) {
        return 0;
    }
    auto & ls = layers_[qsa_layer];

    // Protect all pages needed by this QSA step from being evicted while faulting siblings in the same step!
    std::vector<uint8_t> protect(max_logical_pages_, 0);
    for (uint32_t i = 0; i < n_pages; ++i) {
        if (page_ids[i] < max_logical_pages_) {
            protect[page_ids[i]] = 1;
        }
    }

    uint32_t promoted = 0;
    for (uint32_t i = 0; i < n_pages; ++i) {
        const uint32_t pid = page_ids[i];
        if (pid >= max_logical_pages_) {
            if (out_vram_slots) out_vram_slots[i] = -1;
            continue;
        }
        auto & e = ls.table[pid];
        if (e.loc == LLAMA_QSA_KV_LOC_VRAM) {
            lru_touch(ls, ls.vram_lru, (int32_t) pid);
            ls.stats.vram_hits++;
            if (out_vram_slots) out_vram_slots[i] = e.vram_slot;
            continue;
        }

        if (e.loc == LLAMA_QSA_KV_LOC_RAM) {
            const int32_t old_ram = e.ram_slot;
            lru_remove(ls, ls.ram_lru, (int32_t) pid);
            e.ram_slot = -1;
            if (ls.stats.active_ram_pages > 0) {
                ls.stats.active_ram_pages--;
            }

            const int32_t vslot = acquire_vram_slot(qsa_layer, ls, &protect);
            if (vslot < 0) {
                if (old_ram >= 0) ls.free_ram.push_back(old_ram);
                if (out_vram_slots) out_vram_slots[i] = -1;
                continue;
            }
            if (old_ram >= 0 && ls.ram_slab != nullptr) {
                const uint8_t * src = ls.ram_slab + (size_t) old_ram * page_aligned_bytes_;
                if (cb_h2d_) {
                    cb_h2d_(qsa_layer, vslot, src, page_raw_bytes_);
                } else {
                    if (!ls.vram_slab) {
                        ls.vram_slab = alloc_aligned_4k((size_t) n_vram_pages_ * page_aligned_bytes_);
                    }
                    if (ls.vram_slab) {
                        std::memcpy(ls.vram_slab + (size_t) vslot * page_aligned_bytes_, src, page_raw_bytes_);
                    }
                }
                ls.free_ram.push_back(old_ram);
            }
            e.loc       = LLAMA_QSA_KV_LOC_VRAM;
            e.vram_slot = vslot;
            lru_push_front(ls, ls.vram_lru, (int32_t) pid);
            ls.stats.active_vram_pages++;
            ls.stats.ram_hits++;
            ls.stats.bytes_h2d += page_raw_bytes_;
            promoted++;
            if (out_vram_slots) out_vram_slots[i] = vslot;
            continue;
        }

        if (e.loc == LLAMA_QSA_KV_LOC_NVME && disk_open_ && disk_bounce_ != nullptr) {
            const uint64_t lba = e.nvme_lba;
            if (!disk_read_aligned(lba, disk_bounce_, page_aligned_bytes_)) {
                if (out_vram_slots) out_vram_slots[i] = -1;
                continue;
            }
            if (ls.stats.active_nvme_pages > 0) {
                ls.stats.active_nvme_pages--;
            }
            const int32_t vslot = acquire_vram_slot(qsa_layer, ls, &protect);
            if (vslot < 0) {
                ls.stats.active_nvme_pages++;
                if (out_vram_slots) out_vram_slots[i] = -1;
                continue;
            }
            if (cb_h2d_) {
                cb_h2d_(qsa_layer, vslot, disk_bounce_, page_raw_bytes_);
            } else {
                if (!ls.vram_slab) {
                    ls.vram_slab = alloc_aligned_4k((size_t) n_vram_pages_ * page_aligned_bytes_);
                }
                if (ls.vram_slab) {
                    std::memcpy(ls.vram_slab + (size_t) vslot * page_aligned_bytes_, disk_bounce_, page_raw_bytes_);
                }
            }
            // Note: e.has_disk_copy stays 1 and e.nvme_lba stays valid so future evictions NEVER re-write SSD!
            e.loc       = LLAMA_QSA_KV_LOC_VRAM;
            e.vram_slot = vslot;
            lru_push_front(ls, ls.vram_lru, (int32_t) pid);
            ls.stats.active_vram_pages++;
            ls.stats.nvme_hits++;
            ls.stats.bytes_nvme_read += page_aligned_bytes_;
            ls.stats.bytes_h2d       += page_raw_bytes_;
            promoted++;
            if (out_vram_slots) out_vram_slots[i] = vslot;
            continue;
        }

        // Unwritten logical page
        if (out_vram_slots) out_vram_slots[i] = -1;
    }
    return promoted;
}

uint32_t llama_qsa_kv_tier::touch_selected_cells(uint32_t qsa_layer, const int32_t * cell_ids, uint32_t n_cells) {
    if (!is_active() || !cell_ids || n_cells == 0) {
        return 0;
    }
    std::vector<uint32_t> pages;
    pages.reserve(n_cells / cfg_.page_tokens + 4u);
    uint32_t last = UINT32_MAX;
    for (uint32_t i = 0; i < n_cells; ++i) {
        if (cell_ids[i] < 0) {
            continue;
        }
        const uint32_t pid = (uint32_t) cell_ids[i] / cfg_.page_tokens;
        if (pid != last) {
            pages.push_back(pid);
            last = pid;
        }
    }
    if (pages.empty()) {
        return 0;
    }
    std::sort(pages.begin(), pages.end());
    pages.erase(std::unique(pages.begin(), pages.end()), pages.end());
    return resolve_pages(qsa_layer, pages.data(), (uint32_t) pages.size(), nullptr);
}

llama_qsa_kv_page_entry llama_qsa_kv_tier::get_page_entry(uint32_t qsa_layer, uint32_t page_id) const {
    std::lock_guard<std::mutex> lk(mtx_);
    if (qsa_layer >= layers_.size() || page_id >= max_logical_pages_) {
        return {};
    }
    return layers_[qsa_layer].table[page_id];
}

bool llama_qsa_kv_tier::read_vram_slot_emulated(uint32_t qsa_layer, int32_t vram_slot, void * out_buf, size_t nbytes) const {
    std::lock_guard<std::mutex> lk(mtx_);
    if (qsa_layer >= layers_.size() || vram_slot < 0 || (uint32_t) vram_slot >= n_vram_pages_ || !out_buf) {
        return false;
    }
    const auto & ls = layers_[qsa_layer];
    if (!ls.vram_slab) {
        return false;
    }
    std::memcpy(out_buf, ls.vram_slab + (size_t) vram_slot * page_aligned_bytes_, std::min(nbytes, page_raw_bytes_));
    return true;
}

llama_qsa_kv_layer_counters llama_qsa_kv_tier::get_layer_counters(uint32_t qsa_layer) const {
    std::lock_guard<std::mutex> lk(mtx_);
    if (qsa_layer >= layers_.size()) {
        return {};
    }
    return layers_[qsa_layer].stats;
}

void llama_qsa_kv_tier::get_stats(llama_qsa_kv_stats * out_stats) const {
    if (!out_stats) {
        return;
    }
    std::memset(out_stats, 0, sizeof(*out_stats));
    std::lock_guard<std::mutex> lk(mtx_);
    out_stats->tier               = (int32_t) cfg_.tier;
    out_stats->n_qsa_layers       = cfg_.n_qsa_layers;
    out_stats->page_tokens        = cfg_.page_tokens;
    out_stats->vram_pages_cap     = n_vram_pages_;
    out_stats->ram_pages_cap      = n_ram_pages_;
    out_stats->direct_io_active   = disk_open_ ? 1 : 0;
    for (const auto & ls : layers_) {
        out_stats->vram_hits               += ls.stats.vram_hits;
        out_stats->ram_hits                += ls.stats.ram_hits;
        out_stats->nvme_hits               += ls.stats.nvme_hits;
        out_stats->evictions_to_ram        += ls.stats.evictions_to_ram;
        out_stats->evictions_to_nvme       += ls.stats.evictions_to_nvme;
        out_stats->disk_writes_skipped_tbw += ls.stats.disk_writes_skipped_tbw;
        out_stats->bytes_h2d               += ls.stats.bytes_h2d;
        out_stats->bytes_d2h               += ls.stats.bytes_d2h;
        out_stats->bytes_nvme_read         += ls.stats.bytes_nvme_read;
        out_stats->bytes_nvme_written      += ls.stats.bytes_nvme_written;
        out_stats->active_vram_pages       += ls.stats.active_vram_pages;
        out_stats->active_ram_pages        += ls.stats.active_ram_pages;
        out_stats->active_nvme_pages       += ls.stats.active_nvme_pages;
    }
    const uint64_t total_lookups = out_stats->vram_hits + out_stats->ram_hits + out_stats->nvme_hits;
    if (total_lookups > 0) {
        out_stats->live_ram_miss_rate  = (double) out_stats->ram_hits  / (double) total_lookups;
        out_stats->live_nvme_miss_rate = (double) out_stats->nvme_hits / (double) total_lookups;
    }
}
