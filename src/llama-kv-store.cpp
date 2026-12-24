#include "llama-kv-store.h"

#include "llama-impl.h"
#include "llama-os-file.h"

#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <atomic>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>

#ifndef _WIN32
#include <unistd.h>
#else
#include <process.h>
#define getpid _getpid
#endif

static size_t kvs_pad(size_t n, size_t a) {
    return (n + a - 1)/a*a;
}

// a segment file's name: a 64-bit hash with two seeds of its strips' bytes (xxHash64's rounds; no adversary, our own data)
static uint64_t kvs_rotl(uint64_t x, int r) { return (x << r) | (x >> (64 - r)); }
static uint64_t kvs_hash(const uint8_t * p, size_t n, uint64_t seed) {
    const uint64_t P1 = 0x9E3779B185EBCA87ull, P2 = 0xC2B2AE3D27D4EB4Full, P3 = 0x165667B19E3779F9ull;
    uint64_t v[4] = { seed + P1 + P2, seed + P2, seed, seed - P1 };
    size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        for (int k = 0; k < 4; ++k) {
            uint64_t w;
            memcpy(&w, p + i + 8*k, 8);
            v[k] = kvs_rotl(v[k] + w*P2, 31)*P1;
        }
    }
    uint64_t h = kvs_rotl(v[0], 1) + kvs_rotl(v[1], 7) + kvs_rotl(v[2], 12) + kvs_rotl(v[3], 18) + n;
    for (; i < n; ++i) {
        h = kvs_rotl(h ^ (p[i]*P3), 11)*P1;
    }
    h ^= h >> 33; h *= P2; h ^= h >> 29; h *= P3; h ^= h >> 32;
    return h;
}

std::unique_ptr<llama_kv_store> llama_kv_store::create(const params & p, std::vector<layer> layers, std::string & why) {
    if (p.dir.empty() || layers.empty() || p.kpool == 0 || p.kpool > 4 || p.seg_blocks == 0) {
        why = "nothing to store";
        return nullptr;
    }
    std::error_code ec;
    std::filesystem::create_directories(p.dir, ec);
    if (!std::filesystem::is_directory(p.dir, ec)) {
        why = "the directory '" + p.dir + "' cannot be made";
        return nullptr;
    }
    for (const auto & l : layers) {
        if ((l.where != nullptr) != (layers[0].where != nullptr) ||
                (l.where && (!l.pool_k || !l.pool_v || !l.ram_k || !l.ram_v || l.k_row == 0 || l.v_row == 0))) {
            why = "a layer without its card cache slots";
            return nullptr;
        }
        if (l.where) {
            continue;
        }
        if (l.k.empty() || l.k.size() != l.v.size() || l.k_row == 0 || l.v_row == 0) {
            why = "a layer without rows";
            return nullptr;
        }
        for (size_t s = 0; s < l.k.size(); ++s) {
            if (l.k[s]->nb[1] != l.k_row || l.v[s]->nb[1] != l.v_row) {
                why = "a layer whose cells are not rows (a transposed V: flash attention off)";
                return nullptr;
            }
        }
    }

    std::unique_ptr<llama_kv_store> st(new llama_kv_store());
    st->p_      = p;
    st->layers_ = std::move(layers);
    st->align_  = 4096;   // the direct-I/O alignment of every common drive and file system (a smaller one divides it)

    const size_t toks = (size_t) p.seg_blocks*p.kpool;
    size_t off = 0;
    for (const auto & l : st->layers_) {
        st->lay_off_.push_back(off);
        st->blk_.push_back((size_t) p.kpool*(l.k_row + l.v_row));
        st->reg_.push_back(kvs_pad(toks*(l.k_row + l.v_row), st->align_));
        off += st->reg_.back();
    }
    st->seg_bytes_ = off;
    st->n_slots_   = p.n_slots > 0 ? p.n_slots : 2*p.n_seq + 1;

    const size_t bytes = (size_t) st->n_slots_*st->seg_bytes_;
    if (p.host_buft) {
        st->buf_ = ggml_backend_buft_alloc_buffer(p.host_buft, bytes + st->align_);
    }
    if (st->buf_) {
        const uintptr_t b = (uintptr_t) ggml_backend_buffer_get_base(st->buf_);
        st->base_ = (uint8_t *) kvs_pad(b, st->align_);
    } else {
#ifdef _WIN32
        st->own_ = (uint8_t *) _aligned_malloc(bytes, st->align_);
#else
        void * q = nullptr;
        st->own_ = posix_memalign(&q, st->align_, bytes) == 0 ? (uint8_t *) q : nullptr;
#endif
        st->base_ = st->own_;
    }
    if (!st->base_) {
        why = "no RAM for its segment slots";
        return nullptr;
    }
    size_t strip_max = 0;
    for (size_t il = 0; il < st->layers_.size(); ++il) {
        strip_max = std::max(strip_max, st->reg_[il]);
        st->scr_k_.resize(std::max(st->scr_k_.size(), toks*st->layers_[il].k_row));
        st->scr_v_.resize(std::max(st->scr_v_.size(), toks*st->layers_[il].v_row));
    }
    st->staging_.resize(strip_max + st->align_);
    st->stage_ = (uint8_t *) kvs_pad((uintptr_t) st->staging_.data(), st->align_);
    st->slot_seq_.assign(st->n_slots_, -1);
    st->slot_seg_.assign(st->n_slots_, -1);
    st->seqs_.resize(p.n_seq);
    st->committed_.resize(p.n_seq);
    if (st->layers_.size() > 64) {
        why = "more than 64 layers";
        return nullptr;
    }
    st->full_mask_ = st->layers_.size() == 64 ? ~0ull : ((1ull << st->layers_.size()) - 1);
    // the store's own folder in the directory (<pid>-<n>: another store, a crashed one's left-overs, are never touched here; the
    // folder goes with the store, a saved chat keeps its segments by links of its own)
    static std::atomic<int> n_store { 0 };
    st->pool_ = (std::filesystem::path(p.dir) / (std::to_string((long long) getpid()) + "-" + std::to_string(n_store++))).string();
    std::filesystem::remove_all(st->pool_, ec);
    std::filesystem::create_directories(st->pool_, ec);
    if (!std::filesystem::is_directory(st->pool_, ec)) {
        why = "the folder '" + st->pool_ + "' cannot be made";
        return nullptr;
    }
    st->thr_ = std::thread([s = st.get()] { s->worker(); });
    return st;
}

llama_kv_store::~llama_kv_store() {
    {
        std::lock_guard<std::mutex> lk(mtx_);
        stop_ = true;
    }
    cv_.notify_all();
    if (thr_.joinable()) {
        thr_.join();
    }
    for (auto & ss : seqs_) {
        for (auto & sg : ss.segs) {
            release(sg);
        }
    }
    for (const auto & nm : adopted_) {
        if (refs_.find(nm) == refs_.end()) {
            llama_os_file_remove(pool_path(nm).c_str());
        }
    }
    for (auto & [nm, fd] : fds_) {
        llama_os_file_close(fd);
    }
    fds_.clear();
    if (!pool_.empty()) {
        std::error_code ec;
        std::filesystem::remove_all(pool_, ec);
    }
    if (buf_) {
        ggml_backend_buffer_free(buf_);
    }
    if (own_) {
#ifdef _WIN32
        _aligned_free(own_);
#else
        free(own_);
#endif
    }
}

void llama_kv_store::commit(llama_seq_id seq, uint32_t strm, uint32_t block, const uint32_t * cells) {
    if (seq < 0 || (uint32_t) seq >= p_.n_seq) {
        return;
    }
    auto & done = committed_[seq];
    if (done.size() <= block) {
        done.resize((size_t) block + 1 + 1024, 0);
    }
    if (done[block]) {
        return;
    }
    done[block] = 1;
    job j;
    j.seq = seq;
    j.strm = strm;
    j.block = block;
    j.lmask = 0;
    for (uint32_t k = 0; k < 4; ++k) {
        j.cells[k] = k < p_.kpool ? cells[k] : 0;
    }
    pending_.push_back(j);
}

uint64_t llama_kv_store::layer_mask(int32_t il_from, int32_t il_to) const {
    uint64_t m = 0;
    for (size_t i = 0; i < layers_.size(); ++i) {
        if (layers_[i].il >= il_from && layers_[i].il < il_to) {
            m |= 1ull << i;
        }
    }
    return m;
}

void llama_kv_store::layers_done(uint64_t lmask, const std::vector<ggml_backend_event *> & evs) {
    batch b;
    for (auto & j : pending_) {
        const uint64_t m = lmask & ~j.lmask;
        if (m != 0) {
            job c = j;
            c.lmask = m;
            b.jobs.push_back(c);
            j.lmask |= m;
        }
    }
    if (b.jobs.empty()) {
        return;
    }
    b.evs = evs;
    {
        std::lock_guard<std::mutex> lk(mtx_);
        queue_.push_back(std::move(b));
    }
    cv_.notify_one();
}

void llama_kv_store::device_done() {
    if (pending_.empty()) {
        return;
    }
    // the device is idle: every layer not handed over yet, no event to wait for
    batch b;
    for (const auto & j : pending_) {
        const uint64_t m = full_mask_ & ~j.lmask;
        if (m != 0) {
            job c = j;
            c.lmask = m;
            b.jobs.push_back(c);
        }
    }
    pending_.clear();
    if (b.jobs.empty()) {
        return;
    }
    {
        std::lock_guard<std::mutex> lk(mtx_);
        queue_.push_back(std::move(b));
    }
    cv_.notify_one();
}

void llama_kv_store::barrier() {
    std::unique_lock<std::mutex> lk(mtx_);
    if (queue_.empty() && !busy_) {
        return;
    }
    const int64_t t0 = ggml_time_us();
    cv_idle_.wait(lk, [&] { return queue_.empty() && !busy_; });
    st_.n_barrier    += 1;
    st_.t_barrier_us += ggml_time_us() - t0;
}

void llama_kv_store::seq_drop_from(llama_seq_id seq, uint32_t block_from) {
    std::unique_lock<std::shared_mutex> use(use_mtx_);
    if (seq < 0 || (uint32_t) seq >= p_.n_seq) {
        return;
    }
    pending_.erase(std::remove_if(pending_.begin(), pending_.end(),
            [&](const job & j) { return j.seq == seq && j.block >= block_from; }), pending_.end());
    auto & done = committed_[seq];
    if (done.size() > block_from) {
        std::fill(done.begin() + block_from, done.end(), 0);
    }
    auto & ss = seqs_[seq];
    const uint32_t B = p_.seg_blocks;
    for (uint32_t iseg = block_from/B; iseg < ss.segs.size(); ++iseg) {
        auto & sg = ss.segs[iseg];
        const uint32_t b0 = iseg == block_from/B ? block_from % B : 0;
        for (uint32_t b = b0; b < B && b < sg.present.size(); ++b) {
            if (sg.present[b]) {
                sg.present[b] = 0;
                sg.n_present--;
            }
            sg.lmask[b] = 0;
        }
        if (b0 == 0) {
            // the whole segment goes: its slot is free again, its file is no longer this sequence's
            if (sg.slot >= 0) {
                slot_seq_[sg.slot] = -1;
                slot_seg_[sg.slot] = -1;
            }
            release(sg);
            sg = segment();
        } else {
            sg.on_file = false;   // the blocks before b0 stay valid (in the slot, or in its file until it is read back)
        }
    }
    if (ss.cells.size() > (size_t) block_from*5) {
        ss.cells.resize((size_t) block_from*5);
    }
}

void llama_kv_store::worker() {
    for (;;) {
        batch jobs;
        {
            std::unique_lock<std::mutex> lk(mtx_);
            cv_.wait(lk, [&] { return stop_ || !queue_.empty(); });
            if (stop_) {
                busy_ = false;
                cv_idle_.notify_all();
                return;
            }
            jobs = std::move(queue_.front());
            queue_.pop_front();
            busy_ = true;
        }
        static const bool trace = getenv("MOE_STREAM_TEST_KVS_LOG") != nullptr;   // TEST ONLY: when the store works, and how long
        const int64_t t0 = ggml_time_us();
        const auto    s0 = st_;
        process(jobs);
        {
            std::lock_guard<std::mutex> lk(mtx_);
            busy_ = false;
            st_.t_cpu_us = llama_os_thread_cpu_us();
            if (trace) {
                fprintf(stderr, "kvs_log t=%.3f s: a batch of %zu jobs in %.1f ms: %" PRIu64 " blocks copied (%.1f ms), %" PRIu64
                        " segments written (%.1f ms, %.1f ms waiting for the expert reader), %zu batches queued\n", t0/1e6, jobs.jobs.size(),
                        (ggml_time_us() - t0)/1e3, st_.blocks_copied - s0.blocks_copied, (st_.t_copy_us - s0.t_copy_us)/1e3,
                        st_.segs_written - s0.segs_written, (st_.t_write_us - s0.t_write_us)/1e3, (st_.t_wait_io_us - s0.t_wait_io_us)/1e3,
                        queue_.size());
            }
        }
        cv_idle_.notify_all();
    }
}

int32_t llama_kv_store::slot_for(llama_seq_id seq, uint32_t iseg) {
    auto & sg = seqs_[seq].segs[iseg];
    if (sg.slot >= 0) {
        sg.last_use = ++use_clock_;
        return sg.slot;
    }
    // a free slot, else the least recently used one whose segment the file holds
    int32_t pick = -1;
    uint64_t best = UINT64_MAX;
    for (uint32_t s = 0; s < n_slots_; ++s) {
        if (slot_seq_[s] < 0) {
            pick = (int32_t) s;
            break;
        }
        const auto & o = seqs_[slot_seq_[s]].segs[slot_seg_[s]];
        if (!o.dirty && o.on_file && o.last_use < best) {
            best = o.last_use;
            pick = (int32_t) s;
        }
    }
    if (pick < 0) {
        // every slot holds blocks the file does not: write the complete ones first
        for (uint32_t s = 0; s < n_slots_ && pick < 0; ++s) {
            auto & o = seqs_[slot_seq_[s]].segs[slot_seg_[s]];
            if (o.dirty && o.n_present == p_.seg_blocks && write_segment(slot_seq_[s], slot_seg_[s])) {
                pick = (int32_t) s;
            }
        }
    }
    if (pick < 0) {
        return -1;
    }
    std::unique_lock<std::shared_mutex> use(use_mtx_);   // (until the slot holds what the segment says it does)
    if (slot_seq_[pick] >= 0) {
        seqs_[slot_seq_[pick]].segs[slot_seg_[pick]].slot = -1;
    }
    slot_seq_[pick] = seq;
    slot_seg_[pick] = (int32_t) iseg;
    sg.slot     = pick;
    sg.last_use = ++use_clock_;
    // blocks the file holds for this segment (it was written, then a block of it changed): read them back first
    if ((sg.n_present > 0 || sg.file_lmask != 0) && !sg.dirty) {
        if (read_segment(seq, iseg, slot_ptr(pick))) {
            st_.segs_read_back++;
        }
    }
    return pick;
}

void llama_kv_store::process(batch & bt) {
    const uint32_t B   = p_.seg_blocks;
    const uint32_t kp  = p_.kpool;
    auto & jobs = bt.jobs;

    // the step that wrote these layers has completed on the device
    for (ggml_backend_event * ev : bt.evs) {
        if (ev) {
            ggml_backend_event_synchronize(ev);
        }
    }
    const int64_t  t0  = ggml_time_us();
    uint64_t bytes = 0;
    uint64_t n_done = 0;   // blocks whose every layer is copied now

    // runs of blocks of one segment whose cells follow each other and that copy the same layers: one read per layer and
    // direction
    size_t i = 0;
    while (i < jobs.size()) {
        const job & a = jobs[i];
        auto & ss = seqs_[a.seq];
        const uint32_t iseg = a.block/B;
        size_t n = 1;
        const auto contiguous = [&](const job & j) {
            if (card()) {
                return true;   // (the card cache's blocks are whole slots: copy_rows finds them; consecutive blocks fill the segment)
            }
            for (uint32_t k = 1; k < kp; ++k) {
                if (j.cells[k] != j.cells[0] + k) {
                    return false;
                }
            }
            return true;
        };
        if (contiguous(a)) {
            while (i + n < jobs.size()) {
                const job & b = jobs[i + n];
                if (b.seq != a.seq || b.strm != a.strm || b.lmask != a.lmask || b.block != a.block + n || b.block/B != iseg ||
                        !contiguous(b) || (!card() && b.cells[0] != a.cells[0] + n*kp)) {
                    break;
                }
                n++;
            }
        }
        if (ss.segs.size() <= iseg) {
            std::unique_lock<std::shared_mutex> use(use_mtx_);
            ss.segs.resize(iseg + 1);
        }
        auto & sg = ss.segs[iseg];
        if (sg.present.empty()) {
            sg.present.assign(B, 0);
            sg.lmask.assign(B, 0);
        }
        // a whole segment not in RAM: each layer's strips straight to the file through the staging buffer (a long prompt's
        // segments arrive a layer group at a time, so none of them is complete in RAM before the last group)
        const bool whole = n == B && a.block % B == 0 && contiguous(a) && sg.slot < 0 && open_part(a.seq, iseg);
        if (whole) {
            bool ok = true;
            for (size_t il = 0; il < layers_.size() && ok; ++il) {
                if (!(a.lmask & (1ull << il))) {
                    continue;
                }
                const auto & L = layers_[il];
                const size_t nk = (size_t) B*kp*L.k_row, nv = (size_t) B*kp*L.v_row;
                copy_rows(il, a, B, true, scr_k_.data(), scr_v_.data());
                pack(stage_, il, 0, B, scr_k_.data(), scr_v_.data());
                strip_hash(sg, il, stage_);
                ok = write_bytes(sg.part, stage_, reg_[il], lay_off_[il]);
                bytes += nk + nv;
            }
            if (ok) {
                sg.file_lmask |= a.lmask;
                for (uint32_t ib = 0; ib < B; ++ib) {
                    const job & b = jobs[i + ib];
                    sg.lmask[ib] |= b.lmask;
                    if (!sg.present[ib] && sg.lmask[ib] == full_mask_) {
                        sg.present[ib] = 1;
                        sg.n_present++;
                        n_done++;
                    }
                    if (ss.cells.size() < (size_t) (b.block + 1)*5) {
                        ss.cells.resize((size_t) (b.block + 1)*5, UINT32_MAX);
                    }
                    for (uint32_t k = 0; k < 4; ++k) {
                        ss.cells[(size_t) b.block*5 + k] = b.cells[k];
                    }
                    ss.cells[(size_t) b.block*5 + 4] = b.strm;
                }
                if (sg.file_lmask == full_mask_) {
                    finish_named(a.seq, iseg, nullptr);   // (the .part file holds every strip: it becomes the named file)
                }
                i += n;
                continue;
            }
        }
        const int32_t slot = slot_for(a.seq, iseg);
        if (slot < 0) {
            i += n;   // no slot (cannot happen with two per sequence): these blocks stay on the device only
            continue;
        }
        uint8_t * base = slot_ptr(slot);
        for (size_t il = 0; il < layers_.size(); ++il) {
            if (!(a.lmask & (1ull << il))) {
                continue;
            }
            const auto & L = layers_[il];
            const size_t r0 = (size_t) (a.block % B)*kp;
            copy_rows(il, a, n, contiguous(a), scr_k_.data(), scr_v_.data());
            pack(base + lay_off_[il], il, (uint32_t) (r0/kp), (uint32_t) n, scr_k_.data(), scr_v_.data());
            bytes += n*kp*(L.k_row + L.v_row);
        }
        for (size_t j = 0; j < n; ++j) {
            const job & b = jobs[i + j];
            const uint32_t ib = b.block % B;
            sg.lmask[ib] |= b.lmask;
            if (!sg.present[ib] && sg.lmask[ib] == full_mask_) {
                sg.present[ib] = 1;
                sg.n_present++;
                n_done++;
            }
            if (ss.cells.size() < (size_t) (b.block + 1)*5) {
                ss.cells.resize((size_t) (b.block + 1)*5, UINT32_MAX);
            }
            for (uint32_t k = 0; k < 4; ++k) {
                ss.cells[(size_t) b.block*5 + k] = b.cells[k];
            }
            ss.cells[(size_t) b.block*5 + 4] = b.strm;
        }
        sg.dirty   = true;
        sg.on_file = false;
        i += n;
    }
    const int64_t t1 = ggml_time_us();
    {
        std::lock_guard<std::mutex> lk(mtx_);
        st_.blocks_copied += n_done;
        st_.bytes_copied  += bytes;
        st_.t_copy_us     += t1 - t0;
    }

    // complete segments go to the file now (they never change again unless the chat goes back)
    for (uint32_t s = 0; s < p_.n_seq; ++s) {
        auto & ss = seqs_[s];
        for (uint32_t iseg = 0; iseg < ss.segs.size(); ++iseg) {
            auto & sg = ss.segs[iseg];
            if (sg.dirty && sg.slot >= 0 && sg.n_present == B) {
                write_segment((llama_seq_id) s, iseg);
            }
        }
    }
}

void llama_kv_store::copy_rows(size_t il, const job & a, size_t n, bool run, uint8_t * dk, uint8_t * dv) {
    const auto &   L  = layers_[il];
    const uint32_t kp = p_.kpool;
    if (!L.where) {   // cells of the attention cache: one read per direction for a run, else a row at a time (one block)
        if (run) {
            if (dk) { ggml_backend_tensor_get(L.k[a.strm], dk, (size_t) a.cells[0]*L.k_row, n*kp*L.k_row); }
            if (dv) { ggml_backend_tensor_get(L.v[a.strm], dv, (size_t) a.cells[0]*L.v_row, n*kp*L.v_row); }
            return;
        }
        GGML_ASSERT(n == 1);
        for (uint32_t k = 0; k < kp; ++k) {
            if (dk) { ggml_backend_tensor_get(L.k[a.strm], dk + k*L.k_row, (size_t) a.cells[k]*L.k_row, L.k_row); }
            if (dv) { ggml_backend_tensor_get(L.v[a.strm], dv + k*L.v_row, (size_t) a.cells[k]*L.v_row, L.v_row); }
        }
        return;
    }
    // the card cache: each block from the slot the device gave it when it was made (no block has moved since: a step that moves
    // blocks waits for the store first); neighbouring slots of one place in one read
    for (size_t i = 0; i < n; ) {
        const int32_t w = L.where[a.block + i];
        if (w == INT32_MIN) {
            GGML_ABORT("the KV store: block %u of layer %d was never placed by the card cache", a.block + (uint32_t) i, L.il);
        }
        if (w == INT32_MIN + 1) {   // a prompt's block in its layer image (rows = ranks): consecutive blocks in one read
            size_t m = 1;
            while (i + m < n && L.where[a.block + i + m] == w) {
                m++;
            }
            for (int kv = 0; kv < 2; ++kv) {
                uint8_t * d = kv == 0 ? dk : dv;
                const size_t row = kv == 0 ? L.k_row : L.v_row;
                if (d) {
                    ggml_backend_tensor_get(kv == 0 ? L.stage_k : L.stage_v, d + i*kp*row, (size_t) (a.block + i)*kp*row, m*kp*row);
                }
            }
            i += m;
            continue;
        }
        const int32_t step = w >= 0 ? 1 : -1;   // (RAM slot r is -1 - r: the next slot is one lower)
        size_t m = 1;
        while (i + m < n && L.where[a.block + i + m] == w + step*(int32_t) m) {
            m++;
        }
        for (int kv = 0; kv < 2; ++kv) {
            uint8_t * d = kv == 0 ? dk : dv;
            if (!d) {
                continue;
            }
            const size_t row = kv == 0 ? L.k_row : L.v_row;
            if (w >= 0) {
                ggml_backend_tensor_get(kv == 0 ? L.pool_k : L.pool_v, d + i*kp*row, (L.pool_row0 + (size_t) w*kp)*row, m*kp*row);
            } else {
                memcpy(d + i*kp*row, (kv == 0 ? L.ram_k : L.ram_v) + (size_t) (-1 - w)*kp*row, m*kp*row);
            }
        }
        i += m;
    }
}

std::string llama_kv_store::pool_path(const name_t & n) const {
    char buf[48];
    snprintf(buf, sizeof(buf), "seg-%016llx%016llx.kvs", (unsigned long long) n[0], (unsigned long long) n[1]);
    return (std::filesystem::path(pool_) / buf).string();
}

std::string llama_kv_store::part_path(llama_seq_id seq, uint32_t iseg) const {
    return (std::filesystem::path(pool_) / ("seg-" + std::to_string(seq) + "-" + std::to_string(iseg) + ".part")).string();
}

bool llama_kv_store::open_part(llama_seq_id seq, uint32_t iseg) {
    auto & sg = seqs_[seq].segs[iseg];
    if (sg.part >= 0) {
        return true;
    }
    bool direct = false;
    const std::string path = part_path(seq, iseg);
    sg.part = llama_os_file_open_rw(path.c_str(), direct);
    if (sg.part < 0) {
        static bool said = false;
        if (!said) {
            said = true;
            LLAMA_LOG_WARN("%s: the KV store cannot write in '%s': its blocks stay in RAM / on the device only\n", __func__, p_.dir.c_str());
        }
        return false;
    }
    if (!direct) {
        static bool said = false;
        if (!said) {
            said = true;
            LLAMA_LOG_INFO("%s: the KV store's file system takes no direct I/O: buffered writes\n", __func__);
        }
    }
    return true;
}

void llama_kv_store::strip_hash(segment & sg, size_t il, const uint8_t * region) {
    const size_t n = (size_t) p_.seg_blocks*blk_[il];   // (the padding after it is not the segment's)
    if (sg.strip_h.size() != 2*layers_.size()) {
        sg.strip_h.assign(2*layers_.size(), 0);
    }
    sg.strip_h[2*il + 0] = kvs_hash(region, n, 1);
    sg.strip_h[2*il + 1] = kvs_hash(region, n, 2);
}

void llama_kv_store::pack(uint8_t * region, size_t li, uint32_t j0, uint32_t n, const uint8_t * k, const uint8_t * v) const {
    const size_t kb = (size_t) p_.kpool*layers_[li].k_row, vb = (size_t) p_.kpool*layers_[li].v_row;
    for (uint32_t i = 0; i < n; ++i) {
        if (k) { memcpy(region + rel(li, j0 + i, 0), k + (size_t) i*kb, kb); }
        if (v) { memcpy(region + rel(li, j0 + i, 1), v + (size_t) i*vb, vb); }
    }
}

void llama_kv_store::unpack(const uint8_t * region, size_t li, uint32_t j0, uint32_t n, uint8_t * k, uint8_t * v) const {
    const size_t kb = (size_t) p_.kpool*layers_[li].k_row, vb = (size_t) p_.kpool*layers_[li].v_row;
    for (uint32_t i = 0; i < n; ++i) {
        if (k) { memcpy(k + (size_t) i*kb, region + rel(li, j0 + i, 0), kb); }
        if (v) { memcpy(v + (size_t) i*vb, region + rel(li, j0 + i, 1), vb); }
    }
}

llama_kv_store::name_t llama_kv_store::name_of(const segment & sg) const {
    const auto * d = (const uint8_t *) sg.strip_h.data();
    const size_t n = sg.strip_h.size()*sizeof(uint64_t);
    return { kvs_hash(d, n, 3), kvs_hash(d, n, 4) };
}

// a complete segment (its bytes in slot, or every strip in its .part file when slot is null): its name; the named file made
// from it unless the directory has one of that name already (the same bytes)
bool llama_kv_store::finish_named(llama_seq_id seq, uint32_t iseg, const uint8_t * slot) {
    auto & sg = seqs_[seq].segs[iseg];
    if (slot) {
        for (size_t il = 0; il < layers_.size(); ++il) {
            strip_hash(sg, il, slot + lay_off_[il]);
        }
    }
    const name_t nm = name_of(sg);
    std::error_code ec;
    const std::string path = pool_path(nm);
    const bool have = (sg.has_name && sg.name == nm) || refs_.count(nm) > 0 || std::filesystem::exists(path, ec);
    bool ok = true, wrote = false;
    if (!have) {
        if (slot) {
            ok = open_part(seq, iseg) && write_bytes(sg.part, slot, seg_bytes_, 0);
        }
    }
    std::unique_lock<std::shared_mutex> use(use_mtx_);
    if (!have) {
        if (ok && sg.part >= 0) {
            llama_os_file_close(sg.part);
            sg.part = -1;
            std::filesystem::rename(part_path(seq, iseg), path, ec);
            ok = !ec;
            wrote = ok;
        } else {
            ok = false;
        }
    }
    if (sg.part >= 0) {
        llama_os_file_close(sg.part);
        sg.part = -1;
    }
    std::filesystem::remove(part_path(seq, iseg), ec);
    if (!ok) {
        return false;   // (it stays dirty in its slot, or the prompt's blocks of it are held nowhere: never named)
    }
    if (!(sg.has_name && sg.name == nm)) {
        if (sg.has_name) {
            const name_t old = sg.name;
            sg.has_name = false;
            if (--refs_[old] <= 0) {
                refs_.erase(old);
                {
                    std::lock_guard<std::mutex> lk(fd_mtx_);
                    auto it = fds_.find(old);
                    if (it != fds_.end()) {
                        llama_os_file_close(it->second);
                        fds_.erase(it);
                    }
                }
                if (!is_adopted(old)) {
                    llama_os_file_remove(pool_path(old).c_str());
                }
            }
        }
        refs_[nm]++;
        sg.name     = nm;
        sg.has_name = true;
        adopted_.erase(std::remove(adopted_.begin(), adopted_.end(), nm), adopted_.end());
    }
    sg.on_file = true;
    sg.dirty   = false;
    if (wrote) {
        std::lock_guard<std::mutex> lk(mtx_);
        st_.segs_written++;
    }
    return true;
}

size_t llama_kv_store::read_tmp_bytes(uint32_t n_blocks) const {
    size_t blk = 0;
    for (const size_t b : blk_) {
        blk = std::max(blk, b);
    }
    return kvs_pad((size_t) n_blocks*blk, align_) + 2*align_;
}

bool llama_kv_store::read_blocks(size_t li, uint32_t b, uint32_t n, uint8_t * dk, uint8_t * dv, uint8_t * tmp) const {
    std::shared_lock<std::shared_mutex> use(use_mtx_);
    const uint32_t B = p_.seg_blocks, iseg = b/B, j = b % B;
    const auto & ss = seqs_[0];
    if (li >= layers_.size() || n == 0 || j + n > B || iseg >= ss.segs.size()) {
        return false;
    }
    const auto &  sg  = ss.segs[iseg];
    const size_t  off = lay_off_[li] + rel(li, j, 0), len = (size_t) n*blk_[li];
    if (sg.slot >= 0) {
        unpack(slot_ptr(sg.slot) + lay_off_[li], li, j, n, dk, dv);
        return true;
    }
    intptr_t fd = sg.part;
    if (fd < 0 && sg.has_name) {
        std::lock_guard<std::mutex> lk(fd_mtx_);
        auto it = fds_.find(sg.name);
        if (it == fds_.end()) {
            bool direct = false;
            const intptr_t f = llama_os_file_open_rw(pool_path(sg.name).c_str(), direct);
            if (f < 0) {
                return false;
            }
            it = fds_.emplace(sg.name, f).first;
        }
        fd = it->second;
    }
    if (fd < 0) {
        return false;
    }
    const size_t a0 = off/align_*align_, a1 = kvs_pad(off + len, align_);
    if (!llama_os_file_pread(fd, tmp, a1 - a0, a0)) {
        return false;
    }
    unpack(tmp + (off - a0) - rel(li, j, 0), li, j, n, dk, dv);
    return true;
}

void llama_kv_store::release(segment & sg) {
    if (sg.part >= 0) {
        llama_os_file_close(sg.part);
        sg.part = -1;
        for (uint32_t s = 0; s < p_.n_seq; ++s) {   // (its path names its sequence and place: find them)
            for (uint32_t i = 0; i < seqs_[s].segs.size(); ++i) {
                if (&seqs_[s].segs[i] == &sg) {
                    llama_os_file_remove(part_path((llama_seq_id) s, i).c_str());
                }
            }
        }
    }
    if (sg.has_name) {
        sg.has_name = false;
        if (--refs_[sg.name] <= 0) {
            refs_.erase(sg.name);
            {
                std::lock_guard<std::mutex> lk(fd_mtx_);
                auto it = fds_.find(sg.name);
                if (it != fds_.end()) {
                    llama_os_file_close(it->second);
                    fds_.erase(it);
                }
            }
            if (!is_adopted(sg.name)) {   // (the restore that is about to start names it too: chats with the same beginning)
                llama_os_file_remove(pool_path(sg.name).c_str());
            }
        }
    }
}

bool llama_kv_store::write_bytes(intptr_t fh, const uint8_t * src, size_t n_bytes, uint64_t off) {
    static const bool no_write = getenv("MOE_STREAM_TEST_KVS_NO_WRITE") != nullptr;   // TEST ONLY: the drive writes left out
    if (no_write) {
        return true;
    }
    const int64_t t0 = ggml_time_us();
    int64_t t_wait = 0;
    const size_t piece = (size_t) 1 << 20;
    for (size_t done = 0; done < n_bytes; ) {
        // the drive is the expert reader's first: a piece only while it has nothing in flight (at most ~1 ms of waiting
        // each, so a reader that never rests cannot hold the store back for good)
        if (p_.io_busy) {
            const int64_t tw = ggml_time_us();
            for (int k = 0; k < 5 && p_.io_busy(); ++k) {
                std::this_thread::sleep_for(std::chrono::microseconds(200));
            }
            t_wait += ggml_time_us() - tw;
        }
        const size_t n = std::min(piece, n_bytes - done);
        if (!llama_os_file_pwrite(fh, src + done, n, off + done)) {
            static bool said = false;
            if (!said) {
                said = true;
                LLAMA_LOG_WARN("%s: the KV store's write in '%s' failed: its blocks stay in RAM / on the device only\n", __func__, p_.dir.c_str());
            }
            return false;
        }
        done += n;
    }
    std::lock_guard<std::mutex> lk(mtx_);
    st_.bytes_written += n_bytes;
    st_.t_write_us    += ggml_time_us() - t0 - t_wait;
    st_.t_wait_io_us  += t_wait;
    return true;
}

bool llama_kv_store::has_room(uint32_t n_tokens) const {
    std::error_code ec;
    const auto sp = std::filesystem::space(p_.dir, ec);
    const uint64_t n_seg = n_tokens/(p_.seg_blocks*p_.kpool) + n_slots_ + 1;   // (the ones still in memory too)
    return ec || sp.available >= n_seg*seg_bytes_ + 1000000000;   // (the last GB is left to the system and other programs)
}

bool llama_kv_store::write_segment(llama_seq_id seq, uint32_t iseg) {
    auto & sg = seqs_[seq].segs[iseg];
    return sg.slot >= 0 && finish_named(seq, iseg, slot_ptr(sg.slot));
}

static bool kvs_read_file(const std::string & path, uint8_t * dst, size_t n) {
    std::error_code ec;
    if (!std::filesystem::is_regular_file(path, ec)) {
        return false;
    }
    bool direct = false;
    const intptr_t fh = llama_os_file_open_rw(path.c_str(), direct);
    if (fh < 0) {
        return false;
    }
    const bool ok = llama_os_file_pread(fh, dst, n, 0);
    llama_os_file_close(fh);
    return ok;
}

bool llama_kv_store::read_segment(llama_seq_id seq, uint32_t iseg, uint8_t * dst) const {
    const auto & sg = seqs_[seq].segs[iseg];
    if (sg.part >= 0) {
        return llama_os_file_pread(sg.part, dst, seg_bytes_, 0);
    }
    return sg.has_name && kvs_read_file(pool_path(sg.name), dst, seg_bytes_);
}

std::vector<llama_kv_store::name_t> llama_kv_store::named_prefix(llama_seq_id seq, uint32_t n_max) const {
    std::vector<name_t> out;
    if (seq < 0 || (uint32_t) seq >= p_.n_seq) {
        return out;
    }
    for (const auto & sg : seqs_[seq].segs) {
        if (out.size() >= n_max || !sg.has_name || !sg.on_file || sg.n_present != p_.seg_blocks) {
            break;
        }
        out.push_back(sg.name);
    }
    return out;
}

// a file linked where another name of it is wanted; a copy where the file system has no hard links
static bool kvs_link(const std::string & from, const std::string & to) {
    std::error_code ec;
    if (std::filesystem::exists(to, ec)) {
        return true;
    }
    std::filesystem::create_hard_link(from, to, ec);
    if (!ec) {
        return true;
    }
    const std::string tmp = to + ".copy";
    std::filesystem::copy_file(from, tmp, std::filesystem::copy_options::overwrite_existing, ec);
    if (!ec) {
        std::filesystem::rename(tmp, to, ec);
    }
    if (ec) {
        std::filesystem::remove(tmp, ec);
        return false;
    }
    return true;
}

bool llama_kv_store::link_named(llama_seq_id seq, const std::string & dir) const {
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    bool ok = std::filesystem::is_directory(dir, ec);
    for (const auto & nm : named_prefix(seq)) {
        const std::string from = pool_path(nm);
        ok = ok && kvs_link(from, (std::filesystem::path(dir) / std::filesystem::path(from).filename()).string());
    }
    return ok;
}

bool llama_kv_store::adopt(const std::string & dir) {
    std::error_code ec;
    bool ok = true;
    for (const auto & e : std::filesystem::directory_iterator(dir, ec)) {
        const std::string fn = e.path().filename().string();
        unsigned long long a = 0, b = 0;
        if (fn.size() != 4 + 32 + 4 || fn.rfind("seg-", 0) != 0 || e.path().extension() != ".kvs" ||
                sscanf(fn.c_str() + 4, "%16llx%16llx", &a, &b) != 2) {
            continue;
        }
        const name_t nm = { (uint64_t) a, (uint64_t) b };
        const std::string to = pool_path(nm);
        if (!std::filesystem::exists(to, ec)) {
            ok = kvs_link(e.path().string(), to) && ok;
        }
        if (!is_adopted(nm)) {   // (also one a sequence holds now: the restore drops that sequence before it takes the names)
            adopted_.push_back(nm);
        }
    }
    return ok && !ec;
}

bool llama_kv_store::named_exists(const name_t & nm) const {
    std::error_code ec;
    return std::filesystem::is_regular_file(pool_path(nm), ec);
}

bool llama_kv_store::read_named(const name_t & nm, uint8_t * dst) const {
    if (!kvs_read_file(pool_path(nm), dst, seg_bytes_)) {
        return false;
    }
    segment tmp;   // (the name checked against the bytes: a damaged or foreign file is no segment)
    auto * self = const_cast<llama_kv_store *>(this);
    for (size_t il = 0; il < layers_.size(); ++il) {
        self->strip_hash(tmp, il, dst + lay_off_[il]);
    }
    return name_of(tmp) == nm;
}

void llama_kv_store::set_named(llama_seq_id seq, const std::vector<name_t> & names) {
    std::unique_lock<std::shared_mutex> use(use_mtx_);
    if (seq < 0 || (uint32_t) seq >= p_.n_seq) {
        return;
    }
    const uint32_t B = p_.seg_blocks;
    auto & ss = seqs_[seq];
    auto & done = committed_[seq];
    if (ss.segs.size() < names.size()) {
        ss.segs.resize(names.size());
    }
    if (done.size() < (size_t) names.size()*B) {
        done.resize((size_t) names.size()*B, 0);
    }
    for (size_t i = 0; i < names.size(); ++i) {
        auto & sg = ss.segs[i];
        if (sg.slot >= 0) {
            slot_seq_[sg.slot] = -1;
            slot_seg_[sg.slot] = -1;
        }
        release(sg);
        sg = segment();
        sg.present.assign(B, 1);
        sg.lmask.assign(B, full_mask_);
        sg.n_present = B;
        sg.file_lmask = full_mask_;
        sg.name      = names[i];
        sg.has_name  = true;
        sg.on_file   = true;
        refs_[names[i]]++;
        adopted_.erase(std::remove(adopted_.begin(), adopted_.end(), names[i]), adopted_.end());
        std::fill(done.begin() + (size_t) i*B, done.begin() + (size_t) (i + 1)*B, 1);
    }
    pending_.erase(std::remove_if(pending_.begin(), pending_.end(),
            [&](const job & j) { return j.seq == seq && j.block < (uint32_t) names.size()*B; }), pending_.end());
}

bool llama_kv_store::check(std::string & why, const std::function<bool(size_t, std::vector<uint8_t> &, std::vector<uint8_t> &)> & truth) {
    barrier();
    const uint32_t B  = p_.seg_blocks;
    const uint32_t kp = p_.kpool;
    std::vector<uint8_t> seg(seg_bytes_ + align_), dev;
    uint8_t * tmp = (uint8_t *) kvs_pad((uintptr_t) seg.data(), align_);
    uint64_t n_blocks = 0;
    if (card()) {   // one sequence; a layer at a time (a layer's rows where they are now, from truth), each segment's strips
        if (!truth) {
            why = "no rows to compare with";
            return false;
        }
        auto & ss = seqs_[0];
        std::vector<uint8_t> tk, tv;
        for (size_t il = 0; il < layers_.size(); ++il) {
            const auto & L = layers_[il];
            if (!truth(il, tk, tv)) {
                why = "the rows of layer " + std::to_string(L.il) + " could not be read";
                return false;
            }
            for (uint32_t iseg = 0; iseg < ss.segs.size(); ++iseg) {
                const auto & sg = ss.segs[iseg];
                if (sg.n_present == 0) {
                    continue;
                }
                const uint8_t * src = sg.slot >= 0 ? slot_ptr(sg.slot) : (read_segment(0, iseg, tmp) ? tmp : nullptr);
                if (!src) {
                    why = "segment " + std::to_string(iseg) + " is neither in RAM nor readable";
                    return false;
                }
                for (uint32_t ib = 0; ib < B; ++ib) {
                    if (!sg.present[ib]) {
                        continue;
                    }
                    const size_t blk = (size_t) iseg*B + ib;
                    for (int kv = 0; kv < 2; ++kv) {
                        const size_t row = kv == 0 ? L.k_row : L.v_row;
                        const auto & t = kv == 0 ? tk : tv;
                        const uint8_t * got = src + lay_off_[il] + rel(il, ib, kv);
                        if ((blk + 1)*kp*row > t.size() || memcmp(got, t.data() + blk*kp*row, kp*row) != 0) {
                            why = "block " + std::to_string(blk) + " layer " + std::to_string(L.il) + (kv == 0 ? " K" : " V") +
                                  " differs from its slot" + (sg.slot >= 0 ? " (RAM)" : " (file)");
                            return false;
                        }
                    }
                    n_blocks += il == 0;
                }
            }
        }
    }
    for (uint32_t s = 0; s < p_.n_seq && !card(); ++s) {
        auto & ss = seqs_[s];
        for (uint32_t iseg = 0; iseg < ss.segs.size(); ++iseg) {
            const auto & sg = ss.segs[iseg];
            if (sg.n_present == 0) {
                continue;
            }
            const uint8_t * src = nullptr;
            if (sg.slot >= 0) {
                src = slot_ptr(sg.slot);
            } else if (read_segment((llama_seq_id) s, iseg, tmp)) {
                src = tmp;
            } else {
                why = "segment " + std::to_string(iseg) + " of sequence " + std::to_string(s) + " is neither in RAM nor readable";
                return false;
            }
            for (uint32_t ib = 0; ib < B; ++ib) {
                if (!sg.present[ib]) {
                    continue;
                }
                const size_t blk = (size_t) iseg*B + ib;
                const uint32_t * c = &ss.cells[blk*5];
                for (size_t il = 0; il < layers_.size(); ++il) {
                    const auto & L = layers_[il];
                    for (uint32_t k = 0; k < kp; ++k) {
                        for (int kv = 0; kv < 2; ++kv) {
                            const size_t row = kv == 0 ? L.k_row : L.v_row;
                            dev.resize(row);
                            ggml_backend_tensor_get(kv == 0 ? L.k[c[4]] : L.v[c[4]], dev.data(), (size_t) c[k]*row, row);
                            const uint8_t * got = src + lay_off_[il] + rel(il, ib, kv) + (size_t) k*row;
                            if (memcmp(got, dev.data(), row) != 0) {
                                why = "sequence " + std::to_string(s) + " block " + std::to_string(blk) + " layer " +
                                      std::to_string(L.il) + (kv == 0 ? " K" : " V") + " differs from cell " + std::to_string(c[k]) +
                                      (sg.slot >= 0 ? " (RAM)" : " (file)");
                                return false;
                            }
                        }
                    }
                }
                n_blocks++;
            }
        }
    }
    // every block handed over is held
    uint64_t n_committed = 0;
    for (const auto & done : committed_) {
        for (uint8_t d : done) {
            n_committed += d;
        }
    }
    if (n_committed != n_blocks) {
        why = std::to_string(n_committed) + " blocks committed, " + std::to_string(n_blocks) + " held";
        return false;
    }
    why = std::to_string(n_blocks) + " blocks equal to their cells, every committed block held";
    return true;
}

llama_kv_store::stats llama_kv_store::get_stats() const {
    std::lock_guard<std::mutex> lk(mtx_);
    return st_;
}
