#include "llama-kv-store.h"

#include "llama-impl.h"
#include "llama-os-file.h"

#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cinttypes>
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
        st->strip_k_.push_back(kvs_pad(toks*l.k_row, st->align_));
        st->strip_v_.push_back(kvs_pad(toks*l.v_row, st->align_));
        off += st->strip_k_.back() + st->strip_v_.back();
    }
    st->seg_bytes_ = off;
    // equal chunks (slot -> chunk is a division); the first one holds the starting slots
    if (p.ram_tokens > 0) {
        const size_t segs = ((size_t) p.ram_tokens + toks - 1)/toks + 1;   // + the one a sequence's start may straddle
        st->p_.ram_max = segs*p.n_seq*st->seg_bytes_;
    }
    st->n_slots_ = 0;
    st->spc_     = p.n_slots > 0 ? p.n_slots : 2*p.n_seq + 1;
    if (!st->grow()) {
        why = "no RAM for its segment slots";
        return nullptr;
    }
    size_t strip_max = 0;
    for (size_t il = 0; il < st->layers_.size(); ++il) {
        strip_max = std::max({ strip_max, st->strip_k_[il], st->strip_v_[il] });
    }
    st->staging_.resize(strip_max + st->align_);
    st->stage_ = (uint8_t *) kvs_pad((uintptr_t) st->staging_.data(), st->align_);
    st->seqs_.resize(p.n_seq);
    st->committed_.resize(p.n_seq);
    if (st->layers_.size() > 64) {
        why = "more than 64 layers";
        return nullptr;
    }
    st->full_mask_ = st->layers_.size() == 64 ? ~0ull : ((1ull << st->layers_.size()) - 1);
    for (uint32_t s = 0; s < p.n_seq; ++s) {
        st->seqs_[s].path = (std::filesystem::path(p.dir) / ("kv-" + std::to_string((long long) getpid()) + "-" +
                std::to_string((unsigned long long) (uintptr_t) st.get()) + "-" + std::to_string(s) + ".bin")).string();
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
        if (ss.fd >= 0) {
            llama_os_file_close(ss.fd);
            llama_os_file_remove(ss.path.c_str());
        }
    }
    for (auto * b : chunk_bufs_) {
        if (b) {
            ggml_backend_buffer_free(b);
        }
    }
    for (auto * o : chunk_own_) {
        if (o) {
#ifdef _WIN32
            _aligned_free(o);
#else
            free(o);
#endif
        }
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
    cv_idle_.wait(lk, [&] { return queue_.empty() && !busy_; });
}

void llama_kv_store::seq_drop_from(llama_seq_id seq, uint32_t block_from) {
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
            // the whole segment goes: its slot is free again, the file's copy is stale
            if (sg.slot >= 0) {
                slot_seq_[sg.slot] = -1;
                slot_seg_[sg.slot] = -1;
            }
            sg = segment();
        } else {
            sg.on_file = false;   // the blocks before b0 stay valid (in the slot, or in the file until it is read back)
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
        process(jobs);
        {
            std::lock_guard<std::mutex> lk(mtx_);
            busy_ = false;
        }
        cv_idle_.notify_all();
    }
}

bool llama_kv_store::grow() {
    const size_t bytes = (size_t) spc_*seg_bytes_;
    if (n_slots_ > 0 && (p_.ram_max == 0 || (size_t) n_slots_*seg_bytes_ + bytes > p_.ram_max)) {
        return false;
    }
    ggml_backend_buffer * buf = p_.host_buft ? ggml_backend_buft_alloc_buffer(p_.host_buft, bytes + align_) : nullptr;
    uint8_t * own  = nullptr;
    uint8_t * base = nullptr;
    if (buf) {
        base = (uint8_t *) kvs_pad((uintptr_t) ggml_backend_buffer_get_base(buf), align_);
    } else {
#ifdef _WIN32
        own = (uint8_t *) _aligned_malloc(bytes, align_);
#else
        void * q = nullptr;
        own = posix_memalign(&q, align_, bytes) == 0 ? (uint8_t *) q : nullptr;
#endif
        base = own;
    }
    if (!base) {
        return false;
    }
    chunk_bufs_.push_back(buf);
    chunk_own_.push_back(own);
    chunk_base_.push_back(base);
    n_slots_ += spc_;
    slot_seq_.resize(n_slots_, -1);
    slot_seg_.resize(n_slots_, -1);
    return true;
}

const uint8_t * llama_kv_store::segment_ram(llama_seq_id seq, uint32_t iseg) const {
    if (seq < 0 || (uint32_t) seq >= p_.n_seq || iseg >= seqs_[seq].segs.size() || seqs_[seq].segs[iseg].slot < 0) {
        return nullptr;
    }
    return slot_ptr(seqs_[seq].segs[iseg].slot);
}

int32_t llama_kv_store::slot_for(llama_seq_id seq, uint32_t iseg) {
    auto & sg = seqs_[seq].segs[iseg];
    if (sg.slot >= 0) {
        sg.last_use = ++use_clock_;
        return sg.slot;
    }
    // a free slot, else a new chunk of them (up to ram_max: the whole chat stays in RAM), else the least recently used
    // one whose segment the file holds
    int32_t pick = -1;
    uint64_t best = UINT64_MAX;
    for (uint32_t s = 0; s < n_slots_; ++s) {
        if (slot_seq_[s] < 0) {
            pick = (int32_t) s;
            break;
        }
    }
    if (pick < 0) {
        const uint32_t n0 = n_slots_;
        if (grow()) {
            pick = (int32_t) n0;
        }
    }
    if (pick < 0) {
        for (uint32_t s = 0; s < n_slots_; ++s) {
            const auto & o = seqs_[slot_seq_[s]].segs[slot_seg_[s]];
            if (!o.dirty && o.on_file && o.last_use < best) {
                best = o.last_use;
                pick = (int32_t) s;
            }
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
                        !contiguous(b) || b.cells[0] != a.cells[0] + n*kp) {
                    break;
                }
                n++;
            }
        }
        if (ss.segs.size() <= iseg) {
            ss.segs.resize(iseg + 1);
        }
        auto & sg = ss.segs[iseg];
        if (sg.present.empty()) {
            sg.present.assign(B, 0);
            sg.lmask.assign(B, 0);
        }
        // a whole segment not in RAM: each layer's strips straight to the file through the staging buffer (a long prompt's
        // segments arrive a layer group at a time, so none of them is complete in RAM before the last group)
        const bool whole = n == B && a.block % B == 0 && contiguous(a) && open_file(ss, a.seq);
        if (whole) {
            // into the segment's RAM slot when it has one or can get one (the RAM tier keeps the chat), else through the
            // staging buffer; each layer's strips go to the file at once either way
            if (sg.slot < 0 && p_.ram_max > 0) {
                slot_for(a.seq, iseg);
            }
            bool ok = true;
            for (size_t il = 0; il < layers_.size() && ok; ++il) {
                if (!(a.lmask & (1ull << il))) {
                    continue;
                }
                const auto & L = layers_[il];
                const size_t nk = (size_t) B*kp*L.k_row, nv = (size_t) B*kp*L.v_row;
                uint8_t * dk = sg.slot >= 0 ? slot_ptr(sg.slot) + k_off(il) : stage_;
                ggml_backend_tensor_get(L.k[a.strm], dk, (size_t) a.cells[0]*L.k_row, nk);
                ok = write_bytes(a.seq, dk, strip_k_[il], (uint64_t) iseg*seg_bytes_ + k_off(il));
                uint8_t * dv = sg.slot >= 0 ? slot_ptr(sg.slot) + v_off(il) : stage_;
                ggml_backend_tensor_get(L.v[a.strm], dv, (size_t) a.cells[0]*L.v_row, nv);
                ok = ok && write_bytes(a.seq, dv, strip_v_[il], (uint64_t) iseg*seg_bytes_ + v_off(il));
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
                    sg.on_file = true;
                    sg.dirty   = false;
                    std::lock_guard<std::mutex> lk(mtx_);
                    st_.segs_written++;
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
            if (contiguous(a)) {
                ggml_backend_tensor_get(L.k[a.strm], base + k_off(il) + r0*L.k_row, (size_t) a.cells[0]*L.k_row, n*kp*L.k_row);
                ggml_backend_tensor_get(L.v[a.strm], base + v_off(il) + r0*L.v_row, (size_t) a.cells[0]*L.v_row, n*kp*L.v_row);
            } else {
                for (uint32_t k = 0; k < kp; ++k) {
                    ggml_backend_tensor_get(L.k[a.strm], base + k_off(il) + (r0 + k)*L.k_row, (size_t) a.cells[k]*L.k_row, L.k_row);
                    ggml_backend_tensor_get(L.v[a.strm], base + v_off(il) + (r0 + k)*L.v_row, (size_t) a.cells[k]*L.v_row, L.v_row);
                }
            }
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

bool llama_kv_store::open_file(seq_state & ss, llama_seq_id seq) {
    if (ss.fd >= 0) {
        return true;
    }
    bool direct = false;
    const intptr_t fh = llama_os_file_open_rw(ss.path.c_str(), direct);
    if (fh < 0) {
        static bool said = false;
        if (!said) {
            said = true;
            LLAMA_LOG_WARN("%s: the KV store cannot open '%s': sequence %d's blocks stay in RAM / on the device only\n",
                    __func__, ss.path.c_str(), seq);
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
    ss.fd = (int) fh;
    return true;
}

bool llama_kv_store::write_bytes(llama_seq_id seq, const uint8_t * src, size_t n_bytes, uint64_t off) {
    auto & ss = seqs_[seq];
    if (!open_file(ss, seq)) {
        return false;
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
        if (!llama_os_file_pwrite(ss.fd, src + done, n, off + done)) {
            static bool said = false;
            if (!said) {
                said = true;
                LLAMA_LOG_WARN("%s: the KV store's write to '%s' failed: its blocks stay in RAM / on the device only\n", __func__, ss.path.c_str());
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

bool llama_kv_store::write_segment(llama_seq_id seq, uint32_t iseg) {
    auto & sg = seqs_[seq].segs[iseg];
    if (sg.slot < 0 || !write_bytes(seq, slot_ptr(sg.slot), seg_bytes_, (uint64_t) iseg*seg_bytes_)) {
        return false;
    }
    sg.dirty   = false;
    sg.on_file = true;
    std::lock_guard<std::mutex> lk(mtx_);
    st_.segs_written++;
    return true;
}

bool llama_kv_store::read_segment(llama_seq_id seq, uint32_t iseg, uint8_t * dst) {
    auto & ss = seqs_[seq];
    if (ss.fd < 0) {
        return false;
    }
    return llama_os_file_pread(ss.fd, dst, seg_bytes_, (uint64_t) iseg*seg_bytes_);
}

bool llama_kv_store::check(std::string & why) {
    barrier();
    const uint32_t B  = p_.seg_blocks;
    const uint32_t kp = p_.kpool;
    std::vector<uint8_t> seg(seg_bytes_ + align_), dev;
    uint8_t * tmp = (uint8_t *) kvs_pad((uintptr_t) seg.data(), align_);
    uint64_t n_blocks = 0;
    for (uint32_t s = 0; s < p_.n_seq; ++s) {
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
                            const uint8_t * got = src + (kv == 0 ? k_off(il) : v_off(il)) + ((size_t) ib*kp + k)*row;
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
