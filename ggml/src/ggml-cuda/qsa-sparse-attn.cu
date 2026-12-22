#include "qsa-sparse-attn.cuh"
#include "mma.cuh"
#include "vecdotq.cuh"

#include <atomic>
#include <cstdlib>
#include <cstring>

static std::atomic<bool> g_qsa_fused_on{false};
static std::atomic<bool> g_hc_fused_on{false};
static std::atomic<bool> g_ple_fast_on{false};

static bool qsa_warp32_ok() {
    const int dev = ggml_cuda_get_device();
    return dev >= 0 && dev < ggml_cuda_info().device_count && ggml_cuda_info().devices[dev].warp_size == 32;
}

bool ggml_cuda_qsa_fused_enabled() {
    static const int env = []() {
        const char * s = std::getenv("GGML_CUDA_QSA_FUSED");
        return s ? std::atoi(s) : -1;
    }();
    const bool on = env >= 0 ? (env != 0) : g_qsa_fused_on.load(std::memory_order_relaxed);
    return on && qsa_warp32_ok();
}

void ggml_cuda_set_qsa_fused(bool on) {
    g_qsa_fused_on.store(on, std::memory_order_relaxed);
}

bool ggml_cuda_hc_fused_enabled() {
    static const int env = []() {
        const char * s = std::getenv("GGML_CUDA_HC_FUSED");
        return s ? std::atoi(s) : -1;
    }();
    const bool on = env >= 0 ? (env != 0) : g_hc_fused_on.load(std::memory_order_relaxed);
    return on && qsa_warp32_ok();
}

void ggml_cuda_set_hc_fused(bool on) {
    g_hc_fused_on.store(on, std::memory_order_relaxed);
}

bool ggml_cuda_ple_fast_enabled() {
    static const int env = []() {
        const char * s = std::getenv("GGML_CUDA_PLE_FAST");
        return s ? std::atoi(s) : -1;
    }();
    return env >= 0 ? (env != 0) : g_ple_fast_on.load(std::memory_order_relaxed);
}

void ggml_cuda_set_ple_fast(bool on) {
    g_ple_fast_on.store(on, std::memory_order_relaxed);
}

// The threads of one block of qsa_build_sorted_cells_kernel (4 warps of 32).
#define QSA_BUILD_THREADS 128

// One block per token row: the picked pools sorted (bitonic sort in shared memory, so the cells are read in cache order),
// their cells written in that order and packed (the attention kernel stops at the first group of 8 empty entries), then
// the tail cells not already listed, and -1 for the rest of the row. All threads take part in every step: the row holds
// up to top_k cells, so a single thread walking it (and checking each cell against those before) costs milliseconds per
// layer once the context is long.
static __global__ void __launch_bounds__(QSA_BUILD_THREADS) qsa_build_sorted_cells_kernel(
        const int32_t * __restrict__ top_k,
        const float *   __restrict__ score,
        const int32_t * __restrict__ pool_idxs,
        const int32_t * __restrict__ tail_idxs,
        int32_t *       __restrict__ dst_cells,
        const int32_t * __restrict__ kvc_page,   // the card cache's page table (map mode), else null
        const int32_t * __restrict__ kvc_info,   // [sequence, first rank of the ring, generation]
        int32_t                      kvc_ring,   // ring rows per sequence
        int32_t                      kvc_base,   // the first slot row
        int32_t                      kvc_blk,    // page table entries per sequence
        int32_t                      kvc_split,  // the pool's rows: RAM row r is cell kvc_split + r
        const int32_t * __restrict__ kvc_ram_page,   // block -> RAM slot (map mode)
        int32_t                      n_top_pool,
        int32_t                      n_pool,
        int32_t                      kpool,
        int32_t                      n_tail,
        int32_t                      n_sel,
        int32_t                      n_kv,
        int32_t                      sort_n,
        int64_t                      stk1,
        int64_t                      ssc1,
        int64_t                      spi1,
        int64_t                      sti1,
        int64_t                      sd1) {
    extern __shared__ int32_t s_pools[];   // sort_n entries: a power of two >= n_top_pool
    __shared__ int32_t s_warp[QSA_BUILD_THREADS / 32];
    __shared__ int32_t s_out_n;

    const int tok  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int lane = tid % 32;
    const int warp = tid / 32;

    // live picked pools, INT32_MAX for the rest, sorted ascending
    for (int i = tid; i < sort_n; i += QSA_BUILD_THREADS) {
        int32_t p = INT32_MAX;
        if (i < n_top_pool) {
            const int32_t cand = top_k[(int64_t) tok * stk1 + i];
            if (cand >= 0 && cand < n_pool && score[(int64_t) tok * ssc1 + cand] > -INFINITY) {
                p = cand;
            }
        }
        s_pools[i] = p;
    }
    if (tid == 0) {
        s_out_n = 0;
    }
    __syncthreads();

    for (int k = 2; k <= sort_n; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = tid; i < sort_n; i += QSA_BUILD_THREADS) {
                const int ixj = i ^ j;
                if (ixj > i) {
                    const bool asc = (i & k) == 0;
                    const int32_t a = s_pools[i];
                    const int32_t b = s_pools[ixj];
                    if ((asc && a > b) || (!asc && a < b)) {
                        s_pools[i]   = b;
                        s_pools[ixj] = a;
                    }
                }
            }
            __syncthreads();
        }
    }

    int32_t * out_row = dst_cells + (int64_t) tok * sd1;

    // the cells of each pool once, in pool order: candidate i is cell i % kpool of the i / kpool-th pool; a block-wide
    // prefix count of the kept ones gives each its place
    const int n_cand = n_top_pool * kpool;
    for (int base = 0; base < n_cand; base += QSA_BUILD_THREADS) {
        const int i = base + tid;
        int32_t cell = -1;
        if (i < n_cand) {
            const int     pi = i / kpool;
            const int32_t p  = s_pools[pi];
            if (p != INT32_MAX && (pi == 0 || p != s_pools[pi - 1])) {
                const int     j = i - pi * kpool;
                int32_t c;
                if (kvc_page == nullptr) {
                    c = pool_idxs[(int64_t) p * spi1 + j];
                } else if ((int64_t) p * kpool >= kvc_info[1]) {
                    // still in the ring: the newest ranks
                    c = kvc_info[0] * kvc_ring + (int32_t) (((int64_t) p * kpool + j) % kvc_ring);
                } else {
                    const int32_t sl = kvc_page[(int64_t) kvc_info[0] * kvc_blk + p];
                    // no slot (the call picked more blocks than the cache holds): its rows straight from RAM
                    const int32_t r  = sl >= 0 ? -1 : kvc_ram_page[p];
                    c = sl >= 0 ? kvc_base + sl * kpool + j : r >= 0 ? kvc_split + r * kpool + j : -1;
                }
                if (c >= 0 && c < n_kv) {
                    cell = c;
                }
            }
        }
        const uint32_t kept = (uint32_t) __ballot_sync((uint64_t) 0xffffffff, (int) (cell >= 0));   // (HIP wants a 64-bit mask)
        if (lane == 0) {
            s_warp[warp] = __popc(kept);
        }
        __syncthreads();
        int pos = s_out_n + __popc(kept & ((1u << lane) - 1u));
        for (int w = 0; w < warp; ++w) {
            pos += s_warp[w];
        }
        if (cell >= 0 && pos < n_sel) {
            out_row[pos] = cell;
        }
        __syncthreads();
        if (tid == 0) {
            int n = s_out_n;
            for (int w = 0; w < QSA_BUILD_THREADS / 32; ++w) {
                n += s_warp[w];
            }
            s_out_n = min(n, n_sel);
        }
        __syncthreads();
    }

    // the tail cells (a few), each unless the row has it already
    for (int c = 0; c < n_tail; ++c) {
        const int32_t cell  = tail_idxs[(int64_t) tok * sti1 + c];
        const int     out_n = s_out_n;
        bool skip = cell < 0 || cell >= n_kv || out_n >= n_sel;
        for (int k = tid; !skip && k < out_n; k += QSA_BUILD_THREADS) {
            skip = out_row[k] == cell;
        }
        skip = __syncthreads_or(skip);
        if (!skip && tid == 0) {
            out_row[out_n] = cell;
            s_out_n        = out_n + 1;
        }
        __syncthreads();
    }

    for (int i = s_out_n + tid; i < n_sel; i += QSA_BUILD_THREADS) {
        out_row[i] = -1;
    }
}

// The card's cache of a layer's K / V (llama_memory_hybrid_idx::get_kvc): resolve makes every block the tokens picked
// resident before the cells are built - a hit takes this call's stamp and its reference bit, a missing block is claimed
// once (page -1 or a stale slot -> -2), the last block of the grid gives each miss a victim (a clock sweep from the hand:
// never a slot this call uses; a referenced one loses its bit as the hand passes and goes on the next pass) and points the
// table at it; the copy kernel then fills the slots from RAM, which the device reads directly. A slot holds its block for
// the generation it was filled in: an edit raises the generation, and older slots count as empty. (After Basalt's
// kv_stream.cu, MIT.)
#define QSA_KVC_RT 1024

// the card's waits on the host's reader (the KV on the SSD): a clock in ns for the timeout and the wait counter, a short sleep
// between looks, a load that never comes from a cached line (the host writes that memory). AMD and NVIDIA cards before Volta
// get their own versions
static __device__ __forceinline__ uint64_t qsa_now_ns() {
#if defined(GGML_USE_HIP)
    return (uint64_t) wall_clock64() * 10;   // shortcut: the 100 MHz constant clock of current AMD GPUs; only a timeout and a log counter use it
#elif defined(GGML_USE_MUSA)
    return (uint64_t) clock64();             // shortcut: cycles, not ns (MUSA has no %globaltimer); only a timeout and a log counter use it
#else
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
#endif
}

static __device__ __forceinline__ void qsa_short_sleep() {
#if defined(GGML_USE_HIP)
    __builtin_amdgcn_s_sleep(2);
#elif __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
    __nanosleep(128);
#endif
}

template <typename T> static __device__ __forceinline__ T qsa_load_cv(const T * p) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    return *(const volatile T *) p;
#else
    return __ldcv(p);
#endif
}

// a load from the device's shared cache, past this multiprocessor's own (other blocks of the call write those words)
template <typename T> static __device__ __forceinline__ T qsa_load_cg(const T * p) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    return *(const volatile T *) p;
#else
    return __ldcg(p);
#endif
}

static __device__ __forceinline__ uint4 qsa_load_cv(const uint4 * p) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    const volatile unsigned int * q = (const volatile unsigned int *) p;
    return make_uint4(q[0], q[1], q[2], q[3]);
#else
    return __ldcv(p);
#endif
}

struct qsa_kvc_state {
    int32_t * ctl;   // 0 epoch, 1 hand, 2 placed, 3 overflow, 4-5 misses, 6-7 lookups, 8-9 calls (u64), 10 misses now,
                     // 11 picks found nowhere (a bug), 12 arrived, 13 free RAM slots, 14 checked rows that differ, 15 card scan hand
    int32_t * page;          // block -> card slot (-1, -2 claimed)
    int32_t * slot_block;    // card slot -> block (-1)
    int32_t * slot_stamp;
    int32_t * slot_ref;
    int32_t * ram_page;      // block -> RAM slot (-1)
    int32_t * ram_block;     // RAM slot -> block (-1)
    int32_t * ram_free;      // the free RAM slots (a stack, its height in ctl[13])
    int32_t * miss_block;
    int32_t * miss_slot;
    int32_t * miss_ram;      // the miss's RAM slot, which its card slot's evicted block takes
    int32_t * miss_victim;   // that evicted block (-1: the card slot was empty)
    int32_t * pre;           // the KV on the SSD: the read-ahead lists' copy on the card ([0..1] lengths, < 0 = none; then list
                             // s's (block, RAM slot) pairs at 2 + 2 * QSA_KVC_PRE_CAP * s): what the list step gives back reads here
    // the KV on the SSD (null: off): a layer's mailbox in page-locked RAM the host's reader watches - [0] the lookup's sequence
    // number, [1] its list's length, [2] the sequence the reader has finished, [3] error, [4] blocks to read, then per list entry
    // (block, RAM slot), block -1 = nothing to read. A block in neither the card nor RAM is on the SSD only; a card victim is
    // dropped (it is on the SSD), not moved to RAM, and RAM slots only carry blocks on their way in. Two read-ahead lists (the
    // guesses two and one layer early): list s's [5 + 3s] sequence number, [6 + 3s] the one the reader finished, [7 + 3s] length,
    // its entries after the misses' (QSA_KVC_PRE_CAP each)
    int32_t * mail;
    int32_t * arr;   // per RAM slot (after the lists): 0 = a read into it is under way, 1 = its data is there
    int32_t   n_slots, n_blk, n_ram_slots, n_miss;
};
#define QSA_KVC_MAIL_HDR 16   // ([12] picks the card waited for, [13] its wait in us: counters for the log)
#define QSA_KVC_PRE_CAP  1024   // (LLAMA_KVC_PRE_CAP)

// the layout of llama_kvc_layout (src/llama-memory-hybrid-idx.h): op_params [3] card slots, [4] blocks, [5] RAM slots
static qsa_kvc_state qsa_kvc_state_of(const ggml_tensor * state, const ggml_tensor * op) {
    qsa_kvc_state m;
    m.n_slots     = ggml_get_op_params_i32(op, 3);
    m.n_blk       = ggml_get_op_params_i32(op, 4);
    m.n_ram_slots = ggml_get_op_params_i32(op, 5);
    m.n_miss      = min(m.n_slots, 4096);   // (LLAMA_KVC_MISS_CAP)
    int32_t * b = (int32_t *) state->data;
    m.ctl         = b;
    m.page        = b + 16;
    m.slot_block  = m.page       + m.n_blk;
    m.slot_stamp  = m.slot_block + m.n_slots;
    m.slot_ref    = m.slot_stamp + m.n_slots;
    m.ram_page    = m.slot_ref   + m.n_slots;
    m.ram_block   = m.ram_page   + m.n_blk;
    m.ram_free    = m.ram_block  + m.n_ram_slots;
    m.miss_block  = m.ram_free   + m.n_ram_slots;
    m.miss_slot   = m.miss_block + m.n_miss;
    m.miss_ram    = m.miss_slot  + m.n_miss;
    m.miss_victim = m.miss_ram   + m.n_miss;
    m.pre         = m.miss_victim + m.n_miss;
    memcpy(&m.mail, &op->op_params[13], sizeof(m.mail));   // (op params 13-14)
    m.arr = m.mail ? m.mail + QSA_KVC_MAIL_HDR + 2 * m.n_miss + 4 * QSA_KVC_PRE_CAP : nullptr;
    return m;
}

// block-wide exclusive prefix sum of one int per thread (QSA_KVC_RT threads); total = the block's sum
static __device__ int qsa_kvc_scan(int v, int * warp_sums, int & total) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    int x = v;
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o, 32);
        if (lane >= o) {
            x += y;
        }
    }
    if (lane == 31) {
        warp_sums[w] = x;
    }
    __syncthreads();
    if (w == 0) {
        int t = warp_sums[lane];
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, t, o, 32);
            if (lane >= o) {
                t += y;
            }
        }
        warp_sums[lane] = t;
    }
    __syncthreads();
    total = warp_sums[31];
    const int excl = x - v + (w > 0 ? warp_sums[w - 1] : 0);
    __syncthreads();
    return excl;
}

// grid (chunks of the picks, tokens). Every picked block before the ring is in a card slot or a RAM slot: a hit takes this
// call's stamp and its reference bit; a block in RAM is claimed once (page -1 -> -2). The last block of the grid gives each
// claimed block a card slot (a clock sweep from the hand: never a slot this call uses; a referenced one loses its bit as the
// hand passes and goes on the next pass) and writes the swap: the block takes the card slot, the block it evicts takes its RAM
// slot (an empty card slot: the RAM slot is freed). The copies follow in three launches (qsa_kvc_swap_*)
static __global__ void __launch_bounds__(QSA_KVC_RT) qsa_kvc_resolve_kernel(
        qsa_kvc_state m, const int32_t * __restrict__ top_k, const float * __restrict__ score, const int32_t * __restrict__ info,
        int32_t n_top_pool, int32_t n_pool, int32_t kpool, int64_t stk1, int64_t ssc1) {
    __shared__ int s_lookups, s_cut, s_last;
    __shared__ int warp_sums[32];
    const int ring_lo = info[1];
    const int epoch = m.ctl[0] + 1;   // only the last block moves it
    const int tok = blockIdx.y;
    if (threadIdx.x == 0) {
        s_lookups = 0;
    }
    __syncthreads();
    int lookups = 0;
    for (int i = blockIdx.x * QSA_KVC_RT + threadIdx.x; i < n_top_pool; i += gridDim.x * QSA_KVC_RT) {
        const int32_t b = top_k[(int64_t) tok * stk1 + i];
        if (b < 0 || b >= n_pool || !(score[(int64_t) tok * ssc1 + b] > -INFINITY) || (int64_t) b * kpool >= ring_lo) {
            continue;
        }
        ++lookups;
        const int32_t sl = m.page[b];
        if (sl >= 0 && m.slot_block[sl] == b) {
            m.slot_stamp[sl] = epoch;
            m.slot_ref[sl]   = 1;
        } else if (m.ram_page[b] < 0) {
            if (m.mail) {   // on the SSD only: claimed once (-3), it joins the list with the misses
                if (m.ram_page[b] == -1 && atomicCAS(&m.ram_page[b], -1, -3) == -1) {
                    const int idx = atomicAdd(&m.ctl[10], 1);
                    if (idx < m.n_miss) {
                        m.miss_block[idx] = b;
                    } else {
                        m.ram_page[b] = -1;
                        atomicAdd(&m.ctl[11], 1);   // more than the list holds (never: the list holds a step's picks)
                    }
                }
            } else if (sl != -2) {
                atomicAdd(&m.ctl[11], 1);   // in neither place: never with a complete history (counted, the cells drop it)
            }
        } else if (sl == -1 && atomicCAS(&m.page[b], -1, -2) == -1) {
            const int idx = atomicAdd(&m.ctl[10], 1);
            if (idx < m.n_miss) {
                m.miss_block[idx] = b;
            } else {
                m.page[b] = -1;   // more misses than the scratch: read from RAM where it is
            }
        }
    }
    if (lookups > 0) {
        atomicAdd(&s_lookups, lookups);
    }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        if (s_lookups > 0) {
            atomicAdd((unsigned long long *) (m.ctl + 6), (unsigned long long) s_lookups);
        }
        s_last = atomicAdd(&m.ctl[12], 1) == (int) (gridDim.x * gridDim.y) - 1;
    }
    __syncthreads();
    if (!s_last) {
        return;
    }
    __threadfence();
    const int n = m.n_slots, width = min(n, QSA_KVC_RT);
    const int raw_need = qsa_load_cg(&m.ctl[10]);
    const int need = min(raw_need, m.n_miss);
    int hand = m.ctl[1], got = 0;
    for (int scanned = 0; got < need && scanned < 3 * n; scanned += width) {
        const int  j    = (int) (((int64_t) hand + threadIdx.x) % n);
        const bool in   = (int) threadIdx.x < width;
        const bool mine = in && qsa_load_cg(&m.slot_stamp[j]) == epoch;
        const bool cand = in && !mine && (m.slot_block[j] < 0 || qsa_load_cg(&m.slot_ref[j]) == 0);
        int total = 0;
        const int rank = qsa_kvc_scan(cand ? 1 : 0, warp_sums, total);
        const int want = need - got;
        if (threadIdx.x == 0) {
            s_cut = width;
        }
        __syncthreads();
        if (cand && rank == want - 1) {
            s_cut = threadIdx.x + 1;   // the hand stops just past the last slot taken
        }
        __syncthreads();
        const int cut = s_cut;
        if (cand && rank < want) {
            m.miss_slot[got + rank] = j;
            m.slot_stamp[j] = epoch;   // a sweep that wraps around must not take it twice
        } else if (in && (int) threadIdx.x < cut && !mine) {
            m.slot_ref[j] = 0;
        }
        got += min(total, want);
        hand = (int) (((int64_t) hand + cut) % n);
        __syncthreads();
    }
    const int placed = min(got, need);
    __shared__ int s_fetch;
    if (threadIdx.x == 0) {
        s_fetch = 0;
    }
    __syncthreads();
    for (int k = threadIdx.x; k < need && m.mail; k += QSA_KVC_RT) {
        const int32_t b = qsa_load_cg(&m.miss_block[k]);
        {   // a block on the SSD only takes a RAM slot for its way in; the reader fills it (the wait follows)
            int32_t rb = -1, rr = -1;
            if (qsa_load_cg(&m.ram_page[b]) == -3) {
                const int top = atomicSub(&m.ctl[13], 1) - 1;
                if (top >= 0) {
                    rr = m.ram_free[top];
                    m.ram_page[b]  = rr;
                    m.ram_block[rr] = b;
                    ((volatile int32_t *) m.arr)[rr] = 0;
                    rb = b;
                    atomicAdd(&s_fetch, 1);
                } else {
                    atomicAdd(&m.ctl[13], 1);
                    m.ram_page[b] = -1;
                    atomicAdd(&m.ctl[11], 1);   // no RAM slot left (never: they outnumber a step's list)
                }
            }
            m.mail[QSA_KVC_MAIL_HDR + 2*k]     = rb;
            m.mail[QSA_KVC_MAIL_HDR + 2*k + 1] = rr;
        }
    }
    __syncthreads();   // (every RAM slot taken before any is given back below)
    for (int k = threadIdx.x; k < need; k += QSA_KVC_RT) {
        const int32_t b = qsa_load_cg(&m.miss_block[k]);
        if (k >= placed) {
            m.page[b] = -1;   // (never with enough card slots for the call's picks: read from RAM where it is)
            m.miss_ram[k] = m.ram_page[b];   // (the KV on the SSD: the wait covers its RAM slot too)
            if (m.mail && m.ram_page[b] < 0) {
                atomicAdd(&m.ctl[11], 1);
            }
            continue;
        }
        const int32_t sl  = m.miss_slot[k];
        const int32_t r   = m.ram_page[b];
        const int32_t old = m.slot_block[sl];
        m.miss_ram[k] = r;
        if (m.mail && old >= 0 && m.page[old] == sl) {
            m.page[old] = -1;   // the evicted block is on the SSD: dropped
        }
        if (!m.mail && old >= 0 && m.page[old] == sl) {
            m.miss_victim[k] = old;   // the evicted block takes the miss's RAM slot
            m.page[old]      = -1;
            m.ram_page[old]  = r;
            m.ram_block[r]   = old;
        } else {
            m.miss_victim[k] = -1;    // an empty card slot: the RAM slot is free now
            m.ram_block[r]   = -1;
            m.ram_free[atomicAdd(&m.ctl[13], 1)] = r;
        }
        m.ram_page[b]    = -1;
        m.slot_block[sl] = b;
        m.slot_stamp[sl] = epoch;
        m.slot_ref[sl]   = 1;
        m.page[b]        = sl;
    }
    __syncthreads();
    __syncthreads();
    if (threadIdx.x == 0 && m.mail) {   // the list for the reader: its length, then the sequence number last
        volatile int32_t * vm = m.mail;
        vm[1] = need;      // (the wait and the layer's end go through the step's picks)
        vm[4] = s_fetch;
        if (s_fetch > 0) {   // (posted only with a block to read: nothing else for the reader to do)
            __threadfence_system();
            vm[0] = vm[0] + 1;
            __threadfence_system();
        }
    }
    if (threadIdx.x == 0) {
        m.ctl[0] = epoch;
        m.ctl[1] = hand;
        m.ctl[2] = placed;
        if (placed < raw_need) {
            m.ctl[3] = 1;
        }
        unsigned long long * c = (unsigned long long *) (m.ctl + 4);
        c[0] += (unsigned long long) placed;
        c[2] += 1ull;
        m.ctl[10] = 0;
        m.ctl[12] = 0;
    }
}

// the KV on the SSD: the card waits until the reader has filled the RAM slots this lookup reads (its picks found in RAM: read
// ahead, or listed now as found nowhere) - not the rest of the read-ahead. A read that never comes ends the run (a trap: never
// a wrong answer)
static __global__ void qsa_kvc_wait_kernel(qsa_kvc_state m) {
    volatile int32_t * vm  = m.mail;
    volatile int32_t * arr = m.arr;
    const int need = min(vm[1], m.n_miss);
    __shared__ int s_waited;
    if (threadIdx.x == 0) {
        s_waited = 0;
    }
    __syncthreads();
    const unsigned long long t0 = qsa_now_ns();
    for (int k = threadIdx.x; k < need; k += blockDim.x) {
        const int32_t r = m.miss_ram[k];
        if (r < 0) {
            continue;
        }
        if (arr[r] == 0) {
            atomicAdd(&s_waited, 1);
        }
        while (arr[r] == 0) {
            qsa_short_sleep();
            const unsigned long long t = qsa_now_ns();
            if (t - t0 > 10000000000ull) {   // 10 s
                vm[3] = 1;
                __trap();
            }
        }
    }
    __syncthreads();
    if (threadIdx.x == 0 && s_waited > 0) {
        const unsigned long long t = qsa_now_ns();
        vm[12] = vm[12] + s_waited;
        vm[13] = vm[13] + (int32_t) ((t - t0) / 1000);
    }
    __threadfence_system();
}

// RAM slots that no card slot took given back (the blocks are on the SSD): RAM only carries. s 0 / 1: read-ahead list s, which
// the reader is done with (so a slot is never given back under a read), from its copy on the card; 2: the lookup's picks at its
// layer's end (their reads are done: the wait covered every pick), from the lookup's own arrays. Only the lookup's length is read
// from the mailbox (host memory)
static __device__ void qsa_kvc_release(qsa_kvc_state m, int s) {
    volatile int32_t * vm = m.mail;
    const int n = s < 2 ? max(0, min(m.pre[s], QSA_KVC_PRE_CAP)) : min(vm[1], m.n_miss);
    const int32_t * e = m.pre + 2 + 2 * QSA_KVC_PRE_CAP * s;
    for (int j = threadIdx.x; j < n; j += blockDim.x) {
        const int32_t b = s < 2 ? e[2*j] : m.miss_block[j];
        if (b < 0) {
            continue;
        }
        const int32_t r = s < 2 ? e[2*j + 1] : m.ram_page[b];
        if (r >= 0 && m.ram_page[b] == r && m.page[b] < 0) {
            m.ram_page[b]  = -1;
            m.ram_block[r] = -1;
            m.ram_free[atomicAdd(&m.ctl[13], 1)] = r;
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        if (s < 2) {
            m.pre[s] = 0;
        } else {
            vm[1] = 0;
        }
    }
    __syncthreads();
}

// one block's kpool rows of K, then V: n16 16-byte words each (byte copies when a block is not a whole number of words)
static __device__ __forceinline__ void qsa_kvc_copy_rows(char * dst, const char * src, int64_t len) {
    if (len % 16 == 0 && ((uintptr_t) dst | (uintptr_t) src) % 16 == 0) {
        for (int64_t i = threadIdx.x; i < len / 16; i += blockDim.x) {
            ((uint4 *) dst)[i] = ((const uint4 *) src)[i];
        }
    } else {
        for (int64_t i = threadIdx.x; i < len; i += blockDim.x) {
            dst[i] = src[i];
        }
    }
}

// the same from RAM the host's reader may have written since the card last read it: read through, never from a cached line
static __device__ __forceinline__ void qsa_kvc_copy_rows_cv(char * dst, const char * src, int64_t len) {
    if (len % 16 == 0 && ((uintptr_t) dst | (uintptr_t) src) % 16 == 0) {
        for (int64_t i = threadIdx.x; i < len / 16; i += blockDim.x) {
            ((uint4 *) dst)[i] = qsa_load_cv((const uint4 *) src + i);
        }
    } else {
        for (int64_t i = threadIdx.x; i < len; i += blockDim.x) {
            dst[i] = qsa_load_cv(src + i);
        }
    }
}

// the swaps of a call, one per block of threads: the evicted block from its card slot into shared memory, the miss from its
// RAM slot into that card slot, then the evicted block from shared memory into the miss's RAM slot (the barriers order a
// slot's read before its write). kb / vb: a block's K / V bytes
static __global__ void qsa_kvc_swap_kernel(qsa_kvc_state m, char * __restrict__ ram_k, char * __restrict__ ram_v,
        char * __restrict__ pool_k, char * __restrict__ pool_v, int64_t kb, int64_t vb, int32_t base_row, int64_t k_row, int64_t v_row) {
    extern __shared__ uint4 qsa_kvc_held[];
    char * held_k = (char *) qsa_kvc_held;
    char * held_v = held_k + kb;
    const int placed = m.ctl[2];
    for (int k = blockIdx.x; k < placed; k += gridDim.x) {
        const int64_t sl = m.miss_slot[k], r = m.miss_ram[k];
        const bool    victim = m.miss_victim[k] >= 0;
        char * card_k = pool_k + base_row * k_row + sl * kb;
        char * card_v = pool_v + base_row * v_row + sl * vb;
        if (victim) {
            qsa_kvc_copy_rows(held_k, card_k, kb);
            qsa_kvc_copy_rows(held_v, card_v, vb);
        }
        __syncthreads();
        qsa_kvc_copy_rows_cv(card_k, ram_k + r * kb, kb);
        qsa_kvc_copy_rows_cv(card_v, ram_v + r * vb, vb);
        __syncthreads();
        if (victim) {
            qsa_kvc_copy_rows(ram_k + r * kb, held_k, kb);
            qsa_kvc_copy_rows(ram_v + r * vb, held_v, vb);
        }
        __syncthreads();
    }
}

// test (MOE_STREAM_TEST_KVC_CHECK): every live pick's rows (ring, card slot or RAM slot) against the attention cache's own
// cells; the rows that differ are counted in control word 14
static __global__ void qsa_kvc_check_kernel(
        qsa_kvc_state m, const int32_t * __restrict__ top_k, const float * __restrict__ score, const int32_t * __restrict__ pool_idxs,
        const int32_t * __restrict__ info, const char * __restrict__ pool_k, const char * __restrict__ pool_v,
        const char * __restrict__ full_k, const char * __restrict__ full_v, int64_t k_row, int64_t v_row,
        int32_t n_top_pool, int32_t n_pool, int32_t kpool, int32_t ring, int32_t base, int64_t stk1, int64_t ssc1, int64_t spi1,
        const char * __restrict__ ram_k, const char * __restrict__ ram_v) {
    const int tok = blockIdx.x;
    for (int i = threadIdx.x; i < n_top_pool * kpool; i += blockDim.x) {
        const int     pi = i / kpool, j = i % kpool;
        const int32_t b  = top_k[(int64_t) tok * stk1 + pi];
        if (b < 0 || b >= n_pool || !(score[(int64_t) tok * ssc1 + b] > -INFINITY)) {
            continue;
        }
        const char * rk = nullptr;
        const char * rv = nullptr;
        if ((int64_t) b * kpool >= info[1]) {
            const int64_t row = ((int64_t) b * kpool + j) % ring;
            rk = pool_k + row * k_row;
            rv = pool_v + row * v_row;
        } else if (m.page[b] >= 0 && m.slot_block[m.page[b]] == b) {
            const int64_t row = base + (int64_t) m.page[b] * kpool + j;
            rk = pool_k + row * k_row;
            rv = pool_v + row * v_row;
        } else if (m.ram_page[b] >= 0) {
            const int64_t row = (int64_t) m.ram_page[b] * kpool + j;
            rk = ram_k + row * k_row;
            rv = ram_v + row * v_row;
        }
        const int64_t cell = pool_idxs[(int64_t) b * spi1 + j];
        bool same = rk != nullptr;
        for (int64_t x = 0; same && x < k_row; ++x) {
            same = rk[x] == full_k[cell * k_row + x];
        }
        for (int64_t x = 0; same && x < v_row; ++x) {
            same = rv[x] == full_v[cell * v_row + x];
        }
        if (!same) {
            if (atomicAdd(&m.ctl[14], 1) < 4) {
                const int32_t c = m.page[b], r = m.ram_page[b];
                printf("kvc pick check: block %d row %d differs (%s); card slot %d (holds %d), RAM slot %d (holds %d), ranks done %d\n",
                        b, j, rk ? "rows" : "found nowhere", c, c >= 0 ? m.slot_block[c] : -9, r, r >= 0 ? m.ram_block[r] : -9, info[1]);
            }
        }
    }
}

// a layer-by-layer call's image of one layer: ranks [0, info[3]) - the complete blocks from their card or RAM slots, the
// incomplete block's ranks from the ring - at the layer's first ubatch; the call's own rows are written by its ubatches
static __global__ void qsa_kvc_stage_kernel(qsa_kvc_state m, const int32_t * __restrict__ info, const char * __restrict__ ram_k,
        const char * __restrict__ ram_v, const char * __restrict__ pool_k, const char * __restrict__ pool_v, char * __restrict__ stage_k,
        char * __restrict__ stage_v, int64_t k_row, int64_t v_row, int32_t kpool, int32_t ring, int32_t base, int32_t * __restrict__ have) {
    const int64_t n = info[3];
    const int64_t n_blk_done = n / kpool;
    // (the KV on the SSD: which blocks the image holds - the card's now; the rest is read when picked. A call from rank 0 has none
    // before it, and says so: the marks still hold the count of the call before)
    if (have && (n > 0 || info[4] == 0)) {
        for (int64_t b = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; b < n_blk_done; b += (int64_t) gridDim.x * blockDim.x) {
            const int32_t c = m.page[b];
            have[b] = c >= 0 && m.slot_block[c] == b ? 1 : 0;
        }
        if (blockIdx.x == 0 && threadIdx.x == 0) {
            have[m.n_blk] = (int32_t) n_blk_done;   // (the blocks complete before the call; later ones are written by it)
        }
    }
    for (int a = 0; a < 2; ++a) {
        const int64_t row = a == 0 ? k_row : v_row;
        const char *  ram = a == 0 ? ram_k : ram_v;
        const char *  pool = a == 0 ? pool_k : pool_v;
        char *        dst = a == 0 ? stage_k : stage_v;
        const int64_t w = row % 16 == 0 ? row / 16 : 0;   // 16-byte words per row (0: bytes)
        const int64_t per = w > 0 ? w : row;
        for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n * per; i += (int64_t) gridDim.x * blockDim.x) {
            const int64_t rk = i / per, x = i % per, b = rk / kpool, j = rk % kpool;
            const char * src;
            if (b < n_blk_done) {
                const int32_t c = m.page[b], r = m.ram_page[b];
                if (c >= 0 && m.slot_block[c] == b) {
                    src = pool + (base + (int64_t) c * kpool + j) * row;
                } else if (r >= 0 && !m.mail) {   // (the KV on the SSD: RAM slots carry reads in flight; the host filled it)
                    src = ram + ((int64_t) r * kpool + j) * row;
                } else {
                    if (!m.mail && x == 0 && j == 0 && a == 0) {
                        atomicAdd(&m.ctl[11], 1);   // a complete block in neither place (never): counted, not read
                    }
                    continue;   // (the KV on the SSD: the host filled it before the step)
                }
            } else {
                src = pool + (rk % ring) * row;
            }
            if (w > 0) {
                ((uint4 *) (dst + rk * row))[x] = ((const uint4 *) src)[x];
            } else {
                dst[rk * row + x] = src[x];
            }
        }
    }
}

// test (MOE_STREAM_TEST_KVC_CHECK): a layer image's complete blocks (ranks below the ubatch's end) against the attention
// cache's cells of the block table; the rows that differ are counted in the cache state's control word 14
static __global__ void qsa_kvc_stage_check_kernel(const int32_t * __restrict__ info, const int32_t * __restrict__ tab, int64_t stab,
        int64_t n_tab, const char * __restrict__ stage_k, const char * __restrict__ stage_v, const char * __restrict__ full_k,
        const char * __restrict__ full_v, int64_t k_row, int64_t v_row, int32_t kpool, int32_t ring, int32_t * __restrict__ ctl,
        const int32_t * __restrict__ have, int32_t hv_n) {
    const int64_t r_end = (int64_t) info[1] + ring;
    const int64_t n_blk = min(n_tab, r_end / kpool);
    const int32_t hv_done = have ? have[hv_n] : 0;   // (the KV on the SSD: an older block the image does not hold is never read)
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n_blk * kpool; i += (int64_t) gridDim.x * blockDim.x) {
        const int64_t b = i / kpool, j = i % kpool;
        if (have && b < hv_done && have[b] == 0) {
            continue;
        }
        const int64_t cell = tab[b * stab + j];
        bool same = true;
        for (int64_t x = 0; same && x < k_row; ++x) {
            same = stage_k[i * k_row + x] == full_k[cell * k_row + x];
        }
        for (int64_t x = 0; same && x < v_row; ++x) {
            same = stage_v[i * v_row + x] == full_v[cell * v_row + x];
        }
        if (!same) {
            if (atomicAdd(&ctl[14], 1) < 4) {
                printf("kvc stage check: block %lld (rank %lld) differs; mark %d, blocks before the call %d, ranks [.., %lld)\n",
                        (long long) b, (long long) i, have ? have[b] : -9, hv_done, (long long) r_end);
            }
        }
    }
}

void ggml_cuda_kvc_stage_check(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * tab = dst->src[2], * state = dst->src[4], * info = dst->src[5], * sk = dst->src[8], * sv = dst->src[9];
    const int64_t * full = (const int64_t *) &dst->op_params[8];
    qsa_kvc_stage_check_kernel<<<4 * ggml_cuda_info().devices[ctx.device].nsm, 256, 0, ctx.stream()>>>((const int32_t *) info->data,
        (const int32_t *) tab->data, (int64_t) (tab->nb[1] / sizeof(int32_t)), tab->ne[1], (const char *) sk->data, (const char *) sv->data,
        (const char *) full[0], (const char *) full[1], (int64_t) sk->nb[1], (int64_t) sv->nb[1], (int32_t) tab->ne[0],
        ggml_get_op_params_i32(dst, 2), (int32_t *) state->data, dst->src[3] ? (const int32_t *) dst->src[3]->data : nullptr,
        ggml_get_op_params_i32(dst, 4));   // (src 3: the image's marks with the KV on the SSD; op param 4: the blocks)
    CUDA_CHECK(cudaGetLastError());
}

// the blocks a ubatch completed (ranks [info[4], info[5]) were written: blocks [info[4] / kpool, info[5] / kpool)) get a home:
// a free RAM slot, else (RAM full: the card holds the rest of the context) a free card slot; their rows from the ring. One block
// of threads
static __global__ void __launch_bounds__(QSA_KVC_RT) qsa_kvc_home_kernel(qsa_kvc_state m, const int32_t * __restrict__ info,
        char * __restrict__ ram_k, char * __restrict__ ram_v, char * __restrict__ pool_k, char * __restrict__ pool_v, int64_t k_row,
        int64_t v_row, int32_t kpool, int32_t ring, int32_t base, int32_t * __restrict__ where, int32_t ssd) {
    __shared__ int s_free;
    const int32_t b0 = info[4] / kpool, b1 = info[5] / kpool;
    const int     nb = b1 - b0;
    if (ssd == 1 && m.mail) {
        qsa_kvc_release(m, 2);   // (every reply step: the lookup's RAM slots no card slot took)
    }
    if (nb <= 0) {
        return;
    }
    // the KV on the SSD: a new block goes onto the card - a clock sweep by the whole block of threads (a free slot or one
    // whose reference bit is clear is taken; a referenced one loses its bit as the hand passes, as the lookup's sweep); the
    // block it evicts is on the SSD. A prompt's blocks are copied to the drive from its layer image (a card slot may be taken
    // again by a later ubatch before the copy)
    if (ssd != 0) {
        __shared__ int warp_sums[32];
        __shared__ int s_cut, s_hand;
        const int n = m.n_slots, width = min(n, QSA_KVC_RT);
        if (threadIdx.x == 0) {
            s_hand = m.ctl[15];
        }
        __syncthreads();
        for (int c0 = 0; c0 < nb; c0 += QSA_KVC_RT) {
            const int need = min(QSA_KVC_RT, nb - c0);
            int hand = s_hand, got = 0;
            for (int scanned = 0; got < need && scanned < 3 * n; scanned += width) {
                const int  j    = (int) (((int64_t) hand + threadIdx.x) % n);
                const bool in   = (int) threadIdx.x < width;
                const bool cand = in && (m.slot_block[j] < 0 || m.slot_ref[j] == 0);
                int total = 0;
                const int rank = qsa_kvc_scan(cand ? 1 : 0, warp_sums, total);
                const int want = need - got;
                if (threadIdx.x == 0) {
                    s_cut = width;
                }
                __syncthreads();
                if (cand && rank == want - 1) {
                    s_cut = threadIdx.x + 1;   // the hand stops just past the last slot taken
                }
                __syncthreads();
                const int cut = s_cut;
                if (cand && rank < want) {   // (taken at once: a sweep that wraps around must not take it twice)
                    const int32_t b = b0 + c0 + got + rank, old = m.slot_block[j];
                    if (old >= 0 && m.page[old] == j) {
                        m.page[old] = -1;
                    }
                    m.slot_block[j] = b;
                    m.slot_ref[j]   = 1;
                    m.slot_stamp[j] = -1;
                    m.page[b]       = j;
                    m.ram_page[b]   = -1;
                    if (where) {
                        where[b] = ssd == 2 ? INT32_MIN + 1 : j;
                    }
                } else if (in && (int) threadIdx.x < cut) {
                    m.slot_ref[j] = 0;
                }
                got += min(total, want);
                hand = (int) (((int64_t) hand + cut) % n);
                __syncthreads();
            }
            if (threadIdx.x == 0) {
                s_hand = hand;
            }
            __syncthreads();
        }
        if (threadIdx.x == 0) {
            m.ctl[15] = s_hand;
        }
    }
    if (ssd != 0) {
        __syncthreads();
    } else {
    if (threadIdx.x == 0) {
        s_free = m.ctl[13];
    }
    __syncthreads();
    const int n_ram = min(nb, s_free);
    for (int i = threadIdx.x; i < n_ram; i += blockDim.x) {
        const int32_t b = b0 + i, r = m.ram_free[s_free - 1 - i];
        m.ram_page[b]  = r;
        m.ram_block[r] = b;
        if (where) {
            where[b] = -1 - r;   // (host memory the KV store reads after the step: the slot a block got when it was made)
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        m.ctl[13] = s_free - n_ram;
        // the rest into free card slots (RAM holds only what the card does not: rare, one thread scans)
        int hand = m.ctl[15];
        for (int i = n_ram; i < nb; ++i) {
            int scanned = 0;
            while (scanned < m.n_slots && m.slot_block[hand] >= 0) {
                hand = (hand + 1) % m.n_slots;
                ++scanned;
            }
            if (scanned == m.n_slots) {
                atomicAdd(&m.ctl[11], 1);   // nowhere to put it (never: the card and RAM hold the whole context)
                break;
            }
            const int32_t b = b0 + i;
            m.slot_block[hand] = b;
            m.slot_ref[hand]   = 1;
            m.slot_stamp[hand] = -1;
            m.page[b]          = hand;
            if (where) {
                where[b] = hand;
            }
            hand = (hand + 1) % m.n_slots;
        }
        m.ctl[15] = hand;
    }
    }   // (ssd == 0)
    __syncthreads();
    // the rows: K and V of each block from the ring to its home
    for (int a = 0; a < 2; ++a) {
        const int64_t row = a == 0 ? k_row : v_row;
        const char *  ringp = a == 0 ? pool_k : pool_v;
        char *        ramp  = a == 0 ? ram_k : ram_v;
        char *        cardp = a == 0 ? pool_k : pool_v;
        for (int64_t i = threadIdx.x; i < (int64_t) nb * kpool * row; i += blockDim.x) {
            const int64_t rr = i / row, x = i % row;               // rr: the row among the blocks' rows
            const int32_t b = b0 + (int32_t) (rr / kpool), j = (int32_t) (rr % kpool);
            const int64_t rk = (int64_t) b * kpool + j;
            const char *  src = ringp + (rk % ring) * row;
            char * dst;
            if (m.ram_page[b] >= 0) {
                dst = ramp + ((int64_t) m.ram_page[b] * kpool + j) * row;
            } else if (m.page[b] >= 0) {
                dst = cardp + (base + (int64_t) m.page[b] * kpool + j) * row;
            } else {
                continue;
            }
            dst[x] = src[x];
        }
    }
}

// the read-ahead (one layer before the layer it is for): the guessed blocks on neither the card nor in RAM take a RAM slot and go
// on the layer's read-ahead list; the reader reads them while the card works on. The layer's lookup then finds them in RAM
// (its wait covers the ones not yet arrived) and gives back the slots of the ones it did not pick
static __global__ void __launch_bounds__(QSA_KVC_RT) qsa_kvc_prefetch_kernel(qsa_kvc_state m, const int32_t * __restrict__ top_k,
        const float * __restrict__ score, const int32_t * __restrict__ info, int32_t n_top, int32_t n_pool, int32_t kpool, int32_t s) {
    __shared__ int s_n;
    volatile int32_t * vm = m.mail;
    if (vm[6 + 3*s] != vm[5 + 3*s]) {
        return;   // the reader is still on this list from an earlier step: no new one now (the card never waits for the reader)
    }
    qsa_kvc_release(m, s);   // (this list's slots from the step before: their blocks not picked then stay in RAM until now)
    if (threadIdx.x == 0) {
        s_n = 0;
    }
    __syncthreads();
    const int ring_lo = info[1];
    int32_t * pre = m.mail + QSA_KVC_MAIL_HDR + 2 * m.n_miss + 2 * QSA_KVC_PRE_CAP * s;
    for (int i = threadIdx.x; i < n_top; i += QSA_KVC_RT) {
        const int32_t b = top_k[i];
        if (b < 0 || b >= n_pool || !(score[b] > -INFINITY) || (int64_t) b * kpool >= ring_lo) {
            continue;
        }
        const int32_t sl = m.page[b];
        if ((sl >= 0 && m.slot_block[sl] == b) || m.ram_page[b] != -1 || atomicCAS(&m.ram_page[b], -1, -3) != -1) {
            continue;
        }
        const int top = atomicSub(&m.ctl[13], 1) - 1;
        if (top < 0) {
            atomicAdd(&m.ctl[13], 1);
            m.ram_page[b] = -1;
            continue;
        }
        const int j = atomicAdd(&s_n, 1);
        const int32_t r = m.ram_free[top];
        if (j >= QSA_KVC_PRE_CAP) {   // (never: a guess is at most the picks' width)
            m.ram_page[b] = -1;
            m.ram_free[atomicAdd(&m.ctl[13], 1)] = r;
            continue;
        }
        m.ram_page[b]  = r;
        m.ram_block[r] = b;
        ((volatile int32_t *) m.arr)[r] = 0;
        pre[2*j]     = b;   // (the reader's copy, host memory: written, never read back)
        pre[2*j + 1] = r;
        int32_t * pd = m.pre + 2 + 2 * QSA_KVC_PRE_CAP * s;
        pd[2*j]      = b;
        pd[2*j + 1]  = r;
    }
    __syncthreads();
    if (threadIdx.x == 0 && s_n > 0) {   // (an empty list is not posted: nothing for the reader to do)
        m.pre[s]    = min(s_n, QSA_KVC_PRE_CAP);
        vm[7 + 3*s] = min(s_n, QSA_KVC_PRE_CAP);
        __threadfence_system();   // (the entries and the length before the sequence number)
        vm[5 + 3*s] = vm[5 + 3*s] + 1;
    }
}

void ggml_cuda_kvc_prefetch(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * top_k = dst->src[0], * score = dst->src[1], * state = dst->src[4], * info = dst->src[5];
    const qsa_kvc_state m = qsa_kvc_state_of(state, dst);
    if (!m.mail) {
        return;
    }
    qsa_kvc_prefetch_kernel<<<1, QSA_KVC_RT, 0, ctx.stream()>>>(m, (const int32_t *) top_k->data, (const float *) score->data,
        (const int32_t *) info->data, (int32_t) top_k->ne[0], (int32_t) score->ne[0], ggml_get_op_params_i32(dst, 7),
        ggml_get_op_params_i32(dst, 11));   // (op param 11: which read-ahead list - 0 two layers early, 1 one)
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_kvc_spill(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * state = dst->src[4], * info = dst->src[5], * ram_k = dst->src[6], * ram_v = dst->src[7];
    const ggml_tensor * pool_k = dst->src[8], * pool_v = dst->src[9];
    const qsa_kvc_state m = qsa_kvc_state_of(state, dst);
    int32_t * where = nullptr;   // (op params 8-9: the page-locked table of where each block was placed, or null)
    memcpy(&where, &dst->op_params[8], sizeof(where));
    qsa_kvc_home_kernel<<<1, QSA_KVC_RT, 0, ctx.stream()>>>(m, (const int32_t *) info->data, (char *) ram_k->data, (char *) ram_v->data,
        (char *) pool_k->data, (char *) pool_v->data, (int64_t) ram_k->nb[1], (int64_t) ram_v->nb[1], ggml_get_op_params_i32(dst, 7),
        ggml_get_op_params_i32(dst, 2), ggml_get_op_params_i32(dst, 6), where,
        m.mail ? ggml_get_op_params_i32(dst, 10) : 0);   // (op param 10: the KV on the SSD - 1 a reply step, 2 a prompt)
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_kvc_stage_fill(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * state = dst->src[4], * info = dst->src[5], * ram_k = dst->src[6], * ram_v = dst->src[7];
    const ggml_tensor * stage_k = dst->src[8], * stage_v = dst->src[9], * pool_k = dst->src[0], * pool_v = dst->src[1];
    const qsa_kvc_state m = qsa_kvc_state_of(state, dst);
    int32_t * have = dst->src[2] ? (int32_t *) dst->src[2]->data : nullptr;   // (the KV on the SSD: the image's marks)
    qsa_kvc_stage_kernel<<<4 * ggml_cuda_info().devices[ctx.device].nsm, 256, 0, ctx.stream()>>>(m, (const int32_t *) info->data,
        (const char *) ram_k->data, (const char *) ram_v->data, (const char *) pool_k->data, (const char *) pool_v->data,
        (char *) stage_k->data, (char *) stage_v->data, (int64_t) ram_k->nb[1], (int64_t) ram_v->nb[1],
        ggml_get_op_params_i32(dst, 7), ggml_get_op_params_i32(dst, 2), ggml_get_op_params_i32(dst, 6), have);
    CUDA_CHECK(cudaGetLastError());
}

// the KV on the SSD, a layer image of a prompt: the blocks this layer's tokens picked that the image does not hold (not on the
// card, not read yet this call) read from the drive - listed for the host's reader in rounds of at most the free RAM slots,
// waited for, copied from their RAM slots into the image's rows, the slots given back. One block of threads, after the pick,
// before the attention reads the image. A read that never comes ends the run (a trap: never a wrong answer)
static __global__ void __launch_bounds__(QSA_KVC_RT) qsa_kvc_image_fill_kernel(qsa_kvc_state m, const int32_t * __restrict__ top_k,
        const float * __restrict__ score, int32_t * __restrict__ have, const char * __restrict__ ram_k, const char * __restrict__ ram_v,
        char * __restrict__ stage_k, char * __restrict__ stage_v, int64_t k_row, int64_t v_row, int32_t kpool, int32_t n_top,
        int32_t nt, int32_t n_pool, int64_t stk1, int64_t ssc1) {
    __shared__ int s_n;
    volatile int32_t * vm  = m.mail;
    volatile int32_t * arr = m.arr;
    int32_t * ent = m.mail + QSA_KVC_MAIL_HDR;
    const int32_t nb_done = have[m.n_blk];
    for (;;) {
        if (threadIdx.x == 0) {
            s_n = 0;
        }
        __syncthreads();
        for (int i = threadIdx.x; i < n_top * nt; i += blockDim.x) {
            const int t = i / n_top, k = i % n_top;
            const int32_t b = top_k[(int64_t) t * stk1 + k];
            if (b < 0 || b >= n_pool || b >= nb_done || !(score[(int64_t) t * ssc1 + b] > -INFINITY) || have[b] != 0 ||
                    atomicCAS(&have[b], 0, 2) != 0) {
                continue;
            }
            const int j = atomicAdd(&s_n, 1);
            const int top = j < m.n_miss ? atomicSub(&m.ctl[13], 1) - 1 : -1;
            if (top < 0) {   // (the list full or no RAM slot left: the next round)
                if (j < m.n_miss) {
                    atomicAdd(&m.ctl[13], 1);
                    ent[2*j] = -1;
                    ent[2*j + 1] = -1;
                }
                have[b] = 0;
                continue;
            }
            const int32_t r = m.ram_free[top];
            arr[r] = 0;
            ent[2*j]     = b;
            ent[2*j + 1] = r;
            __threadfence_system();   // (this entry and its mark seen before the list is posted)
        }
        __syncthreads();
        const int n = min(s_n, m.n_miss);
        if (n == 0) {
            if (threadIdx.x == 0) {
                vm[1] = 0;   // (the lookup's length: a reply step gives back the RAM slots of the list it names)
            }
            break;
        }
        if (threadIdx.x == 0) {
            vm[1] = n;
            vm[4] = n;
            __threadfence_system();
            vm[0] = vm[0] + 1;
        }
        const unsigned long long t0 = qsa_now_ns();
        for (int j = threadIdx.x; j < n; j += blockDim.x) {
            const int32_t r = ent[2*j + 1];
            while (r >= 0 && arr[r] == 0) {
                qsa_short_sleep();
                const unsigned long long t = qsa_now_ns();
                if (t - t0 > 10000000000ull) {   // 10 s
                    vm[3] = 1;
                    __trap();
                }
            }
        }
        __threadfence_system();
        __syncthreads();
        for (int a = 0; a < 2; ++a) {   // the rows from the RAM slots into the image
            const int64_t row = a == 0 ? k_row : v_row;
            const char *  src = a == 0 ? ram_k : ram_v;
            char *        dst = a == 0 ? stage_k : stage_v;
            const int64_t per = (int64_t) kpool * row;
            for (int64_t x = threadIdx.x; x < (int64_t) n * per; x += blockDim.x) {
                const int j = (int) (x / per);
                const int32_t b = ent[2*j], r = ent[2*j + 1];
                if (b >= 0 && r >= 0) {
                    const int64_t o = x % per;
                    dst[(int64_t) b * per + o] = qsa_load_cv(src + (int64_t) r * per + o);
                }
            }
        }
        __syncthreads();
        for (int j = threadIdx.x; j < n; j += blockDim.x) {
            const int32_t b = ent[2*j], r = ent[2*j + 1];
            if (b >= 0 && r >= 0) {
                have[b] = 3;   // (held, read from the drive; 1: copied from the card)
                m.ram_free[atomicAdd(&m.ctl[13], 1)] = r;
            }
        }
        __syncthreads();
    }
}

void ggml_cuda_kvc_image_fill(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * top_k = dst->src[0], * score = dst->src[1], * have = dst->src[2], * state = dst->src[4];
    const ggml_tensor * ram_k = dst->src[6], * ram_v = dst->src[7], * stage_k = dst->src[8], * stage_v = dst->src[9];
    const qsa_kvc_state m = qsa_kvc_state_of(state, dst);
    if (!m.mail || !have) {
        return;
    }
    qsa_kvc_image_fill_kernel<<<1, QSA_KVC_RT, 0, ctx.stream()>>>(m, (const int32_t *) top_k->data, (const float *) score->data,
        (int32_t *) have->data, (const char *) ram_k->data, (const char *) ram_v->data, (char *) stage_k->data, (char *) stage_v->data,
        (int64_t) ram_k->nb[1], (int64_t) ram_v->nb[1], ggml_get_op_params_i32(dst, 7), (int32_t) top_k->ne[0], (int32_t) top_k->ne[1],
        (int32_t) score->ne[0], (int64_t) (top_k->nb[1] / sizeof(int32_t)), (int64_t) (score->nb[1] / sizeof(float)));
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_qsa_build_cells(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor *         top_k,
        const ggml_tensor *         score,
        const ggml_tensor *         pool_idxs,
        const ggml_tensor *         tail_idxs,
        int32_t                     n_kv,
        ggml_tensor *               dst_cells) {
    const int32_t n_top_pool = (int32_t) top_k->ne[0];
    const int32_t nt         = (int32_t) top_k->ne[1];
    const int32_t n_pool     = (int32_t) score->ne[0];
    const int32_t kpool      = (int32_t) pool_idxs->ne[0];
    const int32_t n_tail     = (int32_t) tail_idxs->ne[0];
    const int32_t n_sel      = (int32_t) dst_cells->ne[0];

    int32_t sort_n = 1;
    while (sort_n < n_top_pool) {
        sort_n <<= 1;
    }
    // (the graph takes this path only for n_top_pool <= QSA_BUILD_MAX_POOLS, see qwen4exp.cpp)
    GGML_ASSERT(sort_n <= QSA_BUILD_MAX_POOLS);

    // map mode (dst_cells->src[4] = the card cache's state): the picked blocks made resident, then the cells are pool rows
    // (op_params: [2] ring rows, [3] card slots, [4] blocks, [5] RAM slots, [6] the first card slot's row, [12] the pool's rows:
    // a cell from there on is a RAM row)
    const ggml_tensor * state = dst_cells->src[4];
    const ggml_tensor * info  = dst_cells->src[5];
    const int32_t kvc_ring  = state ? ggml_get_op_params_i32(dst_cells, 2) : 0;
    const int32_t kvc_blk   = state ? ggml_get_op_params_i32(dst_cells, 4) : 0;
    const int32_t kvc_base  = state ? ggml_get_op_params_i32(dst_cells, 6) : 0;
    qsa_kvc_state m = {};
    if (state) {
        const ggml_tensor * ram_k = dst_cells->src[6], * ram_v = dst_cells->src[7], * pool_k = dst_cells->src[8], * pool_v = dst_cells->src[9];
        m = qsa_kvc_state_of(state, dst_cells);
        const dim3 grid((n_top_pool + QSA_KVC_RT - 1) / QSA_KVC_RT, nt);
        qsa_kvc_resolve_kernel<<<grid, QSA_KVC_RT, 0, ctx.stream()>>>(m, (const int32_t *) top_k->data,
            (const float *) score->data, (const int32_t *) info->data, n_top_pool, n_pool, kpool,
            (int64_t)(top_k->nb[1] / sizeof(int32_t)), (int64_t)(score->nb[1] / sizeof(float)));
        CUDA_CHECK(cudaGetLastError());
        if (m.mail) {
            qsa_kvc_wait_kernel<<<1, QSA_KVC_RT, 0, ctx.stream()>>>(m);
            CUDA_CHECK(cudaGetLastError());
        }
        const int64_t kb = (int64_t) kpool * ram_k->nb[1], vb = (int64_t) kpool * ram_v->nb[1];
        GGML_ASSERT(kb + vb <= 48 * 1024 && kb % 16 == 0);   // (one block's K and V in shared memory)
        qsa_kvc_swap_kernel<<<96, 128, kb + vb, ctx.stream()>>>(m, (char *) ram_k->data, (char *) ram_v->data,
            (char *) pool_k->data, (char *) pool_v->data, kb, vb, kvc_base, (int64_t) ram_k->nb[1], (int64_t) ram_v->nb[1]);
        CUDA_CHECK(cudaGetLastError());
    }

    const int64_t * chk = state ? (const int64_t *) &dst_cells->op_params[8] : nullptr;
    if (state && chk[0] != 0) {
        const ggml_tensor * pool_k = dst_cells->src[8], * pool_v = dst_cells->src[9];
        qsa_kvc_check_kernel<<<nt, 128, 0, ctx.stream()>>>(m, (const int32_t *) top_k->data, (const float *) score->data,
            (const int32_t *) pool_idxs->data, (const int32_t *) info->data, (const char *) pool_k->data, (const char *) pool_v->data,
            (const char *) chk[0], (const char *) chk[1], (int64_t) pool_k->nb[1], (int64_t) pool_v->nb[1],
            n_top_pool, n_pool, kpool, kvc_ring, kvc_base,
            (int64_t)(top_k->nb[1] / sizeof(int32_t)), (int64_t)(score->nb[1] / sizeof(float)), (int64_t)(pool_idxs->nb[1] / sizeof(int32_t)),
            (const char *) dst_cells->src[6]->data, (const char *) dst_cells->src[7]->data);
        CUDA_CHECK(cudaGetLastError());
    }
    qsa_build_sorted_cells_kernel<<<nt, QSA_BUILD_THREADS, sort_n * sizeof(int32_t), ctx.stream()>>>(
        (const int32_t *) top_k->data,
        (const float *)   score->data,
        (const int32_t *) pool_idxs->data,
        (const int32_t *) tail_idxs->data,
        (int32_t *)       dst_cells->data,
        state ? m.page : nullptr,
        state ? (const int32_t *) info->data : nullptr,
        kvc_ring, kvc_base, kvc_blk, state ? ggml_get_op_params_i32(dst_cells, 12) : 0, state ? m.ram_page : nullptr,
        n_top_pool, n_pool, kpool, n_tail, n_sel, n_kv, sort_n,
        (int64_t)(top_k->nb[1]     / sizeof(int32_t)),
        (int64_t)(score->nb[1]     / sizeof(float)),
        (int64_t)(pool_idxs->nb[1] / sizeof(int32_t)),
        (int64_t)(tail_idxs->nb[1] > 0 && tail_idxs->ne[1] > 1 ? tail_idxs->nb[1] / sizeof(int32_t) : 0),
        (int64_t)(dst_cells->nb[1] / sizeof(int32_t)));
    CUDA_CHECK(cudaGetLastError());
}

static __device__ __forceinline__ half2 qsa_q8x2_to_half2(uint16_t u16, half2 d2) {
    const uint32_t spread = ((uint32_t)(u16 & 0x00FFu)) | (((uint32_t)(u16 & 0xFF00u)) << 8);
    const uint32_t biased = (spread ^ 0x00800080u) | 0x64006400u;
    half2 h2;
    memcpy(&h2, &biased, sizeof(h2));
    const half  zp1 = __float2half(1152.0f);
    const half2 zp2 = __halves2half2(zp1, zp1);
    return __hmul2(__hsub2(h2, zp2), d2);
}

template <ggml_type kv_type>
static __device__ __forceinline__ void qsa_load_kv_row_to_half(
        const char * __restrict__ src_row,
        half *       __restrict__ dst_half,
        int                       D,
        int                       lane) {
    if constexpr (kv_type == GGML_TYPE_F16) {
        const half2 * s2 = (const half2 *) src_row;
        half2 *       d2 = (half2 *)       dst_half;
        for (int i = lane; i < D / 2; i += 32) {
            d2[i] = s2[i];
        }
    } else if constexpr (kv_type == GGML_TYPE_BF16) {
        const uint16_t * sb = (const uint16_t *) src_row;
        for (int i = lane; i < D; i += 32) {
            const float f = __uint_as_float(((uint32_t) sb[i]) << 16);
            dst_half[i]   = __float2half(f);
        }
    } else if constexpr (kv_type == GGML_TYPE_Q8_0) {
        const block_q8_0 * blks = (const block_q8_0 *) src_row;
        half2 * d2 = (half2 *) dst_half;
        for (int i = lane; i < D / 2; i += 32) {
            const int b_idx = i >> 4;
            const int sub   = i & 15;
            const half dh   = blks[b_idx].d;
            uint16_t u16;
            memcpy(&u16, &blks[b_idx].qs[sub * 2], sizeof(u16));
            d2[i] = qsa_q8x2_to_half2(u16, __halves2half2(dh, dh));
        }
    } else if constexpr (kv_type == GGML_TYPE_Q4_0) {
        const block_q4_0 * blks = (const block_q4_0 *) src_row;
        for (int i = lane; i < D / 2; i += 32) {
            const int b_idx  = i >> 3;
            const int j      = i & 7;
            const float d    = __half2float(blks[b_idx].d);
            const uint8_t b0 = blks[b_idx].qs[2 * j + 0];
            const uint8_t b1 = blks[b_idx].qs[2 * j + 1];
            dst_half[b_idx * 32 + 2 * j + 0]      = __float2half(((int)(b0 & 0x0Fu) - 8) * d);
            dst_half[b_idx * 32 + 2 * j + 1]      = __float2half(((int)(b1 & 0x0Fu) - 8) * d);
            dst_half[b_idx * 32 + 16 + 2 * j + 0] = __float2half(((int)(b0 >> 4)    - 8) * d);
            dst_half[b_idx * 32 + 16 + 2 * j + 1] = __float2half(((int)(b1 >> 4)    - 8) * d);
        }
    }
}

template <ggml_type k_type, ggml_type v_type, int HEAD_DIM>
static __global__ void __launch_bounds__(128) qsa_gqa_transposed_attn_kernel(
        const float *   __restrict__ q,
        const char *    __restrict__ k,
        const char *    __restrict__ v,
        const int32_t * __restrict__ sel_cells,
        float *         __restrict__ dst,
        int                          n_head_q,
        int                          n_head_kv,
        int                          n_sel,
        int                          nt_per_stream,
        float                        scale,
        size_t                       nbq1,
        size_t                       nbq2,
        size_t                       nbq3,
        size_t                       nbk1,
        size_t                       nbk2,
        size_t                       nbk3,
        size_t                       nbv1,
        size_t                       nbv2,
        size_t                       nbv3,
        int64_t                      ssel1,
        size_t                       nbd1,
        size_t                       nbd2,
        size_t                       nbd3,
        int                          n_split,
        float *         __restrict__ part,
        const char *    __restrict__ ram_k,    // cells >= ram_split are rows of these (the card cache's RAM), else null
        const char *    __restrict__ ram_v,
        int32_t                      ram_split) {
    constexpr int D_PAD   = HEAD_DIM + 8;
    constexpr int D_PER_T = HEAD_DIM / 8;

    __shared__ half  smem_q[16][D_PAD];
    __shared__ half  smem_kv[8][D_PAD];
    __shared__ float smem_part[4][16][8];
    __shared__ float smem_s[16][8];

    // with n_split > 1 a token's cells are cut into n_split chunks of whole groups of 8, one block each; the blocks leave
    // their unnormalized sums in part and qsa_merge_splits_kernel puts them together
    const int tok_global = blockIdx.x / n_split;
    const int split      = blockIdx.x % n_split;
    const int h_kv       = blockIdx.y;
    const int gqa_grp    = blockIdx.z;
    const int stream_id  = nt_per_stream > 0 ? (tok_global / nt_per_stream) : 0;
    const int tok_local  = nt_per_stream > 0 ? (tok_global % nt_per_stream) : tok_global;

    const int gqa_ratio = n_head_q / n_head_kv;
    const int hq_base   = h_kv * gqa_ratio + gqa_grp * 16;
    const int hq_valid  = min(16, max(0, gqa_ratio - gqa_grp * 16));

    const int lane    = threadIdx.x;
    const int warp_id = threadIdx.y;
    const int tid     = warp_id * 32 + lane;
    const int g       = lane >> 2;
    const int t       = lane & 3;

    // In GGML_OP_FLASH_ATTN_EXT: q is [D, nt_local, n_head_q, n_stream], k/v are [D, n_kv, n_head_kv, n_stream]
    for (int h = warp_id; h < 16; h += 4) {
        const float * q_row = (h < hq_valid)
            ? (const float *)((const char *) q + (size_t) tok_local * nbq1 + (size_t)(hq_base + h) * nbq2 + (size_t) stream_id * nbq3)
            : nullptr;
        for (int d = lane; d < HEAD_DIM; d += 32) {
            smem_q[h][d] = q_row ? __float2half(q_row[d]) : __float2half(0.0f);
        }
    }
    __syncthreads();

    const int my_h    = tid >> 3;      // 0..15
    const int my_d0   = (tid & 7) * D_PER_T;
    float     m_i     = -INFINITY;
    float     l_i     = 0.0f;
    float     o_reg[D_PER_T] = {};

    const int32_t * cells_row = sel_cells + (int64_t) tok_global * ssel1;
    const char * k_base = k + (size_t) h_kv * nbk2 + (size_t) stream_id * nbk3;
    const char * v_base = v + (size_t) h_kv * nbv2 + (size_t) stream_id * nbv3;

    const int chunk   = ((n_sel + n_split - 1) / n_split + 7) / 8 * 8;
    const int s_begin = split * chunk;
    const int s_end   = min(n_sel, s_begin + chunk);

    for (int s0 = s_begin; s0 < s_end; s0 += 8) {
        int32_t c_idx[8];
        int valid_cols = 0;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int32_t ci = (s0 + j < s_end) ? cells_row[s0 + j] : -1;
            c_idx[j] = ci;
            if (ci >= 0) {
                ++valid_cols;
            }
        }
        if (valid_cols == 0) {
            break;
        }

        // Decode 8 selected K rows across 4 warps (2 rows per warp)
        for (int j = warp_id; j < 8; j += 4) {
            if (c_idx[j] >= 0) {
                const char * row = ram_k && c_idx[j] >= ram_split
                    ? ram_k + (size_t) h_kv * nbk2 + (size_t) (c_idx[j] - ram_split) * nbk1 : k_base + (size_t) c_idx[j] * nbk1;
                qsa_load_kv_row_to_half<k_type>(row, smem_kv[j], HEAD_DIM, lane);
            } else {
                for (int d = lane; d < HEAD_DIM; d += 32) {
                    smem_kv[j][d] = __float2half(0.0f);
                }
            }
        }
        __syncthreads();

        // Split HEAD_DIM across 4 warps on Tensor Cores
        constexpr int D_WARP = HEAD_DIM / 4;
        const int d_start    = warp_id * D_WARP;
#if defined(TURING_MMA_AVAILABLE)
        ggml_cuda_mma::tile<16, 8, float> D_s;
        for (int kd = 0; kd < D_WARP; kd += 16) {
            ggml_cuda_mma::tile<16, 8, half2> A_q;
            ggml_cuda_mma::tile<8,  8, half2> B_k;
            const half2 * q_g0 = (const half2 *) &smem_q[g    ][d_start + kd];
            const half2 * q_g8 = (const half2 *) &smem_q[g + 8][d_start + kd];
            const half2 * k_g0 = (const half2 *) &smem_kv[g   ][d_start + kd];
            A_q.x[0] = q_g0[t];
            A_q.x[1] = q_g8[t];
            A_q.x[2] = q_g0[4 + t];
            A_q.x[3] = q_g8[4 + t];
            B_k.x[0] = k_g0[t];
            B_k.x[1] = k_g0[4 + t];
            ggml_cuda_mma::mma(D_s, A_q, B_k);
        }
        smem_part[warp_id][g    ][2 * t + 0] = D_s.x[0];
        smem_part[warp_id][g    ][2 * t + 1] = D_s.x[1];
        smem_part[warp_id][g + 8][2 * t + 0] = D_s.x[2];
        smem_part[warp_id][g + 8][2 * t + 1] = D_s.x[3];
#else
        const int r0 = g, r1 = g + 8, c0 = 2 * t, c1 = 2 * t + 1;
        float s00 = 0.0f, s01 = 0.0f, s10 = 0.0f, s11 = 0.0f;
        for (int kd = d_start; kd < d_start + D_WARP; ++kd) {
            const float q0 = __half2float(smem_q[r0][kd]);
            const float q1 = __half2float(smem_q[r1][kd]);
            const float k0 = __half2float(smem_kv[c0][kd]);
            const float k1 = __half2float(smem_kv[c1][kd]);
            s00 += q0 * k0; s01 += q0 * k1; s10 += q1 * k0; s11 += q1 * k1;
        }
        smem_part[warp_id][r0][c0] = s00; smem_part[warp_id][r0][c1] = s01;
        smem_part[warp_id][r1][c0] = s10; smem_part[warp_id][r1][c1] = s11;
#endif
        __syncthreads();

        // Reduce 4 warps' partial dot products (128 elements = 1 per thread!) + decode 8 V rows
        {
            const int hr = tid >> 3;
            const int jc = tid & 7;
            const float raw = smem_part[0][hr][jc] + smem_part[1][hr][jc] + smem_part[2][hr][jc] + smem_part[3][hr][jc];
            smem_s[hr][jc]  = (c_idx[jc] >= 0) ? (raw * scale) : -INFINITY;
        }
        for (int j = warp_id; j < 8; j += 4) {
            if (c_idx[j] >= 0) {
                const char * row = ram_v && c_idx[j] >= ram_split
                    ? ram_v + (size_t) h_kv * nbv2 + (size_t) (c_idx[j] - ram_split) * nbv1 : v_base + (size_t) c_idx[j] * nbv1;
                qsa_load_kv_row_to_half<v_type>(row, smem_kv[j], HEAD_DIM, lane);
            }
        }
        __syncthreads();

        if (my_h < hq_valid) {
            float block_max = m_i;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                block_max = fmaxf(block_max, smem_s[my_h][j]);
            }
            const float alpha = isfinite(m_i) ? expf(m_i - block_max) : 0.0f;
            #pragma unroll
            for (int d = 0; d < D_PER_T; ++d) {
                o_reg[d] *= alpha;
            }
            float p_sum = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float s_val = smem_s[my_h][j];
                if (isfinite(s_val)) {
                    const float p = expf(s_val - block_max);
                    p_sum += p;
                    const half * vj = smem_kv[j] + my_d0;
                    #pragma unroll
                    for (int d = 0; d < D_PER_T; ++d) {
                        o_reg[d] += p * __half2float(vj[d]);
                    }
                }
            }
            l_i = l_i * alpha + p_sum;
            m_i = block_max;
        }
        __syncthreads();
    }

    if (n_split > 1) {
        // [tok_global][split][head][HEAD_DIM + 2]: the weighted values, then the running max and the sum of weights
        if (my_h < hq_valid) {
            float * p = part + (((size_t) tok_global * n_split + split) * n_head_q + (hq_base + my_h)) * (HEAD_DIM + 2);
            #pragma unroll
            for (int d = 0; d < D_PER_T; ++d) {
                p[my_d0 + d] = o_reg[d];
            }
            if (my_d0 == 0) {
                p[HEAD_DIM + 0] = m_i;
                p[HEAD_DIM + 1] = l_i;
            }
        }
        return;
    }

    if (my_h < hq_valid) {
        const float inv_l = l_i > 0.0f ? (1.0f / l_i) : 0.0f;
        // Note: flash_attn_ext output layout in ggml is [D, n_head_q, nt_local, n_stream]
        float * out_row = (float *)((char *) dst + (size_t)(hq_base + my_h) * nbd1 + (size_t) tok_local * nbd2 + (size_t) stream_id * nbd3);
        #pragma unroll
        for (int d = 0; d < D_PER_T; ++d) {
            out_row[my_d0 + d] = o_reg[d] * inv_l;
        }
    }
}

// One block per (token, query head): the chunks' sums scaled to the largest max, as one softmax over all the cells.
template <int HEAD_DIM>
static __global__ void qsa_merge_splits_kernel(
        const float * __restrict__ part,
        float *       __restrict__ dst,
        int                        n_split,
        int                        n_head_q,
        int                        nt_per_stream,
        size_t                     nbd1,
        size_t                     nbd2,
        size_t                     nbd3) {
    const int tok_global = blockIdx.x;
    const int h          = blockIdx.y;
    const int stream_id  = tok_global / nt_per_stream;
    const int tok_local  = tok_global % nt_per_stream;
    const float * p0 = part + ((size_t) tok_global * n_split * n_head_q + h) * (HEAD_DIM + 2);
    const size_t  ps = (size_t) n_head_q * (HEAD_DIM + 2);   // from one chunk to the next

    float m = -INFINITY;
    for (int s = 0; s < n_split; ++s) {
        m = fmaxf(m, p0[s * ps + HEAD_DIM]);
    }
    float l = 0.0f;
    for (int s = 0; s < n_split; ++s) {
        const float ms = p0[s * ps + HEAD_DIM];
        if (isfinite(ms)) {
            l += expf(ms - m) * p0[s * ps + HEAD_DIM + 1];
        }
    }
    const float inv_l = l > 0.0f ? (1.0f / l) : 0.0f;
    float * out_row = (float *)((char *) dst + (size_t) h * nbd1 + (size_t) tok_local * nbd2 + (size_t) stream_id * nbd3);
    for (int d = threadIdx.x; d < HEAD_DIM; d += blockDim.x) {
        float o = 0.0f;
        for (int s = 0; s < n_split; ++s) {
            const float ms = p0[s * ps + HEAD_DIM];
            if (isfinite(ms)) {
                o += expf(ms - m) * p0[s * ps + d];
            }
        }
        out_row[d] = o * inv_l;
    }
}

template <ggml_type kv_type, int HEAD_DIM>
static void launch_qsa_dim(
        ggml_backend_cuda_context & ctx, const ggml_tensor * q, const ggml_tensor * k, const ggml_tensor * v,
        const ggml_tensor * sel_cells, ggml_tensor * dst, float scale) {
    cudaStream_t stream = ctx.stream();
    const int nt_local  = (int) q->ne[1];
    const int n_head_q  = (int) q->ne[2];
    const int n_stream  = (int) q->ne[3];
    const int n_head_kv = (int) k->ne[2];
    const int n_sel     = (int) sel_cells->ne[0];
    const int nt_total  = nt_local * n_stream;
    const int gqa_ratio = n_head_q / n_head_kv;
    const int gqa_grps  = (gqa_ratio + 15) / 16;

    // A reply token has one block per KV head group: on its own it would walk every picked cell on a few of the GPU's
    // SMs. Too few blocks for two per SM: the cells are cut into chunks of at least 64 (8 groups), one block each.
    const int nsm    = ggml_cuda_info().devices[ctx.device].nsm;
    const int blocks = nt_total * n_head_kv * gqa_grps;
    int n_split = 1;
    if (blocks < 2 * nsm) {
        n_split = std::max(1, std::min((2 * nsm + blocks - 1) / blocks, n_sel / 64));
    }
    ggml_cuda_pool_alloc<float> part(ctx.pool());
    if (n_split > 1) {
        part.alloc((size_t) nt_total * n_split * n_head_q * (HEAD_DIM + 2));
    }

    const dim3 grid(nt_total * n_split, n_head_kv, gqa_grps);
    const dim3 blk(32, 4, 1);
    const bool ram = sel_cells->op == GGML_OP_TOP_K_MASK && ggml_get_op_params_i32(sel_cells, 1) == 1 && sel_cells->src[6] != nullptr;
    qsa_gqa_transposed_attn_kernel<kv_type, kv_type, HEAD_DIM><<<grid, blk, 0, stream>>>(
        (const float *) q->data, (const char *) k->data, (const char *) v->data,
        (const int32_t *) sel_cells->data, (float *) dst->data,
        n_head_q, n_head_kv, n_sel, nt_local, scale,
        q->nb[1], q->nb[2], q->nb[3],
        k->nb[1], k->nb[2], k->nb[3],
        v->nb[1], v->nb[2], v->nb[3],
        (int64_t)(sel_cells->nb[1] / sizeof(int32_t)),
        dst->nb[1], dst->nb[2], dst->nb[3],
        n_split, n_split > 1 ? part.get() : nullptr,
        // the card cache's resolved list (op_params[1] == 1): its cells past op_params[12] are RAM rows
        ram ? (const char *) sel_cells->src[6]->data : nullptr, ram ? (const char *) sel_cells->src[7]->data : nullptr,
        ram ? ggml_get_op_params_i32(sel_cells, 12) : INT32_MAX);
    if (n_split > 1) {
        qsa_merge_splits_kernel<HEAD_DIM><<<dim3(nt_total, n_head_q, 1), dim3(std::min(HEAD_DIM, 128), 1, 1), 0, stream>>>(
            part.get(), (float *) dst->data, n_split, n_head_q, nt_local, dst->nb[1], dst->nb[2], dst->nb[3]);
    }
}

bool ggml_cuda_qsa_sparse_attn_supported(
        const ggml_tensor * q,
        const ggml_tensor * k,
        const ggml_tensor * v,
        const ggml_tensor * sel_cells) {
    if (!q || !k || !v || !sel_cells) {
        return false;
    }
    if (q->type != GGML_TYPE_F32 || sel_cells->type != GGML_TYPE_I32 || k->type != v->type) {
        return false;
    }
    if (k->type != GGML_TYPE_F16 && k->type != GGML_TYPE_BF16 &&
        k->type != GGML_TYPE_Q8_0 && k->type != GGML_TYPE_Q4_0) {
        return false;
    }
    const int64_t D = q->ne[0];
    if ((D != 64 && D != 128 && D != 256) || k->ne[0] != D || v->ne[0] != D) {
        return false;
    }
    if (q->nb[0] != sizeof(float) || sel_cells->nb[0] != sizeof(int32_t) || (q->ne[2] % k->ne[2]) != 0) {
        return false;
    }
    if (sel_cells->ne[1] != q->ne[1] * q->ne[3]) {
        return false;
    }
    return true;
}

void ggml_cuda_qsa_sparse_attn(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor *         q,
        const ggml_tensor *         k,
        const ggml_tensor *         v,
        const ggml_tensor *         sel_cells,
        ggml_tensor *               dst,
        float                       scale) {
    const int D = (int) q->ne[0];
    switch (k->type) {
        case GGML_TYPE_F16:
            if      (D ==  64) { launch_qsa_dim<GGML_TYPE_F16, 64>(ctx, q, k, v, sel_cells, dst, scale); }
            else if (D == 128) { launch_qsa_dim<GGML_TYPE_F16, 128>(ctx, q, k, v, sel_cells, dst, scale); }
            else               { launch_qsa_dim<GGML_TYPE_F16, 256>(ctx, q, k, v, sel_cells, dst, scale); }
            break;
        case GGML_TYPE_BF16:
            if      (D ==  64) { launch_qsa_dim<GGML_TYPE_BF16, 64>(ctx, q, k, v, sel_cells, dst, scale); }
            else if (D == 128) { launch_qsa_dim<GGML_TYPE_BF16, 128>(ctx, q, k, v, sel_cells, dst, scale); }
            else               { launch_qsa_dim<GGML_TYPE_BF16, 256>(ctx, q, k, v, sel_cells, dst, scale); }
            break;
        case GGML_TYPE_Q8_0:
            if      (D ==  64) { launch_qsa_dim<GGML_TYPE_Q8_0, 64>(ctx, q, k, v, sel_cells, dst, scale); }
            else if (D == 128) { launch_qsa_dim<GGML_TYPE_Q8_0, 128>(ctx, q, k, v, sel_cells, dst, scale); }
            else               { launch_qsa_dim<GGML_TYPE_Q8_0, 256>(ctx, q, k, v, sel_cells, dst, scale); }
            break;
        case GGML_TYPE_Q4_0:
            if      (D ==  64) { launch_qsa_dim<GGML_TYPE_Q4_0, 64>(ctx, q, k, v, sel_cells, dst, scale); }
            else if (D == 128) { launch_qsa_dim<GGML_TYPE_Q4_0, 128>(ctx, q, k, v, sel_cells, dst, scale); }
            else               { launch_qsa_dim<GGML_TYPE_Q4_0, 256>(ctx, q, k, v, sel_cells, dst, scale); }
            break;
        default:
            GGML_ABORT("unsupported kv type in qsa_sparse_attn");
    }
    CUDA_CHECK(cudaGetLastError());
}

template <ggml_type wtype>
static __global__ void hc_up_pre_fused_kernel(
        const float * __restrict__ xn,
        const char *  __restrict__ w_up,
        const float * __restrict__ lo,
        float *       __restrict__ dst,
        int                        n_embd,
        int                        hc,
        int                        hc_lr,
        float                      scale,
        int64_t                    sx1,
        int64_t                    sx2,
        size_t                     nbw1,
        int64_t                    slo1,
        int64_t                    sd1) {
    __shared__ float s_lo[64];

    const int tok = blockIdx.y;
    for (int r = threadIdx.x; r < hc_lr; r += blockDim.x) {
        s_lo[r] = lo[(int64_t) tok * slo1 + r];
    }
    __syncthreads();

    const int i0 = blockIdx.x * blockDim.x + threadIdx.x;
    if (i0 >= n_embd) {
        return;
    }

    float acc_mix = 0.0f;
    for (int ih = 0; ih < hc; ++ih) {
        const int row_idx   = ih * n_embd + i0;
        const char * w_row  = w_up + (size_t) row_idx * nbw1;
        float gate_val      = 0.0f;
        if constexpr (wtype == GGML_TYPE_F32) {
            const float * wf = (const float *) w_row;
            for (int r = 0; r < hc_lr; ++r) { gate_val += wf[r] * s_lo[r]; }
        } else if constexpr (wtype == GGML_TYPE_F16) {
            const half * wh = (const half *) w_row;
            for (int r = 0; r < hc_lr; ++r) { gate_val += __half2float(wh[r]) * s_lo[r]; }
        } else if constexpr (wtype == GGML_TYPE_BF16) {
            const uint16_t * wb = (const uint16_t *) w_row;
            for (int r = 0; r < hc_lr; ++r) { gate_val += __uint_as_float(((uint32_t) wb[r]) << 16) * s_lo[r]; }
        }
        const float sig = 1.0f / (1.0f + expf(-gate_val));
        const float xv  = xn[(int64_t) tok * sx2 + (int64_t) ih * sx1 + i0];
        acc_mix += xv * sig;
    }
    dst[(int64_t) tok * sd1 + i0] = acc_mix * scale;
}

bool ggml_cuda_hc_up_pre_supported(
        const ggml_tensor * up_mm,
        const ggml_tensor * hc_pre) {
    if (!ggml_cuda_hc_fused_enabled() || !up_mm || !hc_pre) {
        return false;
    }
    if (up_mm->op != GGML_OP_MUL_MAT || hc_pre->op != GGML_OP_DSV4_HC_PRE) {
        return false;
    }
    if (ggml_get_op_params_i32(hc_pre, 1) == 0) {
        return false;
    }
    const ggml_tensor * w_up    = up_mm->src[0];
    const ggml_tensor * lo      = up_mm->src[1];
    const ggml_tensor * xn      = hc_pre->src[0];
    const ggml_tensor * gate_v  = hc_pre->src[1];
    if (!w_up || !lo || !xn || !gate_v) {
        return false;
    }
    if (gate_v != up_mm && !(gate_v->op == GGML_OP_RESHAPE && gate_v->src[0] == up_mm)) {
        return false;
    }
    if (xn->type != GGML_TYPE_F32 || lo->type != GGML_TYPE_F32 || hc_pre->type != GGML_TYPE_F32) {
        return false;
    }
    if (w_up->type != GGML_TYPE_F32 && w_up->type != GGML_TYPE_F16 && w_up->type != GGML_TYPE_BF16) {
        return false;
    }
    const int64_t hc_lr = w_up->ne[0];
    if (hc_lr <= 0 || hc_lr > 64 || w_up->ne[2] != 1 || w_up->ne[3] != 1 || lo->ne[2] != 1 || lo->ne[3] != 1) {
        return false;
    }
    if (w_up->nb[0] != ggml_type_size(w_up->type) || lo->nb[0] != sizeof(float) ||
        xn->nb[0] != sizeof(float) || hc_pre->nb[0] != sizeof(float)) {
        return false;
    }
    if ((xn->nb[1] % sizeof(float)) != 0 || (xn->nb[2] % sizeof(float)) != 0 ||
        (lo->nb[1] % sizeof(float)) != 0 || (hc_pre->nb[1] % sizeof(float)) != 0) {
        return false;
    }
    if (xn->ne[2] > 64) {
        return false;   // Large prefill batches use Tensor-Core cuBLAS GEMM + DSV4_HC_PRE
    }
    return w_up->ne[1] == xn->ne[0] * xn->ne[1] && lo->ne[1] == xn->ne[2];
}

void ggml_cuda_hc_up_pre_fused(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor *         up_mm,
        ggml_tensor *               hc_pre) {
    const ggml_tensor * w_up = up_mm->src[0];
    const ggml_tensor * lo   = up_mm->src[1];
    const ggml_tensor * xn   = hc_pre->src[0];

    const int   n_embd = (int) xn->ne[0];
    const int   hc     = (int) xn->ne[1];
    const int   nt     = (int) xn->ne[2];
    const int   hc_lr  = (int) w_up->ne[0];
    const float scale  = ggml_get_op_params_f32(hc_pre, 0);

    const dim3 blk(256, 1, 1);
    const dim3 grid((n_embd + 255) / 256, nt, 1);
    const int64_t sx1  = (int64_t)(xn->nb[1] / sizeof(float));
    const int64_t sx2  = (int64_t)(xn->nb[2] / sizeof(float));
    const int64_t slo1 = (int64_t)(lo->nb[1] / sizeof(float));
    const int64_t sd1  = (int64_t)(hc_pre->nb[1] / sizeof(float));

    switch (w_up->type) {
        case GGML_TYPE_F32:
            hc_up_pre_fused_kernel<GGML_TYPE_F32><<<grid, blk, 0, ctx.stream()>>>(
                (const float *) xn->data, (const char *) w_up->data, (const float *) lo->data, (float *) hc_pre->data,
                n_embd, hc, hc_lr, scale, sx1, sx2, w_up->nb[1], slo1, sd1);
            break;
        case GGML_TYPE_F16:
            hc_up_pre_fused_kernel<GGML_TYPE_F16><<<grid, blk, 0, ctx.stream()>>>(
                (const float *) xn->data, (const char *) w_up->data, (const float *) lo->data, (float *) hc_pre->data,
                n_embd, hc, hc_lr, scale, sx1, sx2, w_up->nb[1], slo1, sd1);
            break;
        case GGML_TYPE_BF16:
            hc_up_pre_fused_kernel<GGML_TYPE_BF16><<<grid, blk, 0, ctx.stream()>>>(
                (const float *) xn->data, (const char *) w_up->data, (const float *) lo->data, (float *) hc_pre->data,
                n_embd, hc, hc_lr, scale, sx1, sx2, w_up->nb[1], slo1, sd1);
            break;
        default:
            GGML_ABORT("unsupported w_up type in hc_up_pre_fused");
    }
    CUDA_CHECK(cudaGetLastError());
}

__device__ __constant__ int8_t k_ple_iq4nl_lut[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

static __global__ void ple_gather_dequant_kernel(
        const char *    __restrict__ uniq_raw,
        ggml_type                    ple_type,
        const int32_t * __restrict__ map_idx,
        float *         __restrict__ dst,
        int                          head_dim,
        int                          n_rows_out,
        size_t                       row_bytes) {
    const int64_t idx   = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = (int64_t) head_dim * n_rows_out;
    if (idx >= total) {
        return;
    }
    const int d   = (int)(idx % head_dim);
    const int r   = (int)(idx / head_dim);
    const int u   = map_idx[r];
    const char * src = uniq_raw + (size_t) u * row_bytes;

    float val = 0.0f;
    if (ple_type == GGML_TYPE_IQ4_NL) {
        const block_iq4_nl * b = (const block_iq4_nl *) src + (d >> 5);
        const int j            = d & 31;
        const uint8_t byte     = b->qs[j & 15];
        const uint8_t nib      = (j < 16) ? (byte & 0x0Fu) : (byte >> 4);
        val = __half2float(b->d) * (float) k_ple_iq4nl_lut[nib];
    } else if (ple_type == GGML_TYPE_Q8_0) {
        const block_q8_0 * b = (const block_q8_0 *) src + (d >> 5);
        val = __half2float(b->d) * (float) b->qs[d & 31];
    } else if (ple_type == GGML_TYPE_Q4_0) {
        const block_q4_0 * b = (const block_q4_0 *) src + (d >> 5);
        const int j          = d & 31;
        const uint8_t byte   = b->qs[j & 15];
        const int nib        = (j < 16) ? (byte & 0x0Fu) : (byte >> 4);
        val = __half2float(b->d) * (float)(nib - 8);
    } else if (ple_type == GGML_TYPE_F16) {
        val = __half2float(((const half *) src)[d]);
    } else if (ple_type == GGML_TYPE_BF16) {
        val = __uint_as_float(((uint32_t)((const uint16_t *) src)[d]) << 16);
    } else if (ple_type == GGML_TYPE_F32) {
        val = ((const float *) src)[d];
    }
    dst[idx] = val;
}

void ggml_cuda_ple_gather_dequant(
        ggml_backend_cuda_context & ctx,
        const void *                uniq_raw_d,
        ggml_type                   ple_type,
        const int32_t *             map_idx_d,
        float *                     dst_d,
        int                         head_dim,
        int                         n_rows_out) {
    const size_t  row_bytes = ggml_row_size(ple_type, head_dim);
    const int64_t total     = (int64_t) head_dim * n_rows_out;
    ple_gather_dequant_kernel<<<(int)((total + 255) / 256), 256, 0, ctx.stream()>>>(
        (const char *) uniq_raw_d, ple_type, map_idx_d, dst_d, head_dim, n_rows_out, row_bytes);
    CUDA_CHECK(cudaGetLastError());
}

static __global__ void ple_dilated_conv_silu_kernel(
        const float * __restrict__ padded,
        const char *  __restrict__ conv_w,
        ggml_type                  w_type,
        float *       __restrict__ dst,
        int                        hc_dim,
        int                        n_seq_tokens,
        int                        n_seqs,
        int                        kern,
        int                        dil,
        int                        hist,
        size_t                     nbp1,
        size_t                     nbp2,
        size_t                     nbw0,
        size_t                     nbw1,
        int64_t                    sd1) {
    const int64_t idx   = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = (int64_t) hc_dim * n_seq_tokens * n_seqs;
    if (idx >= total) {
        return;
    }
    const int c     = (int)(idx % hc_dim);
    const int t_all = (int)(idx / hc_dim);
    const int t_seq = t_all % n_seq_tokens;
    const int seq   = t_all / n_seq_tokens;

    const float * p_chan = (const float *)((const char *) padded + (size_t) c * nbp1 + (size_t) seq * nbp2);
    const char *  w_chan = conv_w + (size_t) c * nbw1;

    float acc = 0.0f;
    for (int k = 0; k < kern; ++k) {
        const int pos = hist - (kern - 1 - k) * dil + t_seq;
        float wk = 0.0f;
        const char * wp = w_chan + (size_t) k * nbw0;
        if      (w_type == GGML_TYPE_F32)  { wk = *(const float *) wp; }
        else if (w_type == GGML_TYPE_F16)  { wk = __half2float(*(const half *) wp); }
        else if (w_type == GGML_TYPE_BF16) { wk = __uint_as_float(((uint32_t)(*(const uint16_t *) wp)) << 16); }
        acc += wk * p_chan[pos];
    }
    dst[(int64_t) t_all * sd1 + c] = acc / (1.0f + expf(-acc));
}

bool ggml_cuda_ple_conv_silu_supported(
        const ggml_cgraph *  cgraph,
        int                  node_idx,
        const ggml_tensor ** out_padded,
        const ggml_tensor ** out_conv_w,
        int *                out_kern,
        int *                out_dil,
        int *                out_span) {
    if (!ggml_cuda_ple_fast_enabled() || !cgraph || node_idx < 0 || node_idx + 6 >= cgraph->n_nodes) {
        return false;
    }
    const ggml_tensor * c0 = cgraph->nodes[node_idx];
    if (!c0 || c0->op != GGML_OP_CONT || !c0->src[0] || c0->src[0]->op != GGML_OP_TRANSPOSE) {
        return false;
    }
    const ggml_tensor * t0 = c0->src[0];
    const ggml_tensor * v0 = t0->src[0];
    if (!v0 || v0->op != GGML_OP_VIEW || !v0->src[0] || v0->op_params[0] != 0) {
        return false;
    }
    const ggml_tensor * padded = v0->src[0];
    if (padded->type != GGML_TYPE_F32 || padded->nb[0] != sizeof(float) || v0->ne[3] != 1 || padded->ne[3] != 1) {
        return false;
    }
    const int64_t n_seq_tokens = v0->ne[0];
    const int64_t hc_dim       = v0->ne[1];
    const int64_t n_seqs       = v0->ne[2];
    const int64_t hist         = padded->ne[0] - n_seq_tokens;
    if (n_seq_tokens <= 0 || hc_dim <= 0 || n_seqs <= 0 || hist <= 0 ||
        padded->ne[1] != hc_dim || padded->ne[2] != n_seqs) {
        return false;
    }

    int p = node_idx;
    const ggml_tensor * conv_w = nullptr;
    int kern = 0;
    int dil  = 0;
    const ggml_tensor * acc = nullptr;

    for (int k = 0; k < (kern == 0 ? 1 : kern); ++k) {
        const ggml_tensor * vp = nullptr;
        const ggml_tensor * tp = nullptr;
        const ggml_tensor * cp = nullptr;
        if (k == 0) {
            vp = v0;
            tp = t0;
            cp = cgraph->nodes[p++];
        } else {
            if (p + 5 >= cgraph->n_nodes) { return false; }
            vp = cgraph->nodes[p++];
            tp = cgraph->nodes[p++];
            cp = cgraph->nodes[p++];
        }
        if (p + 3 >= cgraph->n_nodes) { return false; }
        const ggml_tensor * vw = cgraph->nodes[p++];
        const ggml_tensor * cw = cgraph->nodes[p++];
        const ggml_tensor * rw = cgraph->nodes[p++];
        if (!vp || !tp || !cp || !vw || !cw || !rw) { return false; }
        if (vp->op != GGML_OP_VIEW      || vp->src[0] != padded) { return false; }
        if (tp->op != GGML_OP_TRANSPOSE || tp->src[0] != vp)     { return false; }
        if (cp->op != GGML_OP_CONT      || cp->src[0] != tp)     { return false; }
        if (vw->op != GGML_OP_VIEW      || !vw->src[0])          { return false; }
        if (cw->op != GGML_OP_CONT      || cw->src[0] != vw)     { return false; }
        if (rw->op != GGML_OP_RESHAPE   || rw->src[0] != cw)     { return false; }

        if (k == 0) {
            conv_w = vw->src[0];
            if (conv_w->type != GGML_TYPE_F32 && conv_w->type != GGML_TYPE_F16 && conv_w->type != GGML_TYPE_BF16) {
                return false;
            }
            kern = (int) conv_w->ne[0];
            if (kern < 2 || kern > 16 || conv_w->ne[1] != hc_dim || conv_w->ne[2] != 1 || conv_w->ne[3] != 1) {
                return false;
            }
            if ((hist % (kern - 1)) != 0) {
                return false;
            }
            dil = (int)(hist / (kern - 1));
            if (dil < 1) { return false; }
        } else if (vw->src[0] != conv_w) {
            return false;
        }

        const int64_t start = hist - (int64_t)(kern - 1 - k) * dil;
        if ((size_t)(uint32_t) vp->op_params[0] != (size_t) start * sizeof(float) ||
            (size_t)(uint32_t) vw->op_params[0] != (size_t) k * conv_w->nb[0]) {
            return false;
        }
        if (vp->ne[0] != n_seq_tokens || vp->ne[1] != hc_dim || vp->ne[2] != n_seqs ||
            vp->nb[1] != padded->nb[1] || vp->nb[2] != padded->nb[2]) {
            return false;
        }

        const ggml_tensor * wk = rw;
        if (conv_w->type != GGML_TYPE_F32) {
            if (p >= cgraph->n_nodes) { return false; }
            const ggml_tensor * fw = cgraph->nodes[p++];
            if (!fw || fw->op != GGML_OP_CPY || fw->src[0] != rw || fw->type != GGML_TYPE_F32) {
                return false;
            }
            wk = fw;
        }
        if (p >= cgraph->n_nodes) { return false; }
        const ggml_tensor * mul = cgraph->nodes[p++];
        if (!mul || mul->op != GGML_OP_MUL || mul->src[0] != cp || mul->src[1] != wk || mul->type != GGML_TYPE_F32) {
            return false;
        }
        if (k == 0) {
            acc = mul;
        } else {
            if (p >= cgraph->n_nodes) { return false; }
            const ggml_tensor * add = cgraph->nodes[p++];
            if (!add || add->op != GGML_OP_ADD || add->src[0] != acc || add->src[1] != mul || add->type != GGML_TYPE_F32) {
                return false;
            }
            acc = add;
        }
    }

    if (p >= cgraph->n_nodes) { return false; }
    const ggml_tensor * silu = cgraph->nodes[p++];
    if (!silu || silu->op != GGML_OP_UNARY || ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU || silu->src[0] != acc) {
        return false;
    }
    if (p < cgraph->n_nodes) {
        const ggml_tensor * next_c = cgraph->nodes[p];
        const size_t h_s = ggml_hash_find(&cgraph->visited_hash_set, silu);
        if (next_c && next_c->op == GGML_OP_CONT && next_c->src[0] == silu &&
            h_s != GGML_HASHSET_FULL && cgraph->use_counts[h_s] == 1) {
            ++p;
        }
    }

    const int out_idx = p - 1;
    for (int m = node_idx; m < out_idx; ++m) {
        const size_t h = ggml_hash_find(&cgraph->visited_hash_set, cgraph->nodes[m]);
        if (h == GGML_HASHSET_FULL || cgraph->use_counts[h] != 1) {
            return false;
        }
    }
    const ggml_tensor * dst = cgraph->nodes[out_idx];
    if (!dst || dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst) || dst->ne[0] != hc_dim) {
        return false;
    }

    if (out_padded) { *out_padded = padded; }
    if (out_conv_w) { *out_conv_w = conv_w; }
    if (out_kern)   { *out_kern   = kern; }
    if (out_dil)    { *out_dil    = dil; }
    if (out_span)   { *out_span   = p - node_idx; }
    return true;
}

void ggml_cuda_ple_dilated_conv_silu(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor *         padded,
        const ggml_tensor *         conv_w,
        ggml_tensor *               dst,
        int                         kern,
        int                         dil) {
    const int hc_dim       = (int) padded->ne[1];
    const int n_seqs       = (int) padded->ne[2];
    const int hist         = (kern - 1) * dil;
    const int n_seq_tokens = (int) padded->ne[0] - hist;
    const int64_t total    = (int64_t) hc_dim * n_seq_tokens * n_seqs;

    ple_dilated_conv_silu_kernel<<<(int)((total + 255) / 256), 256, 0, ctx.stream()>>>(
        (const float *) padded->data, (const char *) conv_w->data, conv_w->type, (float *) dst->data,
        hc_dim, n_seq_tokens, n_seqs, kern, dil, hist,
        padded->nb[1], padded->nb[2], conv_w->nb[0], conv_w->nb[1],
        (int64_t)(dst->nb[1] / sizeof(float)));
    CUDA_CHECK(cudaGetLastError());
}
