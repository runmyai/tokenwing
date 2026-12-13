// autotuner: measures the parts of this PC that decide TokenWing's settings, without loading a model, and prints one
// JSON line. The streamed experts' CPU matmul reads quantized weights from RAM, so its speed is bound by the memory system:
// a quantized matrix-vector product over more weights than any CPU cache holds runs at 1, 2, ... physical-core threads on a
// quiet CPU, and the reply thread count (-t) is the smallest within 5 % of the best, less the cores the engine's other work
// needs (the SSD readers' measured CPU time, and one for the thread that drives the GPU). Prompts are compute-bound, so their
// count (-tb) is every physical core but the GPU thread's. On CPUs with two kinds of cores (Intel P / E cores, ARM big /
// little, several memory nodes) it measures again on one thread per fast core and names them (--cpu-mask, and --cpu-range
// when they are numbered in one run from 0) only when that is clearly faster.
//
// With --file it reads the model file directly (no file cache) at 1, 2, 4 ... 32 reads in flight, each the size of one
// expert's projection in that model, in three alternating passes, and recommends the SSD reader count
// (--moe-stream-io-threads): the fewest within 5 % of the best. It also lists the graphics cards the engine's backends see
// (discrete ones, and the integrated ones apart) with their memory and the speed they read quantized weights at.
//
//   autotuner [--seconds S] [--file MODEL.gguf] [--self-test]

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "common.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#if defined(_M_X64) || defined(_M_IX86)
#include <intrin.h>
#endif
#elif defined(__APPLE__)
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <time.h>
#include <unistd.h>
#else
#include <fcntl.h>
#include <sched.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#endif

namespace {

#ifdef _WIN32
static std::wstring utf8_to_wide(const std::string & s) {
    if (s.empty()) return {};
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), (int) s.size(), nullptr, 0);
    if (n <= 0) return std::wstring(s.begin(), s.end());
    std::wstring w(n, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), (int) s.size(), w.data(), n);
    return w;
}
#endif

// Calling thread's consumed CPU time (user + kernel) in seconds, for measuring exact `read_cores` of Direct-I/O workers.
static double thread_cpu_seconds() {
#ifdef _WIN32
    FILETIME create_t{}, exit_t{}, kernel_t{}, user_t{};
    if (!GetThreadTimes(GetCurrentThread(), &create_t, &exit_t, &kernel_t, &user_t)) return 0.0;
    const uint64_t k = ((uint64_t) kernel_t.dwHighDateTime << 32) | kernel_t.dwLowDateTime;
    const uint64_t u = ((uint64_t) user_t.dwHighDateTime   << 32) | user_t.dwLowDateTime;
    return (double) (k + u) * 1e-7;
#elif defined(CLOCK_THREAD_CPUTIME_ID)
    struct timespec ts{};
    if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts) == 0) {
        return (double) ts.tv_sec + (double) ts.tv_nsec * 1e-9;
    }
    return 0.0;
#else
    return 0.0;
#endif
}

// Saves and restores the calling thread's OS affinity mask (ggml_threadpool_new pins workers[0] on the caller thread).
struct ThreadAffinityGuard {
#ifdef _WIN32
    GROUP_AFFINITY prev{};
    bool ok = false;
    ThreadAffinityGuard() { ok = GetThreadGroupAffinity(GetCurrentThread(), &prev) != 0; }
    ~ThreadAffinityGuard() { if (ok) SetThreadGroupAffinity(GetCurrentThread(), &prev, nullptr); }
#elif defined(__linux__)
    cpu_set_t prev;
    bool ok = false;
    ThreadAffinityGuard() { CPU_ZERO(&prev); ok = (sched_getaffinity(0, sizeof(prev), &prev) == 0); }
    ~ThreadAffinityGuard() { if (ok) sched_setaffinity(0, sizeof(prev), &prev); }
#else
    ThreadAffinityGuard() = default;
    ~ThreadAffinityGuard() = default;
#endif
};

static double median_of(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return (n & 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

static std::string json_escape(const std::string & s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) {
        if (c == '"' || c == '\\') { out.push_back('\\'); out.push_back((char) c); }
        else if (c >= 0x20) { out.push_back((char) c); }
    }
    return out;
}

// Direct zero-plugin GGUF v2/v3 metadata & tensor-offset reader.
// Works on standard GGUFs AND custom --quant-plugin GGUFs (GGML_TYPE_EXT0..EXT5 / WV-v5 / WV-v6.4 / NVFP4) without loading any
// plugin DLL, because exact tensor byte sizes are derived from sorted GGUF data offsets rather than ggml_blck_size().
struct GgufModelInfo {
    size_t      piece_bytes            = 2u << 20;   // median 4 KiB-aligned single expert projection (gate, up, or down)
    uint32_t    n_experts              = 0;
    uint32_t    n_used                 = 0;
    std::string arch;                                // general.architecture (e.g. "qwen4exp")
    uint32_t    n_layer                = 0;
    uint32_t    n_qsa_layers           = 0;          // full/sparse attention layers (every 4th on qwen4exp)
    uint32_t    n_gdn_layers           = 0;          // recurrent GDN layers
    uint32_t    n_moe_layers           = 0;
    uint32_t    full_attn_interval     = 0;
    uint32_t    n_ctx_train            = 0;
    uint32_t    n_embd                 = 0;
    uint32_t    n_head_kv              = 0;
    uint32_t    head_k                 = 0;
    uint32_t    head_v                 = 0;
    uint32_t    indexer_n_head         = 0;
    uint32_t    indexer_head_size      = 0;
    uint32_t    indexer_top_k          = 0;
    uint32_t    indexer_kpool          = 0;
    uint32_t    ssm_d_conv             = 0;
    uint32_t    ssm_d_inner            = 0;
    uint32_t    ssm_d_state            = 0;
    uint32_t    ssm_dt_rank            = 0;
    uint32_t    ssm_n_group            = 0;
    uint32_t    n_embd_ple             = 0;
    bool        has_ple                = false;
    bool        is_wv_quant            = false;
    std::string wv_model_dir;                        // tokenwing.wv_model_dir metadata from a WV launcher GGUF
    uint64_t    total_weight_bytes     = 0;
    uint64_t    ple_bytes              = 0;
    uint64_t    routed_expert_bytes    = 0;
    uint64_t    dense_trunk_bytes      = 0;
    uint64_t    expert_bytes_per_layer = 0;          // median gate+up+down bytes for one expert in one MoE layer
    bool        parsed                 = false;
};

// The model's header, read in order. On Windows without the file cache: a buffered read leaves the file with a cache section for
// some seconds, and while it is there Windows sends the storage probe's unbuffered reads to the drive one at a time (8 readers:
// 1.3 GB/s instead of 5.0), so the probe right after the header would measure that and pick too few I/O threads.
struct HdrFile {
#ifdef _WIN32
    HANDLE   h = INVALID_HANDLE_VALUE;
    uint8_t * buf = nullptr;   // page-aligned: unbuffered reads need aligned memory, offsets and sizes
    uint64_t size = 0, buf_at = 0, buf_len = 0, pos = 0;
#else
    FILE * f = nullptr;
#endif
};
#ifdef _WIN32
static constexpr size_t HDR_BUF = 1u << 20;
#endif

static HdrFile * hdr_open(const std::string & path, uint64_t * out_size) {
    auto * r = new HdrFile;
#ifdef _WIN32
    const std::wstring wp = utf8_to_wide(path);
    r->h = CreateFileW(wp.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
                       FILE_FLAG_NO_BUFFERING, nullptr);
    LARGE_INTEGER sz{};
    r->buf = (uint8_t *) VirtualAlloc(nullptr, HDR_BUF, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    if (r->h == INVALID_HANDLE_VALUE || !GetFileSizeEx(r->h, &sz) || !r->buf) {
        if (r->buf) VirtualFree(r->buf, 0, MEM_RELEASE);
        if (r->h != INVALID_HANDLE_VALUE) CloseHandle(r->h);
        delete r;
        return nullptr;
    }
    r->size = (uint64_t) sz.QuadPart;
    *out_size = r->size;
#else
    r->f = fopen(path.c_str(), "rb");
    if (!r->f) { delete r; return nullptr; }
    struct stat st{};
    *out_size = (fstat(fileno(r->f), &st) == 0 && st.st_size > 0) ? (uint64_t) st.st_size : 0;
#endif
    return r;
}

static bool hdr_read(HdrFile * r, void * dst, size_t n) {
#ifdef _WIN32
    auto * out = (uint8_t *) dst;
    while (n > 0) {
        if (r->pos < r->buf_at || r->pos >= r->buf_at + r->buf_len) {   // the aligned 1 MiB around pos
            r->buf_at = r->pos / 4096 * 4096;
            OVERLAPPED ov{};
            ov.Offset     = (DWORD) (r->buf_at & 0xffffffffu);
            ov.OffsetHigh = (DWORD) (r->buf_at >> 32);
            DWORD got = 0;
            if (!ReadFile(r->h, r->buf, (DWORD) HDR_BUF, &got, &ov) || r->buf_at + got <= r->pos) return false;
            r->buf_len = got;
        }
        const size_t take = (size_t) std::min<uint64_t>(n, r->buf_at + r->buf_len - r->pos);
        memcpy(out, r->buf + (r->pos - r->buf_at), take);
        out += take; r->pos += take; n -= take;
    }
    return true;
#else
    return fread(dst, 1, n, r->f) == n;
#endif
}

static bool hdr_skip(HdrFile * r, uint64_t n) {
#ifdef _WIN32
    if (n > r->size - std::min(r->pos, r->size)) return false;
    r->pos += n;
    return true;
#else
    return fseeko(r->f, (off_t) n, SEEK_CUR) == 0;
#endif
}

static int64_t hdr_tell(HdrFile * r) {
#ifdef _WIN32
    return (int64_t) r->pos;
#else
    return (int64_t) ftello(r->f);
#endif
}

static void hdr_close(HdrFile * r) {
#ifdef _WIN32
    VirtualFree(r->buf, 0, MEM_RELEASE);
    CloseHandle(r->h);
#else
    fclose(r->f);
#endif
    delete r;
}

static GgufModelInfo inspect_gguf(const std::string & path) {
    GgufModelInfo info;
    if (path.empty()) return info;

    uint64_t file_size = 0;
    HdrFile * f = hdr_open(path, &file_size);
    if (!f || file_size < 64) { if (f) hdr_close(f); return info; }

    auto rd = [&](void * dst, size_t n) -> bool { return hdr_read(f, dst, n); };
    auto skip = [&](uint64_t n) -> bool { return hdr_skip(f, n); };
    auto rd_str = [&](std::string & out) -> bool {
        uint64_t len = 0;
        if (!rd(&len, 8) || len > (1ull << 20)) return false;
        out.resize((size_t) len);
        return len == 0 || rd(out.data(), (size_t) len);
    };
    auto scalar_sz = [](uint32_t t) -> size_t {
        switch (t) {
            case 0: case 1: case 7: return 1;
            case 2: case 3:         return 2;
            case 4: case 5: case 6: return 4;
            case 10: case 11: case 12: return 8;
            default: return 0;
        }
    };
    auto skip_val = [&](auto & self, uint32_t t) -> bool {
        if (const size_t sz = scalar_sz(t)) return skip(sz);
        if (t == 8) { uint64_t l = 0; return rd(&l, 8) && l <= (1ull << 26) && skip(l); }
        if (t == 9) {
            uint32_t et = 0; uint64_t cnt = 0;
            if (!rd(&et, 4) || !rd(&cnt, 8) || cnt > (1ull << 26)) return false;
            if (const size_t esz = scalar_sz(et)) return skip(cnt * esz);
            for (uint64_t i = 0; i < cnt; i++) { if (!self(self, et)) return false; }
            return true;
        }
        return false;
    };

    char magic[4] = {};
    uint32_t version = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (!rd(magic, 4) || memcmp(magic, "GGUF", 4) != 0 || !rd(&version, 4) || version < 2 || version > 3 ||
        !rd(&n_tensors, 8) || !rd(&n_kv, 8) || n_tensors > (1ull << 20) || n_kv > (1ull << 20)) {
        hdr_close(f);
        return info;
    }

    uint64_t alignment = 32;
    auto ends_with = [](const std::string & s, const char * suf) -> bool {
        const size_t sl = strlen(suf);
        return s.size() >= sl && s.compare(s.size() - sl, sl, suf) == 0;
    };
    for (uint64_t i = 0; i < n_kv; i++) {
        std::string key;
        uint32_t vtype = 0;
        if (!rd_str(key) || !rd(&vtype, 4)) { hdr_close(f); return info; }
        auto rd_u32_like = [&](uint32_t & dst) -> bool {
            if (vtype == 4 || vtype == 5) return rd(&dst, 4);
            if (vtype == 10 || vtype == 11) { uint64_t v = 0; if (!rd(&v, 8)) return false; dst = (uint32_t) v; return true; }
            if (vtype == 9) {
                // Per-layer array (e.g. attention.head_count_kv): take max non-zero element.
                uint32_t et = 0; uint64_t cnt = 0;
                if (!rd(&et, 4) || !rd(&cnt, 8) || cnt > (1ull << 20)) return false;
                uint32_t best = 0;
                for (uint64_t k = 0; k < cnt; k++) {
                    uint32_t elem = 0;
                    if (et == 4 || et == 5) { if (!rd(&elem, 4)) return false; }
                    else if (et == 10 || et == 11) { uint64_t v = 0; if (!rd(&v, 8)) return false; elem = (uint32_t) v; }
                    else { if (!skip_val(skip_val, et)) return false; continue; }
                    if (elem > best) best = elem;
                }
                if (best > 0) dst = best;
                return true;
            }
            return skip_val(skip_val, vtype);
        };
        if (key == "general.alignment") {
            uint32_t a = 32;
            if (!rd_u32_like(a)) { hdr_close(f); return info; }
            if (a >= 4 && (a & (a - 1)) == 0) alignment = a;
        } else if (key == "general.architecture" && vtype == 8) {
            if (!rd_str(info.arch)) { hdr_close(f); return info; }
        } else if (key == "tokenwing.wv_format" || key == "general.wv_format") {
            info.is_wv_quant = true;
            if (!skip_val(skip_val, vtype)) { hdr_close(f); return info; }
        } else if (key == "tokenwing.wv_model_dir" && vtype == 8) {
            info.is_wv_quant = true;
            if (!rd_str(info.wv_model_dir)) { hdr_close(f); return info; }
        } else if (ends_with(key, ".expert_count")) {
            if (!rd_u32_like(info.n_experts)) { hdr_close(f); return info; }
        } else if (ends_with(key, ".expert_used_count")) {
            if (!rd_u32_like(info.n_used)) { hdr_close(f); return info; }
        } else if (ends_with(key, ".block_count")) {
            if (!rd_u32_like(info.n_layer)) { hdr_close(f); return info; }
        } else if (ends_with(key, ".full_attention_interval")) {
            if (!rd_u32_like(info.full_attn_interval)) { hdr_close(f); return info; }
        } else if (ends_with(key, ".context_length")) {
            if (!rd_u32_like(info.n_ctx_train)) { hdr_close(f); return info; }
        } else if (ends_with(key, ".embedding_length")) {
            if (!rd_u32_like(info.n_embd)) { hdr_close(f); return info; }
        } else if (ends_with(key, ".attention.head_count_kv")) {
            if (!rd_u32_like(info.n_head_kv)) { hdr_close(f); return info; }
        } else if (ends_with(key, ".attention.key_length")) {
            if (!rd_u32_like(info.head_k)) { hdr_close(f); return info; }
        } else if (ends_with(key, ".attention.value_length")) {
            if (!rd_u32_like(info.head_v)) { hdr_close(f); return info; }
        } else if (ends_with(key, ".attention.indexer.head_count")) {
            if (!rd_u32_like(info.indexer_n_head)) { hdr_close(f); return info; }
        } else if (ends_with(key, ".attention.indexer.key_length")) {
            if (!rd_u32_like(info.indexer_head_size)) { hdr_close(f); return info; }
        } else if (ends_with(key, ".attention.indexer.top_k")) {
            if (!rd_u32_like(info.indexer_top_k)) { hdr_close(f); return info; }
        } else if (ends_with(key, ".attention.indexer.kpool")) {
            if (!rd_u32_like(info.indexer_kpool)) { hdr_close(f); return info; }
        } else if (ends_with(key, ".ssm.conv_kernel")) {
            if (!rd_u32_like(info.ssm_d_conv)) { hdr_close(f); return info; }
        } else if (ends_with(key, ".ssm.inner_size")) {
            if (!rd_u32_like(info.ssm_d_inner)) { hdr_close(f); return info; }
        } else if (ends_with(key, ".ssm.state_size")) {
            if (!rd_u32_like(info.ssm_d_state)) { hdr_close(f); return info; }
        } else if (ends_with(key, ".ssm.time_step_rank")) {
            if (!rd_u32_like(info.ssm_dt_rank)) { hdr_close(f); return info; }
        } else if (ends_with(key, ".ssm.group_count")) {
            if (!rd_u32_like(info.ssm_n_group)) { hdr_close(f); return info; }
        } else if (ends_with(key, ".embedding_length_per_layer_input")) {
            if (!rd_u32_like(info.n_embd_ple)) { hdr_close(f); return info; }
            if (info.n_embd_ple > 0) info.has_ple = true;
        } else {
            if (!skip_val(skip_val, vtype)) { hdr_close(f); return info; }
        }
    }

    struct RawTensor { std::string name; uint64_t ne2 = 1; uint64_t offset = 0; uint32_t ttype = 0; bool is_exp = false; bool is_ple = false; };
    std::vector<RawTensor> tensors;
    tensors.reserve((size_t) n_tensors);
    std::vector<uint64_t> offsets;
    offsets.reserve((size_t) n_tensors + 1);

    uint32_t qsa_attn_tensors = 0;
    uint32_t moe_gate_tensors = 0;
    for (uint64_t i = 0; i < n_tensors; i++) {
        RawTensor rt;
        uint32_t n_dims = 0, ttype = 0;
        uint64_t ne[4] = {1, 1, 1, 1};
        if (!rd_str(rt.name) || !rd(&n_dims, 4) || n_dims == 0 || n_dims > 4) { hdr_close(f); return info; }
        for (uint32_t d = 0; d < n_dims; d++) { if (!rd(&ne[d], 8)) { hdr_close(f); return info; } }
        if (!rd(&ttype, 4) || !rd(&rt.offset, 8)) { hdr_close(f); return info; }
        rt.ne2 = ne[2];
        rt.ttype = ttype;
        rt.is_exp = (rt.name.find("_exps.weight") != std::string::npos && rt.ne2 > 1);
        rt.is_ple = (rt.name == "per_layer_token_embd.weight");
        if (rt.is_ple) info.has_ple = true;
        if (ttype >= 112 && ttype <= 117) info.is_wv_quant = true;   // GGML_TYPE_EXT0..EXT5 (WV-v5/v6)
        if (rt.name.find(".attn_q.weight") != std::string::npos) qsa_attn_tensors++;
        if (rt.name.find(".ffn_gate_exps.weight") != std::string::npos && rt.ne2 > 1) moe_gate_tensors++;
        offsets.push_back(rt.offset);
        tensors.push_back(std::move(rt));
    }

    const int64_t hdr_end = hdr_tell(f);
    hdr_close(f);
    if (hdr_end <= 0) return info;

    const uint64_t data_start = (((uint64_t) hdr_end) + alignment - 1) / alignment * alignment;
    if (data_start >= file_size) return info;
    const uint64_t data_bytes = file_size - data_start;
    info.total_weight_bytes = data_bytes;

    offsets.push_back(data_bytes);
    std::sort(offsets.begin(), offsets.end());
    offsets.erase(std::unique(offsets.begin(), offsets.end()), offsets.end());

    std::vector<double> pieces;
    for (const auto & rt : tensors) {
        auto it = std::upper_bound(offsets.begin(), offsets.end(), rt.offset);
        if (it == offsets.end() || *it <= rt.offset) continue;
        const uint64_t tbytes = *it - rt.offset;
        if (rt.is_ple) info.ple_bytes += tbytes;
        if (!rt.is_exp) continue;
        info.routed_expert_bytes += tbytes;
        const size_t p = (size_t) (((tbytes / rt.ne2) + 4095ull) / 4096ull * 4096ull);
        if (p >= 4096 && p <= (64u << 20)) pieces.push_back((double) p);
        if (info.n_experts == 0) info.n_experts = (uint32_t) rt.ne2;
    }

    info.dense_trunk_bytes = (info.total_weight_bytes > info.ple_bytes + info.routed_expert_bytes)
                             ? (info.total_weight_bytes - info.ple_bytes - info.routed_expert_bytes) : 0;
    info.n_moe_layers = moe_gate_tensors > 0 ? moe_gate_tensors : (info.n_experts > 1 ? info.n_layer : 0);
    if (info.arch == "qwen4exp") {
        const uint32_t interval = info.full_attn_interval > 0 ? info.full_attn_interval : 4u;
        if (qsa_attn_tensors > 0) info.n_qsa_layers = qsa_attn_tensors;
        else if (info.n_layer > 0) info.n_qsa_layers = info.n_layer / interval;
        info.n_gdn_layers = (info.n_layer >= info.n_qsa_layers) ? (info.n_layer - info.n_qsa_layers) : 0;
    } else {
        info.n_qsa_layers = qsa_attn_tensors > 0 ? qsa_attn_tensors : info.n_layer;
        info.n_gdn_layers = (info.n_layer >= info.n_qsa_layers) ? (info.n_layer - info.n_qsa_layers) : 0;
    }

    info.parsed = true;
    if (!pieces.empty()) {
        const size_t med = ((size_t) std::llround(median_of(pieces)) + 4095u) / 4096u * 4096u;
        info.piece_bytes  = std::max<size_t>(4096u, med);
        // 3 projections (gate, up, down) per expert per layer (or routed_expert_bytes / (n_moe_layers * n_experts)).
        if (info.n_moe_layers > 0 && info.n_experts > 0 && info.routed_expert_bytes > 0) {
            info.expert_bytes_per_layer = info.routed_expert_bytes / ((uint64_t) info.n_moe_layers * info.n_experts);
        } else {
            info.expert_bytes_per_layer = (uint64_t) info.piece_bytes * 3ull;
        }
    }
    return info;
}

// Encodes CPU indices (< GGML_MAX_N_THREADS, max 512) as an MSB-first hex mask matching common.cpp:parse_cpu_mask().
static std::string build_cpu_mask_hex(const std::vector<int> & cpus) {
    int max_c = -1;
    std::vector<bool> bits(GGML_MAX_N_THREADS, false);
    for (int c : cpus) {
        if (c >= 0 && c < GGML_MAX_N_THREADS && c < 512) {
            bits[c] = true;
            max_c = std::max(max_c, c);
        }
    }
    if (max_c < 0) return "";
    const int nibbles = (max_c / 4) + 1;
    static const char hex[] = "0123456789abcdef";
    std::string out = "0x";
    out.reserve(2 + nibbles);
    for (int d = nibbles - 1; d >= 0; d--) {
        const int base = d * 4;
        int v = (bits[base + 3] ? 8 : 0) | (bits[base + 2] ? 4 : 0) | (bits[base + 1] ? 2 : 0) | (bits[base] ? 1 : 0);
        out.push_back(hex[v]);
    }
    return out;
}

static std::vector<int> parse_cpulist(const std::string & s) {
    std::vector<int> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (tok.empty()) continue;
        const auto dash = tok.find('-');
        if (dash == std::string::npos) {
            out.push_back(std::atoi(tok.c_str()));
        } else {
            const int lo = std::atoi(tok.substr(0, dash).c_str());
            const int hi = std::atoi(tok.substr(dash + 1).c_str());
            for (int c = lo; c <= hi && c < 1024; c++) out.push_back(c);
        }
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

// Reads Linux cgroup v2 (`cpu.max` = "<quota> <period>") CPU ceiling, or 0 when uncapped.
static int parse_cgroup_cpu_cap(const std::string & cgroup_dir) {
    std::ifstream f(cgroup_dir + "/cpu.max");
    std::string sq;
    uint64_t period = 0;
    if (!(f >> sq >> period) || sq.empty() || sq == "max" || period == 0) return 0;
    const uint64_t quota = std::strtoull(sq.c_str(), nullptr, 10);
    return quota > 0 ? std::max(1, (int) ((quota + period - 1) / period)) : 0;
}

struct CpuTopology {
    int              logical_cores  = 1;
    int              physical_cores = 1;
    std::vector<int> phys_primary;      // 1 primary logical CPU per physical core (on memory-attached, allowed CPUs)
    std::vector<int> fast_primary;      // candidate subset (Intel P-core, ARM big-core, or Socket-0 NUMA; kept only if >5% faster)
    std::vector<int> fast_logical;      // all logical CPUs belonging to candidate fast cores
    std::string      fast_range;        // "0-N" when fast_logical is contiguous from 0, else ""
    std::string      fast_mask;         // hex mask of fast_primary (1 per physical core; handles HT, Arrow Lake, ARM, NUMA)
};

static void finalize_topology_masks(CpuTopology & topo, bool allow_masks = true) {
    std::sort(topo.fast_logical.begin(), topo.fast_logical.end());
    topo.fast_logical.erase(std::unique(topo.fast_logical.begin(), topo.fast_logical.end()), topo.fast_logical.end());
    std::sort(topo.fast_primary.begin(), topo.fast_primary.end());
    topo.fast_primary.erase(std::unique(topo.fast_primary.begin(), topo.fast_primary.end()), topo.fast_primary.end());
    topo.fast_range.clear();
    topo.fast_mask.clear();
    if (!allow_masks || topo.fast_primary.empty() || (int) topo.fast_primary.size() >= topo.physical_cores) {
        topo.fast_primary.clear();
        topo.fast_logical.clear();
        return;
    }
    if (!topo.fast_logical.empty() && topo.fast_logical.front() == 0 &&
        (int) topo.fast_logical.size() == topo.fast_logical.back() + 1) {
        topo.fast_range = "0-" + std::to_string(topo.fast_logical.back());
    }
    topo.fast_mask = build_cpu_mask_hex(topo.fast_primary);
}

// Platform-independent sysfs + cgroup topology parser (used live on Linux and fixture-tested in `--self-test` everywhere).
static void parse_sysfs_cpu_topology(const std::string & sys_devices, const std::string & cgroup_dir,
                                     const std::vector<int> & allowed_cpus, CpuTopology & topo) {
    std::vector<int> mem_cpus, node0_cpus;
    int mem_node_count = 0;
    {
        std::ifstream fmem(sys_devices + "/system/node/has_memory");
        std::string smem;
        if (std::getline(fmem, smem) && !smem.empty()) {
            const auto nodes = parse_cpulist(smem);
            mem_node_count = (int) nodes.size();
            for (size_t idx = 0; idx < nodes.size(); idx++) {
                std::ifstream fn(sys_devices + "/system/node/node" + std::to_string(nodes[idx]) + "/cpulist");
                std::string sn;
                if (std::getline(fn, sn)) {
                    for (int c : parse_cpulist(sn)) {
                        mem_cpus.push_back(c);
                        if (idx == 0) node0_cpus.push_back(c);
                    }
                }
            }
            std::sort(mem_cpus.begin(), mem_cpus.end());
            mem_cpus.erase(std::unique(mem_cpus.begin(), mem_cpus.end()), mem_cpus.end());
            std::sort(node0_cpus.begin(), node0_cpus.end());
        }
    }

    std::ifstream fon(sys_devices + "/system/cpu/online");
    std::string son;
    std::getline(fon, son);
    std::vector<int> online = !son.empty() ? parse_cpulist(son) : std::vector<int>{};
    if (!allowed_cpus.empty()) {
        std::vector<int> inter;
        for (int c : online) {
            if (std::binary_search(allowed_cpus.begin(), allowed_cpus.end(), c)) inter.push_back(c);
        }
        online.swap(inter);
    }
    if (!online.empty()) topo.logical_cores = (int) online.size();

    for (int c : online) {
        if (!mem_cpus.empty() && !std::binary_search(mem_cpus.begin(), mem_cpus.end(), c)) continue;
        std::ifstream fsib(sys_devices + "/system/cpu/cpu" + std::to_string(c) + "/topology/thread_siblings_list");
        std::string ssib;
        if (std::getline(fsib, ssib)) {
            int first_allowed = -1;
            for (int s : parse_cpulist(ssib)) {
                if (std::binary_search(online.begin(), online.end(), s)) { first_allowed = s; break; }
            }
            if (first_allowed == c && c < GGML_MAX_N_THREADS) topo.phys_primary.push_back(c);
        } else if (c < GGML_MAX_N_THREADS) {
            topo.phys_primary.push_back(c);
        }
    }
    if (!topo.phys_primary.empty()) topo.physical_cores = (int) topo.phys_primary.size();

    const int cg_cap = parse_cgroup_cpu_cap(cgroup_dir);
    if (cg_cap > 0) {
        topo.physical_cores = std::min(topo.physical_cores, cg_cap);
        topo.logical_cores  = std::min(topo.logical_cores, cg_cap);
        if ((int) topo.phys_primary.size() > cg_cap) topo.phys_primary.resize((size_t) cg_cap);
    }

    // Candidate 1: Intel x86 hybrid (`cpu_core/cpus` + `cpu_atom/cpus`).
    std::ifstream fp(sys_devices + "/cpu_core/cpus"), fe(sys_devices + "/cpu_atom/cpus");
    std::string sp, se;
    std::getline(fp, sp); std::getline(fe, se);
    if (!sp.empty() && !se.empty()) {
        for (int c : parse_cpulist(sp)) {
            if (c < GGML_MAX_N_THREADS && std::binary_search(online.begin(), online.end(), c)) {
                topo.fast_logical.push_back(c);
                if (std::binary_search(topo.phys_primary.begin(), topo.phys_primary.end(), c)) {
                    topo.fast_primary.push_back(c);
                }
            }
        }
    } else {
        // Candidate 2: ARM64 big.LITTLE / DynamIQ (`cpu_capacity`, e.g. DGX Spark GB10 X925+A725, Snapdragon, RK3588).
        int lo_cap = 1 << 30, hi_cap = 0;
        std::vector<std::pair<int, int>> caps;
        for (int c : topo.phys_primary) {
            std::ifstream fc(sys_devices + "/system/cpu/cpu" + std::to_string(c) + "/cpu_capacity");
            int cap = 0;
            if (fc >> cap && cap > 0) {
                lo_cap = std::min(lo_cap, cap);
                hi_cap = std::max(hi_cap, cap);
                caps.push_back({ c, cap });
            }
        }
        if (hi_cap > 0 && lo_cap < hi_cap) {
            for (const auto & kv : caps) {
                if (kv.second == hi_cap) {
                    topo.fast_primary.push_back(kv.first);
                    topo.fast_logical.push_back(kv.first);
                }
            }
        } else if (mem_node_count > 1 && !node0_cpus.empty()) {
            // Candidate 3: Multi-socket NUMA (Socket 0 local cores vs cross-socket; kept only if measured >5% faster).
            for (int c : topo.phys_primary) {
                if (std::binary_search(node0_cpus.begin(), node0_cpus.end(), c)) {
                    topo.fast_primary.push_back(c);
                }
            }
        }
    }
    finalize_topology_masks(topo, true);
}

static CpuTopology discover_cpu_topology() {
    CpuTopology topo;
    topo.physical_cores = std::max(1, (int) common_cpu_get_num_physical_cores());
    topo.logical_cores  = std::max(topo.physical_cores, (int) std::thread::hardware_concurrency());

#ifdef _WIN32
    topo.logical_cores = std::max<int>(topo.logical_cores, (int) GetActiveProcessorCount(ALL_PROCESSOR_GROUPS));
    const WORD n_groups = GetActiveProcessorGroupCount();
    DWORD_PTR proc_mask = 0, sys_mask = 0;
    const bool has_proc_mask = (n_groups <= 1) && (GetProcessAffinityMask(GetCurrentProcess(), &proc_mask, &sys_mask) != 0) && proc_mask != 0;

    bool check_eff_class = false;
#if defined(_M_X64) || defined(_M_IX86)
    int id[4] = {};
    __cpuid(id, 0);
    char vendor[13] = {};
    memcpy(vendor, &id[1], 4); memcpy(vendor + 4, &id[3], 4); memcpy(vendor + 8, &id[2], 4);
    check_eff_class = (strcmp(vendor, "GenuineIntel") == 0);   // AMD Zen 5c carries EfficiencyClass < Zen 5
#elif defined(_M_ARM64)
    check_eff_class = true;                                    // Snapdragon / Windows-on-ARM big.LITTLE
#endif

    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
    if (len > 0) {
        std::vector<char> buf(len);
        if (GetLogicalProcessorInformationEx(RelationProcessorCore, (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX) buf.data(), &len)) {
            int lo_cls = 255, hi_cls = 0, phys_total = 0;
            for (DWORD off = 0; off < len;) {
                auto * p = (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX) (buf.data() + off);
                bool core_allowed = false;
                for (WORD g = 0; g < p->Processor.GroupCount; g++) {
                    const WORD grp = p->Processor.GroupMask[g].Group;
                    const KAFFINITY m = p->Processor.GroupMask[g].Mask & (has_proc_mask && grp == 0 ? (KAFFINITY) proc_mask : ~(KAFFINITY) 0);
                    for (int b = 0; b < (int) (8 * sizeof(KAFFINITY)); b++) {
                        if (m & ((KAFFINITY) 1 << b)) {
                            const int cpu = (int) grp * 64 + b;
                            if (!core_allowed && cpu < GGML_MAX_N_THREADS) topo.phys_primary.push_back(cpu);
                            core_allowed = true;
                            break;
                        }
                    }
                }
                if (core_allowed) {
                    lo_cls = std::min<int>(lo_cls, p->Processor.EfficiencyClass);
                    hi_cls = std::max<int>(hi_cls, p->Processor.EfficiencyClass);
                    phys_total++;
                }
                off += p->Size;
            }
            if (phys_total > 0) topo.physical_cores = phys_total;
            if (has_proc_mask) {
                int allowed_log = 0;
                for (int b = 0; b < (int) (8 * sizeof(DWORD_PTR)); b++) { if (proc_mask & ((DWORD_PTR) 1 << b)) allowed_log++; }
                if (allowed_log > 0) topo.logical_cores = allowed_log;
            }
            if (check_eff_class && lo_cls < hi_cls) {
                for (DWORD off = 0; off < len;) {
                    auto * p = (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX) (buf.data() + off);
                    if (p->Processor.EfficiencyClass == hi_cls) {
                        bool got_primary = false;
                        for (WORD g = 0; g < p->Processor.GroupCount; g++) {
                            const WORD grp = p->Processor.GroupMask[g].Group;
                            const KAFFINITY m = p->Processor.GroupMask[g].Mask & (has_proc_mask && grp == 0 ? (KAFFINITY) proc_mask : ~(KAFFINITY) 0);
                            for (int b = 0; b < (int) (8 * sizeof(KAFFINITY)); b++) {
                                if (m & ((KAFFINITY) 1 << b)) {
                                    const int cpu = (int) grp * 64 + b;
                                    if (cpu < GGML_MAX_N_THREADS) {
                                        topo.fast_logical.push_back(cpu);
                                        if (!got_primary) { topo.fast_primary.push_back(cpu); got_primary = true; }
                                    }
                                }
                            }
                        }
                    }
                    off += p->Size;
                }
            }
        }
    }
    // ggml on Windows uses single-group 64-bit SetThreadAffinityMask; never emit --cpu-mask on >64-CPU multi-group hosts.
    finalize_topology_masks(topo, n_groups <= 1 && topo.logical_cores <= 64);
#elif defined(__linux__)
    std::vector<int> allowed;
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof(set), &set) == 0) {
        for (int c = 0; c < CPU_SETSIZE; c++) { if (CPU_ISSET(c, &set)) allowed.push_back(c); }
    }
    parse_sysfs_cpu_topology("/sys/devices", "/sys/fs/cgroup", allowed, topo);
#elif defined(__APPLE__)
    int pcpu = 0;
    size_t sz = sizeof(int);
    if (sysctlbyname("hw.physicalcpu", &pcpu, &sz, nullptr, 0) == 0 && pcpu > 0) topo.physical_cores = pcpu;
    finalize_topology_masks(topo, false);   // macOS QoS schedules P-cores automatically without explicit affinity
#else
    finalize_topology_masks(topo, false);
#endif
    return topo;
}

struct StorageProbe {
    bool   readable          = false;
    int    io_threads        = 8;
    int    qd_knee           = 8;     // measured volume queue-depth knee
    double rd_gbps[6]        = {};
    double rd_spread[6]      = {};
    double io_cpu_cores      = 0.0;
    double latency_us        = 0.0;   // lone single-piece read latency at QD=1
    double lambda_nvme_us    = 100.0; // affine large-block latency intercept (us)
    double d_nvme_gbps       = 3.2;   // affine large-block asymptotic bandwidth (GB/s)
    // Step 2: Small-block (8 KiB / 32 KiB) unbuffered random Direct-I/O probe for QSA KV fetches
    bool   kv_small_probed   = false;
    double kv_8k_latency_us  = 0.0;   // lone 8 KiB Direct-I/O read latency (us)
    double kv_8k_gbps        = 0.0;   // 8 KiB saturated Direct-I/O rate (GB/s)
    double kv_32k_latency_us = 0.0;   // lone 32 KiB Direct-I/O read latency (us)
    double kv_32k_gbps       = 0.0;   // 32 KiB saturated Direct-I/O rate (GB/s)
    double lambda_nvme_8k_us = 95.0;  // affine small-block latency intercept (us)
    double d_nvme_8k_gbps    = 2.0;   // affine small-block bandwidth slope (GB/s)
};

// Synchronized single-window read probe across `qd` concurrent Direct-I/O readers.
// Every worker opens its handle and aligned buffer BEFORE signaling ready, then starts & stops on one shared deadline,
// recording both bytes transferred and OS thread CPU seconds (`read_cores`).
static bool probe_qd_once(const std::string & path, size_t blk, int qd, double seconds, uint64_t pass_seed,
                          double * out_gbps, double * out_cores) {
    struct WorkerInit {
        bool ok = false;
        uint64_t bytes = 0;
        double cpu_s = 0.0;
    };
    std::vector<WorkerInit> state(qd);
    std::mutex mtx;
    std::condition_variable cv_ready, cv_go;
    int ready_cnt = 0;
    bool go = false, abort_run = false;
    std::chrono::steady_clock::time_point deadline;

    std::vector<std::thread> workers;
    workers.reserve(qd);
    for (int i = 0; i < qd; i++) {
        workers.emplace_back([&, i] {
#ifdef _WIN32
            const std::wstring wp = utf8_to_wide(path);
            HANDLE h = CreateFileW(wp.c_str(), GENERIC_READ,
                                   FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                   nullptr, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING, nullptr);
            LARGE_INTEGER fsz{};
            const bool h_ok = (h != INVALID_HANDLE_VALUE) && GetFileSizeEx(h, &fsz) && (uint64_t) fsz.QuadPart > 2 * blk;
            const uint64_t size = h_ok ? (uint64_t) fsz.QuadPart : 0;
            void * buf = h_ok ? VirtualAlloc(nullptr, blk, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) : nullptr;
            const bool init_ok = h_ok && buf != nullptr;
#else
            int fd = -1;
            bool drop_cache = false;
#if defined(O_DIRECT)
            fd = open(path.c_str(), O_RDONLY | O_DIRECT);
#endif
            if (fd < 0) {
                fd = open(path.c_str(), O_RDONLY);
                drop_cache = (fd >= 0);
#ifdef __APPLE__
                if (fd >= 0) { fcntl(fd, F_NOCACHE, 1); drop_cache = false; }
#endif
            }
            struct stat st{};
            const bool f_ok = (fd >= 0) && (fstat(fd, &st) == 0) && (uint64_t) st.st_size > 2 * blk;
            const uint64_t size = f_ok ? (uint64_t) st.st_size : 0;
            void * buf = nullptr;
            const bool init_ok = f_ok && (posix_memalign(&buf, 4096, blk) == 0) && buf != nullptr;
#endif
            {
                std::lock_guard<std::mutex> lk(mtx);
                state[i].ok = init_ok;
                if (!init_ok) abort_run = true;
                if (++ready_cnt == qd) cv_ready.notify_one();
            }
            {
                std::unique_lock<std::mutex> lk(mtx);
                cv_go.wait(lk, [&] { return go; });
            }

            if (init_ok && !abort_run) {
                uint64_t rng = 0x9e3779b97f4a7c15ull ^ (pass_seed + (uint64_t) (i + 1) * 0xbf58476d1ce4e5b9ull);
                const uint64_t n_blocks = (size - blk) / 4096ull;
                const double cpu0 = thread_cpu_seconds();
                uint64_t total_b = 0;
                bool read_ok = true;
                while (std::chrono::steady_clock::now() < deadline) {
                    rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
                    const uint64_t off = (rng % (n_blocks ? n_blocks : 1)) * 4096ull;
#ifdef _WIN32
                    OVERLAPPED ov{};
                    ov.Offset     = (DWORD) (off & 0xffffffffu);
                    ov.OffsetHigh = (DWORD) (off >> 32);
                    DWORD got = 0;
                    if (!ReadFile(h, buf, (DWORD) blk, &got, &ov) || got == 0) { read_ok = false; break; }
                    total_b += got;
#else
                    const ssize_t got = pread(fd, buf, blk, (off_t) off);
                    if (got <= 0) { read_ok = false; break; }
#if defined(POSIX_FADV_DONTNEED) && !defined(__APPLE__)
                    if (drop_cache) (void) posix_fadvise(fd, (off_t) off, got, POSIX_FADV_DONTNEED);
#endif
                    total_b += (uint64_t) got;
#endif
                }
                state[i].cpu_s = std::max(0.0, thread_cpu_seconds() - cpu0);
                state[i].bytes = total_b;
                state[i].ok    = read_ok && total_b > 0;
            }

#ifdef _WIN32
            if (buf) VirtualFree(buf, 0, MEM_RELEASE);
            if (h != INVALID_HANDLE_VALUE) CloseHandle(h);
#else
            if (buf) free(buf);
            if (fd >= 0) close(fd);
#endif
        });
    }

    {
        std::unique_lock<std::mutex> lk(mtx);
        cv_ready.wait(lk, [&] { return ready_cnt == qd; });
    }
    const auto t0 = std::chrono::steady_clock::now();
    {
        std::lock_guard<std::mutex> lk(mtx);
        deadline = t0 + std::chrono::duration_cast<std::chrono::steady_clock::duration>(std::chrono::duration<double>(seconds));
        go = true;
    }
    cv_go.notify_all();
    for (auto & w : workers) w.join();
    const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (abort_run || wall <= 0.0) return false;

    uint64_t sum_bytes = 0;
    double   sum_cpu   = 0.0;
    for (const auto & s : state) {
        if (!s.ok) return false;
        sum_bytes += s.bytes;
        sum_cpu   += s.cpu_s;
    }
    *out_gbps  = (double) sum_bytes / wall / 1e9;
    *out_cores = sum_cpu / wall;
    return true;
}

// 3 alternating forward/reverse passes (eliminates monotonic SLC/thermal drift & single-pass 30% knee noise).
// On slow media (< 150 MB/s at QD=1: spinning HDDs, USB thumb drives, throttled shares), caps probing at QD <= 4
// so 32-thread synchronous reads never stall for 10-20s or thrash disk heads.
static StorageProbe probe_storage(const std::string & path, size_t piece, int phys_cores) {
    StorageProbe res;
    if (path.empty()) return res;
    static constexpr int qds[6] = { 1, 2, 4, 8, 16, 32 };
    static constexpr int passes = 3;
    std::vector<double> rates[6], cores[6];

    // Check QD=1 first to detect slow HDD / USB media (< 0.15 GB/s).
    double g0 = 0.0, c0 = 0.0;
    if (!probe_qd_once(path, piece, 1, 0.07, 11ull, &g0, &c0)) return res;
    const int n_qds = (g0 < 0.15) ? 3 : 6;   // QD={1,2,4} on slow media, full QD={1..32} on SSD/NVMe

    for (int p = 0; p < passes; p++) {
        for (int step = 0; step < n_qds; step++) {
            const int j = (p % 2 == 0) ? step : (n_qds - 1 - step);
            if (p == 0 && j == 0) {
                rates[0].push_back(g0);
                cores[0].push_back(c0);
                continue;
            }
            double gbps = 0.0, cpu_c = 0.0;
            if (!probe_qd_once(path, piece, qds[j], 0.07, (uint64_t) (p * 97 + j * 13), &gbps, &cpu_c)) {
                return res;
            }
            rates[j].push_back(gbps);
            cores[j].push_back(cpu_c);
        }
    }

    int top_j = 0;
    for (int j = 0; j < n_qds; j++) {
        res.rd_gbps[j] = median_of(rates[j]);
        const auto mm  = std::minmax_element(rates[j].begin(), rates[j].end());
        res.rd_spread[j] = 0.5 * (*mm.second - *mm.first);
        if (res.rd_gbps[j] > res.rd_gbps[top_j]) top_j = j;
    }
    for (int j = n_qds; j < 6; j++) {
        res.rd_gbps[j]   = res.rd_gbps[n_qds - 1];
        res.rd_spread[j] = res.rd_spread[n_qds - 1];
    }
    if (res.rd_gbps[top_j] <= 0.0) return res;

    res.readable = true;
    res.latency_us = res.rd_gbps[0] > 0.0 ? ((double) piece / (res.rd_gbps[0] * 1e9)) * 1e6 : 0.0;

    const double top_rate = res.rd_gbps[top_j];
    const int min_readers = (phys_cores <= 4 || n_qds == 3) ? 2 : 4;
    const int max_readers = (n_qds == 3) ? 4 : 16;
    int chosen_j = top_j;
    for (int j = 0; j < n_qds; j++) {
        const double tol = std::min(res.rd_spread[j] + res.rd_spread[top_j], 0.08 * top_rate);
        if (res.rd_gbps[j] + tol >= 0.95 * top_rate) {
            chosen_j = j;
            break;
        }
    }
    res.io_threads = std::min(max_readers, std::max(min_readers, qds[chosen_j]));
    res.qd_knee    = res.io_threads;
    int io_idx = 0;
    for (int j = 0; j < n_qds; j++) { if (qds[j] <= res.io_threads) io_idx = j; }
    res.io_cpu_cores = median_of(cores[io_idx]);
    res.d_nvme_gbps  = std::max(0.05, res.rd_gbps[top_j]);
    // Approximate large-block affine intercept from lone QD=1 piece time minus saturated b/D.
    res.lambda_nvme_us = std::max(10.0, res.latency_us - ((double) piece / (res.d_nvme_gbps * 1e9)) * 1e6);

    // Step 2: Small-block (8 KiB / 32 KiB) unbuffered random Direct-I/O probe (< 0.35s extra).
    // QSA KV fetches are latency- (lambda_nvme_8k) dominated; NEVER opens CreateFileMapping/mmap on Windows NTFS.
    double g8_qd1 = 0.0, c8_qd1 = 0.0, g32_qd1 = 0.0, c32_qd1 = 0.0;
    const int kv_qd_sat = std::max(1, std::min(4, res.qd_knee));
    if (probe_qd_once(path, 8192u, 1, 0.07, 701ull, &g8_qd1, &c8_qd1) && g8_qd1 > 0.0 &&
        probe_qd_once(path, 32768u, 1, 0.07, 709ull, &g32_qd1, &c32_qd1) && g32_qd1 > 0.0) {
        double g8_sat = g8_qd1, c8_sat = c8_qd1, g32_sat = g32_qd1, c32_sat = c32_qd1;
        if (kv_qd_sat > 1) {
            (void) probe_qd_once(path, 8192u,  kv_qd_sat, 0.06, 719ull, &g8_sat,  &c8_sat);
            (void) probe_qd_once(path, 32768u, kv_qd_sat, 0.06, 727ull, &g32_sat, &c32_sat);
        }
        res.kv_small_probed   = true;
        res.kv_8k_latency_us  = (8192.0  / (g8_qd1  * 1e9)) * 1e6;
        res.kv_32k_latency_us = (32768.0 / (g32_qd1 * 1e9)) * 1e6;
        res.kv_8k_gbps        = std::max(g8_qd1, g8_sat);
        res.kv_32k_gbps       = std::max(g32_qd1, g32_sat);
        // Two-point affine fit through (8 KiB, t8) and (32 KiB, t32): t(b) = lambda_nvme_8k + b / D_nvme_8k.
        const double dt_us = res.kv_32k_latency_us - res.kv_8k_latency_us;
        if (dt_us > 1.0) {
            res.d_nvme_8k_gbps    = std::max(0.05, (24576.0 / (dt_us * 1e-6)) / 1e9);
            res.lambda_nvme_8k_us = std::max(5.0, res.kv_8k_latency_us - (8192.0 / (res.d_nvme_8k_gbps * 1e9)) * 1e6);
        } else {
            res.d_nvme_8k_gbps    = std::max(0.05, res.kv_32k_gbps);
            res.lambda_nvme_8k_us = std::max(5.0, res.kv_8k_latency_us);
        }
    }
    return res;
}

// Populates Q4_K blocks (144 bytes each: fp16 d, fp16 dmin, 12B scales, 128B nibbles) with deterministic non-zero bits
// so OS zero-page / Windows Memory Compression cannot compress the buffer, while keeping all FP16 scales normal & finite.
static void fill_q4k_noncompressible(void * dst, size_t nbytes, uint64_t seed) {
    auto * p = static_cast<uint8_t *>(dst);
    uint64_t s = seed ? seed : 0x2545f4914f6cdd1dull;
    const size_t n_blocks = nbytes / 144;
    for (size_t b = 0; b < n_blocks; b++) {
        uint8_t * blk = p + b * 144;
        const uint16_t d    = 0x2c00u;   // 0.0625 in IEEE-754 FP16 (exact normal, zero NaN/denormal risk)
        const uint16_t dmin = 0x2800u;   // 0.03125 in IEEE-754 FP16
        memcpy(blk + 0, &d, 2);
        memcpy(blk + 2, &dmin, 2);
        for (size_t off = 4; off < 144; off += 8) {
            s ^= s << 13; s ^= s >> 7; s ^= s << 17;
            memcpy(blk + off, &s, std::min<size_t>(8, 144 - off));
        }
    }
}

// GB/s one GPU reads quantized weights at: four 4096 x 28672 Q4_K matrices (~66 MB each, more than any GPU cache) times a
// vector on that GPU, the median of the runs in `seconds`. 0 when the GPU cannot take them. The engine fills the fastest
// memory first, so the caller ranks the cards by this
static double gpu_gbps(ggml_backend_dev_t d, double seconds) {
    const int64_t K = 4096, N = 28672, M = 4;
    ggml_init_params ip = { /*.mem_size =*/ 16*ggml_tensor_overhead() + ggml_graph_overhead(), /*.mem_buffer =*/ nullptr, /*.no_alloc =*/ true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * x = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, K);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    size_t bytes = 0;
    for (int i = 0; i < M; i++) {
        ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, K, N);
        bytes += ggml_nbytes(w);
        ggml_build_forward_expand(gf, ggml_mul_mat(ctx, w, x));
    }
    double gbps = 0;
    ggml_backend_t be = ggml_backend_dev_init(d, nullptr);
    ggml_backend_buffer_t buf = be ? ggml_backend_alloc_ctx_tensors(ctx, be) : nullptr;
    if (buf) {
        ggml_backend_buffer_clear(buf, 0);
        ggml_backend_graph_compute(be, gf);   // warm-up
        std::vector<double> runs;
        const auto t0 = std::chrono::steady_clock::now();
        do {
            const auto a = std::chrono::steady_clock::now();
            ggml_backend_graph_compute(be, gf);
            ggml_backend_synchronize(be);
            runs.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - a).count());
        } while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < seconds || runs.size() < 3);
        gbps = bytes/median_of(std::move(runs))/1e9;
        ggml_backend_buffer_free(buf);
    }
    if (be) { ggml_backend_free(be); }
    ggml_free(ctx);
    return gbps;
}

struct TuneGpuInfo {
    std::string name;
    size_t      mib  = 0;
    double      gbps = 0.0;
};

// Host RAM discovery (total physical + available RAM, respecting Linux cgroup v2 memory.max when set).
struct HostRamInfo {
    uint64_t total_bytes = 32ull << 30;
    uint64_t avail_bytes = 24ull << 30;
    bool     is_windows  = false;
};

static HostRamInfo discover_host_ram() {
    HostRamInfo r;
#ifdef _WIN32
    r.is_windows = true;
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) {
        r.total_bytes = (uint64_t) ms.ullTotalPhys;
        r.avail_bytes = (uint64_t) ms.ullAvailPhys;
    }
#elif defined(__linux__)
    std::ifstream f("/proc/meminfo");
    std::string line;
    uint64_t mem_total = 0, mem_avail = 0;
    while (std::getline(f, line)) {
        uint64_t kb = 0;
        if (sscanf(line.c_str(), "MemTotal: %llu kB", (unsigned long long *) &kb) == 1) mem_total = kb * 1024ull;
        else if (sscanf(line.c_str(), "MemAvailable: %llu kB", (unsigned long long *) &kb) == 1) mem_avail = kb * 1024ull;
    }
    if (mem_total > 0) r.total_bytes = mem_total;
    if (mem_avail > 0) r.avail_bytes = mem_avail;
    std::ifstream fc("/sys/fs/cgroup/memory.max");
    std::string sm;
    if (fc >> sm && sm != "max") {
        const uint64_t cap = std::strtoull(sm.c_str(), nullptr, 10);
        if (cap > 0) {
            r.total_bytes = std::min(r.total_bytes, cap);
            r.avail_bytes = std::min(r.avail_bytes, cap);
        }
    }
#elif defined(__APPLE__)
    uint64_t mem = 0;
    size_t sz = sizeof(mem);
    if (sysctlbyname("hw.memsize", &mem, &sz, nullptr, 0) == 0 && mem > 0) {
        r.total_bytes = mem;
        r.avail_bytes = (mem * 3) / 4;
    }
#endif
    return r;
}

// Lightweight WV-v6.4 / NVFP4 Qwen4 safetensors directory inspector (parses config.json + sums shard sizes).
static GgufModelInfo inspect_wv_dir(const std::string & dir) {
    GgufModelInfo info;
    if (dir.empty()) return info;
    namespace fs = std::filesystem;
    std::error_code ec;
    if (!fs::is_directory(dir, ec)) return info;

    std::string cfg_txt;
    {
        std::ifstream f(fs::path(dir) / "config.json");
        if (f) {
            std::ostringstream ss;
            ss << f.rdbuf();
            cfg_txt = ss.str();
        }
    }
    auto find_u32 = [&](const char * key, uint32_t def) -> uint32_t {
        const std::string pat = std::string("\"") + key + "\"";
        const size_t pos = cfg_txt.find(pat);
        if (pos == std::string::npos) return def;
        const size_t col = cfg_txt.find(':', pos + pat.size());
        if (col == std::string::npos) return def;
        const char * p = cfg_txt.c_str() + col + 1;
        while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') p++;
        if (*p < '0' || *p > '9') return def;
        return (uint32_t) std::strtoul(p, nullptr, 10);
    };

    info.arch               = "qwen4exp";
    info.is_wv_quant        = true;
    info.n_layer            = find_u32("num_hidden_layers", 40u);
    info.full_attn_interval = find_u32("full_attention_interval", 4u);
    info.n_qsa_layers       = info.n_layer / std::max(1u, info.full_attn_interval);
    info.n_gdn_layers       = info.n_layer - info.n_qsa_layers;
    info.n_ctx_train        = find_u32("max_position_embeddings", 262144u);
    info.n_embd             = find_u32("hidden_size", 2048u);
    info.n_head_kv          = find_u32("num_key_value_heads", 2u);
    info.head_k             = find_u32("head_dim", 256u);
    info.head_v             = info.head_k;
    info.indexer_head_size  = find_u32("indexer_head_dim", 128u);
    info.indexer_top_k      = find_u32("indexer_top_k", 512u);
    info.indexer_kpool      = find_u32("indexer_kpool", 4u);
    info.n_experts          = find_u32("num_experts", 256u);
    info.n_used             = find_u32("num_experts_per_tok", 8u);
    info.n_moe_layers       = info.n_layer;
    info.n_embd_ple         = find_u32("per_layer_input_dim", 256u);
    info.has_ple            = info.n_embd_ple > 0;

    uint64_t non_ple_st = 0, ple_q4_st = 0, ple_other_st = 0;
    for (const auto & entry : fs::directory_iterator(dir, ec)) {
        if (!entry.is_regular_file(ec)) continue;
        const std::string fn = entry.path().filename().string();
        if (fn.size() >= 12 && fn.compare(fn.size() - 12, 12, ".safetensors") == 0) {
            const uint64_t sz = entry.file_size(ec);
            if (fn.find("vision") != std::string::npos) {
                continue; // optional vision encoder is not part of the text WV VRAM footprint
            }
            if (fn.find("ple_q4") != std::string::npos) {
                ple_q4_st += sz;
            } else if (fn.find("ple") != std::string::npos || fn.find("per_layer") != std::string::npos) {
                ple_other_st += sz;
            } else {
                non_ple_st += sz;
            }
        }
    }
    // Prefer ple_q4_0.safetensors when both ple_q4_0 and ple_q8_0 exist (wv_runtime_core only maps ple_q4_0).
    const uint64_t ple_st = ple_q4_st > 0 ? ple_q4_st : ple_other_st;
    const uint64_t total_st = non_ple_st + ple_st;
    if (total_st == 0) return info;
    info.total_weight_bytes  = total_st;
    info.ple_bytes           = ple_st;
    if (ple_st > 0) info.has_ple = true;
    const uint64_t non_ple   = non_ple_st > 0 ? non_ple_st : total_st;
    // Approximate dense trunk (~18%) vs routed experts (~82%) for WV safetensors when per-tensor index isn't parsed.
    info.dense_trunk_bytes   = (non_ple * 18ull) / 100ull;
    info.routed_expert_bytes = non_ple - info.dense_trunk_bytes;
    if (info.n_moe_layers > 0 && info.n_experts > 0) {
        info.expert_bytes_per_layer = info.routed_expert_bytes / ((uint64_t) info.n_moe_layers * info.n_experts);
        info.piece_bytes = (size_t) std::max<uint64_t>(4096ull, ((info.expert_bytes_per_layer / 3ull + 4095ull) / 4096ull) * 4096ull);
    }
    info.parsed = true;
    return info;
}

static bool is_wv_checkpoint_dir(const std::filesystem::path & dir) {
    std::error_code ec;
    if (dir.empty() || !std::filesystem::is_directory(dir, ec)) return false;
    return std::filesystem::is_regular_file(dir / "embed_head_global.safetensors", ec) ||
           std::filesystem::is_regular_file(dir / "model_layer_00.safetensors", ec);
}

// Resolve a WV checkpoint directory from explicit --wv-model-dir, a launcher GGUF's tokenwing.wv_model_dir
// (including portable "." relative to the GGUF's folder), or sibling WV safetensors next to model_file.
static std::string resolve_wv_dir_for_model(
        const std::string & model_file,
        const std::string & explicit_wv_dir,
        const GgufModelInfo & gguf_info) {
    namespace fs = std::filesystem;
    std::error_code ec;
    if (!explicit_wv_dir.empty()) return explicit_wv_dir;
    const fs::path parent = model_file.empty() ? fs::path() : fs::path(model_file).parent_path();
    if (!gguf_info.wv_model_dir.empty()) {
        fs::path cand(gguf_info.wv_model_dir);
        if (cand.is_relative() && !parent.empty()) {
            const fs::path joined = (parent / cand).lexically_normal();
            if (is_wv_checkpoint_dir(joined)) return joined.string();
        }
        if (is_wv_checkpoint_dir(cand)) return cand.string();
    }
    if (!parent.empty() && is_wv_checkpoint_dir(parent)) {
        return parent.string();
    }
    return "";
}

// Choose a large (>=64 MiB) sibling safetensors file for Direct-I/O storage probing when model_file is a tiny
// (~15 MB) vocab-only .wv-launcher.gguf so storage bandwidth/latency is still measured on the real drive.
static std::string pick_storage_probe_file(const std::string & model_file, const std::string & wv_dir) {
    namespace fs = std::filesystem;
    std::error_code ec;
    const uint64_t cur_sz = model_file.empty() ? 0 : fs::file_size(model_file, ec);
    if (cur_sz >= (64ull << 20) || wv_dir.empty()) return model_file;
    std::string best = model_file;
    uint64_t best_sz = cur_sz;
    for (const auto & entry : fs::directory_iterator(wv_dir, ec)) {
        if (!entry.is_regular_file(ec)) continue;
        const std::string fn = entry.path().filename().string();
        if (fn.size() >= 12 && fn.compare(fn.size() - 12, 12, ".safetensors") == 0) {
            const uint64_t sz = entry.file_size(ec);
            if (sz > best_sz) {
                best_sz = sz;
                best = entry.path().string();
            }
        }
    }
    return best;
}

// Step 1: 3-Pool QSA KV Metadata Decomposition for Qwen4 / QFN (GDN + QSA).
struct QsaKvPools {
    bool     is_qsa_hybrid         = false;
    uint32_t n_qsa_layers          = 0;
    uint32_t n_gdn_layers          = 0;
    uint32_t kpool                 = 4;       // 4-token QSA micro-blocks
    uint32_t indexer_budget_tokens = 2048;    // top-512 blocks * 4 tokens = 2,048 tokens
    uint32_t v_kv_hot_min_tokens   = 4096;    // 2 * indexer_budget strictly required in VRAM
    uint64_t b_gdn_state           = 0;       // always VRAM, fixed (~60 MiB regardless of -c)
    uint64_t b_idx_k_per_tok       = 0;       // compressed 4-token QSA indexer keys (640 B/tok BF16, 320 B/tok FP8 on 10L QSA)
    uint64_t b_qsa_kv_per_tok      = 0;       // tierable raw QSA K+V (20 KiB/tok BF16, 10 KiB/tok FP8 on 10L QSA)
    uint64_t b_idx_k_total         = 0;       // always VRAM, NEVER offloaded
    uint64_t b_qsa_kv_total        = 0;       // tierable across VRAM / RAM / NVMe
    uint64_t b_kv_hot_min          = 0;       // 4,096 tok * b_qsa_kv_per_tok (80 MiB BF16 on 10L QSA)
    uint64_t b_microblock_layer    = 8192;    // 4-token micro-block per QSA layer (8 KiB BF16 / 4 KiB FP8, native 4K aligned)
};

static QsaKvPools compute_qsa_kv_pools(const GgufModelInfo & gm, uint32_t ctx_tokens, bool kv_fp8) {
    QsaKvPools p;
    const bool is_q4 = (gm.arch == "qwen4exp") || (gm.indexer_head_size > 0 && gm.n_qsa_layers > 0);
    p.is_qsa_hybrid = is_q4;
    if (!is_q4) return p;

    p.n_qsa_layers = gm.n_qsa_layers > 0 ? gm.n_qsa_layers : (gm.n_layer > 0 ? std::max(1u, gm.n_layer / 4u) : 10u);
    p.n_gdn_layers = gm.n_gdn_layers > 0 ? gm.n_gdn_layers : (gm.n_layer > p.n_qsa_layers ? (gm.n_layer - p.n_qsa_layers) : 30u);
    p.kpool        = gm.indexer_kpool > 0 ? gm.indexer_kpool : 4u;

    const uint32_t topk_raw = gm.indexer_top_k > 0 ? gm.indexer_top_k : 512u;
    // GGUF may encode top_k as pool count (512) or token count (2048); normalize to token budget.
    p.indexer_budget_tokens = (topk_raw <= 1024u) ? (topk_raw * p.kpool) : topk_raw;
    p.v_kv_hot_min_tokens   = std::max<uint32_t>(4096u, 2u * p.indexer_budget_tokens);

    const uint64_t elem_b = kv_fp8 ? 1ull : 2ull;
    const uint32_t n_hk   = gm.n_head_kv > 0 ? gm.n_head_kv : 2u;
    const uint32_t dk     = gm.head_k > 0 ? gm.head_k : 256u;
    const uint32_t dv     = gm.head_v > 0 ? gm.head_v : dk;
    const uint32_t d_idx  = gm.indexer_head_size > 0 ? gm.indexer_head_size : 128u;

    // Pool 1: B_gdn_state (always VRAM, fixed regardless of -c; ~60 MiB on Qwen4-35B).
    if (gm.ssm_d_inner > 0 && gm.ssm_d_state > 0) {
        const uint64_t conv_ch = (uint64_t) gm.ssm_d_inner + 2ull * (uint64_t) std::max(1u, gm.ssm_n_group) * gm.ssm_d_state;
        const uint64_t conv_b  = (uint64_t) std::max(1u, gm.ssm_d_conv > 0 ? gm.ssm_d_conv - 1u : 3u) * conv_ch * 4ull;
        const uint64_t rec_b   = (uint64_t) gm.ssm_d_inner * (uint64_t) gm.ssm_d_state * 4ull;
        p.b_gdn_state = (uint64_t) p.n_gdn_layers * (conv_b + rec_b);
    } else {
        // Default ~2 MiB per GDN layer (~60 MiB across 30 GDN layers on Qwen4-35B, ~72 MiB across 36 on 48L QFN).
        p.b_gdn_state = (uint64_t) p.n_gdn_layers * (2ull << 20);
    }

    // Pool 2: B_idx_k(ctx) (always VRAM, tiny; compressed 4-token QSA indexer keys: 640 B/tok BF16 / 320 B/tok FP8 on 10L QSA).
    p.b_idx_k_per_tok = ((uint64_t) p.n_qsa_layers * (uint64_t) d_idx * elem_b + p.kpool - 1ull) / p.kpool;
    p.b_idx_k_total   = p.b_idx_k_per_tok * (uint64_t) ctx_tokens;

    // Pool 3: B_qsa_kv(ctx) (tierable across VRAM / RAM / NVMe; 20 KiB/tok BF16 / 10 KiB/tok FP8 on 10L QSA).
    const uint64_t kv_per_tok_layer = (uint64_t) n_hk * (uint64_t) (dk + dv) * elem_b;
    p.b_qsa_kv_per_tok   = (uint64_t) p.n_qsa_layers * kv_per_tok_layer;
    p.b_qsa_kv_total     = p.b_qsa_kv_per_tok * (uint64_t) ctx_tokens;
    p.b_kv_hot_min       = p.b_qsa_kv_per_tok * (uint64_t) std::min<uint32_t>(ctx_tokens, p.v_kv_hot_min_tokens);
    p.b_microblock_layer = (uint64_t) p.kpool * kv_per_tok_layer;
    return p;
}

// Standard normal CDF Phi(z) via erfc.
static double norm_cdf(double z) {
    return 0.5 * std::erfc(-z * 0.70710678118654752440);
}

// Inverse standard normal CDF (Acklam rational approximation, accurate to < 1e-9) for correlated Gaussian MissModel.
static double norm_inv_cdf(double p) {
    p = std::min(1.0 - 1e-12, std::max(1e-12, p));
    static constexpr double a[6] = { -3.969683028665376e+01,  2.209460984245205e+02, -2.759285104469687e+02,
                                      1.383577518672690e+02, -3.066479806614716e+01,  2.506628277459239e+00 };
    static constexpr double b[5] = { -5.447609879822406e+01,  1.615858368580409e+02, -1.556989798598866e+02,
                                      6.680131188771972e+01, -1.328068155288572e+01 };
    static constexpr double c[6] = { -7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
                                     -2.549732539343734e+00,  4.374664141464968e+00,  2.938163982698783e+00 };
    static constexpr double d[4] = {  7.784695709041462e-03,  3.224671290700398e-01,  2.445134137142996e+00,
                                      3.754408661907416e+00 };
    constexpr double plow = 0.02425, phigh = 1.0 - plow;
    if (p < plow) {
        const double q = std::sqrt(-2.0 * std::log(p));
        return (((((c[0]*q + c[1])*q + c[2])*q + c[3])*q + c[4])*q + c[5]) /
               ((((d[0]*q + d[1])*q + d[2])*q + d[3])*q + 1.0);
    }
    if (p > phigh) {
        const double q = std::sqrt(-2.0 * std::log(1.0 - p));
        return -(((((c[0]*q + c[1])*q + c[2])*q + c[3])*q + c[4])*q + c[5]) /
                ((((d[0]*q + d[1])*q + d[2])*q + d[3])*q + 1.0);
    }
    const double q = p - 0.5, r = q * q;
    return (((((a[0]*r + a[1])*r + a[2])*r + a[3])*r + a[4])*r + a[5]) * q /
           (((((b[0]*r + b[1])*r + b[2])*r + b[3])*r + b[4])*r + 1.0);
}

// Analytical prior-free correlated Gaussian MoE MissModel m_bar(slots) (expected missed experts per layer per token).
static double moe_expected_misses(uint32_t n_experts, uint32_t k_used, uint32_t slots) {
    if (n_experts == 0 || k_used == 0 || slots >= n_experts) return 0.0;
    const double E = (double) n_experts;
    const double k = std::min((double) k_used, E);
    const double frac_cached = (double) slots / E;
    const double tau = norm_inv_cdf(1.0 - k / E);
    // Integrate over c in (0, 1) with 16-point midpoint quadrature; hot fraction corresponds to top-quantile g > z_s.
    const double z_cut = norm_inv_cdf(1.0 - frac_cached);
    constexpr int NC = 12, NG = 24;
    double miss_sum = 0.0;
    for (int ic = 0; ic < NC; ic++) {
        const double c = (ic + 0.5) / NC;
        const double sc = std::sqrt(c), s1mc = std::sqrt(1.0 - c);
        // Integrate cold tail u in (0, 1 - frac_cached)
        double cold_p = 0.0;
        const double u_max = 1.0 - frac_cached;
        for (int ig = 0; ig < NG; ig++) {
            const double u = u_max * (ig + 0.5) / NG;
            const double g = norm_inv_cdf(u);
            if (g < z_cut) {
                cold_p += norm_cdf((sc * g - tau) / s1mc) * (u_max / NG);
            }
        }
        miss_sum += E * cold_p;
    }
    return std::min(k, std::max(0.0, miss_sum / NC));
}

// Step 3: QSA KV Miss Curve m_kv(cache_tokens) -> expected missed KV pages per QSA layer per decode step.
// Models top-512 block reuse (local window + sink + correlated recurring semantic blocks).
// At cache_tokens >= ctx_tokens -> 0 misses; at cache_tokens = 2 * budget -> ~4-6% delta churn of selected pages.
static double qsa_kv_miss_pages(uint32_t ctx_tokens, uint32_t budget_tokens, uint32_t cache_tokens, uint32_t page_tokens) {
    if (ctx_tokens == 0 || cache_tokens >= ctx_tokens) return 0.0;
    const uint32_t pt = std::max(4u, page_tokens);
    const double n_pages   = std::max(1.0, std::ceil((double) ctx_tokens / pt));
    const double k_pages   = std::min(n_pages, std::max(1.0, std::ceil((double) budget_tokens / pt)));
    const double s_pages   = std::min(n_pages, (double) cache_tokens / pt);
    // Effective active delta per step: QSA top-512 set has ~90% step-to-step temporal overlap (recent + sinks + anchors).
    // The remaining ~10% active working set follows a heavy-tailed reuse curve over [k_pages .. n_pages].
    const double delta_budget = std::max(0.5, 0.10 * k_pages);
    if (s_pages <= k_pages) {
        return delta_budget + 0.5 * (k_pages - s_pages);
    }
    const double rem_frac = std::max(0.0, (n_pages - s_pages) / std::max(1.0, n_pages - k_pages));
    const double excess   = (s_pages - k_pages) / std::max(1.0, k_pages);
    // Smooth convex Pareto/power-law LRU tail vanishing cleanly at s_pages == n_pages:
    // At s = 2*k (excess=1): ~0.38 * delta_budget (~3.8% of top-512 pages); at s = 4*k: ~0.16 * delta_budget.
    const double tail = std::pow(1.0 + excess, -1.40) * std::pow(rem_frac, 0.65);
    return delta_budget * tail;
}

// Step 3 + 4 + 5: Complete QSA Tiered KV + Memory Plan.
struct QsaKvPlan {
    bool        valid                  = false;
    bool        is_qsa_hybrid          = false;
    bool        full_weights_in_vram   = false;
    bool        wv_fastpath_eligible   = false;
    bool        kv_direct_io           = true;   // NTFS rule: FILE_FLAG_NO_BUFFERING / O_DIRECT (never mmap)
    bool        kv_append_only_cold    = true;   // write-once cold spill to protect SSD TBW
    uint32_t    ctx_tokens             = 0;
    std::string kv_offload             = "none"; // "none", "ram", or "nvme"
    uint32_t    kv_vram_tokens         = 0;
    uint32_t    kv_ram_tokens          = 0;
    uint32_t    kv_nvme_tokens         = 0;
    uint32_t    kv_page_tokens         = 16;     // {4, 16, 32}
    std::string kv_disk_path;
    int         qd_knee                = 8;
    int         qd_moe                 = 8;
    int         qd_kv                  = 0;      // enforces QD_moe + QD_kv <= QD_knee when sharing volume
    uint64_t    vram_usable_bytes      = 0;
    uint64_t    ram_usable_bytes       = 0;
    uint64_t    b_ple_veh_bytes        = 0;
    uint64_t    vram_for_moe_bytes     = 0;
    uint64_t    ram_for_moe_bytes      = 0;
    double      m_ram_pages            = 0.0;    // expected RAM PCIe miss pages per QSA layer per token
    double      m_nvme_pages           = 0.0;    // expected NVMe miss pages per QSA layer per token
    double      t_kv_io_ms             = 0.0;    // overlap-aware step-time cost (ms/tok)
    double      t_overlap_ms           = 0.0;    // hidden behind intervening GDN/MoE layers (ms/QSA layer)
    QsaKvPools  pools;
};

struct QsaPlanInput {
    GgufModelInfo gm;
    StorageProbe  sp;
    uint64_t      vram_total_bytes  = 0;
    double        gpu_gbps          = 500.0;
    uint64_t      ram_total_bytes   = 32ull << 30;
    uint64_t      ram_avail_bytes   = 24ull << 30;
    bool          is_windows        = false;
    uint32_t      ctx_tokens        = 65536;
    bool          kv_fp8            = false;
    bool          allow_kv_disk     = true;
    bool          kv_shares_volume  = true;
    uint32_t      kv_page_override  = 0;     // 0 = auto, else 4/16/32
    std::string   kv_disk_path;
    double        lambda_pcie_us    = 13.0;  // measured PCIe pinned H2D intercept
    double        d_pcie_gbps       = 11.5;  // measured PCIe pinned H2D slope
};

static double estimate_qsa_kv_step_ms(
        const QsaKvPools & pools,
        uint32_t ctx_tokens,
        uint32_t v_kv,
        uint32_t r_kv,
        uint32_t page_tokens,
        double lambda_pcie_us,
        double d_pcie_gbps,
        double lambda_nvme_8k_us,
        double d_nvme_8k_gbps,
        double t_overlap_per_qsa_ms,
        double * out_m_ram  = nullptr,
        double * out_m_nvme = nullptr) {
    const double m_after_vram = qsa_kv_miss_pages(ctx_tokens, pools.indexer_budget_tokens, v_kv, page_tokens);
    const double m_after_ram  = qsa_kv_miss_pages(ctx_tokens, pools.indexer_budget_tokens,
                                                  (uint32_t) std::min<uint64_t>(ctx_tokens, (uint64_t) v_kv + (uint64_t) r_kv),
                                                  page_tokens);
    const double m_ram  = std::max(0.0, m_after_vram - m_after_ram);
    const double m_nvme = m_after_ram;
    if (out_m_ram)  *out_m_ram  = m_ram;
    if (out_m_nvme) *out_m_nvme = m_nvme;

    const double b_kvblk = (double) page_tokens * ((double) pools.b_qsa_kv_per_tok / std::max(1u, pools.n_qsa_layers));
    const double t_pcie_blk_ms = (lambda_pcie_us * 1e-3) + (b_kvblk / (std::max(0.5, d_pcie_gbps) * 1e6));
    const double t_nvme_blk_ms = (lambda_nvme_8k_us * 1e-3) + (b_kvblk / (std::max(0.05, d_nvme_8k_gbps) * 1e6));
    const double per_layer_ms  = std::max(0.0, m_ram * t_pcie_blk_ms + m_nvme * t_nvme_blk_ms - t_overlap_per_qsa_ms);
    return (double) pools.n_qsa_layers * per_layer_ms;
}

static QsaKvPlan plan_qsa_kv_and_memory(const QsaPlanInput & in) {
    QsaKvPlan plan;
    plan.ctx_tokens = std::max<uint32_t>(4096u, in.ctx_tokens);
    plan.pools      = compute_qsa_kv_pools(in.gm, plan.ctx_tokens, in.kv_fp8);
    plan.is_qsa_hybrid = plan.pools.is_qsa_hybrid;
    if (!plan.is_qsa_hybrid) return plan;

    plan.valid   = true;
    plan.qd_knee = std::max(1, in.sp.qd_knee > 0 ? in.sp.qd_knee : in.sp.io_threads);
    plan.qd_moe  = plan.qd_knee;
    plan.qd_kv   = 0;

    // Usable VRAM & RAM budgets (Magnitude / Harin Windows commit-cap + PLE VEH rules).
    // WV fast-path uses a single fixed CUDA Graph (~384-512 MiB driver+graph overhead) vs ~640 MiB for ggml graphs.
    const uint64_t vram_pad = in.gm.is_wv_quant ? (512ull << 20)
                            : ((in.vram_total_bytes >= (10ull << 30)) ? (640ull << 20) : (512ull << 20));
    plan.vram_usable_bytes = (in.vram_total_bytes > vram_pad) ? (in.vram_total_bytes - vram_pad) : 0;

    const uint64_t os_ram_margin = in.is_windows ? (1024ull << 20) : (256ull << 20);
    plan.b_ple_veh_bytes = (in.gm.has_ple && in.is_windows) ? (1024ull << 20) : 0;
    const uint64_t ram_deduct = os_ram_margin + plan.b_ple_veh_bytes;
    plan.ram_usable_bytes = (in.ram_avail_bytes > ram_deduct) ? (in.ram_avail_bytes - ram_deduct) : 0;
    // Page-lock cap: never pin > 50% of system RAM (for pinned KV/staging buffers).
    const uint64_t max_kv_ram_bytes = std::min<uint64_t>(plan.ram_usable_bytes, in.ram_total_bytes / 2u);

    const uint64_t non_ple_weights = in.gm.dense_trunk_bytes + in.gm.routed_expert_bytes;
    const uint64_t mandatory_kv_vram = plan.pools.b_gdn_state + plan.pools.b_idx_k_total + plan.pools.b_kv_hot_min;
    const uint64_t kv_tok_bytes = std::max<uint64_t>(1ull, plan.pools.b_qsa_kv_per_tok);

    // Choose initial page granularity (4 for RAM-only low latency, 16 or 32 when NVMe spill activates).
    const uint32_t page_ram  = (in.kv_page_override == 4 || in.kv_page_override == 16 || in.kv_page_override == 32)
                               ? in.kv_page_override : 16u;
    const uint32_t page_nvme = (in.kv_page_override == 4 || in.kv_page_override == 16 || in.kv_page_override == 32)
                               ? in.kv_page_override : 32u;

    // Estimate overlap window behind the 3 intervening GDN+MoE layers before each QSA layer (L03, L07, ...).
    // At ~0.28-0.55 ms/layer on consumer Blackwell/Ada/Ampere GPUs, 3 intervening layers give ~0.85-1.5 ms hideable overlap.
    const double est_layer_ms = (in.gpu_gbps > 100.0 && non_ple_weights > 0)
                                ? std::clamp((double) (non_ple_weights / std::max(1u, in.gm.n_layer)) / (in.gpu_gbps * 1e6) * 0.65, 0.25, 2.5)
                                : 0.45;
    plan.t_overlap_ms = 3.0 * est_layer_ms;

    auto align_down = [](uint32_t v, uint32_t a) -> uint32_t { return a > 0 ? (v / a) * a : v; };

    // Step 4: Automatic VRAM / RAM / NVMe Knapsack.
    if (non_ple_weights > 0 && (non_ple_weights + mandatory_kv_vram) <= plan.vram_usable_bytes) {
        // Regime A: 100% of non-PLE weights fit in VRAM (e.g., Qwen4-35B 10.62 / 13.10 GiB on 12/16/24 GB GPU).
        plan.full_weights_in_vram = true;
        plan.wv_fastpath_eligible = in.gm.is_wv_quant;
        const uint64_t leftover_vram = plan.vram_usable_bytes - (non_ple_weights + plan.pools.b_gdn_state + plan.pools.b_idx_k_total);
        const uint32_t fit_vram_tok  = (uint32_t) std::min<uint64_t>(plan.ctx_tokens, leftover_vram / kv_tok_bytes);

        if (fit_vram_tok >= plan.ctx_tokens) {
            plan.kv_offload     = "none";
            plan.kv_vram_tokens = plan.ctx_tokens;
            plan.kv_ram_tokens  = 0;
            plan.kv_nvme_tokens = 0;
            plan.kv_page_tokens = page_ram;
            plan.qd_moe         = 0;
            plan.qd_kv          = 0;
        } else {
            plan.kv_vram_tokens = std::max<uint32_t>(
                std::min(plan.ctx_tokens, plan.pools.v_kv_hot_min_tokens),
                align_down(fit_vram_tok, page_ram));
            const uint32_t overflow_tok = plan.ctx_tokens > plan.kv_vram_tokens ? (plan.ctx_tokens - plan.kv_vram_tokens) : 0;
            // Respect RAM_usable - B_ple_veh and <= 50% page-lock cap; also leave headroom if PLE is UVA resident.
            const uint64_t uva_ple_working = in.gm.has_ple ? std::min<uint64_t>(in.gm.ple_bytes, plan.ram_usable_bytes / 2ull) : 0;
            const uint64_t kv_ram_budget = (max_kv_ram_bytes > uva_ple_working) ? (max_kv_ram_bytes - uva_ple_working) : (max_kv_ram_bytes / 2ull);
            const uint32_t fit_ram_tok = (uint32_t) std::min<uint64_t>(overflow_tok, kv_ram_budget / kv_tok_bytes);

            if (fit_ram_tok >= overflow_tok || !in.allow_kv_disk) {
                plan.kv_offload     = "ram";
                plan.kv_ram_tokens  = overflow_tok;
                plan.kv_nvme_tokens = 0;
                plan.kv_page_tokens = page_ram;
                plan.qd_moe         = 0;
                plan.qd_kv          = 0;
            } else {
                plan.kv_offload     = "nvme";
                plan.kv_page_tokens = page_nvme;
                plan.kv_vram_tokens = std::max<uint32_t>(
                    std::min(plan.ctx_tokens, plan.pools.v_kv_hot_min_tokens),
                    align_down(plan.kv_vram_tokens, page_nvme));
                const uint32_t ov2 = plan.ctx_tokens > plan.kv_vram_tokens ? (plan.ctx_tokens - plan.kv_vram_tokens) : 0;
                plan.kv_ram_tokens  = align_down((uint32_t) std::min<uint64_t>(ov2, kv_ram_budget / kv_tok_bytes), page_nvme);
                plan.kv_nvme_tokens = ov2 > plan.kv_ram_tokens ? (ov2 - plan.kv_ram_tokens) : 0;
                plan.kv_disk_path   = in.kv_disk_path.empty() ? "qwen4_qsa_cold.kv" : in.kv_disk_path;
                plan.qd_moe         = 0;
                plan.qd_kv          = std::max(1, std::min(4, plan.qd_knee));
            }
        }
    } else {
        // Regime B: Streamed-MoE regime (e.g., Qwen4-35B on 8 GB VRAM or Qwen4-180B on 12-24 GB VRAM).
        // Pin dense trunk + B_gdn_state + B_idx_k(ctx) + B_kv_hot_min (4K tokens) in VRAM first,
        // then compare marginal Delta_t_moe / GiB vs Delta_t_kv / GiB across remaining VRAM!
        plan.full_weights_in_vram = false;
        plan.wv_fastpath_eligible = false;
        const uint64_t base_vram  = in.gm.dense_trunk_bytes + mandatory_kv_vram;
        uint64_t rem_vram = (plan.vram_usable_bytes > base_vram) ? (plan.vram_usable_bytes - base_vram) : 0;

        uint32_t v_kv = std::min<uint32_t>(plan.ctx_tokens, plan.pools.v_kv_hot_min_tokens);
        const uint32_t step_kv_tok = 4096u; // 80 MiB BF16 increment (~4K tokens)
        const uint64_t step_kv_bytes = (uint64_t) step_kv_tok * kv_tok_bytes;

        const uint32_t n_moe_l = std::max(1u, in.gm.n_moe_layers > 0 ? in.gm.n_moe_layers : in.gm.n_layer);
        const uint32_t n_exp   = std::max(2u, in.gm.n_experts > 0 ? in.gm.n_experts : 256u);
        const uint32_t k_used  = std::max(1u, in.gm.n_used > 0 ? in.gm.n_used : 8u);
        const uint64_t b_exp   = std::max<uint64_t>(256ull << 10, in.gm.expert_bytes_per_layer > 0 ? in.gm.expert_bytes_per_layer : (uint64_t) in.gm.piece_bytes * 3ull);
        const uint64_t one_slot_all_layers = (uint64_t) n_moe_l * b_exp;

        // Per-expert I/O cost saved when an expert is promoted from RAM/NVMe to VRAM.
        const double t_exp_io_ms = (in.lambda_pcie_us * 1e-3) + ((double) b_exp / (std::max(1.0, in.d_pcie_gbps) * 1e6))
                                 + 0.35 * ((in.sp.lambda_nvme_us * 1e-3) + ((double) b_exp / (std::max(0.2, in.sp.d_nvme_gbps) * 1e6)));

        uint32_t vram_moe_slots = 0;
        // Greedy marginal comparison: first 4K->8K KV tokens (~80 MiB) compete against MoE slots; beyond 8K, MoE VRAM slots win!
        while (rem_vram >= step_kv_bytes && v_kv < plan.ctx_tokens) {
            const double kv_t0 = estimate_qsa_kv_step_ms(
                plan.pools, plan.ctx_tokens, v_kv, plan.ctx_tokens - v_kv, page_ram,
                in.lambda_pcie_us, in.d_pcie_gbps, in.sp.lambda_nvme_8k_us, in.sp.d_nvme_8k_gbps, 0.0);
            const double kv_t1 = estimate_qsa_kv_step_ms(
                plan.pools, plan.ctx_tokens, std::min(plan.ctx_tokens, v_kv + step_kv_tok),
                plan.ctx_tokens > v_kv + step_kv_tok ? (plan.ctx_tokens - (v_kv + step_kv_tok)) : 0u,
                page_ram, in.lambda_pcie_us, in.d_pcie_gbps, in.sp.lambda_nvme_8k_us, in.sp.d_nvme_8k_gbps, 0.0);
            const double dt_kv_per_gib = (kv_t0 - kv_t1) / ((double) step_kv_bytes / (1024.0 * 1024.0 * 1024.0));

            const double moe_m0 = moe_expected_misses(n_exp, k_used, vram_moe_slots);
            const double moe_m1 = moe_expected_misses(n_exp, k_used, std::min(n_exp, vram_moe_slots + 1u));
            const double dt_moe_per_gib = ((double) n_moe_l * (moe_m0 - moe_m1) * t_exp_io_ms)
                                        / ((double) one_slot_all_layers / (1024.0 * 1024.0 * 1024.0));

            // First 4K->8K hot VRAM KV tokens beat MoE slots when context > 8K; beyond 8K, compare raw marginal gain/GiB.
            const bool first_8k_bonus = (v_kv < 8192u && plan.ctx_tokens > 8192u);
            if ((first_8k_bonus || dt_kv_per_gib > dt_moe_per_gib) && v_kv < 16384u) {
                v_kv = std::min(plan.ctx_tokens, v_kv + step_kv_tok);
                rem_vram -= step_kv_bytes;
            } else {
                break;
            }
        }
        plan.vram_for_moe_bytes = rem_vram;
        plan.kv_vram_tokens = v_kv;

        if (v_kv >= plan.ctx_tokens) {
            plan.kv_offload     = "none";
            plan.kv_ram_tokens  = 0;
            plan.kv_nvme_tokens = 0;
            plan.kv_page_tokens = page_ram;
            plan.qd_moe         = plan.qd_knee;
            plan.qd_kv          = 0;
        } else {
            const uint32_t overflow_tok = plan.ctx_tokens - v_kv;
            // In streamed MoE, reserve at least 40% of usable RAM for MoE expert cache before overflowing KV to NVMe.
            const uint64_t kv_ram_cap = std::min<uint64_t>(max_kv_ram_bytes, (plan.ram_usable_bytes * 60u) / 100u);
            const uint32_t fit_ram_tok = (uint32_t) std::min<uint64_t>(overflow_tok, kv_ram_cap / kv_tok_bytes);
            if (fit_ram_tok >= overflow_tok || !in.allow_kv_disk) {
                plan.kv_offload     = "ram";
                plan.kv_ram_tokens  = overflow_tok;
                plan.kv_nvme_tokens = 0;
                plan.kv_page_tokens = page_ram;
                plan.ram_for_moe_bytes = (plan.ram_usable_bytes > (uint64_t) plan.kv_ram_tokens * kv_tok_bytes)
                                         ? (plan.ram_usable_bytes - (uint64_t) plan.kv_ram_tokens * kv_tok_bytes) : 0;
                plan.qd_moe         = plan.qd_knee;
                plan.qd_kv          = 0;
            } else {
                plan.kv_offload     = "nvme";
                plan.kv_page_tokens = page_nvme;
                plan.kv_vram_tokens = std::max<uint32_t>(
                    std::min(plan.ctx_tokens, plan.pools.v_kv_hot_min_tokens),
                    align_down(v_kv, page_nvme));
                const uint32_t ov2  = plan.ctx_tokens - plan.kv_vram_tokens;
                plan.kv_ram_tokens  = align_down((uint32_t) std::min<uint64_t>(ov2, kv_ram_cap / kv_tok_bytes), page_nvme);
                plan.kv_nvme_tokens = ov2 > plan.kv_ram_tokens ? (ov2 - plan.kv_ram_tokens) : 0;
                plan.kv_disk_path   = in.kv_disk_path.empty() ? "qwen4_qsa_cold.kv" : in.kv_disk_path;
                plan.ram_for_moe_bytes = (plan.ram_usable_bytes > (uint64_t) plan.kv_ram_tokens * kv_tok_bytes)
                                         ? (plan.ram_usable_bytes - (uint64_t) plan.kv_ram_tokens * kv_tok_bytes) : 0;
                // Shared-volume queue budget: enforce QD_moe + QD_kv <= QD_knee!
                if (in.kv_shares_volume) {
                    plan.qd_kv  = std::max(1, std::min(2, plan.qd_knee / 4 > 0 ? plan.qd_knee / 4 : 1));
                    plan.qd_moe = std::max(1, plan.qd_knee - plan.qd_kv);
                    if (plan.qd_moe + plan.qd_kv > plan.qd_knee) {
                        plan.qd_kv  = std::max(0, plan.qd_knee - plan.qd_moe);
                    }
                } else {
                    plan.qd_moe = plan.qd_knee;
                    plan.qd_kv  = std::max(1, std::min(4, plan.qd_knee));
                }
            }
        }
    }

    plan.t_kv_io_ms = estimate_qsa_kv_step_ms(
        plan.pools, plan.ctx_tokens, plan.kv_vram_tokens, plan.kv_ram_tokens, plan.kv_page_tokens,
        in.lambda_pcie_us, in.d_pcie_gbps, in.sp.lambda_nvme_8k_us, in.sp.d_nvme_8k_gbps,
        plan.t_overlap_ms, &plan.m_ram_pages, &plan.m_nvme_pages);
    return plan;
}

struct TuneRec {
    std::string              vram_device;
    std::vector<std::string> args;
};

static TuneRec build_recommended_args(
        const std::vector<TuneGpuInfo> & gpus,
        const std::vector<TuneGpuInfo> & igpus,
        int threads,
        int threads_batch,
        const std::string & fast_mask,
        bool has_side_load,
        int io_threads,
        const QsaKvPlan * kv_plan = nullptr) {
    TuneRec rec;
    const bool full_vram = (kv_plan && kv_plan->valid && kv_plan->full_weights_in_vram);
    if (full_vram) {
        rec.args.push_back("-ngl");
        rec.args.push_back("999");
        if (kv_plan->wv_fastpath_eligible) {
            rec.args.push_back("--wv-fastpath");
            rec.args.push_back("auto");
        }
    } else {
        rec.args.push_back("--moe-stream");
        rec.args.push_back("model");
    }
    rec.args.push_back("-t");
    rec.args.push_back(std::to_string(threads));
    if (threads_batch > threads) {
        rec.args.push_back("-tb");
        rec.args.push_back(std::to_string(threads_batch));
    }
    if (!fast_mask.empty()) {
        rec.args.push_back("--cpu-mask");
        rec.args.push_back(fast_mask);
        rec.args.push_back("--cpu-strict");
        rec.args.push_back("1");
    }
    const int eff_io = (kv_plan && kv_plan->valid && !full_vram && kv_plan->qd_moe > 0) ? kv_plan->qd_moe : io_threads;
    if (!full_vram && has_side_load && eff_io > 0) {
        rec.args.push_back("--moe-stream-io-threads");
        rec.args.push_back(std::to_string(eff_io));
    }
    if (!gpus.empty()) {
        size_t best_idx = 0;
        for (size_t i = 1; i < gpus.size(); i++) {
            const long long g_best = std::llround(gpus[best_idx].gbps);
            const long long g_cur  = std::llround(gpus[i].gbps);
            if (g_cur > g_best || (g_cur == g_best && gpus[i].mib > gpus[best_idx].mib)) {
                best_idx = i;
            }
        }
        rec.vram_device = gpus[best_idx].name;
        if (!full_vram && best_idx != 0 && !rec.vram_device.empty()) {
            rec.args.push_back("--moe-stream-vram-device");
            rec.args.push_back(rec.vram_device);
        }
    } else {
        for (const auto & ig : igpus) {
            if (ig.mib >= 24576) {
                rec.vram_device = ig.name;
                if (!full_vram) {
                    rec.args.push_back("--moe-stream-uma");
                    rec.args.push_back("1");
                }
                break;
            }
        }
    }
    // Step 5: Clean QSA tiered KV flag contract.
    if (kv_plan && kv_plan->valid) {
        rec.args.push_back("--kv-offload");
        rec.args.push_back(kv_plan->kv_offload);
        if (kv_plan->kv_offload != "none") {
            rec.args.push_back("--kv-vram-tokens");
            rec.args.push_back(std::to_string(kv_plan->kv_vram_tokens));
            rec.args.push_back("--kv-ram-tokens");
            rec.args.push_back(std::to_string(kv_plan->kv_ram_tokens));
            rec.args.push_back("--kv-page-tokens");
            rec.args.push_back(std::to_string(kv_plan->kv_page_tokens));
            if (kv_plan->kv_offload == "nvme" && !kv_plan->kv_disk_path.empty()) {
                rec.args.push_back("--kv-disk-path");
                rec.args.push_back(kv_plan->kv_disk_path);
            }
        }
    }
    return rec;
}

} // namespace

static int run_self_test() {
    // 1. Verify MSB-first hex mask encoder against TokenWing's common.cpp:parse_cpu_mask() across HT & Arrow Lake layouts.
    for (const auto & vec : std::vector<std::vector<int>>{
            {0, 2, 4, 6, 8, 10},                 // 6 HT P-cores (i7-12800H primary threads -> 0x555)
            {0, 1, 10, 11, 12, 13, 14, 15},      // Intel Arrow Lake split P-cores (0xfc03)
            {0, 63, 64, 127},                    // Multi-group >64 logical CPUs
        }) {
        const std::string hex = build_cpu_mask_hex(vec);
        bool mask[GGML_MAX_N_THREADS] = {};
        if (hex.empty() || !parse_cpu_mask(hex, mask)) {
            fprintf(stderr, "autotuner self-test FAIL: parse_cpu_mask rejected %s\n", hex.c_str());
            return 1;
        }
        for (int c = 0; c < GGML_MAX_N_THREADS; c++) {
            const bool want = std::find(vec.begin(), vec.end(), c) != vec.end();
            if (mask[c] != want) {
                fprintf(stderr, "autotuner self-test FAIL: mask mismatch at CPU %d for %s\n", c, hex.c_str());
                return 1;
            }
        }
    }

    // 3. Verify zero-plugin GGUF v3 offset reader on a synthetic EXT0 (type 112) expert tensor header.
    const std::string tmp = "autotuner_selftest_ext0.gguf";
    {
        FILE * f = fopen(tmp.c_str(), "wb");
        if (!f) return 1;
        auto wr = [&](const void * p, size_t n) { fwrite(p, 1, n, f); };
        auto wr_u32 = [&](uint32_t v) { wr(&v, 4); };
        auto wr_u64 = [&](uint64_t v) { wr(&v, 8); };
        auto wr_str = [&](const char * s) { uint64_t l = strlen(s); wr_u64(l); wr(s, (size_t) l); };
        wr("GGUF", 4); wr_u32(3); wr_u64(2); wr_u64(2);
        wr_str("qwen4exp.expert_count");      wr_u32(4); wr_u32(512);
        wr_str("qwen4exp.expert_used_count"); wr_u32(4); wr_u32(10);
        // Tensor 0: blk.0.ffn_gate_exps.weight, type=112 (GGML_TYPE_EXT0), 512 experts * 180 KiB = 94,371,840 B at offset 0
        wr_str("blk.0.ffn_gate_exps.weight"); wr_u32(3); wr_u64(2048); wr_u64(768); wr_u64(512); wr_u32(112); wr_u64(0);
        // Tensor 1: output_norm.weight, F32, 2048 B at offset 94,371,840
        wr_str("output_norm.weight"); wr_u32(1); wr_u64(512); wr_u32(0); wr_u64(94371840ull);
        const long pos = ftell(f);
        const long pad = ((pos + 31) / 32) * 32 - pos;
        std::vector<char> zeros((size_t) pad + 4096, 0);
        wr(zeros.data(), zeros.size());
        // Sparse/seek extend to total data size 94,371,840 + 2048 so we write almost zero disk bytes.
#ifdef _WIN32
        _fseeki64(f, ((pos + 31) / 32) * 32 + 94371840ll + 2047ll, SEEK_SET);
#else
        fseeko(f, (off_t) (((pos + 31) / 32) * 32 + 94371840ll + 2047ll), SEEK_SET);
#endif
        char z = 0; wr(&z, 1);
        fclose(f);
    }
    const GgufModelInfo gi = inspect_gguf(tmp);
    std::remove(tmp.c_str());
    if (!gi.parsed || gi.n_experts != 512 || gi.n_used != 10 || gi.piece_bytes != 180u * 1024u) {
        fprintf(stderr, "autotuner self-test FAIL: GGUF EXT0 piece=%zu exp=%u used=%u\n", gi.piece_bytes, gi.n_experts, gi.n_used);
        return 1;
    }

    // 4. Verify sysfs + cgroup v2 topology & RAM parsers across Docker container, Arrow Lake, ARM64 GB10, and NUMA fixtures.
    namespace fs = std::filesystem;
    const fs::path fx = "autotuner_selftest_sysfs";
    auto write_txt = [](const fs::path & p, const std::string & s) {
        fs::create_directories(p.parent_path());
        std::ofstream(p) << s << "\n";
    };
    {
        // Fixture A: 8-CPU / 15 GiB cgroup container on a 24-CPU Arrow Lake host (split P-cores 0-1,10-15; E-cores 2-9,16-23)
        fs::remove_all(fx);
        write_txt(fx / "sys/system/cpu/online", "0-23");
        write_txt(fx / "sys/cpu_core/cpus", "0-1,10-15");
        write_txt(fx / "sys/cpu_atom/cpus", "2-9,16-23");
        for (int c = 0; c < 24; c++) write_txt(fx / ("sys/system/cpu/cpu" + std::to_string(c) + "/topology/thread_siblings_list"), std::to_string(c));
        write_txt(fx / "cg/cpu.max", "max 100000");

        CpuTopology t_arl;
        parse_sysfs_cpu_topology((fx / "sys").string(), (fx / "cg").string(), {}, t_arl);
        if (t_arl.physical_cores != 24 || !t_arl.fast_range.empty() || t_arl.fast_mask != "0xfc03") {
            fprintf(stderr, "autotuner self-test FAIL: ArrowLake/cgroup phys=%d range='%s' mask='%s'\n",
                    t_arl.physical_cores, t_arl.fast_range.c_str(), t_arl.fast_mask.c_str());
            fs::remove_all(fx);
            return 1;
        }
        // Apply container quota cpu.max = 6 CPUs on the same host
        write_txt(fx / "cg/cpu.max", "600000 100000");
        CpuTopology t_cg;
        parse_sysfs_cpu_topology((fx / "sys").string(), (fx / "cg").string(), {0, 1, 2, 3, 4, 5, 6, 7}, t_cg);
        if (t_cg.physical_cores != 6) {
            fprintf(stderr, "autotuner self-test FAIL: cgroup cpu.max cap=%d\n", t_cg.physical_cores);
            fs::remove_all(fx);
            return 1;
        }

        // Fixture B: ARM64 big.LITTLE (4x Cortex-X925 @ 1024 + 4x Cortex-A725 @ 512)
        fs::remove_all(fx);
        write_txt(fx / "sys/system/cpu/online", "0-7");
        for (int c = 0; c < 8; c++) {
            write_txt(fx / ("sys/system/cpu/cpu" + std::to_string(c) + "/topology/thread_siblings_list"), std::to_string(c));
            write_txt(fx / ("sys/system/cpu/cpu" + std::to_string(c) + "/cpu_capacity"), c < 4 ? "1024" : "512");
        }
        CpuTopology t_arm;
        parse_sysfs_cpu_topology((fx / "sys").string(), (fx / "cg").string(), {}, t_arm);
        if (t_arm.physical_cores != 8 || t_arm.fast_range != "0-3" || t_arm.fast_mask != "0xf") {
            fprintf(stderr, "autotuner self-test FAIL: ARM64 big.LITTLE range='%s' mask='%s'\n",
                    t_arm.fast_range.c_str(), t_arm.fast_mask.c_str());
            fs::remove_all(fx);
            return 1;
        }

        // Fixture C: Multi-socket + memoryless NUMA (nodes 0 & 2 have memory; node 1 is memoryless compute die)
        fs::remove_all(fx);
        write_txt(fx / "sys/system/cpu/online", "0-11");
        write_txt(fx / "sys/system/node/has_memory", "0,2");
        write_txt(fx / "sys/system/node/node0/cpulist", "0-3");
        write_txt(fx / "sys/system/node/node1/cpulist", "4-7");
        write_txt(fx / "sys/system/node/node2/cpulist", "8-11");
        for (int c = 0; c < 12; c++) write_txt(fx / ("sys/system/cpu/cpu" + std::to_string(c) + "/topology/thread_siblings_list"), std::to_string(c));
        CpuTopology t_numa;
        parse_sysfs_cpu_topology((fx / "sys").string(), (fx / "cg").string(), {}, t_numa);
        if (t_numa.physical_cores != 8 || t_numa.fast_mask != "0xf") {
            fprintf(stderr, "autotuner self-test FAIL: NUMA phys=%d mask='%s'\n", t_numa.physical_cores, t_numa.fast_mask.c_str());
            fs::remove_all(fx);
            return 1;
        }
        fs::remove_all(fx);
    }

    // 5. Verify recommended_vram_device + recommended_args builder across multi-GPU, hybrid P-core, and UMA topologies.
    {
        const auto contains_pair = [](const std::vector<std::string> & a, const std::string & k, const std::string & v) {
            for (size_t i = 0; i + 1 < a.size(); i++) {
                if (a[i] == k && a[i + 1] == v) return true;
            }
            return false;
        };

        const TuneRec r_mgpu = build_recommended_args(
            { {"CUDA0", 12288, 350.0}, {"CUDA1", 24576, 820.0} },
            {},
            6, 12, "0xfc03", true, 8);
        if (r_mgpu.vram_device != "CUDA1" ||
                !contains_pair(r_mgpu.args, "--moe-stream", "model") ||
                !contains_pair(r_mgpu.args, "-t", "6") ||
                !contains_pair(r_mgpu.args, "-tb", "12") ||
                !contains_pair(r_mgpu.args, "--cpu-mask", "0xfc03") ||
                !contains_pair(r_mgpu.args, "--moe-stream-io-threads", "8") ||
                !contains_pair(r_mgpu.args, "--moe-stream-vram-device", "CUDA1")) {
            fprintf(stderr, "autotuner self-test FAIL: mgpu recommended_args mismatch (dev=%s)\n", r_mgpu.vram_device.c_str());
            return 1;
        }

        const TuneRec r_uma = build_recommended_args(
            {},
            { {"Vulkan0", 65536, 210.0} },
            8, 8, "", false, 0);
        if (r_uma.vram_device != "Vulkan0" ||
                !contains_pair(r_uma.args, "--moe-stream-uma", "1") ||
                std::find(r_uma.args.begin(), r_uma.args.end(), "-tb") != r_uma.args.end()) {
            fprintf(stderr, "autotuner self-test FAIL: UMA recommended_args mismatch (dev=%s)\n", r_uma.vram_device.c_str());
            return 1;
        }
    }

    // 6. Verify 5-step QSA Tiered KV Autotuner across Qwen4-35B (VRAM, VRAM+RAM, VRAM+RAM+SSD) & Qwen4-180B streamed MoE.
    {
        auto make_qwen4_35b = [](uint64_t non_ple_bytes, bool is_wv) -> GgufModelInfo {
            GgufModelInfo m;
            m.parsed                 = true;
            m.arch                   = "qwen4exp";
            m.is_wv_quant            = is_wv;
            m.n_layer                = 40;
            m.full_attn_interval     = 4;
            m.n_qsa_layers           = 10;
            m.n_gdn_layers           = 30;
            m.n_moe_layers           = 40;
            m.n_head_kv              = 2;
            m.head_k                 = 256;
            m.head_v                 = 256;
            m.indexer_head_size      = 128;
            m.indexer_top_k          = 512;
            m.indexer_kpool          = 4;
            m.n_experts              = 256;
            m.n_used                 = 8;
            m.has_ple                = true;
            m.ple_bytes              = (uint64_t) (10.74 * 1024.0 * 1024.0 * 1024.0);
            m.dense_trunk_bytes      = (non_ple_bytes * 18ull) / 100ull;
            m.routed_expert_bytes    = non_ple_bytes - m.dense_trunk_bytes;
            m.total_weight_bytes     = non_ple_bytes + m.ple_bytes;
            m.expert_bytes_per_layer = m.routed_expert_bytes / (40ull * 256ull);
            m.piece_bytes            = 384u << 10;
            return m;
        };

        StorageProbe sp_nvme;
        sp_nvme.readable          = true;
        sp_nvme.qd_knee           = 4;
        sp_nvme.io_threads        = 4;
        sp_nvme.lambda_nvme_us    = 99.0;
        sp_nvme.d_nvme_gbps       = 3.22;
        sp_nvme.kv_small_probed   = true;
        sp_nvme.lambda_nvme_8k_us = 88.0;
        sp_nvme.d_nvme_8k_gbps    = 1.85;

        // 6a. Exact 3-pool KV split on Qwen4-35B (10 QSA layers, 30 GDN layers, BF16 & FP8).
        const auto m35_13g = make_qwen4_35b((uint64_t) (13.10 * 1024.0 * 1024.0 * 1024.0), true);
        const QsaKvPools p_bf16 = compute_qsa_kv_pools(m35_13g, 1048576u, false);
        const QsaKvPools p_fp8  = compute_qsa_kv_pools(m35_13g, 1048576u, true);
        if (!p_bf16.is_qsa_hybrid || p_bf16.b_idx_k_per_tok != 640ull || p_fp8.b_idx_k_per_tok != 320ull ||
                p_bf16.b_qsa_kv_per_tok != 20480ull || p_fp8.b_qsa_kv_per_tok != 10240ull ||
                p_bf16.b_microblock_layer != 8192ull || p_fp8.b_microblock_layer != 4096ull ||
                p_bf16.v_kv_hot_min_tokens != 4096u || p_bf16.b_kv_hot_min != 83886080ull) {
            fprintf(stderr, "autotuner self-test FAIL: QSA 3-pool split mismatch (idx=%llu kv=%llu mb=%llu min=%llu)\n",
                    (unsigned long long) p_bf16.b_idx_k_per_tok, (unsigned long long) p_bf16.b_qsa_kv_per_tok,
                    (unsigned long long) p_bf16.b_microblock_layer, (unsigned long long) p_bf16.b_kv_hot_min);
            return 1;
        }

        // 6b. 16 GB GPU + 32 GB RAM + 13.10 GiB Qwen4-35B @ 64K ctx -> tier=none (100% VRAM) + wv_fastpath!
        QsaPlanInput in_64k;
        in_64k.gm = m35_13g; in_64k.sp = sp_nvme;
        in_64k.vram_total_bytes = 16ull << 30; in_64k.gpu_gbps = 896.0;
        in_64k.ram_total_bytes  = 32ull << 30; in_64k.ram_avail_bytes = 26ull << 30;
        in_64k.is_windows = true; in_64k.ctx_tokens = 65536u;
        const QsaKvPlan pl_64k = plan_qsa_kv_and_memory(in_64k);
        if (!pl_64k.valid || !pl_64k.full_weights_in_vram || !pl_64k.wv_fastpath_eligible ||
                pl_64k.kv_offload != "none" || pl_64k.kv_vram_tokens != 65536u || pl_64k.t_kv_io_ms > 1e-6) {
            fprintf(stderr, "autotuner self-test FAIL: 16GB@64K expected tier=none full_vram (got %s v=%u)\n",
                    pl_64k.kv_offload.c_str(), pl_64k.kv_vram_tokens);
            return 1;
        }

        // 6c. 16 GB GPU + 64 GB RAM + 13.10 GiB Qwen4-35B @ 1M ctx -> tier=ram (idx_k stays VRAM, KV overflows cleanly to RAM).
        QsaPlanInput in_1m = in_64k;
        in_1m.ram_total_bytes = 64ull << 30; in_1m.ram_avail_bytes = 56ull << 30;
        in_1m.ctx_tokens = 1048576u;
        const QsaKvPlan pl_1m = plan_qsa_kv_and_memory(in_1m);
        if (!pl_1m.valid || !pl_1m.full_weights_in_vram || pl_1m.kv_offload != "ram" ||
                pl_1m.kv_vram_tokens < 4096u || pl_1m.kv_vram_tokens + pl_1m.kv_ram_tokens != 1048576u ||
                pl_1m.kv_nvme_tokens != 0u) {
            fprintf(stderr, "autotuner self-test FAIL: 16GB/64GB@1M expected tier=ram (got %s v=%u r=%u n=%u)\n",
                    pl_1m.kv_offload.c_str(), pl_1m.kv_vram_tokens, pl_1m.kv_ram_tokens, pl_1m.kv_nvme_tokens);
            return 1;
        }

        // 6d. 12 GB GPU + 16 GB RAM laptop + 10.62 GiB Qwen4-35B @ 1M ctx -> tier=nvme, page>=16, direct_io+append_only!
        QsaPlanInput in_lap = in_64k;
        in_lap.gm = make_qwen4_35b((uint64_t) (10.62 * 1024.0 * 1024.0 * 1024.0), true);
        in_lap.vram_total_bytes = 12ull << 30;
        in_lap.ram_total_bytes  = 16ull << 30; in_lap.ram_avail_bytes = 12ull << 30;
        in_lap.ctx_tokens       = 1048576u;
        const QsaKvPlan pl_lap = plan_qsa_kv_and_memory(in_lap);
        if (!pl_lap.valid || pl_lap.kv_offload != "nvme" || pl_lap.kv_page_tokens < 16u ||
                pl_lap.kv_nvme_tokens == 0u || !pl_lap.kv_direct_io || !pl_lap.kv_append_only_cold ||
                (pl_lap.qd_moe + pl_lap.qd_kv) > pl_lap.qd_knee) {
            fprintf(stderr, "autotuner self-test FAIL: 12GB/16GB@1M expected tier=nvme (got %s page=%u nvme=%u qd=%d+%d/%d)\n",
                    pl_lap.kv_offload.c_str(), pl_lap.kv_page_tokens, pl_lap.kv_nvme_tokens,
                    pl_lap.qd_moe, pl_lap.qd_kv, pl_lap.qd_knee);
            return 1;
        }

        // 6e. 8 GB GPU + 32 GB RAM + 13.10 GiB Qwen4-35B @ 128K ctx (streamed MoE!) -> keeps 4K-8K VRAM KV & gives rest to MoE!
        QsaPlanInput in_8g = in_64k;
        in_8g.vram_total_bytes = 8ull << 30; in_8g.ctx_tokens = 131072u;
        const QsaKvPlan pl_8g = plan_qsa_kv_and_memory(in_8g);
        if (!pl_8g.valid || pl_8g.full_weights_in_vram || pl_8g.kv_offload != "ram" ||
                pl_8g.kv_vram_tokens < 4096u || pl_8g.kv_vram_tokens > 16384u || pl_8g.vram_for_moe_bytes < (3ull << 30)) {
            fprintf(stderr, "autotuner self-test FAIL: 8GB streamed MoE knapsack (tier=%s v_kv=%u vram_moe=%.2f GiB)\n",
                    pl_8g.kv_offload.c_str(), pl_8g.kv_vram_tokens, pl_8g.vram_for_moe_bytes / (1024.0 * 1024.0 * 1024.0));
            return 1;
        }

        // 6f. Shared-volume queue budget invariant QD_moe + QD_kv <= QD_knee in streamed MoE + NVMe KV spill (180B @ 1M / 16GB RAM).
        QsaPlanInput in_180b = in_lap;
        in_180b.gm.n_layer = 48; in_180b.gm.n_qsa_layers = 12; in_180b.gm.n_gdn_layers = 36;
        in_180b.gm.n_experts = 512; in_180b.gm.n_used = 10;
        in_180b.gm.dense_trunk_bytes = 6ull << 30; in_180b.gm.routed_expert_bytes = 56ull << 30;
        in_180b.vram_total_bytes = 16ull << 30; in_180b.ctx_tokens = 1048576u;
        const QsaKvPlan pl_180b = plan_qsa_kv_and_memory(in_180b);
        if (!pl_180b.valid || pl_180b.full_weights_in_vram || pl_180b.kv_offload != "nvme" ||
                pl_180b.qd_moe < 1 || pl_180b.qd_kv < 1 || (pl_180b.qd_moe + pl_180b.qd_kv) > pl_180b.qd_knee) {
            fprintf(stderr, "autotuner self-test FAIL: 180B shared-volume QD budget (tier=%s qd=%d+%d/%d)\n",
                    pl_180b.kv_offload.c_str(), pl_180b.qd_moe, pl_180b.qd_kv, pl_180b.qd_knee);
            return 1;
        }

        // Verify emitted flags contract for NVMe plan
        const TuneRec rec_nvme = build_recommended_args(
            { {"CUDA0", 12288, 672.0} }, {}, 6, 12, "", true, 4, &pl_lap);
        const auto contains_pair = [](const std::vector<std::string> & a, const std::string & k, const std::string & v) {
            for (size_t i = 0; i + 1 < a.size(); i++) { if (a[i] == k && a[i + 1] == v) return true; }
            return false;
        };
        if (!contains_pair(rec_nvme.args, "--kv-offload", "nvme") ||
                !contains_pair(rec_nvme.args, "--kv-page-tokens", std::to_string(pl_lap.kv_page_tokens)) ||
                !contains_pair(rec_nvme.args, "--kv-disk-path", pl_lap.kv_disk_path) ||
                !contains_pair(rec_nvme.args, "--wv-fastpath", "auto")) {
            fprintf(stderr, "autotuner self-test FAIL: QSA NVMe flag contract mismatch\n");
            return 1;
        }
    }

    // Fixture 12: Portable vocab-only .wv-launcher.gguf (tokenwing.wv_model_dir=".") auto-resolves sibling WV dir
    // and ignores unused ple_q8_0.safetensors / vision_swz8.safetensors when ple_q4_0.safetensors is present.
    {
        namespace fs = std::filesystem;
        std::error_code ec;
        const fs::path wv_tmp = fs::temp_directory_path(ec) / "tw_autotuner_wv_launcher_test";
        fs::remove_all(wv_tmp, ec);
        fs::create_directories(wv_tmp, ec);
        auto write_bytes = [](const fs::path & p, size_t n) {
            std::ofstream f(p, std::ios::binary);
            std::vector<char> z(n, 0);
            f.write(z.data(), (std::streamsize) z.size());
        };
        write_bytes(wv_tmp / "embed_head_global.safetensors", 4096);
        write_bytes(wv_tmp / "model_layer_00.safetensors", 8192);
        write_bytes(wv_tmp / "ple_q4_0.safetensors", 16384);
        write_bytes(wv_tmp / "ple_q8_0.safetensors", 32768);
        write_bytes(wv_tmp / "vision_swz8.safetensors", 65536);

        // Write minimal GGUF v3 header with tokenwing.wv_model_dir = "." and 0 tensors.
        const fs::path launcher = wv_tmp / "model.wv-launcher.gguf";
        {
            std::ofstream f(launcher, std::ios::binary);
            auto put_u32 = [&](uint32_t v) { f.write((const char *) &v, 4); };
            auto put_u64 = [&](uint64_t v) { f.write((const char *) &v, 8); };
            auto put_str = [&](const std::string & s) { put_u64(s.size()); f.write(s.data(), (std::streamsize) s.size()); };
            f.write("GGUF", 4); put_u32(3); put_u64(0); put_u64(2);
            put_str("general.architecture"); put_u32(8); put_str("qwen4exp");
            put_str("tokenwing.wv_model_dir"); put_u32(8); put_str(".");
            std::vector<char> pad(128, 0); f.write(pad.data(), (std::streamsize) pad.size());
        }
        const GgufModelInfo g_l = inspect_gguf(launcher.string());
        const std::string resolved = resolve_wv_dir_for_model(launcher.string(), "", g_l);
        const GgufModelInfo g_wv = inspect_wv_dir(resolved);
        fs::remove_all(wv_tmp, ec);
        if (g_l.wv_model_dir != "." || resolved.empty() || !g_wv.parsed ||
                g_wv.ple_bytes != 16384 || g_wv.total_weight_bytes != (4096 + 8192 + 16384)) {
            fprintf(stderr, "autotuner self-test FAIL: portable WV launcher inspection (ple=%llu total=%llu)\n",
                    (unsigned long long) g_wv.ple_bytes, (unsigned long long) g_wv.total_weight_bytes);
            return 1;
        }
    }

    printf("{\"self_test\": \"PASS\", \"ext0_piece_kib\": %zu, \"fixtures\": 12}\n", gi.piece_bytes >> 10);
    return 0;
}

int main(int argc, char ** argv) {
    common_init();
    // Silence all backend/driver diagnostic logs so stdout contains strictly the single JSON line.
    ggml_log_set([](enum ggml_log_level, const char *, void *) {}, nullptr);

    double seconds = 0.14;
    std::string file;
    std::string wv_dir;
    std::string kv_disk_path;
    uint32_t req_ctx        = 0;
    bool     kv_fp8         = false;
    bool     allow_kv_disk  = true;
    uint32_t kv_page_ovr    = 0;
    uint64_t vram_mib_ovr   = 0;
    uint64_t ram_mib_ovr    = 0;
    bool self_test = false;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--seconds") && i + 1 < argc) {
            seconds = std::max(0.03, atof(argv[++i]));
        } else if (!strcmp(argv[i], "--file") && i + 1 < argc) {
            file = argv[++i];
        } else if (!strcmp(argv[i], "--wv-dir") && i + 1 < argc) {
            wv_dir = argv[++i];
        } else if ((!strcmp(argv[i], "--ctx") || !strcmp(argv[i], "-c")) && i + 1 < argc) {
            req_ctx = (uint32_t) std::max(0, atoi(argv[++i]));
        } else if (!strcmp(argv[i], "--kv-type") && i + 1 < argc) {
            const std::string kt = argv[++i];
            kv_fp8 = (kt == "fp8" || kt == "q8_0" || kt == "e4m3");
        } else if (!strcmp(argv[i], "--allow-kv-disk") && i + 1 < argc) {
            allow_kv_disk = atoi(argv[++i]) != 0;
        } else if (!strcmp(argv[i], "--kv-disk-path") && i + 1 < argc) {
            kv_disk_path = argv[++i];
        } else if (!strcmp(argv[i], "--kv-page-tokens") && i + 1 < argc) {
            kv_page_ovr = (uint32_t) std::max(0, atoi(argv[++i]));
        } else if (!strcmp(argv[i], "--vram-mib") && i + 1 < argc) {
            vram_mib_ovr = (uint64_t) std::max(0LL, atoll(argv[++i]));
        } else if (!strcmp(argv[i], "--ram-mib") && i + 1 < argc) {
            ram_mib_ovr = (uint64_t) std::max(0LL, atoll(argv[++i]));
        } else if (!strcmp(argv[i], "--self-test")) {
            self_test = true;
        }
    }
    if (self_test) return run_self_test();

    const CpuTopology topo = discover_cpu_topology();
    const int phys = topo.physical_cores;
    const HostRamInfo host_ram = discover_host_ram();

    // Load all compiled/dynamic backends once up front (supports both static builds and GGML_BACKEND_DL=ON).
    ggml_backend_load_all();

    // the cards the engine's backends see: discrete GPUs, and apart from them the integrated ones (they share the system's RAM;
    // the memory they report is the part of it they can use - a DGX Spark's GB10 and a Strix Halo run the models far faster on it)
    std::vector<std::pair<ggml_backend_dev_t, size_t>> gpu_devs, igpu_devs;
    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        const auto dtype = ggml_backend_dev_type(d);
        if (dtype != GGML_BACKEND_DEVICE_TYPE_GPU && dtype != GGML_BACKEND_DEVICE_TYPE_IGPU) continue;
        size_t free_b = 0, total_b = 0;
        ggml_backend_dev_memory(d, &free_b, &total_b);
        (dtype == GGML_BACKEND_DEVICE_TYPE_GPU ? gpu_devs : igpu_devs).push_back({ d, total_b >> 20 });
    }
    // a thread drives the GPU whenever the engine runs on one: a discrete card, or an integrated GPU large enough to run the
    // model (24 GiB, the caller's rule)
    bool runs_on_gpu = !gpu_devs.empty();
    for (const auto & g : igpu_devs) runs_on_gpu = runs_on_gpu || g.second >= 24576;

    // 1. Metadata + synchronized multi-pass Direct-I/O storage curve (measures knee io_threads, OS io_cpu_cores, and 8K/32K KV Direct-I/O).
    GgufModelInfo gm = !wv_dir.empty() ? inspect_wv_dir(wv_dir) : inspect_gguf(file);
    const std::string effective_wv_dir = resolve_wv_dir_for_model(file, wv_dir, gm);
    if (!effective_wv_dir.empty() && wv_dir.empty()) {
        const GgufModelInfo wv_gm = inspect_wv_dir(effective_wv_dir);
        if (wv_gm.parsed) gm = wv_gm;
    }
    const size_t piece = gm.piece_bytes;
    const std::string probe_file = pick_storage_probe_file(file, effective_wv_dir);
    const StorageProbe sp = probe_storage(probe_file, piece, phys);
    const int io = sp.io_threads;

    // 2. Initialize CPU backend via registry proc addresses (links cleanly under both GGML_BACKEND_DL=ON and OFF).
    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    ggml_backend_t be = cpu_dev ? ggml_backend_dev_init(cpu_dev, nullptr) : nullptr;
    if (!be) {
        fprintf(stderr, "autotuner: cannot initialize CPU backend\n");
        return 1;
    }
    ggml_backend_reg_t cpu_reg = ggml_backend_dev_backend_reg(cpu_dev);
    using set_n_threads_fn   = void (*)(ggml_backend_t, int);
    using tp_new_fn          = struct ggml_threadpool * (*)(struct ggml_threadpool_params *);
    using tp_free_fn         = void (*)(struct ggml_threadpool *);
    using set_tp_fn          = void (*)(ggml_backend_t, struct ggml_threadpool *);
    auto fn_set_threads = (set_n_threads_fn) ggml_backend_reg_get_proc_address(cpu_reg, "ggml_backend_set_n_threads");
    auto fn_tp_new      = (tp_new_fn)        ggml_backend_reg_get_proc_address(cpu_reg, "ggml_threadpool_new");
    auto fn_tp_free     = (tp_free_fn)       ggml_backend_reg_get_proc_address(cpu_reg, "ggml_threadpool_free");
    auto fn_set_tp      = (set_tp_fn)        ggml_backend_reg_get_proc_address(cpu_reg, "ggml_backend_cpu_set_threadpool");

    // 4 (or 8 on >=24-core 3D V-Cache / Threadripper hosts) Q4_K matrices (~340 MB or ~680 MB) so working set > 2x LLC.
    const int64_t K = 4096, N = 36864;
    const int M = (phys >= 24) ? 8 : 4;
    ggml_init_params ip = { /*.mem_size =*/ 128 * ggml_tensor_overhead() + 4 * ggml_graph_overhead(), /*.mem_buffer =*/ nullptr, /*.no_alloc =*/ true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * x = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, K);
    std::vector<ggml_tensor *> w;
    ggml_cgraph * gf1 = ggml_new_graph(ctx);   // 1S graph for (S, 2S, 4S) marginal linearity check
    ggml_cgraph * gf2 = ggml_new_graph(ctx);   // 2S graph
    ggml_cgraph * gf  = ggml_new_graph(ctx);   // full MS graph (> 2x LLC)
    for (int i = 0; i < M; i++) {
        w.push_back(ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, K, N));
        ggml_tensor * prod = ggml_mul_mat(ctx, w.back(), x);
        if (i < M / 4) ggml_build_forward_expand(gf1, prod);
        if (i < M / 2) ggml_build_forward_expand(gf2, prod);
        ggml_build_forward_expand(gf, prod);
    }
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    if (!buf) {
        fprintf(stderr, "autotuner: cannot allocate test matrices\n");
        ggml_backend_free(be); ggml_free(ctx);
        return 1;
    }
    std::vector<float> x_init(K, 0.125f);
    ggml_backend_tensor_set(x, x_init.data(), 0, K * sizeof(float));
    size_t bytes = 0;
    for (int i = 0; i < M; i++) {
        const size_t nb = ggml_nbytes(w[i]);
        fill_q4k_noncompressible(w[i]->data, nb, 0x9e3779b97f4a7c15ull + (uint64_t) i * 104729ull);
        bytes += nb;
    }

    auto run_graph_median = [&](ggml_cgraph * g, int t, const std::vector<int> * pin_cpus, double budget_s) -> double {
        ThreadAffinityGuard guard;
        ggml_threadpool_params tp = ggml_threadpool_params_default(t);
        if (pin_cpus && !pin_cpus->empty()) {
            for (int c : *pin_cpus) {
                if (c >= 0 && c < GGML_MAX_N_THREADS) tp.cpumask[c] = true;
            }
        }
        struct ggml_threadpool * pool = fn_tp_new ? fn_tp_new(&tp) : nullptr;
        if (fn_set_threads) fn_set_threads(be, t);
        if (fn_set_tp && pool) fn_set_tp(be, pool);

        ggml_backend_graph_compute(be, g);   // warm-up (wakes worker pool & TLBs)
        std::vector<double> times;
        times.reserve(16);
        const auto t0 = std::chrono::steady_clock::now();
        do {
            const auto a = std::chrono::steady_clock::now();
            ggml_backend_graph_compute(be, g);
            times.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - a).count());
        } while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < budget_s || times.size() < 3);

        if (fn_set_tp) fn_set_tp(be, nullptr);
        if (fn_tp_free && pool) fn_tp_free(pool);
        return median_of(std::move(times));
    };

    auto measure = [&](int t, const std::vector<int> * pin_cpus) -> double {
        const double med_s = run_graph_median(gf, t, pin_cpus, seconds);
        return med_s > 0.0 ? (double) bytes / med_s / 1e9 : 0.0;
    };

    auto saturation = [](const std::vector<double> & gb, int n) -> int {
        const double best = *std::max_element(gb.begin() + 1, gb.begin() + n + 1);
        for (int t = 1; t <= n; t++) {
            if (gb[t] >= 0.95 * best) return t;
        }
        return n;
    };

    // Sweep 1..phys unpinned on an idle machine (deterministic, free of synthetic barrier convoy stalls).
    std::vector<double> gbps(phys + 1, 0.0);
    for (int t = 1; t <= phys; t++) {
        gbps[t] = measure(t, nullptr);
    }
    const int sat = saturation(gbps, phys);

    // Verify (S, 2S, 4S) scaling at `sat` threads to confirm working set escaped L3 / 3D V-Cache.
    const double t_1s = run_graph_median(gf1, sat, nullptr, 0.05);
    const double t_2s = run_graph_median(gf2, sat, nullptr, 0.05);
    const double t_4s = run_graph_median(gf,  sat, nullptr, 0.05);
    const bool cache_escaped = (t_1s > 0.0) && (t_2s > 1.35 * t_1s) && (t_4s > 1.65 * t_2s);

    // Analytical core reservation: OS-measured Direct-I/O reader CPU cores + GPU submission/spin thread.
    const int io_reserve  = sp.readable ? std::max(1, (int) std::ceil(sp.io_cpu_cores)) : 1;
    const int gpu_reserve = runs_on_gpu ? 1 : 0;
    int threads = std::max(1, std::min(sat, phys - io_reserve - gpu_reserve));

    // Hybrid P-core test (1 primary hardware thread per physical P-core -> prevents SMT sibling collisions and handles
    // non-contiguous Intel Arrow Lake layouts such as 0-1,10-15 via `fast_mask`).
    std::string fast_out;
    std::string fast_mask_out;
    std::vector<double> gbps_fast;
    const int n_fast_phys = (int) topo.fast_primary.size();
    if (n_fast_phys > 0 && n_fast_phys < phys) {
        gbps_fast.assign(n_fast_phys + 1, 0.0);
        for (int t = 1; t <= n_fast_phys; t++) {
            gbps_fast[t] = measure(t, &topo.fast_primary);
        }
        const int sat_f  = saturation(gbps_fast, n_fast_phys);
        const int n_slow = std::max(0, phys - n_fast_phys);
        // Candidate cores (Intel P-core, ARM big-core, or Socket-0 NUMA) are kept ONLY when measured > 5% faster.
        const int p_reserve = std::max(0, (io_reserve + gpu_reserve) - n_slow);
        const int tf = std::max(1, std::min(sat_f, n_fast_phys - p_reserve));
        if (gbps_fast[tf] > 1.05 * gbps[threads]) {
            threads       = tf;
            fast_out      = topo.fast_range;
            fast_mask_out = topo.fast_mask;
        }
    }

    // Prompt prefill (`-tb`) is compute-bound (tiled GEMM / iqk), so it scales across all physical cores minus GPU driver.
    const int threads_batch = std::max(threads, std::max(1, phys - gpu_reserve));
    auto list_json = [&](const std::vector<std::pair<ggml_backend_dev_t, size_t>> & devs, std::vector<TuneGpuInfo> & info) {
        std::string out;
        for (const auto & g : devs) {
            const std::string name = ggml_backend_dev_name(g.first);
            const double cur_gbps  = gpu_gbps(g.first, seconds);
            info.push_back({ name, g.second, cur_gbps });
            char gb[32];
            snprintf(gb, sizeof(gb), "%.0f", cur_gbps);
            out += (out.empty() ? "" : ", ") + std::string("{\"name\": \"") + json_escape(name) +
                   "\", \"desc\": \"" + json_escape(ggml_backend_dev_description(g.first)) +
                   "\", \"mib\": " + std::to_string(g.second) + ", \"gbps\": " + gb + "}";
        }
        return out;
    };
    std::vector<TuneGpuInfo> gpu_info, igpu_info;
    const std::string gpus = list_json(gpu_devs, gpu_info), igpus = list_json(igpu_devs, igpu_info);

    // Step 1-5: QSA Tiered KV & Memory Plan when inspecting a Qwen4 / QSA hybrid model.
    QsaKvPlan kv_plan;
    if (gm.parsed && (gm.arch == "qwen4exp" || (gm.indexer_head_size > 0 && gm.n_qsa_layers > 0))) {
        QsaPlanInput pin;
        pin.gm = gm;
        pin.sp = sp;
        size_t best_mib = 0;
        double best_gbps = 0.0;
        for (const auto & g : gpu_info) {
            if (g.gbps > best_gbps || (g.gbps == best_gbps && g.mib > best_mib)) { best_gbps = g.gbps; best_mib = g.mib; }
        }
        if (best_mib == 0) {
            for (const auto & g : igpu_info) {
                if (g.mib >= 24576 && g.mib > best_mib) { best_gbps = g.gbps; best_mib = g.mib; }
            }
        }
        pin.vram_total_bytes = vram_mib_ovr > 0 ? (vram_mib_ovr << 20) : ((uint64_t) best_mib << 20);
        pin.gpu_gbps         = best_gbps > 0.0 ? best_gbps : 450.0;
        pin.ram_total_bytes  = ram_mib_ovr > 0 ? (ram_mib_ovr << 20) : host_ram.total_bytes;
        pin.ram_avail_bytes  = ram_mib_ovr > 0 ? ((ram_mib_ovr << 20) * 85ull / 100ull) : host_ram.avail_bytes;
        pin.is_windows       = host_ram.is_windows;
        pin.ctx_tokens       = req_ctx > 0 ? req_ctx : (gm.n_ctx_train > 0 ? std::min<uint32_t>(gm.n_ctx_train, 65536u) : 65536u);
        pin.kv_fp8           = kv_fp8;
        pin.allow_kv_disk    = allow_kv_disk;
        pin.kv_page_override = kv_page_ovr;
        pin.kv_disk_path     = kv_disk_path;
        kv_plan = plan_qsa_kv_and_memory(pin);
    }

    const TuneRec rec = build_recommended_args(
        gpu_info, igpu_info, threads, threads_batch, fast_mask_out, !file.empty() && sp.readable, io,
        kv_plan.valid ? &kv_plan : nullptr);

    printf("{\"gpus\": [%s], \"igpus\": [%s], \"physical_cores\": %d, \"logical_cores\": %d, "
           "\"threads\": %d, \"threads_batch\": %d, \"saturation\": %d, "
           "\"fast_cpus\": \"%s\", \"fast_mask\": \"%s\", \"cache_escaped\": %s, \"gbps\": [",
           gpus.c_str(), igpus.c_str(), phys, topo.logical_cores,
           threads, threads_batch, sat,
           fast_out.c_str(), fast_mask_out.c_str(), cache_escaped ? "true" : "false");
    for (int t = 1; t <= phys; t++) {
        printf("%s%.1f", t > 1 ? ", " : "", gbps[t]);
    }
    printf("]");
    if (!gbps_fast.empty()) {
        printf(", \"fast_cores\": \"%s\", \"gbps_fast\": [",
               (!topo.fast_range.empty() ? topo.fast_range : topo.fast_mask).c_str());
        for (size_t t = 1; t < gbps_fast.size(); t++) {
            printf("%s%.1f", t > 1 ? ", " : "", gbps_fast[t]);
        }
        printf("]");
    }
    if (!file.empty()) {
        printf(", \"side_load\": %s, \"io_threads\": %d, \"io_cores\": %.2f, \"latency_us\": %.1f, "
               "\"piece_kib\": %zu, \"read_gbps\": [%.2f, %.2f, %.2f, %.2f, %.2f, %.2f]",
               sp.readable ? "true" : "false", io, sp.io_cpu_cores, sp.latency_us,
               piece >> 10,
               sp.rd_gbps[0], sp.rd_gbps[1], sp.rd_gbps[2], sp.rd_gbps[3], sp.rd_gbps[4], sp.rd_gbps[5]);
        if (sp.kv_small_probed) {
            printf(", \"kv_small_io\": {\"kv_8k_latency_us\": %.1f, \"kv_8k_gbps\": %.3f, "
                   "\"kv_32k_latency_us\": %.1f, \"kv_32k_gbps\": %.3f, "
                   "\"lambda_nvme_8k_us\": %.1f, \"d_nvme_8k_gbps\": %.3f, \"qd_knee\": %d}",
                   sp.kv_8k_latency_us, sp.kv_8k_gbps, sp.kv_32k_latency_us, sp.kv_32k_gbps,
                   sp.lambda_nvme_8k_us, sp.d_nvme_8k_gbps, sp.qd_knee);
        }
    } else {
        printf(", \"side_load\": false");
    }
    if (kv_plan.valid) {
        printf(", \"kv_plan\": {\"arch\": \"%s\", \"ctx\": %u, \"tier\": \"%s\", "
               "\"full_weights_in_vram\": %s, \"wv_fastpath_eligible\": %s, "
               "\"vram_tokens\": %u, \"ram_tokens\": %u, \"nvme_tokens\": %u, \"page_tokens\": %u, "
               "\"b_gdn_state_mib\": %.1f, \"b_idx_k_mib\": %.1f, \"b_qsa_kv_mib\": %.1f, \"b_kv_hot_min_mib\": %.1f, "
               "\"qd_knee\": %d, \"qd_moe\": %d, \"qd_kv\": %d, "
               "\"m_ram_pages\": %.2f, \"m_nvme_pages\": %.2f, \"t_kv_io_ms\": %.3f, \"t_overlap_ms\": %.3f, "
               "\"direct_io\": %s, \"append_only_cold\": %s}",
               json_escape(gm.arch).c_str(), kv_plan.ctx_tokens, kv_plan.kv_offload.c_str(),
               kv_plan.full_weights_in_vram ? "true" : "false", kv_plan.wv_fastpath_eligible ? "true" : "false",
               kv_plan.kv_vram_tokens, kv_plan.kv_ram_tokens, kv_plan.kv_nvme_tokens, kv_plan.kv_page_tokens,
               kv_plan.pools.b_gdn_state / (1024.0 * 1024.0),
               kv_plan.pools.b_idx_k_total / (1024.0 * 1024.0),
               kv_plan.pools.b_qsa_kv_total / (1024.0 * 1024.0),
               kv_plan.pools.b_kv_hot_min / (1024.0 * 1024.0),
               kv_plan.qd_knee, kv_plan.qd_moe, kv_plan.qd_kv,
               kv_plan.m_ram_pages, kv_plan.m_nvme_pages, kv_plan.t_kv_io_ms, kv_plan.t_overlap_ms,
               kv_plan.kv_direct_io ? "true" : "false", kv_plan.kv_append_only_cold ? "true" : "false");
    }
    printf(", \"recommended_vram_device\": \"%s\", \"recommended_args\": [", json_escape(rec.vram_device).c_str());
    for (size_t i = 0; i < rec.args.size(); i++) {
        printf("%s\"%s\"", i > 0 ? ", " : "", json_escape(rec.args[i]).c_str());
    }
    printf("]}\n");

    ggml_backend_buffer_free(buf);
    ggml_backend_free(be);
    ggml_free(ctx);
    return 0;
}
