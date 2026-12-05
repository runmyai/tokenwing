#include "llama-wv-fastpath.h"

#include "llama-impl.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>
#include <unordered_map>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#include <unistd.h>
#endif

namespace {

// ---- Exact ABI v5 Mirror of wv_universal_runtime/csrc/wv_c_api.h ----
constexpr int32_t WV_ABI_MIN_VERSION    = 5;
constexpr int32_t WV_TIER_2B25_VQ8      = 0;
constexpr int32_t WV_TIER_3B38_LUT3     = 1;
constexpr int32_t WV_TIER_4B38_LUT4     = 2;
constexpr int32_t WV_TIER_VQ12_4096     = 3;
constexpr int32_t WV_TIER_NVFP4         = 4;
constexpr int32_t WV_TIER_1B75_VQ8_4C32 = 5;
constexpr int32_t WV_TIER_SWZ8_G32      = 8;

constexpr int32_t WV_WMODE_LUT34    = 0;
constexpr int32_t WV_WMODE_VQ8      = 1;
constexpr int32_t WV_WMODE_SWZ8     = 2;
constexpr int32_t WV_WMODE_VQ12     = 3;
constexpr int32_t WV_WMODE_NVFP4    = 4;
constexpr int32_t WV_WMODE_VQ8_4C32 = 5;

struct WvSwzWeightC {
    const void * pk     = nullptr;
    const void * sc     = nullptr;
    const void * bk     = nullptr;
    int32_t      w_mode = 0;
    int32_t      pad0   = 0;
};

struct WvQ4GlobalsC {
    int32_t      device_id          = 0;
    int32_t      num_layers         = 40;
    int32_t      hidden_size        = 2048;
    int32_t      hc_num_streams     = 4;
    int32_t      hc_lowrank         = 256;
    int32_t      vocab_size_padded  = 248320;
    int32_t      vocab_size_real    = 248320;
    int32_t      max_seq            = 4096;
    int32_t      b_max              = 1;
    int32_t      eos_id             = 248044;
    int32_t      eot_id             = 248044;
    int32_t      image_token_id     = 248056;
    int32_t      video_token_id     = 248057;
    int32_t      emb_mode           = 0;
    int32_t      kv_mode            = 2;
    int32_t      scomm_is_bf16      = 0;
    int32_t      scomm_sr           = 0;
    int32_t      use_vhead_2stage   = 1;
    int32_t      use_pdl            = 1;
    int32_t      enable_cuda_graphs = 1;
    int32_t      has_ple            = 0;
    int32_t      mrope_sec_t        = 11;
    int32_t      mrope_sec_h        = 11;
    int32_t      mrope_sec_w        = 10;
    int32_t      head_fwht_mode     = 0;
    uint32_t     head_randsign_seed = 0;
    int32_t      hc_is_bf16         = 1;
    int32_t      sign_mode          = 0;
    float        rms_eps            = 1e-6f;
    float        rope_theta         = 1e7f;
    const void * emb                = nullptr;
    const float* out_hc_norm        = nullptr;
    const void * out_hc_dn_q8       = nullptr;
    const void * out_hc_dn_sc       = nullptr;
    const void * out_hc_up_q8       = nullptr;
    const void * out_hc_up_sc       = nullptr;
    WvSwzWeightC head;
};

struct WvQ4PleC {
    int32_t         ple_layer_idx    = 1;
    int32_t         ple_dim          = 2048;
    int32_t         ple_num_heads    = 16;
    int32_t         ple_kv_rows      = 10240;
    int32_t         dilation         = 3;
    int32_t         conv_k           = 4;
    int32_t         ple_kv_fwht_mode = 0;
    uint32_t        ple_kv_seed      = 0;
    int32_t         ple_kv_is_bf16   = 1;
    int32_t         pad_ple0         = 0;
    const void *    ple_q4           = nullptr;
    const int64_t * ple_mult3        = nullptr;
    const int64_t * ple_vsz          = nullptr;
    const int64_t * ple_off          = nullptr;
    const void *    ple_kv_bf16      = nullptr;
    WvSwzWeightC    ple_kv;
    const float *   ple_nk           = nullptr;
    const float *   ple_nq           = nullptr;
    const float *   ple_nc           = nullptr;
    const void *    ple_cw           = nullptr;
};

struct WvQ4LayerC {
    int32_t         is_qsa             = 0;
    int32_t         hc_lowrank         = 256;
    int32_t         gdn_hk             = 16;
    int32_t         gdn_hv             = 32;
    int32_t         gdn_dh             = 128;
    int32_t         gdn_gate_mode      = 0;
    int32_t         ab_w_is_bf16       = 1;
    int32_t         num_q_heads        = 16;
    int32_t         num_kv_heads       = 2;
    int32_t         head_dim           = 256;
    int32_t         rotary_dim         = 64;
    int32_t         idx_n_heads        = 4;
    int32_t         idx_kv_heads       = 1;
    int32_t         idx_head_dim       = 128;
    int32_t         idx_compress_ratio = 4;
    int32_t         idx_budget         = 2048;
    int32_t         num_experts        = 256;
    int32_t         top_k              = 8;
    int32_t         inter_size         = 512;
    int32_t         shared_inter_size  = 512;
    int32_t         hot_w_mode         = WV_WMODE_VQ12;
    int32_t         cold_w_mode        = WV_WMODE_VQ8;
    int32_t         has_sh_exp         = 0;
    int32_t         has_sh_gate        = 0;
    int32_t         w_router_is_bf16   = 1;
    int32_t         svd_rank           = 0;
    int32_t         n_svd              = 0;
    int32_t         attn_in_fwht       = 0;
    uint32_t        attn_in_seed       = 0;
    int32_t         attn_out_fwht      = 0;
    uint32_t        attn_out_seed      = 0;
    int32_t         moe_in_fwht        = 2;
    uint32_t        moe_in_seed        = 0;
    int32_t         moe_mid_fwht       = 2;
    uint32_t        moe_mid_seed       = 0;
    int32_t         sh_in_fwht         = 0;
    uint32_t        sh_in_seed         = 0;
    int32_t         sh_mid_fwht        = 0;
    uint32_t        sh_mid_seed        = 0;
    int32_t         pad0               = 0;
    int32_t         pad1               = 0;
    const float *   hc_a_norm          = nullptr;
    const void *    hc_a_dn_q8         = nullptr;
    const void *    hc_a_dn_sc         = nullptr;
    const void *    hc_a_up_q8         = nullptr;
    const void *    hc_a_up_sc         = nullptr;
    const void *    hc_a_inj           = nullptr;
    const float *   hc_f_norm          = nullptr;
    const void *    hc_f_dn_q8         = nullptr;
    const void *    hc_f_dn_sc         = nullptr;
    const void *    hc_f_up_q8         = nullptr;
    const void *    hc_f_up_sc         = nullptr;
    const void *    hc_f_inj           = nullptr;
    WvSwzWeightC    br_in;
    WvSwzWeightC    br_out;
    const void *    ab_w               = nullptr;
    const float *   conv_w             = nullptr;
    const float *   A_log              = nullptr;
    const float *   dt_bias            = nullptr;
    const float *   ssm_norm           = nullptr;
    const float *   q_norm             = nullptr;
    const float *   k_norm             = nullptr;
    const void *    idx_qk_bf16        = nullptr;
    const float *   idx_q_norm         = nullptr;
    const float *   idx_k_norm         = nullptr;
    const void *    w_router           = nullptr;
    const float *   w_sh_gate          = nullptr;
    const uint8_t * exp_tiers          = nullptr;
    const int32_t * hot_map            = nullptr;
    const int32_t * cold_map           = nullptr;
    WvSwzWeightC    hot_gu;
    WvSwzWeightC    hot_dn;
    WvSwzWeightC    cold_gu;
    WvSwzWeightC    cold_dn;
    WvSwzWeightC    sh_gu;
    WvSwzWeightC    sh_dn;
    const int32_t * dn_svd_map         = nullptr;
    const void *    dn_svd_u_f16       = nullptr;
    const void *    dn_svd_v_f16       = nullptr;
};

struct WvQ4MtpC {
    int32_t         enabled       = 0;
    int32_t         k_draft       = 4;
    int32_t         use_sam       = 1;
    int32_t         sam_min_match = 3;
    int32_t         sam_max_ext   = 4;
    int32_t         sam_ctx_win   = 32;
    int32_t         fc_is_bf16    = 1;
    int32_t         fc_fwht_mode  = 0;
    uint32_t        fc_emb_seed   = 0;
    uint32_t        fc_hid_seed   = 0;
    const float *   fc_emb_norm   = nullptr;
    const float *   fc_hid_norm   = nullptr;
    const void *    fc_emb_bf16   = nullptr;
    const void *    fc_hid_bf16   = nullptr;
    WvSwzWeightC    fc_emb_sw;
    WvSwzWeightC    fc_hid_sw;
    const float *   out_hc_norm   = nullptr;
    const void *    out_hc_dn_q8  = nullptr;
    const void *    out_hc_dn_sc  = nullptr;
    const void *    out_hc_up_q8  = nullptr;
    const void *    out_hc_up_sc  = nullptr;
    const uint8_t * sam_ident_mask = nullptr;
    WvQ4LayerC      layer;
};

struct WvQ4SpecStatsC {
    int64_t total_steps    = 0;
    int64_t verify_rounds  = 0;
    int64_t total_drafted  = 0;
    int64_t total_accepted = 0;
    int64_t mtp_hits       = 0;
    int64_t sam_hits       = 0;
    double  accept_len_avg = 0.0;
    double  decode_ms      = 0.0;
    double  prefill_ms     = 0.0;
};

// IEEE-754 FP16 <-> FP32 conversion helpers for rescale_swz8_wire_x127 & BF16 -> F32 norm loading.
static float fp16_to_f32(uint16_t h) {
    const uint32_t s = ((uint32_t) (h >> 15)) << 31;
    uint32_t e = (h >> 10) & 0x1fu;
    uint32_t m = h & 0x3ffu;
    uint32_t f = 0;
    if (e == 0) {
        if (m == 0) {
            f = s;
        } else {
            e = 127 - 14;
            while ((m & 0x400u) == 0) { m <<= 1; e--; }
            m &= 0x3ffu;
            f = s | (e << 23) | (m << 13);
        }
    } else if (e == 31) {
        f = s | 0x7f800000u | (m << 13);
    } else {
        f = s | ((e + (127 - 15)) << 23) | (m << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &f, 4);
    return out;
}

static uint16_t f32_to_fp16(float x) {
    if (x > 65504.0f) x = 65504.0f;
    if (x < -65504.0f) x = -65504.0f;
    uint32_t f = 0;
    std::memcpy(&f, &x, 4);
    const uint16_t s = (uint16_t) ((f >> 16) & 0x8000u);
    int32_t e = (int32_t) ((f >> 23) & 0xffu) - 127 + 15;
    uint32_t m = f & 0x7fffffu;
    if (e <= 0) {
        if (e < -10) return s;
        m |= 0x800000u;
        const uint32_t shift = (uint32_t) (14 - e);
        const uint32_t round_bit = 1u << (shift - 1);
        return (uint16_t) (s | ((m + round_bit) >> shift));
    }
    if (e >= 31) return (uint16_t) (s | 0x7bffu);
    const uint32_t rounded = (m + 0x1000u) >> 13;
    if (rounded >= 0x400u) {
        e++;
        return (e >= 31) ? (uint16_t) (s | 0x7bffu) : (uint16_t) (s | ((uint16_t) e << 10));
    }
    return (uint16_t) (s | ((uint16_t) e << 10) | (uint16_t) rounded);
}

static float bf16_to_f32(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float out = 0.0f;
    std::memcpy(&out, &u, 4);
    return out;
}

static void rescale_swz8_wire_x127_inplace(std::vector<uint8_t> & wire) {
    const size_t n_blks = wire.size() / 34u;
    for (size_t b = 0; b < n_blks; ++b) {
        uint16_t h = 0;
        std::memcpy(&h, wire.data() + b * 34u, 2);
        const uint16_t h2 = f32_to_fp16(fp16_to_f32(h) * 127.0f);
        std::memcpy(wire.data() + b * 34u, &h2, 2);
    }
}

static std::vector<uint8_t> deinterleave_qsa_qproj(
        const std::vector<uint8_t> & q_wire, int32_t num_q_heads, int32_t head_dim) {
    const size_t total_rows = (size_t) (2 * num_q_heads * head_dim);
    if (total_rows == 0 || (q_wire.size() % total_rows) != 0) {
        return q_wire;
    }
    const size_t rb = q_wire.size() / total_rows;
    std::vector<uint8_t> out(q_wire.size());
    for (int32_t h = 0; h < num_q_heads; ++h) {
        for (int32_t p = 0; p < 2; ++p) {
            const size_t src_row = (size_t) ((h * 2 + p) * head_dim);
            const size_t dst_row = (size_t) ((p * num_q_heads + h) * head_dim);
            std::memcpy(out.data() + dst_row * rb, q_wire.data() + src_row * rb, (size_t) head_dim * rb);
        }
    }
    return out;
}

static bool mode_name_to_tier_wmode(const std::string & name, int32_t & out_tier, int32_t & out_wmode) {
    if (name == "vq4096" || name == "vq12") { out_tier = WV_TIER_VQ12_4096;     out_wmode = WV_WMODE_VQ12;     return true; }
    if (name == "vq8_4coset" || name == "vq8") { out_tier = WV_TIER_2B25_VQ8;   out_wmode = WV_WMODE_VQ8;      return true; }
    if (name == "vq8_4c32")                 { out_tier = WV_TIER_1B75_VQ8_4C32; out_wmode = WV_WMODE_VQ8_4C32; return true; }
    if (name == "swz8")                     { out_tier = WV_TIER_SWZ8_G32;      out_wmode = WV_WMODE_SWZ8;     return true; }
    if (name == "nvfp4" || name == "fp4")   { out_tier = WV_TIER_NVFP4;         out_wmode = WV_WMODE_NVFP4;    return true; }
    if (name == "lut3")                     { out_tier = WV_TIER_3B38_LUT3;     out_wmode = WV_WMODE_LUT34;    return true; }
    if (name == "lut4")                     { out_tier = WV_TIER_4B38_LUT4;     out_wmode = WV_WMODE_LUT34;    return true; }
    return false;
}

static void swizzled_sizes(int32_t w_mode, int32_t R, int32_t K, uint64_t & pk_b, uint64_t & sc_b, uint64_t & bk_b) {
    const uint64_t n_t8   = (uint64_t) (R >> 3);
    const uint64_t n_b128 = (uint64_t) (K >> 7);
    const uint64_t n_kc32 = (uint64_t) (K >> 5);
    if (w_mode == WV_WMODE_VQ8) {
        const uint64_t n_b64 = (uint64_t) (K >> 6);
        pk_b = n_t8 * n_b64 * 32ull * 4ull;
        sc_b = n_t8 * n_kc32 * 8ull * 2ull;
        bk_b = 0;
    } else if (w_mode == WV_WMODE_VQ8_4C32) {
        const uint64_t n_b256 = (uint64_t) (K >> 8);
        pk_b = n_t8 * (n_b256 * 3ull) * 32ull * 4ull;
        sc_b = n_t8 * n_kc32 * 8ull * 2ull;
        bk_b = 0;
    } else if (w_mode == WV_WMODE_SWZ8) {
        pk_b = n_t8 * (n_kc32 * 2ull) * 32ull * 4ull;
        sc_b = n_t8 * n_kc32 * 8ull * 2ull;
        bk_b = 0;
    } else {
        // VQ12 / NVFP4 / LUT34
        pk_b = n_t8 * n_kc32 * 32ull * 4ull;
        sc_b = n_t8 * n_kc32 * 8ull * 2ull;
        bk_b = n_t8 * n_b128 * 8ull;
    }
}

// Pure C++ Safetensors shard reader (zero Python dependency).
struct SafetensorsShard {
    struct Entry {
        std::string           dtype;
        std::vector<int64_t>  shape;
        uint64_t              off_beg = 0;
        uint64_t              off_end = 0;
    };

    std::ifstream                          ifs;
    uint64_t                               data_base = 0;
    std::unordered_map<std::string, Entry> entries;

    bool open(const std::filesystem::path & path) {
        entries.clear();
        ifs.close();
        ifs.open(path, std::ios::binary);
        if (!ifs) return false;
        uint64_t hdr_len = 0;
        ifs.read(reinterpret_cast<char *>(&hdr_len), 8);
        if (!ifs || hdr_len == 0 || hdr_len > (256ull << 20)) return false;
        std::string hdr((size_t) hdr_len, '\0');
        ifs.read(hdr.data(), (std::streamsize) hdr_len);
        if (!ifs) return false;
        data_base = 8ull + hdr_len;
        auto j = nlohmann::json::parse(hdr, nullptr, false);
        if (j.is_discarded() || !j.is_object()) return false;
        for (auto it = j.begin(); it != j.end(); ++it) {
            if (it.key() == "__metadata__" || !it.value().is_object()) continue;
            Entry e;
            e.dtype = it.value().value("dtype", "");
            if (it.value().contains("shape") && it.value()["shape"].is_array()) {
                for (const auto & d : it.value()["shape"]) e.shape.push_back(d.get<int64_t>());
            }
            if (it.value().contains("data_offsets") && it.value()["data_offsets"].is_array() &&
                    it.value()["data_offsets"].size() == 2) {
                e.off_beg = it.value()["data_offsets"][0].get<uint64_t>();
                e.off_end = it.value()["data_offsets"][1].get<uint64_t>();
            }
            entries.emplace(it.key(), std::move(e));
        }
        return true;
    }

    bool has(const std::string & k) const { return entries.find(k) != entries.end(); }

    bool read_raw(const std::string & k, std::vector<uint8_t> & out, Entry * out_entry = nullptr) {
        auto it = entries.find(k);
        if (it == entries.end()) return false;
        const auto & e = it->second;
        const uint64_t n = e.off_end >= e.off_beg ? (e.off_end - e.off_beg) : 0;
        out.resize((size_t) n);
        if (n > 0) {
            ifs.seekg((std::streamoff) (data_base + e.off_beg), std::ios::beg);
            ifs.read(reinterpret_cast<char *>(out.data()), (std::streamsize) n);
            if (!ifs) return false;
        }
        if (out_entry) *out_entry = e;
        return true;
    }

    uint64_t byte_size(const std::string & k) const {
        auto it = entries.find(k);
        if (it == entries.end()) return 0;
        const auto & e = it->second;
        return e.off_end >= e.off_beg ? (e.off_end - e.off_beg) : 0;
    }

    // Stream tensor bytes directly into caller-owned memory (e.g. UVA pinned RAM for 11.5 GB ple_q4_0.safetensors)
    // to avoid allocating a second multi-GB host copy.
    bool read_raw_into(const std::string & k, void * dst, uint64_t nbytes) {
        auto it = entries.find(k);
        if (it == entries.end() || !dst) return false;
        const auto & e = it->second;
        const uint64_t n = e.off_end >= e.off_beg ? (e.off_end - e.off_beg) : 0;
        if (n != nbytes) return false;
        ifs.seekg((std::streamoff) (data_base + e.off_beg), std::ios::beg);
        uint8_t * p = static_cast<uint8_t *>(dst);
        uint64_t rem = n;
        constexpr uint64_t kChunk = 64ull << 20;
        while (rem > 0) {
            const uint64_t take = std::min<uint64_t>(rem, kChunk);
            ifs.read(reinterpret_cast<char *>(p), (std::streamsize) take);
            if (!ifs) return false;
            p   += take;
            rem -= take;
        }
        return true;
    }

    bool read_f32(const std::string & k, std::vector<float> & out, float add_bias = 0.0f) {
        std::vector<uint8_t> raw;
        Entry e;
        if (!read_raw(k, raw, &e)) return false;
        if (e.dtype == "F32") {
            const size_t n = raw.size() / 4u;
            out.resize(n);
            std::memcpy(out.data(), raw.data(), n * 4u);
        } else if (e.dtype == "BF16") {
            const size_t n = raw.size() / 2u;
            out.resize(n);
            for (size_t i = 0; i < n; ++i) {
                uint16_t b = 0;
                std::memcpy(&b, raw.data() + i * 2u, 2);
                out[i] = bf16_to_f32(b);
            }
        } else if (e.dtype == "F16") {
            const size_t n = raw.size() / 2u;
            out.resize(n);
            for (size_t i = 0; i < n; ++i) {
                uint16_t h = 0;
                std::memcpy(&h, raw.data() + i * 2u, 2);
                out[i] = fp16_to_f32(h);
            }
        } else {
            return false;
        }
        if (add_bias != 0.0f) {
            for (float & v : out) v += add_bias;
        }
        return true;
    }
};

// Dynamic library symbol table for wv_runtime_core (ABI v5).
struct WvCoreApi {
    void * lib = nullptr;

    int32_t (*abi_version)() = nullptr;
    const char * (*get_last_error)() = nullptr;
    int32_t (*init_tables)(int32_t, const void *, const void *, const void *, const void *, void *) = nullptr;
    int32_t (*set_vq8_4c32_table)(int32_t, const void *) = nullptr;
    int32_t (*swizzle_wire_gpu)(const void *, void *, void *, void *, int32_t, int32_t, int32_t, void *) = nullptr;
    int32_t (*cuda_malloc)(int32_t, uint64_t, void **) = nullptr;
    int32_t (*cuda_free)(int32_t, void *) = nullptr;
    int32_t (*cuda_pinned_alloc)(uint64_t, void **) = nullptr;
    void    (*cuda_pinned_free)(void *) = nullptr;
    int32_t (*cuda_memcpy_h2d)(int32_t, void *, const void *, uint64_t, void *) = nullptr;
    int32_t (*cuda_sync_device)(int32_t) = nullptr;

    int32_t (*q4_create)(const WvQ4GlobalsC *, void **) = nullptr;
    int32_t (*q4_set_ple)(void *, const WvQ4PleC *) = nullptr;
    int32_t (*q4_set_layer)(void *, int32_t, const WvQ4LayerC *) = nullptr;
    int32_t (*q4_set_mtp)(void *, const WvQ4MtpC *) = nullptr;
    int32_t (*q4_finalize)(void *) = nullptr;
    int32_t (*q4_reset)(void *) = nullptr;
    int32_t (*q4_reset_slot)(void *, int32_t) = nullptr;
    int32_t (*q4_deactivate_slot)(void *, int32_t) = nullptr;
    int32_t (*q4_prefill)(void *, const int32_t *, int32_t, int32_t *) = nullptr;
    int32_t (*q4_prefill_slot)(void *, int32_t, const int32_t *, int32_t, int32_t *) = nullptr;
    int32_t (*q4_prefill_slot_last_logits)(void *, int32_t, const int32_t *, int32_t, float *, int32_t *) = nullptr;
    int32_t (*q4_prefill_mm)(void *, const int32_t *, int32_t, const void *, int32_t, int32_t,
                             const void *, int32_t, int32_t, const int32_t *, int32_t, int32_t *) = nullptr;
    int32_t (*q4_prefill_slot_mm)(void *, int32_t, const int32_t *, int32_t, const void *, int32_t, int32_t,
                                  const void *, int32_t, int32_t, const int32_t *, int32_t, int32_t *) = nullptr;
    int32_t (*q4_forward_step)(void *, int32_t, int32_t *) = nullptr;
    int32_t (*q4_forward_step_logits)(void *, int32_t, float *) = nullptr;
    int32_t (*q4_forward_mm_logits_f32)(void *, const int32_t *, int32_t, const void *, int32_t, int32_t,
                                        const void *, int32_t, int32_t, const int32_t *, int32_t, float *) = nullptr;
    int32_t (*q4_step_batch)(void *, const int32_t *, const int32_t *, int32_t, int32_t *) = nullptr;
    int32_t (*q4_decode_greedy)(void *, const int32_t *, int32_t, int32_t, int32_t, int32_t *, int32_t *) = nullptr;
    int32_t (*q4_decode_mtp)(void *, const int32_t *, int32_t, int32_t, int32_t, int32_t, int32_t,
                             int32_t *, int32_t *, WvQ4SpecStatsC *) = nullptr;
    void    (*q4_destroy)(void *) = nullptr;

    template <typename Fn>
    bool load_sym(const char * name, Fn & out, bool required = true) {
#ifdef _WIN32
        void * p = reinterpret_cast<void *>(GetProcAddress((HMODULE) lib, name));
#else
        void * p = dlsym(lib, name);
#endif
        out = reinterpret_cast<Fn>(p);
        return !required || p != nullptr;
    }

    bool open(const std::string & explicit_path, std::string * out_err) {
        std::vector<std::string> cands;
        if (!explicit_path.empty()) cands.push_back(explicit_path);
        if (const char * env = std::getenv("WV_RUNTIME_LIB"); env && env[0]) cands.push_back(env);
        std::filesystem::path exe_dir;
#ifdef _WIN32
        char exe_buf[MAX_PATH] = {};
        if (DWORD n = GetModuleFileNameA(nullptr, exe_buf, MAX_PATH); n > 0 && n < MAX_PATH) {
            exe_dir = std::filesystem::path(exe_buf).parent_path();
        }
        if (!exe_dir.empty()) {
            cands.push_back((exe_dir / "wv_runtime_core.dll").string());
        }
        cands.push_back("wv_runtime_core.dll");
        cands.push_back("bin\\wv_runtime_core.dll");
#elif defined(__APPLE__)
        cands.push_back("libwv_runtime_core.dylib");
        cands.push_back("wv_runtime_core.dylib");
#else
        char exe_buf[4096] = {};
        if (ssize_t n = readlink("/proc/self/exe", exe_buf, sizeof(exe_buf) - 1); n > 0) {
            exe_buf[n] = '\0';
            exe_dir = std::filesystem::path(exe_buf).parent_path();
        }
        if (!exe_dir.empty()) {
            cands.push_back((exe_dir / "wv_runtime_core.so").string());
            cands.push_back((exe_dir / "libwv_runtime_core.so").string());
        }
        cands.push_back("wv_runtime_core.so");
        cands.push_back("./wv_runtime_core.so");
        cands.push_back("libwv_runtime_core.so");
        cands.push_back("./libwv_runtime_core.so");
#endif
        for (const auto & p : cands) {
#ifdef _WIN32
            lib = (void *) LoadLibraryA(p.c_str());
#else
            lib = dlopen(p.c_str(), RTLD_NOW | RTLD_LOCAL);
#endif
            if (lib) break;
        }
        if (!lib) {
            if (out_err) *out_err = "could not load wv_runtime_core shared library (set --wv-runtime or WV_RUNTIME_LIB)";
            return false;
        }
        bool ok = true;
        ok &= load_sym("wv_abi_version",           abi_version);
        ok &= load_sym("wv_get_last_error",        get_last_error, false);
        ok &= load_sym("wv_init_tables",           init_tables);
        ok &= load_sym("wv_set_vq8_4c32_table",    set_vq8_4c32_table, false);
        ok &= load_sym("wv_swizzle_wire_gpu",      swizzle_wire_gpu);
        ok &= load_sym("wv_cuda_malloc",           cuda_malloc);
        ok &= load_sym("wv_cuda_free",             cuda_free);
        ok &= load_sym("wv_cuda_pinned_alloc",     cuda_pinned_alloc);
        ok &= load_sym("wv_cuda_pinned_free",      cuda_pinned_free);
        ok &= load_sym("wv_cuda_memcpy_h2d",       cuda_memcpy_h2d);
        ok &= load_sym("wv_cuda_sync_device",      cuda_sync_device);
        ok &= load_sym("wv_q4_create",             q4_create);
        ok &= load_sym("wv_q4_set_ple",            q4_set_ple);
        ok &= load_sym("wv_q4_set_layer",          q4_set_layer);
        ok &= load_sym("wv_q4_set_mtp",            q4_set_mtp);
        ok &= load_sym("wv_q4_finalize",           q4_finalize);
        ok &= load_sym("wv_q4_reset",              q4_reset);
        ok &= load_sym("wv_q4_reset_slot",         q4_reset_slot);
        ok &= load_sym("wv_q4_deactivate_slot",    q4_deactivate_slot);
        ok &= load_sym("wv_q4_prefill",            q4_prefill);
        ok &= load_sym("wv_q4_prefill_slot",       q4_prefill_slot);
        ok &= load_sym("wv_q4_prefill_slot_last_logits", q4_prefill_slot_last_logits, false);
        ok &= load_sym("wv_q4_prefill_mm",         q4_prefill_mm, false);
        ok &= load_sym("wv_q4_prefill_slot_mm",    q4_prefill_slot_mm, false);
        ok &= load_sym("wv_q4_forward_step",       q4_forward_step);
        ok &= load_sym("wv_q4_forward_step_logits", q4_forward_step_logits);
        ok &= load_sym("wv_q4_forward_mm_logits_f32", q4_forward_mm_logits_f32, false);
        ok &= load_sym("wv_q4_step_batch",         q4_step_batch);
        ok &= load_sym("wv_q4_decode_greedy",      q4_decode_greedy, false);
        ok &= load_sym("wv_q4_decode_mtp",         q4_decode_mtp, false);
        ok &= load_sym("wv_q4_destroy",            q4_destroy);
        if (!ok) {
            if (out_err) *out_err = "wv_runtime_core is missing required wv_q4_* ABI v5 symbols";
            close();
            return false;
        }
        const int32_t ver = abi_version();
        if (ver < WV_ABI_MIN_VERSION) {
            if (out_err) *out_err = "wv_runtime_core ABI version too old (need >= 5, got " + std::to_string(ver) + ")";
            close();
            return false;
        }
        return true;
    }

    void close() {
        if (!lib) return;
#ifdef _WIN32
        FreeLibrary((HMODULE) lib);
#else
        dlclose(lib);
#endif
        lib = nullptr;
    }
};

} // namespace

struct llama_wv_fastpath::Impl {
    WvCoreApi                  api;
    llama_wv_fastpath_config   cfg;
    void *                     handle = nullptr;
    std::vector<void *>        dev_allocs;
    std::vector<void *>        uva_allocs;
    std::unordered_map<llama_seq_id, int32_t> seq_to_slot;
    std::vector<bool>          slot_used;

    // Live runtime counters
    uint64_t n_prefill_calls    = 0;
    uint64_t n_prefill_tokens   = 0;
    uint64_t n_greedy_steps     = 0;
    uint64_t n_logits_steps     = 0;
    uint64_t n_batch_steps      = 0;
    uint64_t n_mtp_calls        = 0;
    uint64_t n_mtp_accepted     = 0;
    uint64_t n_mtp_drafted      = 0;
    double   t_prefill_ms       = 0.0;
    double   t_decode_ms        = 0.0;
    mutable std::mutex mtx;

    void * upload_dev(const void * src, uint64_t nbytes) {
        if (!src || nbytes == 0) return nullptr;
        void * dptr = nullptr;
        if (api.cuda_malloc(cfg.device_id, std::max<uint64_t>(16ull, nbytes), &dptr) != 0 || !dptr) {
            return nullptr;
        }
        if (api.cuda_memcpy_h2d(cfg.device_id, dptr, src, nbytes, nullptr) != 0) {
            api.cuda_free(cfg.device_id, dptr);
            return nullptr;
        }
        dev_allocs.push_back(dptr);
        return dptr;
    }

    void * upload_uva(const void * src, uint64_t nbytes) {
        if (!src || nbytes == 0) return nullptr;
        void * hptr = nullptr;
        if (api.cuda_pinned_alloc(std::max<uint64_t>(16ull, nbytes), &hptr) != 0 || !hptr) {
            return nullptr;
        }
        std::memcpy(hptr, src, (size_t) nbytes);
        uva_allocs.push_back(hptr);
        return hptr;
    }

    WvSwzWeightC swizzle_to_gpu(const uint8_t * wire, uint64_t wire_bytes, int32_t tier, int32_t w_mode, int32_t R, int32_t K) {
        WvSwzWeightC out{};
        out.w_mode = w_mode;
        if (!wire || wire_bytes == 0 || R <= 0 || K <= 0) return out;
        uint64_t pk_b = 0, sc_b = 0, bk_b = 0;
        swizzled_sizes(w_mode, R, K, pk_b, sc_b, bk_b);
        void * pk = nullptr; void * sc = nullptr; void * bk = nullptr; void * stage = nullptr;
        if (api.cuda_malloc(cfg.device_id, std::max<uint64_t>(16ull, pk_b), &pk) != 0) return out;
        if (api.cuda_malloc(cfg.device_id, std::max<uint64_t>(16ull, sc_b), &sc) != 0) { api.cuda_free(cfg.device_id, pk); return out; }
        if (bk_b > 0 && api.cuda_malloc(cfg.device_id, bk_b, &bk) != 0) {
            api.cuda_free(cfg.device_id, pk); api.cuda_free(cfg.device_id, sc); return out;
        }
        if (api.cuda_malloc(cfg.device_id, wire_bytes, &stage) != 0) {
            api.cuda_free(cfg.device_id, pk); api.cuda_free(cfg.device_id, sc);
            if (bk) api.cuda_free(cfg.device_id, bk);
            return out;
        }
        api.cuda_memcpy_h2d(cfg.device_id, stage, wire, wire_bytes, nullptr);
        api.swizzle_wire_gpu(stage, pk, sc, bk, tier, R, K, nullptr);
        api.cuda_sync_device(cfg.device_id);
        api.cuda_free(cfg.device_id, stage);
        dev_allocs.push_back(pk);
        dev_allocs.push_back(sc);
        if (bk) dev_allocs.push_back(bk);
        out.pk = pk; out.sc = sc; out.bk = bk;
        return out;
    }

    WvSwzWeightC swizzle_stacked_to_gpu(
            const uint8_t * wire, int32_t n_exp, uint64_t one_wire_bytes,
            int32_t tier, int32_t w_mode, int32_t R, int32_t K) {
        WvSwzWeightC out{};
        out.w_mode = w_mode;
        if (!wire || n_exp <= 0 || one_wire_bytes == 0) return out;
        uint64_t pk_e = 0, sc_e = 0, bk_e = 0;
        swizzled_sizes(w_mode, R, K, pk_e, sc_e, bk_e);
        void * pk = nullptr; void * sc = nullptr; void * bk = nullptr; void * stage = nullptr;
        if (api.cuda_malloc(cfg.device_id, std::max<uint64_t>(16ull, (uint64_t) n_exp * pk_e), &pk) != 0) return out;
        if (api.cuda_malloc(cfg.device_id, std::max<uint64_t>(16ull, (uint64_t) n_exp * sc_e), &sc) != 0) {
            api.cuda_free(cfg.device_id, pk); return out;
        }
        if (bk_e > 0 && api.cuda_malloc(cfg.device_id, (uint64_t) n_exp * bk_e, &bk) != 0) {
            api.cuda_free(cfg.device_id, pk); api.cuda_free(cfg.device_id, sc); return out;
        }
        if (api.cuda_malloc(cfg.device_id, one_wire_bytes, &stage) != 0) {
            api.cuda_free(cfg.device_id, pk); api.cuda_free(cfg.device_id, sc);
            if (bk) api.cuda_free(cfg.device_id, bk);
            return out;
        }
        for (int32_t e = 0; e < n_exp; ++e) {
            api.cuda_memcpy_h2d(cfg.device_id, stage, wire + (uint64_t) e * one_wire_bytes, one_wire_bytes, nullptr);
            api.swizzle_wire_gpu(
                stage,
                static_cast<uint8_t *>(pk) + (uint64_t) e * pk_e,
                static_cast<uint8_t *>(sc) + (uint64_t) e * sc_e,
                bk ? (static_cast<uint8_t *>(bk) + (uint64_t) e * bk_e) : nullptr,
                tier, R, K, nullptr);
        }
        api.cuda_sync_device(cfg.device_id);
        api.cuda_free(cfg.device_id, stage);
        dev_allocs.push_back(pk);
        dev_allocs.push_back(sc);
        if (bk) dev_allocs.push_back(bk);
        out.pk = pk; out.sc = sc; out.bk = bk;
        return out;
    }

    int32_t get_or_alloc_slot(llama_seq_id seq_id) {
        auto it = seq_to_slot.find(seq_id);
        if (it != seq_to_slot.end()) return it->second;
        for (size_t s = 0; s < slot_used.size(); ++s) {
            if (!slot_used[s]) {
                slot_used[s] = true;
                seq_to_slot[seq_id] = (int32_t) s;
                return (int32_t) s;
            }
        }
        // Fallback to slot 0 if single-slot or overflow
        return 0;
    }

    bool load_layer(
            SafetensorsShard & rd, int32_t li, int32_t H, int32_t LR, int32_t Hq, int32_t Hkv,
            int32_t head_dim, int32_t rotary_dim, int32_t gdn_hk, int32_t gdn_hv, int32_t gdn_dh,
            int32_t num_experts, int32_t top_k, int32_t inter_size, int32_t sh_inter,
            WvQ4LayerC & lay, std::string & detected_fmt) {
        lay = WvQ4LayerC{};
        bool is_qsa = false;
        for (const auto & kv : rd.entries) {
            if (kv.first.rfind("self_attn.", 0) == 0) { is_qsa = true; break; }
        }
        lay.is_qsa             = is_qsa ? 1 : 0;
        lay.hc_lowrank         = LR;
        lay.gdn_hk             = gdn_hk;
        lay.gdn_hv             = gdn_hv;
        lay.gdn_dh             = gdn_dh;
        lay.gdn_gate_mode      = 0;
        lay.ab_w_is_bf16       = 1;
        lay.num_q_heads        = Hq;
        lay.num_kv_heads       = Hkv;
        lay.head_dim           = head_dim;
        lay.rotary_dim         = rotary_dim;
        lay.idx_n_heads        = 4;
        lay.idx_kv_heads       = 1;
        lay.idx_head_dim       = 128;
        lay.idx_compress_ratio = 4;
        lay.idx_budget         = 2048;
        lay.num_experts        = num_experts;
        lay.top_k              = top_k;
        lay.inter_size         = inter_size;
        lay.shared_inter_size  = sh_inter;
        lay.has_sh_exp         = (rd.has("mlp.shared_expert.gate_proj.weight.swz8") || rd.has("mlp.shared_expert.gate_proj.weight.nvfp4")) ? 1 : 0;
        lay.has_sh_gate        = rd.has("mlp.shared_expert_gate.weight") ? 1 : 0;
        lay.w_router_is_bf16   = 1;

        if (rd.has("wv_meta.seeds_i64")) {
            std::vector<uint8_t> raw;
            if (rd.read_raw("wv_meta.seeds_i64", raw) && raw.size() >= 16) {
                int64_t s[2] = {};
                std::memcpy(s, raw.data(), 16);
                lay.moe_in_seed  = (uint32_t) ((uint64_t) s[0] & 0xffffffffull);
                lay.moe_mid_seed = (uint32_t) ((uint64_t) s[1] & 0xffffffffull);
            }
        } else {
            const uint32_t base = 0x51573400u + (uint32_t) li * 0x1000u;
            lay.moe_in_seed  = base + 0x11u;
            lay.moe_mid_seed = base + 0x22u;
        }
        lay.moe_in_fwht  = 2;
        lay.moe_mid_fwht = 2;

        auto up_norm_p1 = [&](const std::string & k) -> const float * {
            std::vector<float> v;
            if (!rd.read_f32(k, v, 1.0f)) return nullptr;
            return static_cast<const float *>(upload_dev(v.data(), v.size() * sizeof(float)));
        };
        auto up_f32 = [&](const std::string & k) -> const float * {
            std::vector<float> v;
            if (!rd.read_f32(k, v, 0.0f)) return nullptr;
            return static_cast<const float *>(upload_dev(v.data(), v.size() * sizeof(float)));
        };
        auto up_raw = [&](const std::string & k) -> const void * {
            std::vector<uint8_t> v;
            if (!rd.read_raw(k, v)) return nullptr;
            return upload_dev(v.data(), v.size());
        };
        auto read_proj_wire = [&](const std::string & base_key, std::vector<uint8_t> & out_w, int32_t & out_tier, int32_t & out_wmode) -> bool {
            if (rd.has(base_key + ".swz8")) {
                if (!rd.read_raw(base_key + ".swz8", out_w)) return false;
                if (cfg.swz8_d_is_div127) rescale_swz8_wire_x127_inplace(out_w);
                out_tier = WV_TIER_SWZ8_G32; out_wmode = WV_WMODE_SWZ8;
                return true;
            }
            if (rd.has(base_key + ".nvfp4")) {
                if (!rd.read_raw(base_key + ".nvfp4", out_w)) return false;
                out_tier = WV_TIER_NVFP4; out_wmode = WV_WMODE_NVFP4;
                detected_fmt = "nvfp4";
                return true;
            }
            return false;
        };

        // Hyper-Connections (lossless BF16)
        lay.hc_a_norm  = up_norm_p1("attn_hyper_connection.hc_norm.weight");
        lay.hc_a_dn_q8 = up_raw("attn_hyper_connection.input_mix_weight_down.weight");
        lay.hc_a_up_q8 = up_raw("attn_hyper_connection.input_mix_weight_up.weight");
        lay.hc_a_inj   = up_raw("attn_hyper_connection.block_inject_weight.weight");
        lay.hc_f_norm  = up_norm_p1("mlp_hyper_connection.hc_norm.weight");
        lay.hc_f_dn_q8 = up_raw("mlp_hyper_connection.input_mix_weight_down.weight");
        lay.hc_f_up_q8 = up_raw("mlp_hyper_connection.input_mix_weight_up.weight");
        lay.hc_f_inj   = up_raw("mlp_hyper_connection.block_inject_weight.weight");

        if (is_qsa) {
            std::vector<uint8_t> wq, wk, wv, wo;
            int32_t tq = WV_TIER_SWZ8_G32, wmq = WV_WMODE_SWZ8, to = WV_TIER_SWZ8_G32, wmo = WV_WMODE_SWZ8;
            if (!read_proj_wire("self_attn.q_proj.weight", wq, tq, wmq) ||
                !read_proj_wire("self_attn.k_proj.weight", wk, tq, wmq) ||
                !read_proj_wire("self_attn.v_proj.weight", wv, tq, wmq) ||
                !read_proj_wire("self_attn.o_proj.weight", wo, to, wmo)) {
                return false;
            }
            wq = deinterleave_qsa_qproj(wq, Hq, head_dim);
            std::vector<uint8_t> br_in;
            br_in.reserve(wq.size() + wk.size() + wv.size());
            br_in.insert(br_in.end(), wq.begin(), wq.end());
            br_in.insert(br_in.end(), wk.begin(), wk.end());
            br_in.insert(br_in.end(), wv.begin(), wv.end());
            lay.br_in  = swizzle_to_gpu(br_in.data(), br_in.size(), tq, wmq, (2 * Hq + 2 * Hkv) * head_dim, H);
            lay.br_out = swizzle_to_gpu(wo.data(), wo.size(), to, wmo, H, Hq * head_dim);
            lay.q_norm = up_norm_p1("self_attn.q_norm.weight");
            lay.k_norm = up_norm_p1("self_attn.k_norm.weight");
            if (rd.has("self_attn.indexer.index_qk_proj.weight")) {
                lay.idx_qk_bf16 = up_raw("self_attn.indexer.index_qk_proj.weight");
                lay.idx_q_norm  = up_norm_p1("self_attn.indexer.q_layernorm.weight");
                lay.idx_k_norm  = up_norm_p1("self_attn.indexer.k_layernorm.weight");
            }
        } else {
            std::vector<uint8_t> wqkv, wz, wo, wa, wb;
            int32_t ti = WV_TIER_SWZ8_G32, wmi = WV_WMODE_SWZ8, to = WV_TIER_SWZ8_G32, wmo = WV_WMODE_SWZ8;
            if (!read_proj_wire("linear_attn.in_proj_qkv.weight", wqkv, ti, wmi) ||
                !read_proj_wire("linear_attn.in_proj_z.weight", wz, ti, wmi) ||
                !read_proj_wire("linear_attn.out_proj.weight", wo, to, wmo)) {
                return false;
            }
            std::vector<uint8_t> br_in;
            br_in.reserve(wqkv.size() + wz.size());
            br_in.insert(br_in.end(), wqkv.begin(), wqkv.end());
            br_in.insert(br_in.end(), wz.begin(), wz.end());
            lay.br_in  = swizzle_to_gpu(br_in.data(), br_in.size(), ti, wmi, (2 * gdn_hk + 2 * gdn_hv) * gdn_dh, H);
            lay.br_out = swizzle_to_gpu(wo.data(), wo.size(), to, wmo, H, gdn_hv * gdn_dh);
            if (rd.read_raw("linear_attn.in_proj_a.weight", wa) && rd.read_raw("linear_attn.in_proj_b.weight", wb)) {
                wa.insert(wa.end(), wb.begin(), wb.end());
                lay.ab_w = upload_dev(wa.data(), wa.size());
            }
            lay.conv_w   = up_f32("linear_attn.conv1d.weight");
            lay.A_log    = up_f32("linear_attn.A_log");
            lay.dt_bias  = up_f32("linear_attn.dt_bias");
            lay.ssm_norm = up_f32("linear_attn.norm.weight"); // ones-init, NOT +1 folded
        }

        // Router & Shared Expert
        lay.w_router = up_raw("mlp.gate.weight");
        if (lay.has_sh_gate) lay.w_sh_gate = up_f32("mlp.shared_expert_gate.weight");
        if (lay.has_sh_exp) {
            std::vector<uint8_t> wsg, wsu, wsd;
            int32_t ts = WV_TIER_SWZ8_G32, wms = WV_WMODE_SWZ8, td = WV_TIER_SWZ8_G32, wmd = WV_WMODE_SWZ8;
            if (read_proj_wire("mlp.shared_expert.gate_proj.weight", wsg, ts, wms) &&
                read_proj_wire("mlp.shared_expert.up_proj.weight", wsu, ts, wms) &&
                read_proj_wire("mlp.shared_expert.down_proj.weight", wsd, td, wmd)) {
                wsg.insert(wsg.end(), wsu.begin(), wsu.end());
                lay.sh_gu = swizzle_to_gpu(wsg.data(), wsg.size(), ts, wms, 2 * sh_inter, H);
                lay.sh_dn = swizzle_to_gpu(wsd.data(), wsd.size(), td, wmd, H, sh_inter);
            }
        }

        // Routed MoE Experts (auto-detect hot & cold modes: vq4096, vq8_4coset, vq8_4c32, swz8, OR nvfp4!)
        std::vector<uint8_t> is_hot_raw, hot_ids_raw, cold_ids_raw;
        if (rd.read_raw("wv_meta.is_hot_u8", is_hot_raw) &&
            rd.read_raw("wv_meta.hot_expert_ids_i32", hot_ids_raw) &&
            rd.read_raw("wv_meta.cold_expert_ids_i32", cold_ids_raw)) {
            std::vector<int32_t> hot_map((size_t) num_experts, -1), cold_map((size_t) num_experts, -1);
            const int32_t n_hot  = (int32_t) (hot_ids_raw.size() / 4u);
            const int32_t n_cold = (int32_t) (cold_ids_raw.size() / 4u);
            for (int32_t ci = 0; ci < n_hot; ++ci) {
                int32_t eid = 0; std::memcpy(&eid, hot_ids_raw.data() + ci * 4, 4);
                if (eid >= 0 && eid < num_experts) hot_map[eid] = ci;
            }
            for (int32_t ci = 0; ci < n_cold; ++ci) {
                int32_t eid = 0; std::memcpy(&eid, cold_ids_raw.data() + ci * 4, 4);
                if (eid >= 0 && eid < num_experts) cold_map[eid] = ci;
            }
            lay.exp_tiers = static_cast<const uint8_t *>(upload_dev(is_hot_raw.data(), is_hot_raw.size()));
            lay.hot_map   = static_cast<const int32_t *>(upload_dev(hot_map.data(), hot_map.size() * 4u));
            lay.cold_map  = static_cast<const int32_t *>(upload_dev(cold_map.data(), cold_map.size() * 4u));

            auto detect_tier = [&](const std::string & prefix) -> std::string {
                const std::string suf = ".gate_up_u8";
                for (const auto & kv : rd.entries) {
                    if (kv.first.rfind(prefix, 0) == 0 && kv.first.size() > prefix.size() + suf.size() &&
                            kv.first.compare(kv.first.size() - suf.size(), suf.size(), suf) == 0) {
                        return kv.first.substr(prefix.size(), kv.first.size() - prefix.size() - suf.size());
                    }
                }
                return "";
            };
            const std::string hot_name  = detect_tier("mlp.experts.hot_");
            const std::string cold_name = detect_tier("mlp.experts.cold_");
            int32_t ht = WV_TIER_VQ12_4096, hwm = WV_WMODE_VQ12;
            if (!hot_name.empty() && mode_name_to_tier_wmode(hot_name, ht, hwm) && n_hot > 0) {
                lay.hot_w_mode = hwm;
                if (hwm == WV_WMODE_NVFP4) detected_fmt = "nvfp4";
                std::vector<uint8_t> gu, dn;
                if (rd.read_raw("mlp.experts.hot_" + hot_name + ".gate_up_u8", gu) &&
                    rd.read_raw("mlp.experts.hot_" + hot_name + ".down_u8", dn)) {
                    if (hwm == WV_WMODE_SWZ8 && cfg.swz8_d_is_div127) {
                        rescale_swz8_wire_x127_inplace(gu);
                        rescale_swz8_wire_x127_inplace(dn);
                    }
                    lay.hot_gu = swizzle_stacked_to_gpu(gu.data(), n_hot, gu.size() / (size_t) n_hot, ht, hwm, 2 * inter_size, H);
                    lay.hot_dn = swizzle_stacked_to_gpu(dn.data(), n_hot, dn.size() / (size_t) n_hot, ht, hwm, H, inter_size);
                }
            }
            int32_t ct = WV_TIER_2B25_VQ8, cwm = WV_WMODE_VQ8;
            if (!cold_name.empty() && mode_name_to_tier_wmode(cold_name, ct, cwm) && n_cold > 0) {
                lay.cold_w_mode = cwm;
                if (cwm == WV_WMODE_NVFP4 && detected_fmt.empty()) detected_fmt = "nvfp4";
                std::vector<uint8_t> gu, dn;
                if (rd.read_raw("mlp.experts.cold_" + cold_name + ".gate_up_u8", gu) &&
                    rd.read_raw("mlp.experts.cold_" + cold_name + ".down_u8", dn)) {
                    if (cwm == WV_WMODE_SWZ8 && cfg.swz8_d_is_div127) {
                        rescale_swz8_wire_x127_inplace(gu);
                        rescale_swz8_wire_x127_inplace(dn);
                    }
                    lay.cold_gu = swizzle_stacked_to_gpu(gu.data(), n_cold, gu.size() / (size_t) n_cold, ct, cwm, 2 * inter_size, H);
                    lay.cold_dn = swizzle_stacked_to_gpu(dn.data(), n_cold, dn.size() / (size_t) n_cold, ct, cwm, H, inter_size);
                }
            }
        }

        // Optional Rank-R FP16 SVD residual on routed down_proj
        if (rd.has("mlp.experts.down_svd.expert_ids_i32")) {
            std::vector<uint8_t> ids_raw, a_raw, b_raw;
            SafetensorsShard::Entry ae;
            if (rd.read_raw("mlp.experts.down_svd.expert_ids_i32", ids_raw) &&
                rd.read_raw("mlp.experts.down_svd.A_fp16", a_raw, &ae) &&
                rd.read_raw("mlp.experts.down_svd.B_fp16", b_raw)) {
                const int32_t n_svd = (int32_t) (ids_raw.size() / 4u);
                std::vector<int32_t> svd_map((size_t) num_experts, -1);
                for (int32_t si = 0; si < n_svd; ++si) {
                    int32_t eid = 0; std::memcpy(&eid, ids_raw.data() + si * 4, 4);
                    if (eid >= 0 && eid < num_experts) svd_map[eid] = si;
                }
                lay.n_svd        = n_svd;
                lay.svd_rank     = (!ae.shape.empty()) ? (int32_t) ae.shape.back() : 8;
                lay.dn_svd_map   = static_cast<const int32_t *>(upload_dev(svd_map.data(), svd_map.size() * 4u));
                lay.dn_svd_u_f16 = upload_dev(a_raw.data(), a_raw.size());
                lay.dn_svd_v_f16 = upload_dev(b_raw.data(), b_raw.size());
            }
        }
        return true;
    }
};

llama_wv_fastpath::llama_wv_fastpath()  = default;
llama_wv_fastpath::~llama_wv_fastpath() { shutdown(); }

bool llama_wv_fastpath::is_qwen4_wv_dir(const std::string & dir) {
    if (dir.empty()) return false;
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path root(dir);
    if (!fs::is_directory(root, ec)) return false;
    if (fs::exists(root / "embed_head_global.safetensors", ec)) {
        return true;
    }
    if (fs::exists(root / "config.json", ec)) {
        std::ifstream f(root / "config.json");
        auto j = nlohmann::json::parse(f, nullptr, false);
        if (!j.is_discarded() && j.is_object()) {
            const auto & tc = j.contains("text_config") && j["text_config"].is_object() ? j["text_config"] : j;
            const std::string mt = tc.value("model_type", j.value("model_type", ""));
            if (mt == "qwen4_moe" || mt == "qwen4_moe_text") return true;
        }
    }
    return false;
}

std::string llama_wv_fastpath::resolve_model_dir(const std::string & candidate, const std::string & gguf_path) {
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path gguf_parent = gguf_path.empty() ? fs::path() : fs::path(gguf_path).parent_path();

    if (!candidate.empty()) {
        fs::path p(candidate);
        if (p.is_relative() && !gguf_parent.empty()) {
            const fs::path rel = fs::weakly_canonical(gguf_parent / p, ec);
            if (!ec && is_qwen4_wv_dir(rel.string())) {
                return rel.string();
            }
            const fs::path joined = (gguf_parent / p).lexically_normal();
            if (is_qwen4_wv_dir(joined.string())) {
                return joined.string();
            }
        }
        if (is_qwen4_wv_dir(candidate)) {
            return candidate;
        }
    }

    if (!gguf_parent.empty() && is_qwen4_wv_dir(gguf_parent.string())) {
        return gguf_parent.string();
    }
    return candidate;
}

bool llama_wv_fastpath::init(const llama_wv_fastpath_config & cfg, std::string * out_err) {
    shutdown();
    if (cfg.mode == LLAMA_WV_FASTPATH_OFF || cfg.model_dir.empty()) {
        return false;
    }
    namespace fs = std::filesystem;
    const fs::path root(cfg.model_dir);
    if (!is_qwen4_wv_dir(cfg.model_dir)) {
        if (out_err) *out_err = "directory is not a Qwen4 WV-v6.4/NVFP4 checkpoint: " + cfg.model_dir;
        return false;
    }

    auto im = std::make_unique<Impl>();
    im->cfg = cfg;
    if (!im->api.open(cfg.runtime_lib, out_err)) {
        return false;
    }

    // 1. Parse config.json
    nlohmann::json jcfg = nlohmann::json::object();
    if (fs::exists(root / "config.json")) {
        std::ifstream f(root / "config.json");
        auto parsed = nlohmann::json::parse(f, nullptr, false);
        if (!parsed.is_discarded() && parsed.is_object()) jcfg = std::move(parsed);
    }
    const auto & tc = jcfg.contains("text_config") && jcfg["text_config"].is_object() ? jcfg["text_config"] : jcfg;

    const int32_t H          = tc.value("hidden_size", 2048);
    const int32_t L          = tc.value("num_hidden_layers", 40);
    const int32_t C          = tc.value("hc_count", 4);
    const int32_t LR         = tc.value("hc_lowrank", 256);
    const int32_t V_real     = tc.value("vocab_size", 248320);
    const int32_t V_pad      = (V_real + 7) & ~7;
    const int32_t eos_id     = tc.value("eos_token_id", 248044);
    const int32_t Hq         = tc.value("num_attention_heads", 16);
    const int32_t Hkv        = tc.value("num_key_value_heads", 2);
    const int32_t head_dim   = tc.value("head_dim", 256);
    const int32_t rotary_dim = tc.value("rotary_dim", 64);
    const int32_t gdn_hk     = tc.value("linear_num_key_heads", 16);
    const int32_t gdn_hv     = tc.value("linear_num_value_heads", 32);
    const int32_t gdn_dh     = tc.value("linear_key_head_dim", 128);
    const int32_t n_exp      = tc.value("num_experts", 256);
    const int32_t top_k      = tc.value("num_experts_per_tok", 8);
    const int32_t inter_sz   = tc.value("moe_intermediate_size", 512);
    const int32_t sh_inter   = tc.value("shared_expert_intermediate_size", 512);
    const float   eps        = tc.value("rms_norm_eps", 1e-6f);
    float rope_theta = tc.value("rope_theta", 10000000.0f);
    int32_t mrope_sec[3] = { 11, 11, 10 };
    if (tc.contains("rope_parameters") && tc["rope_parameters"].is_object()) {
        const auto & rp = tc["rope_parameters"];
        rope_theta = rp.value("rope_theta", rope_theta);
        if (rp.contains("mrope_section") && rp["mrope_section"].is_array() && rp["mrope_section"].size() >= 3) {
            for (int k = 0; k < 3; ++k) mrope_sec[k] = rp["mrope_section"][k].get<int32_t>();
        }
    }

    // 2. Load embed_head_global.safetensors + codebooks
    SafetensorsShard eh;
    if (!eh.open(root / "embed_head_global.safetensors")) {
        if (out_err) *out_err = "missing embed_head_global.safetensors in " + cfg.model_dir;
        im->api.close();
        return false;
    }

    SafetensorsShard cb_extra;
    SafetensorsShard * cb_rd = &eh;
    std::string cb_pref = "codebooks.";
    if (!eh.has("codebooks.cb4096_i8")) {
        const fs::path cb_sf = root / "codebooks_qwen4_fwht.safetensors";
        if (fs::exists(cb_sf) && cb_extra.open(cb_sf)) {
            cb_rd = &cb_extra;
            cb_pref = cb_extra.has("codebooks.cb4096_i8") ? "codebooks." : "";
        }
    }
    std::vector<uint8_t> cb4096, vq8_u, vq8_v;
    const bool has_cb = cb_rd->read_raw(cb_pref + "cb4096_i8", cb4096) &&
                        cb_rd->read_raw(cb_pref + "vq8_4coset_u_i8", vq8_u) &&
                        cb_rd->read_raw(cb_pref + "vq8_4coset_v_i8", vq8_v);
    if (has_cb) {
        std::vector<uint8_t> vq8_uv;
        vq8_uv.reserve(vq8_u.size() + vq8_v.size());
        vq8_uv.insert(vq8_uv.end(), vq8_u.begin(), vq8_u.end());
        vq8_uv.insert(vq8_uv.end(), vq8_v.begin(), vq8_v.end());
        if (im->api.init_tables(cfg.device_id, vq8_uv.data(), nullptr, nullptr, cb4096.data(), nullptr) != 0) {
            if (out_err) *out_err = "wv_init_tables failed";
            im->api.close();
            return false;
        }
    }
    if (im->api.set_vq8_4c32_table && cb_rd->has(cb_pref + "vq8_4c32_u_i8") && cb_rd->has(cb_pref + "vq8_4c32_v_i8")) {
        std::vector<uint8_t> u32, v32;
        if (cb_rd->read_raw(cb_pref + "vq8_4c32_u_i8", u32) && cb_rd->read_raw(cb_pref + "vq8_4c32_v_i8", v32)) {
            u32.insert(u32.end(), v32.begin(), v32.end());
            im->api.set_vq8_4c32_table(cfg.device_id, u32.data());
        }
    }

    std::vector<uint8_t> emb_raw, hc_dn_raw, hc_up_raw, lm_wire;
    std::vector<float>   hc_norm_f32;
    if (!eh.read_raw("model.language_model.embed_tokens.weight", emb_raw) ||
        !eh.read_f32("model.language_model.hyper_connection_mixer.hc_norm.weight", hc_norm_f32, 1.0f) ||
        !eh.read_raw("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight", hc_dn_raw) ||
        !eh.read_raw("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight", hc_up_raw)) {
        if (out_err) *out_err = "missing global embedding/HC tensors in embed_head_global.safetensors";
        im->api.close();
        return false;
    }

    int32_t lm_tier = WV_TIER_SWZ8_G32, lm_wmode = WV_WMODE_SWZ8;
    std::string detected_fmt = "wv_v6.4";
    if (eh.has("lm_head.weight.swz8")) {
        eh.read_raw("lm_head.weight.swz8", lm_wire);
        if (cfg.swz8_d_is_div127) rescale_swz8_wire_x127_inplace(lm_wire);
    } else if (eh.has("lm_head.weight.nvfp4")) {
        eh.read_raw("lm_head.weight.nvfp4", lm_wire);
        lm_tier = WV_TIER_NVFP4; lm_wmode = WV_WMODE_NVFP4;
        detected_fmt = "nvfp4";
    } else {
        if (out_err) *out_err = "missing lm_head.weight.{swz8,nvfp4} in embed_head_global.safetensors";
        im->api.close();
        return false;
    }
    if (V_pad > V_real && V_real > 0) {
        const size_t rb = lm_wire.size() / (size_t) V_real;
        lm_wire.resize((size_t) V_pad * rb, 0);
    }

    fs::path ple_sf = root / "ple_q4_0.safetensors";
    if (!fs::exists(ple_sf)) ple_sf = root.parent_path() / "shared" / "ple_q4_0.safetensors";
    const bool has_ple = fs::exists(ple_sf);

    WvQ4GlobalsC glob{};
    glob.device_id          = cfg.device_id;
    glob.num_layers         = L;
    glob.hidden_size        = H;
    glob.hc_num_streams     = C;
    glob.hc_lowrank         = LR;
    glob.vocab_size_padded  = V_pad;
    glob.vocab_size_real    = V_real;
    glob.max_seq            = (int32_t) std::max<uint32_t>(64u, cfg.max_seq);
    glob.b_max              = (int32_t) std::max<uint32_t>(1u, std::min<uint32_t>(16u, cfg.b_max));
    glob.eos_id             = eos_id;
    glob.eot_id             = eos_id;
    glob.image_token_id     = jcfg.value("image_token_id", 248056);
    glob.video_token_id     = jcfg.value("video_token_id", 248057);
    glob.emb_mode           = 0;
    glob.kv_mode            = cfg.kv_q8 ? 2 : 0;
    glob.use_vhead_2stage   = cfg.use_vhead_2stage ? 1 : 0;
    glob.use_pdl            = 1;
    glob.enable_cuda_graphs = cfg.enable_graphs ? 1 : 0;
    glob.has_ple            = has_ple ? 1 : 0;
    glob.mrope_sec_t        = mrope_sec[0];
    glob.mrope_sec_h        = mrope_sec[1];
    glob.mrope_sec_w        = mrope_sec[2];
    glob.hc_is_bf16         = 1;
    glob.sign_mode          = 0;
    glob.rms_eps            = eps;
    glob.rope_theta         = rope_theta;
    glob.emb                = im->upload_dev(emb_raw.data(), emb_raw.size());
    glob.out_hc_norm        = static_cast<const float *>(im->upload_dev(hc_norm_f32.data(), hc_norm_f32.size() * 4u));
    glob.out_hc_dn_q8       = im->upload_dev(hc_dn_raw.data(), hc_dn_raw.size());
    glob.out_hc_up_q8       = im->upload_dev(hc_up_raw.data(), hc_up_raw.size());
    glob.head               = im->swizzle_to_gpu(lm_wire.data(), lm_wire.size(), lm_tier, lm_wmode, V_pad, H);

    if (im->api.q4_create(&glob, &im->handle) != 0 || !im->handle) {
        if (out_err) *out_err = "wv_q4_create failed";
        impl_ = std::move(im);
        shutdown();
        return false;
    }

    // 3. Load all layers + optional UVA PLE Q4_0 on layer 1
    const int32_t ple_layer_idx = 1;
    bool loaded_ple = false;
    for (int32_t li = 0; li < L; ++li) {
        char fn[64];
        std::snprintf(fn, sizeof(fn), "model_layer_%02d.safetensors", li);
        SafetensorsShard lrd;
        if (!lrd.open(root / fn)) {
            if (out_err) *out_err = std::string("missing layer shard ") + fn;
            impl_ = std::move(im);
            shutdown();
            return false;
        }
        WvQ4LayerC lay{};
        if (!im->load_layer(lrd, li, H, LR, Hq, Hkv, head_dim, rotary_dim, gdn_hk, gdn_hv, gdn_dh,
                            n_exp, top_k, inter_sz, sh_inter, lay, detected_fmt) ||
            im->api.q4_set_layer(im->handle, li, &lay) != 0) {
            if (out_err) *out_err = std::string("failed loading layer ") + std::to_string(li);
            impl_ = std::move(im);
            shutdown();
            return false;
        }

        if (li == ple_layer_idx && has_ple && lrd.has("ple.key_proj.weight")) {
            SafetensorsShard prd;
            if (prd.open(ple_sf) && !prd.entries.empty()) {
                const std::string pkey = prd.has("ple.q4_0") ? "ple.q4_0" : prd.entries.begin()->first;
                const std::string k_mult = lrd.has("ple.ple_embedding.layer_multipliers")
                    ? "ple.ple_embedding.layer_multipliers" : "ple.layer_multipliers";
                const std::string k_vsz = lrd.has("ple.ple_embedding.ngram_heads_vocab_sizes")
                    ? "ple.ple_embedding.ngram_heads_vocab_sizes" : "ple.ngram_heads_vocab_sizes";
                const std::string k_off = lrd.has("ple.ple_embedding.ngram_heads_offsets")
                    ? "ple.ple_embedding.ngram_heads_offsets" : "ple.ngram_heads_offsets";
                std::vector<uint8_t> pk_raw, pv_raw, mult3, vsz, off, cw;
                std::vector<float> nk, nq, nc;
                const uint64_t ple_bytes = prd.byte_size(pkey);
                void * ple_q4_ptr = nullptr;
                if (ple_bytes > 0 &&
                    lrd.read_raw("ple.key_proj.weight", pk_raw) &&
                    lrd.read_raw("ple.value_proj.weight", pv_raw) &&
                    lrd.read_raw(k_mult, mult3) &&
                    lrd.read_raw(k_vsz, vsz) &&
                    lrd.read_raw(k_off, off) &&
                    lrd.read_f32("ple.norm_key.weight", nk, 1.0f) &&
                    lrd.read_f32("ple.norm_query.weight", nq, 1.0f) &&
                    lrd.read_f32("ple.norm_conv.weight", nc, 1.0f) &&
                    lrd.read_raw("ple.conv1d.weight", cw)) {
                    if (cfg.ple_in_vram) {
                        std::vector<uint8_t> ple_q4_raw;
                        if (prd.read_raw(pkey, ple_q4_raw)) {
                            ple_q4_ptr = im->upload_dev(ple_q4_raw.data(), ple_q4_raw.size());
                        }
                    } else {
                        void * hptr = nullptr;
                        if (im->api.cuda_pinned_alloc(std::max<uint64_t>(16ull, ple_bytes), &hptr) == 0 && hptr) {
                            if (prd.read_raw_into(pkey, hptr, ple_bytes)) {
                                im->uva_allocs.push_back(hptr);
                                ple_q4_ptr = hptr;
                            } else {
                                im->api.cuda_pinned_free(hptr);
                            }
                        }
                    }
                    if (ple_q4_ptr) {
                        pk_raw.insert(pk_raw.end(), pv_raw.begin(), pv_raw.end());
                        WvQ4PleC ple_c{};
                        ple_c.ple_layer_idx  = ple_layer_idx;
                        ple_c.ple_dim        = H;
                        ple_c.ple_num_heads  = 16;
                        ple_c.ple_kv_rows    = (C + 1) * H;
                        ple_c.dilation       = 3;
                        ple_c.conv_k         = 4;
                        ple_c.ple_kv_is_bf16 = 1;
                        ple_c.ple_q4         = ple_q4_ptr;
                        ple_c.ple_mult3      = static_cast<const int64_t *>(im->upload_dev(mult3.data(), mult3.size()));
                        ple_c.ple_vsz        = static_cast<const int64_t *>(im->upload_dev(vsz.data(), vsz.size()));
                        ple_c.ple_off        = static_cast<const int64_t *>(im->upload_dev(off.data(), off.size()));
                        ple_c.ple_kv_bf16    = im->upload_dev(pk_raw.data(), pk_raw.size());
                        ple_c.ple_nk         = static_cast<const float *>(im->upload_dev(nk.data(), nk.size() * 4u));
                        ple_c.ple_nq         = static_cast<const float *>(im->upload_dev(nq.data(), nq.size() * 4u));
                        ple_c.ple_nc         = static_cast<const float *>(im->upload_dev(nc.data(), nc.size() * 4u));
                        ple_c.ple_cw         = im->upload_dev(cw.data(), cw.size());
                        if (im->api.q4_set_ple(im->handle, &ple_c) == 0) {
                            loaded_ple = true;
                        }
                    }
                }
            }
        }
    }

    // 4. Optional 1L MoE+QSA MTP + SAM-128K
    bool loaded_mtp = false;
    fs::path mtp_path = root / "mtp_layer_00.safetensors";
    if (!fs::exists(mtp_path)) mtp_path = root / "mtp_layer.safetensors";
    if (!fs::exists(mtp_path)) mtp_path = root / "mtp.safetensors";
    if (cfg.enable_mtp && fs::exists(mtp_path)) {
        SafetensorsShard mrd;
        if (mrd.open(mtp_path)) {
            WvQ4MtpC mtp{};
            mtp.enabled       = 1;
            mtp.k_draft       = 4;
            mtp.use_sam       = 1;
            mtp.sam_min_match = 3;
            mtp.sam_max_ext   = 4;
            mtp.sam_ctx_win   = 32;
            mtp.fc_is_bf16    = 1;
            std::vector<float> emb_n, hid_n, out_n;
            std::vector<uint8_t> fc_e, fc_h, oh_d, oh_u;
            if (mrd.read_f32("mtp.pre_fc_norm_embedding.weight", emb_n, 1.0f))
                mtp.fc_emb_norm = static_cast<const float *>(im->upload_dev(emb_n.data(), emb_n.size() * 4u));
            if (mrd.read_f32("mtp.pre_fc_norm_hidden.weight", hid_n, 1.0f)) {
                if ((int32_t) hid_n.size() == H && C > 1) {
                    std::vector<float> tiled((size_t) (C * H));
                    for (int32_t c = 0; c < C; ++c) {
                        std::memcpy(tiled.data() + (size_t) c * (size_t) H, hid_n.data(), (size_t) H * sizeof(float));
                    }
                    hid_n = std::move(tiled);
                }
                mtp.fc_hid_norm = static_cast<const float *>(im->upload_dev(hid_n.data(), hid_n.size() * 4u));
            }
            if (mrd.read_raw("mtp.fc_embedding.weight", fc_e)) mtp.fc_emb_bf16 = im->upload_dev(fc_e.data(), fc_e.size());
            if (mrd.read_raw("mtp.fc_hidden.weight", fc_h))    mtp.fc_hid_bf16 = im->upload_dev(fc_h.data(), fc_h.size());
            if (mrd.read_f32("mtp.hyper_connection_mixer.hc_norm.weight", out_n, 1.0f))
                mtp.out_hc_norm = static_cast<const float *>(im->upload_dev(out_n.data(), out_n.size() * 4u));
            if (mrd.read_raw("mtp.hyper_connection_mixer.input_mix_weight_down.weight", oh_d))
                mtp.out_hc_dn_q8 = im->upload_dev(oh_d.data(), oh_d.size());
            if (mrd.read_raw("mtp.hyper_connection_mixer.input_mix_weight_up.weight", oh_u))
                mtp.out_hc_up_q8 = im->upload_dev(oh_u.data(), oh_u.size());
            if (im->load_layer(mrd, L, H, LR, Hq, Hkv, head_dim, rotary_dim, gdn_hk, gdn_hv, gdn_dh,
                               n_exp, top_k, inter_sz, sh_inter, mtp.layer, detected_fmt) &&
                im->api.q4_set_mtp(im->handle, &mtp) == 0) {
                loaded_mtp = true;
            }
        }
    }

    if (im->api.q4_finalize(im->handle) != 0) {
        if (out_err) *out_err = "wv_q4_finalize failed";
        impl_ = std::move(im);
        shutdown();
        return false;
    }

    im->slot_used.assign((size_t) glob.b_max, false);
    impl_            = std::move(im);
    ready_           = true;
    has_mtp_         = loaded_mtp;
    has_ple_         = loaded_ple;
    vocab_size_real_ = V_real;
    b_max_           = glob.b_max;
    quant_format_    = detected_fmt;

    LLAMA_LOG_INFO("%s: embedded wv_q4 fast-path active (format=%s, layers=%d, vocab=%d, b_max=%d, ple=%s, mtp=%s, vhead_2stage=%d)\n",
            __func__, quant_format_.c_str(), L, V_real, b_max_,
            has_ple_ ? "uva_q4_0" : "none", has_mtp_ ? "1L_mtp+sam" : "off", glob.use_vhead_2stage);
    return true;
}

void llama_wv_fastpath::shutdown() {
    ready_ = false;
    if (!impl_) return;
    if (impl_->handle && impl_->api.q4_destroy) {
        impl_->api.q4_destroy(impl_->handle);
        impl_->handle = nullptr;
    }
    if (impl_->api.cuda_free) {
        for (void * p : impl_->dev_allocs) {
            if (p) impl_->api.cuda_free(impl_->cfg.device_id, p);
        }
    }
    if (impl_->api.cuda_pinned_free) {
        for (void * p : impl_->uva_allocs) {
            if (p) impl_->api.cuda_pinned_free(p);
        }
    }
    impl_->dev_allocs.clear();
    impl_->uva_allocs.clear();
    impl_->api.close();
    impl_.reset();
}

void llama_wv_fastpath::reset_all() {
    if (!ready_ || !impl_) return;
    std::lock_guard<std::mutex> lk(impl_->mtx);
    impl_->api.q4_reset(impl_->handle);
    impl_->seq_to_slot.clear();
    std::fill(impl_->slot_used.begin(), impl_->slot_used.end(), false);
}

void llama_wv_fastpath::reset_seq(llama_seq_id seq_id) {
    if (!ready_ || !impl_) return;
    std::lock_guard<std::mutex> lk(impl_->mtx);
    auto it = impl_->seq_to_slot.find(seq_id);
    if (it != impl_->seq_to_slot.end()) {
        impl_->api.q4_reset_slot(impl_->handle, it->second);
    }
}

void llama_wv_fastpath::deactivate_seq(llama_seq_id seq_id) {
    if (!ready_ || !impl_) return;
    std::lock_guard<std::mutex> lk(impl_->mtx);
    auto it = impl_->seq_to_slot.find(seq_id);
    if (it != impl_->seq_to_slot.end()) {
        const int32_t s = it->second;
        impl_->api.q4_reset_slot(impl_->handle, s);
        impl_->api.q4_deactivate_slot(impl_->handle, s);
        if (s >= 0 && (size_t) s < impl_->slot_used.size()) impl_->slot_used[(size_t) s] = false;
        impl_->seq_to_slot.erase(it);
    }
}

int32_t llama_wv_fastpath::decode_batch(
        int32_t                n_tokens,
        const llama_token    * tokens,
        const llama_seq_id   * seq_ids,
        const int8_t         * logits_flags,
        bool                   need_full_logits,
        float                * out_logits_buf,
        int32_t                vocab_stride,
        llama_token          * out_sampled_tokens,
        int32_t              * out_n_outputs,
        std::vector<int32_t> * out_output_ids) {
    if (!ready_ || !impl_ || !tokens || n_tokens <= 0) {
        return -1;
    }
    std::lock_guard<std::mutex> lk(impl_->mtx);
    const auto t0 = std::chrono::steady_clock::now();

    if (out_output_ids) out_output_ids->assign((size_t) n_tokens, -1);
    int32_t n_out = 0;

    // Synthesize a clean greedy peak logit row if caller inspects logits buffer after 2-stage VHead argmax.
    auto write_greedy_logit_peak = [&](int32_t row, int32_t best_tok) {
        if (!out_logits_buf || vocab_stride <= 0) return;
        float * dst = out_logits_buf + (size_t) row * (size_t) vocab_stride;
        std::fill(dst, dst + vocab_stride, -1e9f);
        if (best_tok >= 0 && best_tok < vocab_stride) dst[best_tok] = 0.0f;
    };

    // Case 1: Single-token B=1 decode step (hottest path!).
    if (n_tokens == 1) {
        const llama_seq_id sid  = seq_ids ? seq_ids[0] : 0;
        const int32_t      slot = impl_->get_or_alloc_slot(sid);
        const bool         want = !logits_flags || logits_flags[0] != 0;
        int32_t next_tok = 0;
        int32_t rc = 0;
        if (need_full_logits && out_logits_buf && vocab_stride >= vocab_size_real_) {
            if (slot == 0) {
                rc = impl_->api.q4_forward_step_logits(impl_->handle, (int32_t) tokens[0], out_logits_buf);
            } else {
                // Slot > 0 fallback via batch step if multi-slot logits API isn't separate
                const int32_t s_arr[1] = { slot };
                const int32_t t_arr[1] = { (int32_t) tokens[0] };
                rc = impl_->api.q4_step_batch(impl_->handle, s_arr, t_arr, 1, &next_tok);
                if (rc == 0) write_greedy_logit_peak(0, next_tok);
            }
            if (rc == 0 && slot == 0) {
                // Track argmax for convenience
                int32_t best = 0;
                float best_v = out_logits_buf[0];
                for (int32_t v = 1; v < vocab_size_real_; ++v) {
                    if (out_logits_buf[v] > best_v) { best_v = out_logits_buf[v]; best = v; }
                }
                next_tok = best;
            }
            impl_->n_logits_steps++;
        } else {
            if (slot == 0) {
                rc = impl_->api.q4_forward_step(impl_->handle, (int32_t) tokens[0], &next_tok);
            } else {
                const int32_t s_arr[1] = { slot };
                const int32_t t_arr[1] = { (int32_t) tokens[0] };
                rc = impl_->api.q4_step_batch(impl_->handle, s_arr, t_arr, 1, &next_tok);
            }
            if (rc == 0 && want) write_greedy_logit_peak(0, next_tok);
            impl_->n_greedy_steps++;
        }
        if (rc != 0) return rc;
        if (want) {
            if (out_sampled_tokens) out_sampled_tokens[0] = (llama_token) next_tok;
            if (out_output_ids) (*out_output_ids)[0] = 0;
            n_out = 1;
        }
        if (out_n_outputs) *out_n_outputs = n_out;
        impl_->t_decode_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return 0;
    }

    // Check if all tokens belong to one sequence (prompt prefill) vs distinct sequences (continuous batching B > 1).
    bool same_seq = true;
    const llama_seq_id seq0 = seq_ids ? seq_ids[0] : 0;
    for (int32_t i = 1; i < n_tokens; ++i) {
        if ((seq_ids ? seq_ids[i] : 0) != seq0) { same_seq = false; break; }
    }

    // Case 2: Prompt prefill for a single sequence (n_tokens > 1).
    if (same_seq) {
        const int32_t slot = impl_->get_or_alloc_slot(seq0);
        int32_t last_next = 0;
        int32_t rc = 0;
        if (need_full_logits && out_logits_buf && vocab_stride >= vocab_size_real_ &&
            (impl_->api.q4_prefill_slot_last_logits != nullptr || (slot == 0 && n_tokens >= 2))) {
            if (impl_->api.q4_prefill_slot_last_logits != nullptr) {
                // Single-pass fused prefill + final-token full-vocab FP32 logits (zero extra 40-layer pass!)
                rc = impl_->api.q4_prefill_slot_last_logits(
                    impl_->handle, slot, reinterpret_cast<const int32_t *>(tokens), n_tokens,
                    out_logits_buf, &last_next);
            } else {
                // Fallback for older wv_runtime_core binaries without wv_q4_prefill_slot_last_logits:
                rc = impl_->api.q4_prefill_slot(impl_->handle, slot, reinterpret_cast<const int32_t *>(tokens), n_tokens - 1, &last_next);
                if (rc == 0) {
                    rc = impl_->api.q4_forward_step_logits(impl_->handle, (int32_t) tokens[n_tokens - 1], out_logits_buf);
                    if (rc == 0) {
                        int32_t best = 0; float best_v = out_logits_buf[0];
                        for (int32_t v = 1; v < vocab_size_real_; ++v) {
                            if (out_logits_buf[v] > best_v) { best_v = out_logits_buf[v]; best = v; }
                        }
                        last_next = best;
                    }
                }
            }
            impl_->n_logits_steps++;
        } else {
            rc = impl_->api.q4_prefill_slot(impl_->handle, slot, reinterpret_cast<const int32_t *>(tokens), n_tokens, &last_next);
            if (rc == 0) write_greedy_logit_peak(0, last_next);
        }
        if (rc != 0) return rc;
        if (out_sampled_tokens) out_sampled_tokens[0] = (llama_token) last_next;
        if (out_output_ids) (*out_output_ids)[(size_t) (n_tokens - 1)] = 0;
        if (out_n_outputs) *out_n_outputs = 1;
        impl_->n_prefill_calls++;
        impl_->n_prefill_tokens += (uint64_t) n_tokens;
        impl_->t_prefill_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return 0;
    }

    // Case 3: Continuous batching step across B distinct sequences (`wv_q4_step_batch`).
    if (n_tokens <= b_max_) {
        std::vector<int32_t> slots((size_t) n_tokens);
        std::vector<int32_t> tids((size_t) n_tokens);
        std::vector<int32_t> nexts((size_t) n_tokens, 0);
        for (int32_t i = 0; i < n_tokens; ++i) {
            slots[(size_t) i] = impl_->get_or_alloc_slot(seq_ids[i]);
            tids[(size_t) i]  = (int32_t) tokens[i];
        }
        const int32_t rc = impl_->api.q4_step_batch(impl_->handle, slots.data(), tids.data(), n_tokens, nexts.data());
        if (rc != 0) return rc;
        for (int32_t i = 0; i < n_tokens; ++i) {
            const bool want = !logits_flags || logits_flags[i] != 0;
            if (want) {
                if (out_sampled_tokens) out_sampled_tokens[n_out] = (llama_token) nexts[(size_t) i];
                write_greedy_logit_peak(n_out, nexts[(size_t) i]);
                if (out_output_ids) (*out_output_ids)[(size_t) i] = n_out;
                n_out++;
            }
        }
        if (out_n_outputs) *out_n_outputs = n_out;
        impl_->n_batch_steps++;
        impl_->t_decode_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return 0;
    }

    return -2; // fall back to standard ggml path for mixed multi-seq prefill exceeding b_max
}

int32_t llama_wv_fastpath::prefill_mm(
        llama_seq_id seq_id, const int32_t * tok_ids, int32_t n_toks,
        const void * img_bf16, int32_t n_img, bool img_is_device,
        const void * vid_bf16, int32_t n_vid, bool vid_is_device,
        const int32_t * pos_3d_host, int32_t mrope_delta, int32_t * out_last_next_tok) {
    if (!ready_ || !impl_ || !impl_->api.q4_prefill_slot_mm) return -1;
    std::lock_guard<std::mutex> lk(impl_->mtx);
    const int32_t slot = impl_->get_or_alloc_slot(seq_id);
    return impl_->api.q4_prefill_slot_mm(
        impl_->handle, slot, tok_ids, n_toks,
        img_bf16, n_img, img_is_device ? 1 : 0,
        vid_bf16, n_vid, vid_is_device ? 1 : 0,
        pos_3d_host, mrope_delta, out_last_next_tok);
}

int32_t llama_wv_fastpath::decode_mtp(
        const int32_t * prompt_ids, int32_t prompt_len,
        int32_t max_new_tokens, int32_t stop_eos_id,
        int32_t k_draft, bool use_sam,
        int32_t * out_tokens, int32_t * out_len,
        llama_wv_fastpath_stats * out_stats) {
    if (!ready_ || !impl_ || !impl_->api.q4_decode_mtp) return -1;
    std::lock_guard<std::mutex> lk(impl_->mtx);
    WvQ4SpecStatsC st{};
    const int32_t rc = impl_->api.q4_decode_mtp(
        impl_->handle, prompt_ids, prompt_len, max_new_tokens, stop_eos_id,
        k_draft, use_sam ? 1 : 0, out_tokens, out_len, &st);
    if (rc == 0) {
        impl_->n_mtp_calls++;
        impl_->n_mtp_drafted  += (uint64_t) std::max<int64_t>(0, st.total_drafted);
        impl_->n_mtp_accepted += (uint64_t) std::max<int64_t>(0, st.total_accepted);
        impl_->t_prefill_ms   += st.prefill_ms;
        impl_->t_decode_ms    += st.decode_ms;
    }
    if (out_stats) {
        // release-free inline snapshot
        std::memset(out_stats, 0, sizeof(*out_stats));
        out_stats->active           = 1;
        out_stats->has_mtp          = has_mtp_ ? 1 : 0;
        out_stats->has_ple          = has_ple_ ? 1 : 0;
        out_stats->b_max            = b_max_;
        out_stats->n_prefill_calls  = impl_->n_prefill_calls;
        out_stats->n_prefill_tokens = impl_->n_prefill_tokens;
        out_stats->n_greedy_steps   = impl_->n_greedy_steps;
        out_stats->n_logits_steps   = impl_->n_logits_steps;
        out_stats->n_batch_steps    = impl_->n_batch_steps;
        out_stats->n_mtp_calls      = impl_->n_mtp_calls;
        out_stats->n_mtp_drafted    = impl_->n_mtp_drafted;
        out_stats->n_mtp_accepted   = impl_->n_mtp_accepted;
        out_stats->t_prefill_ms     = impl_->t_prefill_ms;
        out_stats->t_decode_ms      = impl_->t_decode_ms;
    }
    return rc;
}

void llama_wv_fastpath::get_stats(llama_wv_fastpath_stats * out_stats) const {
    if (!out_stats) return;
    std::memset(out_stats, 0, sizeof(*out_stats));
    if (!ready_ || !impl_) return;
    std::lock_guard<std::mutex> lk(impl_->mtx);
    out_stats->active           = 1;
    out_stats->has_mtp          = has_mtp_ ? 1 : 0;
    out_stats->has_ple          = has_ple_ ? 1 : 0;
    out_stats->b_max            = b_max_;
    out_stats->n_prefill_calls  = impl_->n_prefill_calls;
    out_stats->n_prefill_tokens = impl_->n_prefill_tokens;
    out_stats->n_greedy_steps   = impl_->n_greedy_steps;
    out_stats->n_logits_steps   = impl_->n_logits_steps;
    out_stats->n_batch_steps    = impl_->n_batch_steps;
    out_stats->n_mtp_calls      = impl_->n_mtp_calls;
    out_stats->n_mtp_drafted    = impl_->n_mtp_drafted;
    out_stats->n_mtp_accepted   = impl_->n_mtp_accepted;
    out_stats->t_prefill_ms     = impl_->t_prefill_ms;
    out_stats->t_decode_ms      = impl_->t_decode_ms;
}
