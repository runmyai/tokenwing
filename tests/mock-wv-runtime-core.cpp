// Minimal ABI v5 mock of wv_runtime_core (.dll / .so) for unit-testing TokenWing's embedded
// llama-wv-fastpath backend without requiring a Blackwell GPU or the proprietary runtime binary.

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#ifdef _WIN32
#define MOCK_API extern "C" __declspec(dllexport)
#else
#define MOCK_API extern "C" __attribute__((visibility("default")))
#endif

struct MockSwzWeightC {
    const void * pk;
    const void * sc;
    const void * bk;
    int32_t      w_mode;
    int32_t      pad0;
};

struct MockQ4GlobalsC {
    int32_t device_id, num_layers, hidden_size, hc_num_streams, hc_lowrank;
    int32_t vocab_size_padded, vocab_size_real, max_seq, b_max;
    int32_t eos_id, eot_id, image_token_id, video_token_id;
    int32_t emb_mode, kv_mode, scomm_is_bf16, scomm_sr;
    int32_t use_vhead_2stage, use_pdl, enable_cuda_graphs, has_ple;
    int32_t mrope_sec_t, mrope_sec_h, mrope_sec_w;
    int32_t head_fwht_mode;
    uint32_t head_randsign_seed;
    int32_t hc_is_bf16, sign_mode;
    float rms_eps, rope_theta;
    const void * emb;
    const float * out_hc_norm;
    const void * out_hc_dn_q8, * out_hc_dn_sc, * out_hc_up_q8, * out_hc_up_sc;
    MockSwzWeightC head;
};

struct MockQ4SpecStatsC {
    int64_t total_steps, verify_rounds, total_drafted, total_accepted, mtp_hits, sam_hits;
    double accept_len_avg, decode_ms, prefill_ms;
};

struct MockEngine {
    int32_t num_layers = 0;
    int32_t vocab_real = 0;
    int32_t b_max      = 1;
    int32_t layers_set = 0;
    int32_t has_ple    = 0;
    int32_t has_mtp    = 0;
    int32_t finalized  = 0;
    int32_t saw_nvfp4  = 0;
    std::vector<int32_t> slot_last_tok;
};

static int32_t g_tables_inited = 0;
static int32_t g_swizzle_calls = 0;

MOCK_API int32_t wv_abi_version() { return 5; }
MOCK_API const char * wv_get_last_error() { return ""; }

MOCK_API int32_t wv_init_tables(int32_t, const void * vq8, const void *, const void *, const void * cb4096, void *) {
    if (!vq8 || !cb4096) return -1;
    g_tables_inited = 1;
    return 0;
}

MOCK_API int32_t wv_set_vq8_4c32_table(int32_t, const void * uv) { return uv ? 0 : -1; }

MOCK_API int32_t wv_swizzle_wire_gpu(const void * wire, void * pk, void * sc, void *, int32_t tier, int32_t R, int32_t K, void *) {
    if (!wire || !pk || !sc || R <= 0 || K <= 0) return -1;
    (void) tier;
    g_swizzle_calls++;
    return 0;
}

MOCK_API int32_t wv_cuda_malloc(int32_t, uint64_t bytes, void ** out_ptr) {
    *out_ptr = std::calloc(1, (size_t) (bytes > 0 ? bytes : 16));
    return *out_ptr ? 0 : -1;
}

MOCK_API int32_t wv_cuda_free(int32_t, void * ptr) { std::free(ptr); return 0; }

MOCK_API int32_t wv_cuda_pinned_alloc(uint64_t bytes, void ** out_ptr) {
    *out_ptr = std::calloc(1, (size_t) (bytes > 0 ? bytes : 16));
    return *out_ptr ? 0 : -1;
}

MOCK_API void wv_cuda_pinned_free(void * ptr) { std::free(ptr); }

MOCK_API int32_t wv_cuda_memcpy_h2d(int32_t, void * dst, const void * src, uint64_t bytes, void *) {
    if (dst && src && bytes > 0) std::memcpy(dst, src, (size_t) bytes);
    return 0;
}

MOCK_API int32_t wv_cuda_sync_device(int32_t) { return 0; }

MOCK_API int32_t wv_q4_create(const MockQ4GlobalsC * g, void ** out_handle) {
    if (!g || !out_handle || !g->emb || !g->head.pk) return -1;
    auto * e = new MockEngine();
    e->num_layers = g->num_layers;
    e->vocab_real = g->vocab_size_real;
    e->b_max      = g->b_max;
    e->slot_last_tok.assign((size_t) (g->b_max > 0 ? g->b_max : 1), 0);
    *out_handle = e;
    return 0;
}

MOCK_API int32_t wv_q4_set_ple(void * h, const void * ple) {
    if (!h || !ple) return -1;
    static_cast<MockEngine *>(h)->has_ple = 1;
    return 0;
}

MOCK_API int32_t wv_q4_set_layer(void * h, int32_t li, const void * lay) {
    if (!h || !lay || li < 0) return -1;
    auto * e = static_cast<MockEngine *>(h);
    // Check hot_w_mode / cold_w_mode offsets in WvQ4LayerC (int32 index 20 and 21)
    const int32_t * i32 = static_cast<const int32_t *>(lay);
    if (i32[20] == 4 || i32[21] == 4) e->saw_nvfp4 = 1;
    e->layers_set++;
    return 0;
}

MOCK_API int32_t wv_q4_set_mtp(void * h, const void * mtp) {
    if (!h || !mtp) return -1;
    static_cast<MockEngine *>(h)->has_mtp = 1;
    return 0;
}

MOCK_API int32_t wv_q4_finalize(void * h) {
    auto * e = static_cast<MockEngine *>(h);
    if (!e || e->layers_set != e->num_layers) return -1;
    e->finalized = 1;
    return 0;
}

MOCK_API int32_t wv_q4_reset(void * h) {
    auto * e = static_cast<MockEngine *>(h);
    if (!e) return -1;
    std::fill(e->slot_last_tok.begin(), e->slot_last_tok.end(), 0);
    return 0;
}

MOCK_API int32_t wv_q4_reset_slot(void * h, int32_t b) {
    auto * e = static_cast<MockEngine *>(h);
    if (!e || b < 0 || b >= (int32_t) e->slot_last_tok.size()) return -1;
    e->slot_last_tok[(size_t) b] = 0;
    return 0;
}

MOCK_API int32_t wv_q4_deactivate_slot(void * h, int32_t b) { return wv_q4_reset_slot(h, b); }

MOCK_API int32_t wv_q4_prefill(void * h, const int32_t * toks, int32_t n, int32_t * out_next) {
    auto * e = static_cast<MockEngine *>(h);
    if (!e || !e->finalized || !toks || n <= 0) return -1;
    const int32_t next = (toks[n - 1] + 7) % e->vocab_real;
    e->slot_last_tok[0] = next;
    if (out_next) *out_next = next;
    return 0;
}

MOCK_API int32_t wv_q4_prefill_slot(void * h, int32_t b, const int32_t * toks, int32_t n, int32_t * out_next) {
    auto * e = static_cast<MockEngine *>(h);
    if (!e || !e->finalized || b < 0 || b >= e->b_max || !toks || n <= 0) return -1;
    const int32_t next = (toks[n - 1] + 7 + b) % e->vocab_real;
    e->slot_last_tok[(size_t) b] = next;
    if (out_next) *out_next = next;
    return 0;
}

MOCK_API int32_t wv_q4_prefill_mm(void * h, const int32_t * toks, int32_t n, const void *, int32_t, int32_t,
                                  const void *, int32_t, int32_t, const int32_t *, int32_t, int32_t * out_next) {
    return wv_q4_prefill(h, toks, n, out_next);
}

MOCK_API int32_t wv_q4_prefill_slot_mm(void * h, int32_t b, const int32_t * toks, int32_t n, const void *, int32_t, int32_t,
                                       const void *, int32_t, int32_t, const int32_t *, int32_t, int32_t * out_next) {
    return wv_q4_prefill_slot(h, b, toks, n, out_next);
}

MOCK_API int32_t wv_q4_prefill_slot_last_logits(void * h, int32_t b, const int32_t * toks, int32_t n,
                                                float * out_logits, int32_t * out_next) {
    auto * e = static_cast<MockEngine *>(h);
    if (!e || !e->finalized || b < 0 || b >= e->b_max || !toks || n <= 0 || !out_logits) return -1;
    const int32_t best = (toks[n - 1] + 19) % e->vocab_real;
    for (int32_t v = 0; v < e->vocab_real; ++v) out_logits[v] = -5.0f;
    out_logits[best] = 12.5f;
    e->slot_last_tok[(size_t) b] = best;
    if (out_next) *out_next = best;
    return 0;
}

MOCK_API int32_t wv_q4_forward_step(void * h, int32_t tok, int32_t * out_next) {
    auto * e = static_cast<MockEngine *>(h);
    if (!e || !e->finalized || !out_next) return -1;
    *out_next = (tok + 13) % e->vocab_real;
    e->slot_last_tok[0] = *out_next;
    return 0;
}

MOCK_API int32_t wv_q4_forward_step_logits(void * h, int32_t tok, float * out_logits) {
    auto * e = static_cast<MockEngine *>(h);
    if (!e || !e->finalized || !out_logits) return -1;
    const int32_t best = (tok + 19) % e->vocab_real;
    for (int32_t v = 0; v < e->vocab_real; ++v) out_logits[v] = -5.0f;
    out_logits[best] = 12.5f;
    return 0;
}

MOCK_API int32_t wv_q4_step_batch(void * h, const int32_t * slots, const int32_t * toks, int32_t B, int32_t * out_nexts) {
    auto * e = static_cast<MockEngine *>(h);
    if (!e || !e->finalized || !slots || !toks || !out_nexts || B <= 0) return -1;
    for (int32_t i = 0; i < B; ++i) {
        out_nexts[i] = (toks[i] + 23 + slots[i]) % e->vocab_real;
    }
    return 0;
}

MOCK_API int32_t wv_q4_decode_mtp(void * h, const int32_t * prompt, int32_t plen, int32_t max_new, int32_t eos_id,
                                  int32_t k_draft, int32_t use_sam, int32_t * out_toks, int32_t * out_len, MockQ4SpecStatsC * st) {
    auto * e = static_cast<MockEngine *>(h);
    if (!e || !e->finalized || !e->has_mtp || !prompt || plen <= 0 || !out_toks || !out_len) return -1;
    (void) eos_id; (void) use_sam;
    const int32_t n = max_new < 8 ? max_new : 8;
    for (int32_t i = 0; i < n; ++i) out_toks[i] = (prompt[plen - 1] + 1 + i) % e->vocab_real;
    *out_len = n;
    if (st) {
        st->total_steps    = n;
        st->verify_rounds  = 2;
        st->total_drafted  = (int64_t) k_draft * 2;
        st->total_accepted = n;
        st->accept_len_avg = (double) n / 2.0;
        st->prefill_ms     = 1.2;
        st->decode_ms      = 0.8;
    }
    return 0;
}

MOCK_API void wv_q4_destroy(void * h) {
    delete static_cast<MockEngine *>(h);
}
