// CTest for ggml-quant-plugin ABI v3 CPU paths (and optional external plugin via TOKENWING_TEST_QUANT_PLUGIN).

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-quant-plugin.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

struct mock_aux_header {
    uint32_t magic;
    uint32_t n_entries;
};

struct mock_aux_entry {
    char     name[48];
    uint32_t aux_id;
    float    scale_mult;
};

static std::vector<uint8_t> make_mock_aux_blob() {
    mock_aux_header hdr{ 0x4B434F4Du, 2 };
    mock_aux_entry e[2] = {};
    std::snprintf(e[0].name, sizeof(e[0].name), "blk.0.weight");
    e[0].aux_id = 1;
    e[0].scale_mult = 1.25f;
    std::snprintf(e[1].name, sizeof(e[1].name), "blk.0.ffn_gate_exps.weight");
    e[1].aux_id = 2;
    e[1].scale_mult = 0.75f;

    std::vector<uint8_t> out(sizeof(hdr) + sizeof(e));
    std::memcpy(out.data(), &hdr, sizeof(hdr));
    std::memcpy(out.data() + sizeof(hdr), e, sizeof(e));
    return out;
}

static bool test_ext_type_cpu(const ggml_quant_plugin_api * api, enum ggml_type t, int ext_idx) {
    ggml_quant_plugin_type_info info{};
    if (api->get_type_info(ext_idx, &info) != 0 || !info.enabled) {
        return true;
    }

    if (ggml_blck_size(t) != info.blck_size || ggml_type_size(t) != info.type_size) {
        std::fprintf(stderr, "FAIL: traits mismatch for slot %d (%s)\n", ext_idx, info.type_name);
        return false;
    }

    const int64_t K = std::max<int64_t>(256, info.blck_size * 2);
    const int64_t M = 8;
    const int64_t N = 3;
    const size_t row_bytes = static_cast<size_t>(K / info.blck_size) * info.type_size;

    // Build deterministic weight matrix (using from_float_ref if available, else deterministic byte pattern)
    std::vector<float> ref_f32(static_cast<size_t>(M * K));
    for (int64_t m = 0; m < M; ++m) {
        for (int64_t k = 0; k < K; ++k) {
            ref_f32[static_cast<size_t>(m * K + k)] = std::sin(static_cast<float>(m * 13 + k) * 0.037f);
        }
    }

    std::vector<uint8_t> w_quant(static_cast<size_t>(M) * row_bytes, 0);
    if (info.from_float_ref != nullptr) {
        for (int64_t m = 0; m < M; ++m) {
            info.from_float_ref(ref_f32.data() + m * K, w_quant.data() + static_cast<size_t>(m) * row_bytes, K);
        }
    } else {
        // Use 6-bit pattern (0..63) so arbitrary plugin FP16/UE4M3 scale headers stay finite and non-NaN.
        for (size_t i = 0; i < w_quant.size(); ++i) {
            w_quant[i] = static_cast<uint8_t>((i * 29 + 7) & 0x3F);
        }
    }

    // Dequantize via plugin to_float as exact ground truth for this quantized payload
    std::vector<float> w_deq(static_cast<size_t>(M * K), 0.0f);
    for (int64_t m = 0; m < M; ++m) {
        info.to_float(w_quant.data() + static_cast<size_t>(m) * row_bytes, w_deq.data() + m * K, K);
    }

    std::vector<float> x_f32(static_cast<size_t>(N * K));
    for (int64_t n = 0; n < N; ++n) {
        for (int64_t k = 0; k < K; ++k) {
            x_f32[static_cast<size_t>(n * K + k)] = std::cos(static_cast<float>(n * 7 + k) * 0.051f);
        }
    }

    // Build ggml CPU graph for GGML_OP_MUL_MAT and verify against to_float reference
    ggml_backend_t cpu = ggml_backend_cpu_init();
    if (!cpu) {
        std::fprintf(stderr, "FAIL: ggml_backend_cpu_init returned null\n");
        return false;
    }

    ggml_init_params gp{ /* .mem_size = */ 64 * 1024 * 1024, /* .mem_buffer = */ nullptr, /* .no_alloc = */ false };
    ggml_context * ctx = ggml_init(gp);
    ggml_tensor * W = ggml_new_tensor_2d(ctx, t, K, M);
    ggml_tensor * X = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, N);
    std::memcpy(W->data, w_quant.data(), w_quant.size());
    std::memcpy(X->data, x_f32.data(), x_f32.size() * sizeof(float));

    ggml_tensor * Y = ggml_mul_mat(ctx, W, X);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, Y);

    const ggml_status st = ggml_backend_graph_compute(cpu, gf);
    if (st != GGML_STATUS_SUCCESS) {
        std::fprintf(stderr, "FAIL: CPU graph compute failed (%d) for %s\n", (int) st, info.type_name);
        ggml_free(ctx);
        ggml_backend_free(cpu);
        return false;
    }

    const float * y_got = reinterpret_cast<const float *>(Y->data);
    float max_err = 0.0f;
    for (int64_t n = 0; n < N; ++n) {
        for (int64_t m = 0; m < M; ++m) {
            double ref = 0.0;
            for (int64_t k = 0; k < K; ++k) {
                ref += static_cast<double>(w_deq[static_cast<size_t>(m * K + k)]) *
                       static_cast<double>(x_f32[static_cast<size_t>(n * K + k)]);
            }
            const float got = y_got[static_cast<size_t>(n * M + m)];
            const float err = std::fabs(got - static_cast<float>(ref));
            if (!std::isfinite(got) || !std::isfinite(static_cast<float>(ref))) {
                std::fprintf(stderr, "FAIL: non-finite CPU MUL_MAT output for %s (got=%g ref=%g)\n",
                    info.type_name, got, ref);
                ggml_free(ctx);
                ggml_backend_free(cpu);
                return false;
            }
            if (err > max_err) {
                max_err = err;
            }
        }
    }

    ggml_free(ctx);
    ggml_backend_free(cpu);

    if (!std::isfinite(max_err) || max_err > 1e-2f) {
        std::fprintf(stderr, "FAIL: CPU MUL_MAT error %g too large for %s\n", max_err, info.type_name);
        return false;
    }

    // Also verify repack_expert_slot probe + identity/valid copy if implemented
    if (api->repack_expert_slot != nullptr) {
        if (api->repack_expert_slot(static_cast<int32_t>(t), nullptr, nullptr, K, M) == 0) {
            std::vector<uint8_t> repacked(w_quant.size());
            if (api->repack_expert_slot(static_cast<int32_t>(t), repacked.data(), w_quant.data(), K, M) != 0) {
                std::fprintf(stderr, "FAIL: repack_expert_slot copy failed for %s\n", info.type_name);
                return false;
            }
        }
    }

    std::printf("PASS CPU: slot %d (%s) K=%lld M=%lld max_err=%g\n",
        ext_idx, info.type_name, (long long) K, (long long) M, max_err);
    return true;
}

} // namespace

int main(int argc, char ** argv) {
    const char * env_plugin = std::getenv("TOKENWING_TEST_QUANT_PLUGIN");
    const char * plugin_path = (env_plugin && env_plugin[0] != '\0')
        ? env_plugin
        : (argc > 1 ? argv[1] : nullptr);

    if (!plugin_path || plugin_path[0] == '\0') {
        std::fprintf(stderr, "Usage: %s <plugin-path> (or set TOKENWING_TEST_QUANT_PLUGIN)\n", argv[0]);
        return 1;
    }

    // Ensure ggml CPU backend is registered before loading plugin
    ggml_backend_cpu_init();

    if (!ggml_quant_plugin_load(plugin_path)) {
        std::fprintf(stderr, "FAIL: ggml_quant_plugin_load('%s') failed\n", plugin_path);
        return 1;
    }

    const ggml_quant_plugin_api * api = ggml_quant_plugin_get();
    if (!api) {
        std::fprintf(stderr, "FAIL: ggml_quant_plugin_get() returned null\n");
        return 1;
    }
    if (api->abi_version < 2) {
        std::fprintf(stderr, "FAIL: unexpected abi_version %u\n", api->abi_version);
        return 1;
    }

    std::printf("Loaded plugin '%s' version '%s' ABI v%u\n",
        api->plugin_name ? api->plugin_name : "?",
        api->plugin_version ? api->plugin_version : "?",
        api->abi_version);

    const bool is_mock = api->plugin_name && std::strcmp(api->plugin_name, "mock-wv-plugin-v3") == 0;
    if (is_mock) {
        if (api->abi_version != GGML_QUANT_PLUGIN_ABI_VERSION) {
            std::fprintf(stderr, "FAIL: mock plugin abi_version=%u expected=%u\n",
                api->abi_version, (unsigned) GGML_QUANT_PLUGIN_ABI_VERSION);
            return 1;
        }

        const auto aux = make_mock_aux_blob();
        if (ggml_quant_plugin_load_aux_blob_all(aux.data(), aux.size()) != 0) {
            std::fprintf(stderr, "FAIL: ggml_quant_plugin_load_aux_blob_all failed\n");
            return 1;
        }
        if (!api->resolve_tensor_aux_id ||
            api->resolve_tensor_aux_id("blk.0.weight") != 1 ||
            api->resolve_tensor_aux_id("blk.0.ffn_gate_exps.weight") != 2 ||
            api->resolve_tensor_aux_id("unknown.weight") != 0) {
            std::fprintf(stderr, "FAIL: resolve_tensor_aux_id mismatch\n");
            return 1;
        }

        // Verify span registration & stream slot aux scaling affect to_float
        ggml_quant_plugin_type_info info0{};
        api->get_type_info(0, &info0);
        std::vector<float> src_f32(32, 1.0f);
        std::vector<uint8_t> blk(info0.type_size, 0);
        info0.from_float_ref(src_f32.data(), blk.data(), 32);

        std::vector<float> out_unbound(32, 0.0f);
        info0.to_float(blk.data(), out_unbound.data(), 32);

        std::vector<uint8_t> span_buf(blk);
        if (api->register_tensor_span(span_buf.data(), span_buf.size(), 1, 0) != 0) {
            std::fprintf(stderr, "FAIL: register_tensor_span failed\n");
            return 1;
        }
        std::vector<float> out_span(32, 0.0f);
        info0.to_float(span_buf.data(), out_span.data(), 32);
        if (std::fabs(out_span[0] - out_unbound[0] * 1.25f) > 1e-4f) {
            std::fprintf(stderr, "FAIL: span aux scale not applied (%g vs %g)\n",
                out_span[0], out_unbound[0] * 1.25f);
            return 1;
        }

        std::vector<uint8_t> slot_buf(blk);
        if (api->set_stream_slot_aux(slot_buf.data(), slot_buf.size(), 2, 5) != 0) {
            std::fprintf(stderr, "FAIL: set_stream_slot_aux failed\n");
            return 1;
        }
        std::vector<float> out_slot(32, 0.0f);
        info0.to_float(slot_buf.data(), out_slot.data(), 32);
        if (std::fabs(out_slot[0] - out_unbound[0] * 0.75f) > 1e-4f) {
            std::fprintf(stderr, "FAIL: stream slot aux scale not applied (%g vs %g)\n",
                out_slot[0], out_unbound[0] * 0.75f);
            return 1;
        }
        std::printf("PASS mock ABI v3 aux_blob / resolve_tensor_aux_id / span / stream_slot checks\n");
    }

    int tested = 0;
    for (int i = 0; i < GGML_QUANT_PLUGIN_MAX_TYPES; ++i) {
        ggml_quant_plugin_type_info info{};
        if (api->get_type_info(i, &info) == 0 && info.enabled) {
            if (!test_ext_type_cpu(api, static_cast<enum ggml_type>(GGML_TYPE_EXT0 + i), i)) {
                return 1;
            }
            ++tested;
        }
    }
    if (tested == 0) {
        std::fprintf(stderr, "FAIL: plugin enabled 0 EXT types\n");
        return 1;
    }

    std::printf("ALL CPU plugin tests passed (%d types).\n", tested);
    return 0;
}
