// CTest for ggml-quant-plugin ABI v3 Vulkan paths (and optional external plugin via TOKENWING_TEST_QUANT_PLUGIN).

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

static bool run_graph_compare(
        ggml_backend_t vk, ggml_backend_t cpu,
        ggml_context * ctx, ggml_tensor * dst_tensor,
        const std::vector<ggml_tensor *> & inputs,
        const std::vector<const void *> & input_data,
        const std::vector<size_t> & input_bytes,
        std::vector<uint8_t> & vk_out,
        std::vector<uint8_t> & cpu_out,
        const ggml_quant_plugin_api * api = nullptr,
        uint32_t cpu_w_aux_id = 0) {
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, dst_tensor);

    // Run on Vulkan
    ggml_backend_buffer_t vk_buf = ggml_backend_alloc_ctx_tensors(ctx, vk);
    if (!vk_buf) {
        std::fprintf(stderr, "FAIL: ggml_backend_alloc_ctx_tensors(vk) failed\n");
        return false;
    }
    for (size_t i = 0; i < inputs.size(); ++i) {
        ggml_backend_tensor_set(inputs[i], input_data[i], 0, input_bytes[i]);
    }
    if (ggml_backend_graph_compute(vk, gf) != GGML_STATUS_SUCCESS) {
        std::fprintf(stderr, "FAIL: Vulkan graph compute failed\n");
        ggml_backend_buffer_free(vk_buf);
        return false;
    }
    vk_out.resize(ggml_nbytes(dst_tensor));
    ggml_backend_tensor_get(dst_tensor, vk_out.data(), 0, vk_out.size());
    ggml_backend_buffer_free(vk_buf);

    // Clear tensor buffers/data for CPU re-allocation
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
        t->buffer = nullptr;
        t->data = nullptr;
    }

    ggml_backend_buffer_t cpu_buf = ggml_backend_alloc_ctx_tensors(ctx, cpu);
    if (!cpu_buf) {
        std::fprintf(stderr, "FAIL: ggml_backend_alloc_ctx_tensors(cpu) failed\n");
        return false;
    }
    for (size_t i = 0; i < inputs.size(); ++i) {
        ggml_backend_tensor_set(inputs[i], input_data[i], 0, input_bytes[i]);
    }
    if (cpu_w_aux_id != 0 && api && api->abi_version >= 3 && api->register_tensor_span && !inputs.empty() && inputs[0]->data) {
        api->register_tensor_span(inputs[0]->data, ggml_nbytes(inputs[0]), cpu_w_aux_id, 0);
    }
    if (ggml_backend_graph_compute(cpu, gf) != GGML_STATUS_SUCCESS) {
        std::fprintf(stderr, "FAIL: CPU graph compute failed\n");
        ggml_backend_buffer_free(cpu_buf);
        return false;
    }
    cpu_out.resize(ggml_nbytes(dst_tensor));
    ggml_backend_tensor_get(dst_tensor, cpu_out.data(), 0, cpu_out.size());
    ggml_backend_buffer_free(cpu_buf);
    return true;
}

static bool verify_f32_close(const char * label, const std::vector<uint8_t> & vk_b, const std::vector<uint8_t> & cpu_b, float tol) {
    if (vk_b.size() != cpu_b.size()) {
        std::fprintf(stderr, "FAIL %s: size mismatch %zu vs %zu\n", label, vk_b.size(), cpu_b.size());
        return false;
    }
    const size_t n = vk_b.size() / sizeof(float);
    const float * a = reinterpret_cast<const float *>(vk_b.data());
    const float * b = reinterpret_cast<const float *>(cpu_b.data());
    float max_err = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
            std::fprintf(stderr, "FAIL %s: non-finite value at idx %zu (vk=%g cpu=%g)\n", label, i, a[i], b[i]);
            return false;
        }
        const float err = std::fabs(a[i] - b[i]);
        if (err > max_err) {
            max_err = err;
        }
    }
    if (!std::isfinite(max_err) || max_err > tol) {
        std::fprintf(stderr, "FAIL %s: max_err=%g > tol=%g (first vk=%g cpu=%g)\n",
            label, max_err, tol, n ? a[0] : 0.0f, n ? b[0] : 0.0f);
        return false;
    }
    std::printf("PASS %s: max_err=%g (n=%zu)\n", label, max_err, n);
    return true;
}

static bool test_ext_type_vulkan(
        const ggml_quant_plugin_api * api,
        ggml_backend_t vk, ggml_backend_dev_t vk_dev, ggml_backend_t cpu,
        enum ggml_type t, int ext_idx, bool is_mock) {
    ggml_quant_plugin_type_info info{};
    if (api->get_type_info(ext_idx, &info) != 0 || !info.enabled) {
        return true;
    }
    if (!ggml_quant_plugin_has_vulkan(t, GGML_QUANT_PLUGIN_VK_OP_MUL_MAT)) {
        std::printf("SKIP Vulkan for slot %d (%s): has_vulkan=0\n", ext_idx, info.type_name);
        return true;
    }

    const int64_t K = std::max<int64_t>(256, info.blck_size * 2);
    const int64_t M = 16;
    const int64_t N = 4;
    const int64_t E = 6;
    const int64_t K_USED = 2;
    const size_t row_bytes = static_cast<size_t>(K / info.blck_size) * info.type_size;

    // 1. Test vk_dequant via GGML_OP_CPY (if supported)
    if (ggml_quant_plugin_has_vulkan(t, GGML_QUANT_PLUGIN_VK_OP_DEQUANT)) {
        std::vector<uint8_t> w_quant(static_cast<size_t>(M) * row_bytes, 0);
        if (info.from_float_ref) {
            std::vector<float> tmp(static_cast<size_t>(M * K));
            for (size_t i = 0; i < tmp.size(); ++i) {
                tmp[i] = std::sin(static_cast<float>(i) * 0.043f);
            }
            for (int64_t m = 0; m < M; ++m) {
                info.from_float_ref(tmp.data() + m * K, w_quant.data() + static_cast<size_t>(m) * row_bytes, K);
            }
        } else {
            for (size_t i = 0; i < w_quant.size(); ++i) {
                w_quant[i] = static_cast<uint8_t>((i * 19 + 3) & 0x3F);
            }
        }

        ggml_init_params gp{ 16 * 1024 * 1024, nullptr, true };
        ggml_context * ctx = ggml_init(gp);
        ggml_tensor * src = ggml_new_tensor_2d(ctx, t, K, M);
        if (is_mock) {
            ggml_set_name(src, "blk.0.weight");
        }
        ggml_tensor * dst_tmpl = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, M);
        ggml_tensor * cpy = ggml_cpy(ctx, src, dst_tmpl);

        if (ggml_backend_dev_supports_op(vk_dev, cpy)) {
            std::vector<uint8_t> vk_out;
            // Compute CPU reference directly via to_float (with span registered for mock aux scale check)
            if (is_mock && api->register_tensor_span) {
                api->register_tensor_span(w_quant.data(), w_quant.size(), 1, 0);
            }
            std::vector<uint8_t> cpu_out(static_cast<size_t>(M * K) * sizeof(float));
            float * cpu_f = reinterpret_cast<float *>(cpu_out.data());
            for (int64_t m = 0; m < M; ++m) {
                info.to_float(w_quant.data() + static_cast<size_t>(m) * row_bytes, cpu_f + m * K, K);
            }

            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, cpy);
            ggml_backend_buffer_t vk_buf = ggml_backend_alloc_ctx_tensors(ctx, vk);
            ggml_backend_tensor_set(src, w_quant.data(), 0, w_quant.size());
            if (ggml_backend_graph_compute(vk, gf) != GGML_STATUS_SUCCESS) {
                std::fprintf(stderr, "FAIL: Vulkan CPY dequant compute failed\n");
                ggml_backend_buffer_free(vk_buf);
                ggml_free(ctx);
                return false;
            }
            vk_out.resize(cpu_out.size());
            ggml_backend_tensor_get(cpy, vk_out.data(), 0, vk_out.size());
            ggml_backend_buffer_free(vk_buf);

            if (!verify_f32_close("Vulkan vk_dequant (CPY->F32)", vk_out, cpu_out, 1e-2f)) {
                ggml_free(ctx);
                return false;
            }
        }
        ggml_free(ctx);
    }

    // 2. Test vk_mul_mat (F32 activations, and F16 activations if supported)
    {
        std::vector<uint8_t> w_quant(static_cast<size_t>(M) * row_bytes, 0);
        if (info.from_float_ref) {
            std::vector<float> tmp(static_cast<size_t>(M * K));
            for (size_t i = 0; i < tmp.size(); ++i) {
                tmp[i] = std::sin(static_cast<float>(i) * 0.031f);
            }
            for (int64_t m = 0; m < M; ++m) {
                info.from_float_ref(tmp.data() + m * K, w_quant.data() + static_cast<size_t>(m) * row_bytes, K);
            }
        } else {
            for (size_t i = 0; i < w_quant.size(); ++i) {
                w_quant[i] = static_cast<uint8_t>((i * 23 + 5) & 0x3F);
            }
        }
        std::vector<float> x_f32(static_cast<size_t>(N * K));
        for (size_t i = 0; i < x_f32.size(); ++i) {
            x_f32[i] = std::cos(static_cast<float>(i) * 0.029f);
        }

        ggml_init_params gp{ 16 * 1024 * 1024, nullptr, true };
        ggml_context * ctx = ggml_init(gp);
        ggml_tensor * W = ggml_new_tensor_2d(ctx, t, K, M);
        if (is_mock) {
            ggml_set_name(W, "blk.0.weight");
        }
        ggml_tensor * X = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, N);
        ggml_tensor * Y = ggml_mul_mat(ctx, W, X);

        if (!ggml_backend_dev_supports_op(vk_dev, Y)) {
            std::fprintf(stderr, "FAIL: Vulkan dev_supports_op returned false for EXT MUL_MAT\n");
            ggml_free(ctx);
            return false;
        }

        if (is_mock && api->register_tensor_span) {
            api->register_tensor_span(w_quant.data(), w_quant.size(), 1, 0);
        }

        std::vector<uint8_t> vk_out, cpu_out;
        if (!run_graph_compare(
                vk, cpu, ctx, Y,
                { W, X },
                { w_quant.data(), x_f32.data() },
                { w_quant.size(), x_f32.size() * sizeof(float) },
                vk_out, cpu_out, api, is_mock ? 1u : 0u)) {
            ggml_free(ctx);
            return false;
        }
        ggml_free(ctx);

        if (!verify_f32_close("Vulkan vk_mul_mat (F32)", vk_out, cpu_out, 5e-2f)) {
            return false;
        }
    }

    // 3. Test vk_mul_mat_id (both without and with GGML_MOE_ZERO_TAIL_PARAM first_zero)
    if (ggml_quant_plugin_has_vulkan(t, GGML_QUANT_PLUGIN_VK_OP_MUL_MAT_ID)) {
        std::vector<uint8_t> w_quant(static_cast<size_t>(E * M) * row_bytes, 0);
        if (info.from_float_ref) {
            std::vector<float> tmp(static_cast<size_t>(E * M * K));
            for (size_t i = 0; i < tmp.size(); ++i) {
                tmp[i] = std::sin(static_cast<float>(i) * 0.017f);
            }
            for (int64_t r = 0; r < E * M; ++r) {
                info.from_float_ref(tmp.data() + r * K, w_quant.data() + static_cast<size_t>(r) * row_bytes, K);
            }
        } else {
            for (size_t i = 0; i < w_quant.size(); ++i) {
                w_quant[i] = static_cast<uint8_t>((i * 31 + 11) & 0x3F);
            }
        }
        // Zero out experts [4, 5] for first_zero test (n_zero_tail = 2 -> first_zero = 4)
        const size_t slice_bytes = static_cast<size_t>(M) * row_bytes;
        std::memset(w_quant.data() + 4 * slice_bytes, 0, 2 * slice_bytes);

        std::vector<float> x_f32(static_cast<size_t>(N * K_USED * K));
        for (size_t i = 0; i < x_f32.size(); ++i) {
            x_f32[i] = std::cos(static_cast<float>(i) * 0.023f);
        }
        std::vector<int32_t> ids_data = {
            0, 4,
            1, 5,
            2, 3,
            4, 0,
        };

        for (int use_zero_tail = 0; use_zero_tail <= 1; ++use_zero_tail) {
            ggml_init_params gp{ 16 * 1024 * 1024, nullptr, true };
            ggml_context * ctx = ggml_init(gp);
            ggml_tensor * W   = ggml_new_tensor_3d(ctx, t, K, M, E);
            if (is_mock) {
                ggml_set_name(W, "blk.0.ffn_gate_exps.weight");
            }
            ggml_tensor * X   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, K_USED, N);
            ggml_tensor * IDS = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, K_USED, N);
            ggml_tensor * Y   = ggml_mul_mat_id(ctx, W, X, IDS);
            if (use_zero_tail) {
                Y->op_params[GGML_MOE_ZERO_TAIL_PARAM] = GGML_MOE_ZERO_TAIL_MAGIC | 2;
            }

            if (!ggml_backend_dev_supports_op(vk_dev, Y)) {
                std::fprintf(stderr, "FAIL: Vulkan dev_supports_op returned false for EXT MUL_MAT_ID\n");
                ggml_free(ctx);
                return false;
            }

            if (is_mock && api->register_tensor_span) {
                api->register_tensor_span(w_quant.data(), w_quant.size(), 2, 0);
            }

            std::vector<uint8_t> vk_out, cpu_out;
            if (!run_graph_compare(
                    vk, cpu, ctx, Y,
                    { W, X, IDS },
                    { w_quant.data(), x_f32.data(), ids_data.data() },
                    { w_quant.size(), x_f32.size() * sizeof(float), ids_data.size() * sizeof(int32_t) },
                    vk_out, cpu_out, api, is_mock ? 2u : 0u)) {
                ggml_free(ctx);
                return false;
            }
            ggml_free(ctx);

            const char * label = use_zero_tail
                ? "Vulkan vk_mul_mat_id (with first_zero)"
                : "Vulkan vk_mul_mat_id (no first_zero)";
            if (!verify_f32_close(label, vk_out, cpu_out, 5e-2f)) {
                return false;
            }
        }
    }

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

    ggml_backend_load_all();

    if (!ggml_quant_plugin_load(plugin_path)) {
        std::fprintf(stderr, "FAIL: ggml_quant_plugin_load('%s') failed\n", plugin_path);
        return 1;
    }

    const ggml_quant_plugin_api * api = ggml_quant_plugin_get();
    if (!api || api->abi_version < 3) {
        std::fprintf(stderr, "FAIL: plugin missing or abi_version < 3\n");
        return 1;
    }

    ggml_backend_reg_t vk_reg = ggml_backend_reg_by_name("Vulkan");
    if (!vk_reg || ggml_backend_reg_dev_count(vk_reg) == 0) {
        const char * req = std::getenv("TOKENWING_REQUIRE_VULKAN");
        if (req && std::strcmp(req, "1") == 0) {
            std::fprintf(stderr, "FAIL: no Vulkan device found and TOKENWING_REQUIRE_VULKAN=1\n");
            return 1;
        }
        std::printf("SKIP: no Vulkan device available on this host\n");
        return 0;
    }

    const size_t n_vk_devs = ggml_backend_reg_dev_count(vk_reg);
    ggml_backend_t cpu = ggml_backend_cpu_init();
    if (!cpu) {
        std::fprintf(stderr, "FAIL: failed to initialize CPU backend\n");
        return 1;
    }

    const bool is_mock = api->plugin_name && std::strcmp(api->plugin_name, "mock-wv-plugin-v3") == 0;
    if (is_mock) {
        const auto aux = make_mock_aux_blob();
        if (ggml_quant_plugin_load_aux_blob_all(aux.data(), aux.size()) != 0) {
            std::fprintf(stderr, "FAIL: ggml_quant_plugin_load_aux_blob_all failed\n");
            ggml_backend_free(cpu);
            return 1;
        }
    }

    int total_tested = 0;
    for (size_t di = 0; di < n_vk_devs; ++di) {
        ggml_backend_dev_t vk_dev = ggml_backend_reg_dev_get(vk_reg, di);
        ggml_backend_t vk = ggml_backend_dev_init(vk_dev, nullptr);
        if (!vk) {
            std::fprintf(stderr, "FAIL: failed to initialize Vulkan device %zu\n", di);
            ggml_backend_free(cpu);
            return 1;
        }

        std::printf("Testing Vulkan device %zu/%zu: %s (%s) with plugin '%s'\n",
            di + 1, n_vk_devs,
            ggml_backend_dev_name(vk_dev),
            ggml_backend_dev_description(vk_dev),
            api->plugin_name ? api->plugin_name : "?");

        int tested = 0;
        for (int i = 0; i < GGML_QUANT_PLUGIN_MAX_TYPES; ++i) {
            ggml_quant_plugin_type_info info{};
            if (api->get_type_info(i, &info) == 0 && info.enabled) {
                if (!test_ext_type_vulkan(api, vk, vk_dev, cpu, static_cast<enum ggml_type>(GGML_TYPE_EXT0 + i), i, is_mock)) {
                    ggml_backend_free(vk);
                    ggml_backend_free(cpu);
                    return 1;
                }
                ++tested;
            }
        }
        ggml_backend_free(vk);
        total_tested += tested;
    }

    ggml_backend_free(cpu);

    if (total_tested == 0) {
        std::fprintf(stderr, "FAIL: plugin enabled 0 EXT types\n");
        return 1;
    }

    std::printf("ALL Vulkan plugin tests passed across %zu device(s) (%d type-runs).\n", n_vk_devs, total_tested);
    return 0;
}
