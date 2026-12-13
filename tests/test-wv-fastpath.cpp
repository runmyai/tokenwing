#include "llama-wv-fastpath.h"

#include <nlohmann/json.hpp>

#include <cassert>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

struct StTensor {
    std::string          name;
    std::string          dtype;
    std::vector<int64_t> shape;
    std::vector<uint8_t> data;
};

static void write_safetensors(const fs::path & path, const std::vector<StTensor> & tensors) {
    nlohmann::json hdr = nlohmann::json::object();
    uint64_t off = 0;
    for (const auto & t : tensors) {
        hdr[t.name] = {
            { "dtype",        t.dtype },
            { "shape",        t.shape },
            { "data_offsets", { off, off + (uint64_t) t.data.size() } },
        };
        off += (uint64_t) t.data.size();
    }
    const std::string hdr_s = hdr.dump();
    const uint64_t hdr_len  = (uint64_t) hdr_s.size();
    std::ofstream ofs(path, std::ios::binary);
    assert(ofs.good());
    ofs.write(reinterpret_cast<const char *>(&hdr_len), 8);
    ofs.write(hdr_s.data(), (std::streamsize) hdr_s.size());
    for (const auto & t : tensors) {
        if (!t.data.empty()) ofs.write(reinterpret_cast<const char *>(t.data.data()), (std::streamsize) t.data.size());
    }
}

static StTensor make_zeros(const std::string & name, const std::string & dtype, std::vector<int64_t> shape, size_t elem_b) {
    size_t n = 1;
    for (auto d : shape) n *= (size_t) d;
    return { name, dtype, std::move(shape), std::vector<uint8_t>(n * elem_b, 0) };
}

static void add_layer_tensors(
        std::vector<StTensor> & ts, bool is_qsa, bool use_nvfp4,
        int H, int LR, int Hq, int Hkv, int hd, int gdn_hk, int gdn_hv, int gdn_dh, int E, int I) {
    const int64_t swz8_rb_H = (H / 32) * 34;
    const int64_t swz8_rb_I = (I / 32) * 34;
    const int64_t nvfp4_rb_H = (H / 128) * 72;
    const int64_t nvfp4_rb_I = (I / 128) * 72;

    ts.push_back(make_zeros("attn_hyper_connection.hc_norm.weight", "F32", {4 * H}, 4));
    ts.push_back(make_zeros("attn_hyper_connection.input_mix_weight_down.weight", "BF16", {LR, 4 * H}, 2));
    ts.push_back(make_zeros("attn_hyper_connection.input_mix_weight_up.weight", "BF16", {4 * H, LR}, 2));
    ts.push_back(make_zeros("attn_hyper_connection.block_inject_weight.weight", "BF16", {4, 4 * H}, 2));
    ts.push_back(make_zeros("mlp_hyper_connection.hc_norm.weight", "F32", {4 * H}, 4));
    ts.push_back(make_zeros("mlp_hyper_connection.input_mix_weight_down.weight", "BF16", {LR, 4 * H}, 2));
    ts.push_back(make_zeros("mlp_hyper_connection.input_mix_weight_up.weight", "BF16", {4 * H, LR}, 2));
    ts.push_back(make_zeros("mlp_hyper_connection.block_inject_weight.weight", "BF16", {4, 4 * H}, 2));

    if (is_qsa) {
        ts.push_back(make_zeros("self_attn.q_proj.weight.swz8", "U8", {2 * Hq * hd, swz8_rb_H}, 1));
        ts.push_back(make_zeros("self_attn.k_proj.weight.swz8", "U8", {Hkv * hd, swz8_rb_H}, 1));
        ts.push_back(make_zeros("self_attn.v_proj.weight.swz8", "U8", {Hkv * hd, swz8_rb_H}, 1));
        ts.push_back(make_zeros("self_attn.o_proj.weight.swz8", "U8", {H, (Hq * hd / 32) * 34}, 1));
        ts.push_back(make_zeros("self_attn.q_norm.weight", "F32", {hd}, 4));
        ts.push_back(make_zeros("self_attn.k_norm.weight", "F32", {hd}, 4));
        ts.push_back(make_zeros("self_attn.indexer.index_qk_proj.weight", "BF16", {640, H}, 2));
        ts.push_back(make_zeros("self_attn.indexer.q_layernorm.weight", "F32", {128}, 4));
        ts.push_back(make_zeros("self_attn.indexer.k_layernorm.weight", "F32", {128}, 4));
    } else {
        ts.push_back(make_zeros("linear_attn.in_proj_qkv.weight.swz8", "U8", {(2 * gdn_hk + gdn_hv) * gdn_dh, swz8_rb_H}, 1));
        ts.push_back(make_zeros("linear_attn.in_proj_z.weight.swz8", "U8", {gdn_hv * gdn_dh, swz8_rb_H}, 1));
        ts.push_back(make_zeros("linear_attn.out_proj.weight.swz8", "U8", {H, (gdn_hv * gdn_dh / 32) * 34}, 1));
        ts.push_back(make_zeros("linear_attn.in_proj_a.weight", "BF16", {gdn_hv, H}, 2));
        ts.push_back(make_zeros("linear_attn.in_proj_b.weight", "BF16", {gdn_hv, H}, 2));
        ts.push_back(make_zeros("linear_attn.conv1d.weight", "F32", {(2 * gdn_hk + gdn_hv) * gdn_dh, 4}, 4));
        ts.push_back(make_zeros("linear_attn.A_log", "F32", {gdn_hv}, 4));
        ts.push_back(make_zeros("linear_attn.dt_bias", "F32", {gdn_hv}, 4));
        ts.push_back(make_zeros("linear_attn.norm.weight", "F32", {gdn_dh}, 4));
    }

    ts.push_back(make_zeros("mlp.gate.weight", "BF16", {E, H}, 2));
    ts.push_back(make_zeros("mlp.shared_expert_gate.weight", "F32", {H}, 4));
    ts.push_back(make_zeros("mlp.shared_expert.gate_proj.weight.swz8", "U8", {I, swz8_rb_H}, 1));
    ts.push_back(make_zeros("mlp.shared_expert.up_proj.weight.swz8", "U8", {I, swz8_rb_H}, 1));
    ts.push_back(make_zeros("mlp.shared_expert.down_proj.weight.swz8", "U8", {H, swz8_rb_I}, 1));

    // Half hot, half cold experts (testing both WV-v6.4 vq4096/vq8_4coset AND NVFP4!)
    std::vector<uint8_t> is_hot((size_t) E, 0);
    std::vector<int32_t> hot_ids, cold_ids;
    for (int e = 0; e < E; ++e) {
        if (e < E / 2) { is_hot[(size_t) e] = 1; hot_ids.push_back(e); }
        else           { cold_ids.push_back(e); }
    }
    ts.push_back({ "wv_meta.is_hot_u8", "U8", {E}, is_hot });
    {
        std::vector<uint8_t> hb(hot_ids.size() * 4u), cb(cold_ids.size() * 4u);
        std::memcpy(hb.data(), hot_ids.data(), hb.size());
        std::memcpy(cb.data(), cold_ids.data(), cb.size());
        ts.push_back({ "wv_meta.hot_expert_ids_i32", "I32", {(int64_t) hot_ids.size()}, hb });
        ts.push_back({ "wv_meta.cold_expert_ids_i32", "I32", {(int64_t) cold_ids.size()}, cb });
    }
    if (use_nvfp4) {
        ts.push_back(make_zeros("mlp.experts.hot_nvfp4.gate_up_u8", "U8", {(int64_t) hot_ids.size(), 2 * I, nvfp4_rb_H}, 1));
        ts.push_back(make_zeros("mlp.experts.hot_nvfp4.down_u8",    "U8", {(int64_t) hot_ids.size(), H, nvfp4_rb_I}, 1));
        ts.push_back(make_zeros("mlp.experts.cold_nvfp4.gate_up_u8","U8", {(int64_t) cold_ids.size(), 2 * I, nvfp4_rb_H}, 1));
        ts.push_back(make_zeros("mlp.experts.cold_nvfp4.down_u8",   "U8", {(int64_t) cold_ids.size(), H, nvfp4_rb_I}, 1));
    } else {
        ts.push_back(make_zeros("mlp.experts.hot_vq4096.gate_up_u8",    "U8", {(int64_t) hot_ids.size(), 2 * I, (H / 128) * 53}, 1));
        ts.push_back(make_zeros("mlp.experts.hot_vq4096.down_u8",       "U8", {(int64_t) hot_ids.size(), H, (I / 128) * 53}, 1));
        ts.push_back(make_zeros("mlp.experts.cold_vq8_4coset.gate_up_u8","U8", {(int64_t) cold_ids.size(), 2 * I, (H / 64) * 18}, 1));
        ts.push_back(make_zeros("mlp.experts.cold_vq8_4coset.down_u8",  "U8", {(int64_t) cold_ids.size(), H, (I / 64) * 18}, 1));
    }
}

static void run_case(const std::string & mock_dll, bool use_nvfp4) {
    const fs::path dir = use_nvfp4 ? "test_wv_q4_nvfp4_dir" : "test_wv_q4_wv64_dir";
    fs::remove_all(dir);
    fs::create_directories(dir);

    const int H = 256, LR = 64, V = 64, Hq = 2, Hkv = 1, hd = 64;
    const int gdn_hk = 2, gdn_hv = 2, gdn_dh = 64, E = 4, I = 128;

    nlohmann::json cfg = {
        { "model_type", "qwen4_moe" },
        { "hidden_size", H },
        { "num_hidden_layers", 2 },
        { "hc_count", 4 },
        { "hc_lowrank", LR },
        { "vocab_size", V },
        { "eos_token_id", 1 },
        { "num_attention_heads", Hq },
        { "num_key_value_heads", Hkv },
        { "head_dim", hd },
        { "rotary_dim", 32 },
        { "linear_num_key_heads", gdn_hk },
        { "linear_num_value_heads", gdn_hv },
        { "linear_key_head_dim", gdn_dh },
        { "num_experts", E },
        { "num_experts_per_tok", 2 },
        { "moe_intermediate_size", I },
        { "shared_expert_intermediate_size", I },
    };
    std::ofstream(dir / "config.json") << cfg.dump(2);

    // Globals + codebooks
    write_safetensors(dir / "embed_head_global.safetensors", {
        make_zeros("codebooks.cb4096_i8", "I8", {4096, 4}, 1),
        make_zeros("codebooks.vq8_4coset_u_i8", "I8", {512, 4}, 1),
        make_zeros("codebooks.vq8_4coset_v_i8", "I8", {512, 4}, 1),
        make_zeros("model.language_model.embed_tokens.weight", "BF16", {V, H}, 2),
        make_zeros("model.language_model.hyper_connection_mixer.hc_norm.weight", "F32", {4 * H}, 4),
        make_zeros("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight", "BF16", {LR, 4 * H}, 2),
        make_zeros("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight", "BF16", {4 * H, LR}, 2),
        use_nvfp4 ? make_zeros("lm_head.weight.nvfp4", "U8", {V, (H / 128) * 72}, 1)
                  : make_zeros("lm_head.weight.swz8",  "U8", {V, (H / 32) * 34}, 1),
    });

    // Layer 0: GDN
    {
        std::vector<StTensor> l0;
        add_layer_tensors(l0, /*is_qsa=*/false, use_nvfp4, H, LR, Hq, Hkv, hd, gdn_hk, gdn_hv, gdn_dh, E, I);
        write_safetensors(dir / "model_layer_00.safetensors", l0);
    }
    // Layer 1: QSA + PLE
    {
        std::vector<StTensor> l1;
        add_layer_tensors(l1, /*is_qsa=*/true, use_nvfp4, H, LR, Hq, Hkv, hd, gdn_hk, gdn_hv, gdn_dh, E, I);
        l1.push_back(make_zeros("ple.key_proj.weight", "BF16", {4 * H, H}, 2));
        l1.push_back(make_zeros("ple.value_proj.weight", "BF16", {H, H}, 2));
        l1.push_back(make_zeros("ple.layer_multipliers", "I64", {3}, 8));
        l1.push_back(make_zeros("ple.ngram_heads_vocab_sizes", "I64", {16}, 8));
        l1.push_back(make_zeros("ple.ngram_heads_offsets", "I64", {16}, 8));
        l1.push_back(make_zeros("ple.norm_key.weight", "F32", {4 * H}, 4));
        l1.push_back(make_zeros("ple.norm_query.weight", "F32", {4 * H}, 4));
        l1.push_back(make_zeros("ple.norm_conv.weight", "F32", {4 * H}, 4));
        l1.push_back(make_zeros("ple.conv1d.weight", "BF16", {4 * H, 4}, 2));
        write_safetensors(dir / "model_layer_01.safetensors", l1);
    }
    write_safetensors(dir / "ple_q4_0.safetensors", { make_zeros("ple.q4_0", "U8", {256, 36}, 1) });

    // Optional 1L MTP layer
    {
        std::vector<StTensor> mtp;
        add_layer_tensors(mtp, /*is_qsa=*/true, use_nvfp4, H, LR, Hq, Hkv, hd, gdn_hk, gdn_hv, gdn_dh, E, I);
        mtp.push_back(make_zeros("mtp.pre_fc_norm_embedding.weight", "F32", {H}, 4));
        mtp.push_back(make_zeros("mtp.pre_fc_norm_hidden.weight", "F32", {H}, 4));
        mtp.push_back(make_zeros("mtp.fc_embedding.weight", "BF16", {H, H}, 2));
        mtp.push_back(make_zeros("mtp.fc_hidden.weight", "BF16", {H, H}, 2));
        mtp.push_back(make_zeros("mtp.hyper_connection_mixer.hc_norm.weight", "F32", {4 * H}, 4));
        mtp.push_back(make_zeros("mtp.hyper_connection_mixer.input_mix_weight_down.weight", "BF16", {LR, 4 * H}, 2));
        mtp.push_back(make_zeros("mtp.hyper_connection_mixer.input_mix_weight_up.weight", "BF16", {4 * H, LR}, 2));
        write_safetensors(dir / "mtp_layer.safetensors", mtp);
    }

    assert(llama_wv_fastpath::is_qwen4_wv_dir(dir.string()));

    llama_wv_fastpath_config wcfg;
    wcfg.mode        = LLAMA_WV_FASTPATH_ON;
    wcfg.runtime_lib = mock_dll;
    wcfg.model_dir   = dir.string();
    wcfg.b_max       = 4;
    wcfg.max_seq     = 2048;

    llama_wv_fastpath fp;
    std::string err;
    if (!fp.init(wcfg, &err)) {
        fprintf(stderr, "test-wv-fastpath FAIL (%s): %s\n", use_nvfp4 ? "nvfp4" : "wv64", err.c_str());
        assert(false);
    }
    assert(fp.is_ready());
    assert(fp.has_ple());
    assert(fp.has_mtp());
    assert(fp.quant_format() == (use_nvfp4 ? "nvfp4" : "wv_v6.4"));

    std::vector<float> logits((size_t) (4 * V), 0.0f);
    std::vector<llama_token> sampled(4, -1);
    std::vector<int32_t> out_ids;
    int32_t n_out = 0;

    // 1. Prompt prefill (full-logits mode for non-greedy samplers/grammar)
    const llama_token prompt[4] = { 2, 5, 9, 10 };
    const llama_seq_id pseq[4]  = { 0, 0, 0, 0 };
    assert(fp.decode_batch(4, prompt, pseq, nullptr, /*need_full_logits=*/true,
                           logits.data(), V, sampled.data(), &n_out, &out_ids) == 0);
    assert(n_out == 1);
    assert(sampled[0] == (10 + 19) % V);
    assert(logits[(size_t) sampled[0]] > 10.0f);

    // 2. Greedy 2-stage 248K VHead step (zero logits D2H path)
    const llama_token t1[1] = { 12 };
    const llama_seq_id s1[1] = { 0 };
    assert(fp.decode_batch(1, t1, s1, nullptr, /*need_full_logits=*/false,
                           logits.data(), V, sampled.data(), &n_out, &out_ids) == 0);
    assert(n_out == 1);
    assert(sampled[0] == (12 + 13) % V);

    // 3. Full-logits B=1 step (temp / top-p / grammar)
    assert(fp.decode_batch(1, t1, s1, nullptr, /*need_full_logits=*/true,
                           logits.data(), V, sampled.data(), &n_out, &out_ids) == 0);
    assert(n_out == 1);
    assert(sampled[0] == (12 + 19) % V);

    // 4. Continuous batching B=2 step across sequences 0 and 1
    const llama_token bt[2]  = { 15, 20 };
    const llama_seq_id bs[2] = { 0, 1 };
    assert(fp.decode_batch(2, bt, bs, nullptr, false,
                           logits.data(), V, sampled.data(), &n_out, &out_ids) == 0);
    assert(n_out == 2);
    assert(sampled[0] == (15 + 23 + 0) % V);
    assert(sampled[1] == (20 + 23 + 1) % V);

    // 5. Native 1L MTP + SAM-128K speculative decode
    int32_t mtp_out[8] = {};
    int32_t mtp_len = 0;
    llama_wv_fastpath_stats st{};
    assert(fp.decode_mtp(prompt, 4, 6, 1, 4, true, mtp_out, &mtp_len, &st) == 0);
    assert(mtp_len == 6);
    assert(st.n_prefill_calls == 1 && st.n_greedy_steps == 1 && st.n_logits_steps == 2 && st.n_batch_steps == 1 && st.n_mtp_calls == 1);

    fp.deactivate_seq(1);
    fp.reset_all();
    fp.shutdown();
    fs::remove_all(dir);
}

int main(int argc, char ** argv) {
    const std::string mock_dll = (argc > 1) ? argv[1] : "mock_wv_runtime_core.dll";
    run_case(mock_dll, /*use_nvfp4=*/false);
    run_case(mock_dll, /*use_nvfp4=*/true);
    printf("test-wv-fastpath: PASS (WV-v6.4 + NVFP4 + UVA PLE + 1L MTP + greedy/logits/batched ABI v5 verified)\n");
    return 0;
}
