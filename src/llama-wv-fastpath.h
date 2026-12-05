#pragma once

#include "llama.h"

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

// Embedded Option-1 Fast-Path Backend bridging TokenWing's llama_decode / llama_context
// directly to wv_runtime_core (ABI v5: wv_q4_create, wv_q4_prefill_slot[_mm],
// wv_q4_forward_step, wv_q4_forward_step_logits, wv_q4_decode_mtp, wv_q4_step_batch)
// via dynamic LoadLibrary / dlopen — zero link-time dependency, zero impact on --moe-stream.
//
// Supports:
//   - Qwen4-35B WV-v6.4 checkpoints (VQ-4096 hot + 4-Coset VQ8 / VQ8_4C32 cold + SWZ8 + UVA PLE Q4_0 + 1L MTP)
//   - Future larger Qwen4 NVFP4 checkpoints (WV_TIER_NVFP4 / WV_WMODE_NVFP4)
//   - 2-stage 248K VHead greedy fast-path (wv_q4_forward_step) AND full-vocab logits (wv_q4_forward_step_logits)
//     for non-greedy TokenWing samplers (temp / top-p / penalties / grammar)
//   - Continuous batching (wv_q4_step_batch) across active server slots

struct llama_wv_fastpath_config {
    enum llama_wv_fastpath_mode mode            = LLAMA_WV_FASTPATH_OFF;
    std::string                 runtime_lib;    // optional explicit path to wv_runtime_core.dll / libwv_runtime_core.so
    std::string                 model_dir;      // WV-v6.4 or NVFP4 checkpoint directory (config.json + *.safetensors)
    int32_t                     device_id       = 0;
    uint32_t                    max_seq         = 4096;
    uint32_t                    b_max           = 1;
    bool                        enable_mtp      = true;
    bool                        enable_graphs   = true;
    bool                        use_vhead_2stage = true;
    bool                        kv_q8           = true;
    bool                        ple_in_vram     = false; // default false: UVA pinned CPU RAM (zero VRAM cost)
    bool                        swz8_d_is_div127 = true;
};

class llama_wv_fastpath {
public:
    llama_wv_fastpath();
    ~llama_wv_fastpath();

    llama_wv_fastpath(const llama_wv_fastpath &) = delete;
    llama_wv_fastpath & operator=(const llama_wv_fastpath &) = delete;

    // Inspect directory for Qwen4 WV-v6.4 or NVFP4 checkpoint markers (<1 ms).
    static bool is_qwen4_wv_dir(const std::string & dir);

    // Resolve a CLI/GGUF-metadata wv_model_dir (including relative paths like ".") against gguf_path's folder,
    // or auto-detect the sibling WV checkpoint when gguf_path itself sits inside a WV directory.
    static std::string resolve_model_dir(const std::string & candidate, const std::string & gguf_path);

    // Dynamically load wv_runtime_core (ABI v5), ingest weights from cfg.model_dir, and finalize wv_q4 engine.
    bool init(const llama_wv_fastpath_config & cfg, std::string * out_err = nullptr);

    void shutdown();

    bool is_ready() const { return ready_; }
    int32_t vocab_size_real() const { return vocab_size_real_; }
    int32_t b_max() const { return b_max_; }
    bool has_mtp() const { return has_mtp_; }
    bool has_ple() const { return has_ple_; }
    const std::string & quant_format() const { return quant_format_; }

    // Sequence slot management (maps llama_seq_id -> wv_q4 slot_b in [0 .. b_max - 1]).
    void reset_all();
    void reset_seq(llama_seq_id seq_id);
    void deactivate_seq(llama_seq_id seq_id);

    // Core decode bridge called from llama_context::decode() when fast-path is active.
    // - When `need_full_logits` is true: fills `out_logits_buf` ([n_outputs, vocab_size_real]) via wv_q4_forward_step_logits
    //   so TokenWing samplers (temp/top-p/grammar/penalties) work seamlessly.
    // - When `need_full_logits` is false (greedy/argmax): uses 2-stage 248K VHead (`wv_q4_forward_step` / `wv_q4_step_batch`)
    //   and writes exact next tokens to `out_sampled_tokens` (and sharp peak logits if `out_logits_buf` is non-null).
    // Returns 0 on success, < 0 on error.
    int32_t decode_batch(
        int32_t                n_tokens,
        const llama_token    * tokens,
        const llama_seq_id   * seq_ids,
        const int8_t         * logits_flags,
        bool                   need_full_logits,
        float                * out_logits_buf,
        int32_t                vocab_stride,
        llama_token          * out_sampled_tokens,
        int32_t              * out_n_outputs,
        std::vector<int32_t> * out_output_ids);

    // Multimodal prefill bridge (image/video BF16 vision embeddings + 3D M-RoPE positions).
    int32_t prefill_mm(
        llama_seq_id           seq_id,
        const int32_t        * tok_ids,
        int32_t                n_toks,
        const void           * img_bf16,
        int32_t                n_img,
        bool                   img_is_device,
        const void           * vid_bf16,
        int32_t                n_vid,
        bool                   vid_is_device,
        const int32_t        * pos_3d_host,
        int32_t                mrope_delta,
        int32_t              * out_last_next_tok);

    // Native 1L MoE+QSA MTP + SAM-128K speculative decode entrypoint.
    int32_t decode_mtp(
        const int32_t        * prompt_ids,
        int32_t                prompt_len,
        int32_t                max_new_tokens,
        int32_t                stop_eos_id,
        int32_t                k_draft,
        bool                   use_sam,
        int32_t              * out_tokens,
        int32_t              * out_len,
        llama_wv_fastpath_stats * out_stats = nullptr);

    void get_stats(llama_wv_fastpath_stats * out_stats) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;

    bool        ready_           = false;
    bool        has_mtp_         = false;
    bool        has_ple_         = false;
    int32_t     vocab_size_real_ = 0;
    int32_t     b_max_           = 1;
    std::string quant_format_;
};
