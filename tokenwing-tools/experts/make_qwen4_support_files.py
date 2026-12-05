#!/usr/bin/env python3
"""Generate all TokenWing supporting files for Qwen4 (`qwen4exp`: WV-v6.4, NVFP4, or GGUF).

Creates the complete set of sidecar / split / pinning / seed files TokenWing uses across
VRAM-only (`--wv-fastpath`), VRAM+RAM (`--moe-stream` + `--kv-offload ram`), and
VRAM+RAM+SSD (`--moe-stream` + `--kv-offload nvme`) regimes:

  1. <out_prefix>.vram-experts.json  ("tokenwing vram-experts v1" — ranked hot experts per layer
                                      extracted directly from WV-v6.4/NVFP4 `wv_meta.hot_expert_ids_i32`
                                      or trace counts; feeds VRAM pinning + unified decayed hotness tier)
  2. <out_prefix>.usage-seed.json    ("tokenwing usage v1" — initial usage table for `--moe-stream-idle-load`)
  3. <out_prefix>.layer-order.json   ("tokenwing layer order v1" — Prelude L00..L03 + QSA boundary L03,L07,...
                                      + shallow-to-deep split order for whole-GPU layer placement)
  4. <out_prefix>.share-file.txt     (`slots <il> <slots>` starting RAM split for `--moe-stream-shares 1`)
  5. <out_prefix>.wv-launcher.gguf   (optional lightweight GGUF tagging `tokenwing.wv_model_dir` &
                                      `tokenwing.wv_format` for single-command `-m ... --wv-fastpath auto`)

Note: `.correction` (`TWCORR01`) requires live router-logit recordings and continues to be built with
`tokenwing-tools/correction/make_correction.py --model <GGUF> ...` and embedded via `make_model_file.py --correction`.

Usage:
  python3 make_qwen4_support_files.py --wv-dir <WV64_OR_NVFP4_DIR> --out-prefix <PATH_PREFIX> [--base-slots 64] [--top-vram 64]
  python3 make_qwen4_support_files.py --self-test
"""

import argparse
import json
import os
import struct
import sys
import tempfile
from pathlib import Path


def read_safetensors_header(path: Path):
    with open(path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        return hdr, 8 + hdr_len


def read_safetensors_tensor_bytes(path: Path, key: str):
    hdr, base = read_safetensors_header(path)
    if key not in hdr:
        return None, None
    meta = hdr[key]
    off0, off1 = meta["data_offsets"]
    with open(path, "rb") as f:
        f.seek(base + off0)
        raw = f.read(off1 - off0)
    return raw, meta


def qwen4_layer_order(n_layers: int, full_attn_interval: int = 4):
    """Optimal whole-GPU split order for Qwen4 (Prelude L00..L03 -> QSA layers -> remaining shallow->deep)."""
    order = []
    for il in range(min(4, n_layers)):
        if il not in order:
            order.append(il)
    step = max(1, full_attn_interval)
    for il in range(step - 1, n_layers, step):
        if il not in order:
            order.append(il)
    for il in range(n_layers):
        if il not in order:
            order.append(il)
    return order


def qwen4_ram_share_weights(n_layers: int, base_slots: int, n_experts: int, full_attn_interval: int = 4):
    """Per-layer starting RAM slot split (`slots <il> <slots>`) giving extra slots to early + QSA layers."""
    step = max(1, full_attn_interval)
    weights = []
    for il in range(n_layers):
        w = 1.0
        if il < 4:
            w = 1.30
        elif (il + 1) % step == 0:
            w = 1.15
        elif il >= n_layers - 4:
            w = 0.90
        weights.append(w)
    avg_w = sum(weights) / max(1, len(weights))
    out = {}
    for il, w in enumerate(weights):
        s = int(round(base_slots * (w / avg_w)))
        s = max(8, min(n_experts, s))
        out[il] = s
    return out


def inspect_wv_checkpoint(wv_dir: Path):
    cfg_p = wv_dir / "config.json"
    cfg = json.loads(cfg_p.read_text(encoding="utf-8")) if cfg_p.exists() else {}
    tcfg = cfg.get("text_config", cfg)
    n_layers = int(tcfg.get("num_hidden_layers", 40))
    n_experts = int(tcfg.get("num_experts", 256))
    k_used = int(tcfg.get("num_experts_per_tok", 8))
    interval = int(tcfg.get("full_attention_interval", 4))

    fmt = "wv_v6.4"
    eh = wv_dir / "embed_head_global.safetensors"
    if eh.exists():
        eh_hdr, _ = read_safetensors_header(eh)
        if "lm_head.weight.nvfp4" in eh_hdr:
            fmt = "nvfp4"

    hot_per_layer = {}
    for li in range(n_layers):
        lp = wv_dir / f"model_layer_{li:02d}.safetensors"
        if not lp.exists():
            continue
        hdr, _ = read_safetensors_header(lp)
        if any("nvfp4" in k for k in hdr.keys()):
            fmt = "nvfp4"
        raw, _ = read_safetensors_tensor_bytes(lp, "wv_meta.hot_expert_ids_i32")
        if raw is not None and len(raw) >= 4:
            cnt = len(raw) // 4
            hot_ids = list(struct.unpack(f"<{cnt}i", raw))
            hot_per_layer[li] = [e for e in hot_ids if 0 <= e < n_experts]
        else:
            hot_per_layer[li] = []

    return {
        "n_layers": n_layers,
        "n_experts": n_experts,
        "k_used": k_used,
        "full_attn_interval": interval,
        "format": fmt,
        "hot_per_layer": hot_per_layer,
    }


def generate_support_files(wv_dir: Path, out_prefix: Path, top_vram: int = 64, base_slots: int = 64):
    meta = inspect_wv_checkpoint(wv_dir)
    n_layers = meta["n_layers"]
    n_experts = meta["n_experts"]
    k_used = meta["k_used"]
    interval = meta["full_attn_interval"]
    fmt = meta["format"]
    hot_per_layer = meta["hot_per_layer"]

    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    written = {}

    # 1. <prefix>.layer-order.json ("tokenwing layer order v1")
    layer_order = qwen4_layer_order(n_layers, interval)
    p_order = Path(str(out_prefix) + ".layer-order.json")
    p_order.write_text(json.dumps({
        "format": "tokenwing layer order v1",
        "arch": "qwen4exp",
        "source": f"qwen4 {fmt} prelude+QSA priority ({n_layers} layers, interval={interval})",
        "order": layer_order,
    }, separators=(",", ":")), encoding="utf-8")
    written["layer_order"] = str(p_order)

    # 2. <prefix>.vram-experts.json ("tokenwing vram-experts v1")
    vram_layers = {}
    for li in range(n_layers):
        hot = hot_per_layer.get(li, [])
        seen = set(hot)
        ranked = list(hot) + [e for e in range(n_experts) if e not in seen]
        top = ranked[:min(top_vram, n_experts)]
        # Assign descending synthetic priority weights (hot experts weighted 4x cold)
        vram_layers[str(li)] = [
            [int(e), int((4000 - idx * 16) if e in seen else max(1, 800 - idx * 4))]
            for idx, e in enumerate(top)
        ]
    p_vram = Path(str(out_prefix) + ".vram-experts.json")
    p_vram.write_text(json.dumps({
        "format": "tokenwing vram-experts v1",
        "arch": "qwen4exp",
        "n_expert": n_experts,
        "n_expert_used": k_used,
        "source": f"qwen4 {fmt} calibrated hot-tier expert list",
        "counted": "hot-tier experts first (4x weight), ties by expert id",
        "layers": vram_layers,
    }, separators=(",", ":")), encoding="utf-8")
    written["vram_experts"] = str(p_vram)

    # 3. <prefix>.usage-seed.json ("tokenwing usage v1")
    total_picks = k_used * 16384
    usage_layers = {}
    for li in range(n_layers):
        hot_set = set(hot_per_layer.get(li, []))
        raw_w = [4.0 if e in hot_set else 1.0 for e in range(n_experts)]
        sw = sum(raw_w) or 1.0
        usage_layers[str(li)] = [max(1, int(total_picks * (w / sw))) for w in raw_w]
    p_seed = Path(str(out_prefix) + ".usage-seed.json")
    p_seed.write_text(json.dumps({
        "format": "tokenwing usage v1",
        "arch": "qwen4exp",
        "n_expert": n_experts,
        "counted": f"seed: calibrated from {fmt} hot/cold tiers, scaled to {total_picks} picks per layer",
        "layers": usage_layers,
    }, separators=(",", ":")), encoding="utf-8")
    written["usage_seed"] = str(p_seed)

    # 4. <prefix>.share-file.txt (--moe-stream-share-file)
    shares = qwen4_ram_share_weights(n_layers, base_slots, n_experts, interval)
    p_shares = Path(str(out_prefix) + ".share-file.txt")
    p_shares.write_text(
        "".join(f"slots {il} {slots}\n" for il, slots in sorted(shares.items())),
        encoding="utf-8",
    )
    written["share_file"] = str(p_shares)

    # 5. <prefix>.wv-manifest.json (metadata summary for autotuner & launcher tooling)
    p_man = Path(str(out_prefix) + ".wv-manifest.json")
    p_man.write_text(json.dumps({
        "format": "tokenwing qwen4 wv manifest v1",
        "arch": "qwen4exp",
        "wv_format": fmt,
        "wv_model_dir": str(wv_dir.resolve()),
        "n_layers": n_layers,
        "n_experts": n_experts,
        "n_expert_used": k_used,
        "full_attention_interval": interval,
        "support_files": written,
    }, indent=2), encoding="utf-8")
    written["manifest"] = str(p_man)
    return written, meta


def write_launcher_gguf(wv_dir: Path, out_gguf: Path, *, wv_format: str = "wv_v6.4") -> Path:
    """Build a standalone vocab-only Qwen4 (`qwen4exp`) launcher GGUF directly from HF tokenizer/config JSONs.

    Allocates 0 weight tensors (~15 MB) so `llama-server -m <launcher.gguf> --wv-fastpath on --wv-model-dir <dir>`
    uses 100% of VRAM for `wv_runtime_core` while preserving full TokenWing chat templates, BPE tokenization, and OpenAI HTTP UX.
    """
    cfg_p = wv_dir / "config.json"
    tok_p = wv_dir / "tokenizer.json"
    tcfg_p = wv_dir / "tokenizer_config.json"
    if not tok_p.exists():
        raise FileNotFoundError(f"missing tokenizer.json in {wv_dir}")

    cfg = json.loads(cfg_p.read_text(encoding="utf-8")) if cfg_p.exists() else {}
    tcfg = cfg.get("text_config", cfg)
    tok = json.loads(tok_p.read_text(encoding="utf-8"))
    tok_cfg = json.loads(tcfg_p.read_text(encoding="utf-8")) if tcfg_p.exists() else {}

    vocab_size = int(tcfg.get("vocab_size", 248320))
    model_vocab = tok.get("model", {}).get("vocab", {})
    added_tokens = tok.get("added_tokens", [])

    tokens = [""] * vocab_size
    token_types = [1] * vocab_size  # 1 = NORMAL, 3 = CONTROL, 4 = USER_DEFINED, 6 = UNUSED
    assigned = [False] * vocab_size

    for piece, tid in model_vocab.items():
        if 0 <= int(tid) < vocab_size:
            tokens[int(tid)] = piece
            token_types[int(tid)] = 1
            assigned[int(tid)] = True
    for item in added_tokens:
        tid = int(item.get("id", -1))
        if 0 <= tid < vocab_size:
            piece = str(item.get("content", ""))
            tokens[tid] = piece
            is_ctrl = bool(item.get("special", False)) or (piece.startswith("<|") and piece.endswith("|>"))
            token_types[tid] = 3 if is_ctrl else 4
            assigned[tid] = True
    for tid in range(vocab_size):
        if not assigned[tid]:
            tokens[tid] = f"<|unused_{tid}|>"
            token_types[tid] = 6

    raw_merges = tok.get("model", {}).get("merges", [])
    merges = []
    for m in raw_merges:
        if isinstance(m, str):
            merges.append(m)
        elif isinstance(m, (list, tuple)) and len(m) == 2:
            merges.append(f"{m[0]} {m[1]}")

    chat_tpl = ""
    tpl_p = wv_dir / "chat_template.jinja"
    if tpl_p.exists():
        chat_tpl = tpl_p.read_text(encoding="utf-8")
    elif isinstance(tok_cfg.get("chat_template"), str):
        chat_tpl = tok_cfg["chat_template"]

    # Map special token ids matching Qwen4 GGUF conventions
    sym_to_id = {tokens[i]: i for i in range(vocab_size) if assigned[i]}
    eos_id = int(sym_to_id.get("<|im_end|>", tcfg.get("eos_token_id", 248046)))
    pad_id = int(sym_to_id.get("<|endoftext|>", tcfg.get("bos_token_id", 248044)))
    bos_id = pad_id

    # GGUF v3 binary serializer (zero external dependencies)
    GGUF_T_UINT32 = 4
    GGUF_T_INT32  = 5
    GGUF_T_BOOL   = 7
    GGUF_T_STRING = 8
    GGUF_T_ARRAY  = 9

    def enc_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    # Use portable "." when the launcher GGUF sits directly inside the WV checkpoint folder
    # so the file works on any machine/path (e.g. when hosted on Hugging Face for 1-click download).
    wv_meta_dir = "." if out_gguf.resolve().parent == wv_dir.resolve() else str(wv_dir.resolve())

    kvs = [
        ("general.architecture", GGUF_T_STRING, "qwen4exp"),
        ("general.type", GGUF_T_STRING, "model"),
        ("general.name", GGUF_T_STRING, wv_dir.name),
        ("general.alignment", GGUF_T_UINT32, 4096),
        ("qwen4exp.context_length", GGUF_T_UINT32, int(tcfg.get("max_position_embeddings", 262144))),
        ("qwen4exp.embedding_length", GGUF_T_UINT32, int(tcfg.get("hidden_size", 2048))),
        ("qwen4exp.block_count", GGUF_T_UINT32, int(tcfg.get("num_hidden_layers", 40))),
        ("tokenwing.wv_model_dir", GGUF_T_STRING, wv_meta_dir),
        ("tokenwing.wv_format", GGUF_T_STRING, wv_format),
        ("tokenizer.ggml.model", GGUF_T_STRING, "gpt2"),
        ("tokenizer.ggml.pre", GGUF_T_STRING, "qwen35"),
        ("tokenizer.ggml.tokens", GGUF_T_ARRAY, (GGUF_T_STRING, tokens)),
        ("tokenizer.ggml.token_type", GGUF_T_ARRAY, (GGUF_T_INT32, token_types)),
        ("tokenizer.ggml.merges", GGUF_T_ARRAY, (GGUF_T_STRING, merges)),
        ("tokenizer.ggml.eos_token_id", GGUF_T_UINT32, eos_id),
        ("tokenizer.ggml.padding_token_id", GGUF_T_UINT32, pad_id),
        ("tokenizer.ggml.bos_token_id", GGUF_T_UINT32, bos_id),
        ("tokenizer.ggml.add_bos_token", GGUF_T_BOOL, False),
        ("tokenizer.ggml.add_eos_token", GGUF_T_BOOL, False),
    ]
    if chat_tpl:
        kvs.append(("tokenizer.chat_template", GGUF_T_STRING, chat_tpl))

    out_gguf.parent.mkdir(parents=True, exist_ok=True)
    with open(out_gguf, "wb") as f:
        f.write(struct.pack("<4sIQQ", b"GGUF", 3, 0, len(kvs)))
        for k, vt, val in kvs:
            f.write(enc_str(k))
            f.write(struct.pack("<I", vt))
            if vt == GGUF_T_UINT32:
                f.write(struct.pack("<I", int(val)))
            elif vt == GGUF_T_INT32:
                f.write(struct.pack("<i", int(val)))
            elif vt == GGUF_T_BOOL:
                f.write(struct.pack("<?", bool(val)))
            elif vt == GGUF_T_STRING:
                f.write(enc_str(str(val)))
            elif vt == GGUF_T_ARRAY:
                et, arr = val
                f.write(struct.pack("<IQ", et, len(arr)))
                if et == GGUF_T_STRING:
                    for item in arr:
                        f.write(enc_str(str(item)))
                elif et == GGUF_T_INT32:
                    f.write(struct.pack(f"<{len(arr)}i", *arr))
                else:
                    raise ValueError(f"unsupported array type {et}")
        # Pad file to 4096-byte alignment for mmap friendliness
        pos = f.tell()
        rem = pos % 4096
        if rem:
            f.write(b"\x00" * (4096 - rem))
    return out_gguf


def run_self_test():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / "q4_ckpt"
        root.mkdir()
        (root / "config.json").write_text(json.dumps({
            "model_type": "qwen4_moe",
            "num_hidden_layers": 8,
            "num_experts": 16,
            "num_experts_per_tok": 4,
            "full_attention_interval": 4,
        }), encoding="utf-8")

        def write_st(p: Path, items):
            hdr = {}
            off = 0
            chunks = []
            for name, dtype, shape, raw in items:
                hdr[name] = {"dtype": dtype, "shape": shape, "data_offsets": [off, off + len(raw)]}
                off += len(raw)
                chunks.append(raw)
            hb = json.dumps(hdr).encode("utf-8")
            with open(p, "wb") as f:
                f.write(struct.pack("<Q", len(hb)))
                f.write(hb)
                for c in chunks:
                    f.write(c)

        write_st(root / "embed_head_global.safetensors", [
            ("lm_head.weight.nvfp4", "U8", [16, 72], b"\x00" * (16 * 72)),
        ])
        for li in range(8):
            hot = struct.pack("<4i", 2, 5, 9, 13)
            write_st(root / f"model_layer_{li:02d}.safetensors", [
                ("wv_meta.hot_expert_ids_i32", "I32", [4], hot),
                ("mlp.experts.hot_nvfp4.gate_up_u8", "U8", [4, 16, 72], b"\x00" * 64),
            ])

        out_prefix = Path(td) / "out" / "Qwen4-Test"
        written, meta = generate_support_files(root, out_prefix, top_vram=8, base_slots=10)
        assert meta["format"] == "nvfp4"
        lo = json.loads(Path(written["layer_order"]).read_text(encoding="utf-8"))
        assert lo["format"] == "tokenwing layer order v1" and lo["arch"] == "qwen4exp"
        assert lo["order"] == [0, 1, 2, 3, 7, 4, 5, 6]
        ve = json.loads(Path(written["vram_experts"]).read_text(encoding="utf-8"))
        assert ve["format"] == "tokenwing vram-experts v1"
        assert [x[0] for x in ve["layers"]["0"][:4]] == [2, 5, 9, 13]
        us = json.loads(Path(written["usage_seed"]).read_text(encoding="utf-8"))
        assert us["format"] == "tokenwing usage v1"
        assert us["layers"]["0"][2] > us["layers"]["0"][0]
        sh = Path(written["share_file"]).read_text(encoding="utf-8").strip().splitlines()
        assert len(sh) == 8 and sh[0].startswith("slots 0 ")
        print(f"make_qwen4_support_files self-test: PASS (format={meta['format']}, order={lo['order']})")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--wv-dir", help="Qwen4 WV-v6.4 or NVFP4 checkpoint directory")
    ap.add_argument("--out-prefix", help="Output file prefix (e.g. ./Qwen4-35B-WV64)")
    ap.add_argument("--top-vram", type=int, default=64, help="Experts per layer in .vram-experts.json (default 64)")
    ap.add_argument("--base-slots", type=int, default=64, help="Average RAM slots per layer in .share-file.txt")
    ap.add_argument("--make-launcher-gguf", default="", help="Optional path to write a vocab-only Qwen4 WV launcher GGUF")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        run_self_test()
        return
    if not args.wv_dir or not args.out_prefix:
        ap.error("--wv-dir and --out-prefix are required (or pass --self-test)")
    written, meta = generate_support_files(Path(args.wv_dir), Path(args.out_prefix), args.top_vram, args.base_slots)
    if args.make_launcher_gguf:
        lg = write_launcher_gguf(Path(args.wv_dir), Path(args.make_launcher_gguf), wv_format=meta["format"])
        written["launcher_gguf"] = str(lg)
    print(f"generated Qwen4 ({meta['format']}) support files ({meta['n_layers']}L, {meta['n_experts']}E):")
    for k, v in written.items():
        print(f"  {k:14s} -> {v}")


if __name__ == "__main__":
    main()
