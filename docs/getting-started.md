# Getting started

This page takes you from nothing to a running server: get TokenWing, get a model, run the autotuner, start `llama-server`, and check that it works. If you'd rather not use the command line, [Run My AI](https://runmyai.org/download) does all of this for you.

## 1. Get TokenWing

Download the package for your PC from [Releases](https://github.com/runmyai/tokenwing/releases/latest) and unpack it. You get a folder `tokenwing` with `llama-server` and `autotuner` in it.

| Your PC | Linux | Windows |
|---|---|---|
| NVIDIA card, RTX 20 or newer, driver 580 or newer | `linux-x64-cuda13` | `windows-x64-cuda13` |
| Older NVIDIA card or driver | `linux-x64-cuda12` | `windows-x64-cuda12` |
| AMD card | `linux-x64-rocm` | `windows-x64-hip` |
| Another graphics card, or AMD without ROCm (not all speed-ups run there) | `linux-x64-vulkan` | `windows-x64-vulkan` |
| No graphics card | `linux-x64-cpu` | `windows-x64-cpu` |
| ARM | `linux-arm64-cpu`, or `linux-arm64-cuda13` with an NVIDIA card | `windows-arm64-cpu` |

To build it yourself, see [Building](building.md). The programs are then in `build/bin/`.

Run the commands on this page from that folder. They are written for Linux. On Windows, use `llama-server.exe` and `autotuner.exe`, your own paths, and write each command on one line without the `\`.

## 2. Get a model

| Model | Longest context | Size on disk | Load this file |
|---|---|---|---|
| [Qwen4 35B A3B](https://huggingface.co/runmyai/Qwen4-35B-A3B-TokenWing) | 1M | 37 GB | `Qwen4-35B-A3B-UD-Q4_K_XL.tokenwing-00001-of-00002.gguf` |
| [Qwen 3.8 Flash Next](https://huggingface.co/runmyai/Qwen3.8-Flash-Next-TokenWing) | 262k | 85 GB | `Qwen3.8-Flash-Next-WV-v5-3.5bpw.tokenwing-00001-of-00002.gguf` |
| [Ling 3.0 Flash](https://huggingface.co/runmyai/Ling-3.0-Flash-TokenWing) | 262k | 70 GB | `Ling-3.0-flash-MXFP4_MOE.tokenwing.gguf` |
| [Flint 40B](https://huggingface.co/runmyai/Flint-40B-TokenWing) | 262k | 25 GB | `flint-UD-Q4_K_XL.tokenwing.gguf` |

Download all files of a model into one folder:

```bash
hf download runmyai/Qwen4-35B-A3B-TokenWing --local-dir $HOME/models/qwen4
```

Use these files, not a GGUF of the same model from another source: they are laid out so the engine can read an expert from the SSD straight into memory. With `--moe-stream model`, any other file is refused with one line.

**Put the model on an internal NVMe SSD.** The engine reads experts from it while the model runs, so a slow disk, such as a USB disk, makes everything slower.

## 3. Run the autotuner

```bash
./autotuner --file $HOME/models/flint/flint-UD-Q4_K_XL.tokenwing.gguf
```

It measures your processor, graphics cards and SSD, and prints one line of JSON. The flags for your PC are in `"recommended_args"`: the number of threads, how many reads at once suit your SSD, and which graphics card does what. Close other big programs first, so they don't disturb the measurement. Run it again when your hardware changes.

## 4. Start the server

Close other big programs first: the engine fills the RAM that is free when it starts. Add the autotuner's `recommended_args` to the end of the command (`--moe-stream model` is one of them, it's enough to have it once).

Flint 40B:

```bash
./llama-server -m $HOME/models/flint/flint-UD-Q4_K_XL.tokenwing.gguf \
  -c 65536 -ctk q8_0 -ctv q8_0 --moe-stream model --moe-stream-elastic 1
```

Ling 3.0 Flash:

```bash
./llama-server -m $HOME/models/ling/Ling-3.0-flash-MXFP4_MOE.tokenwing.gguf \
  -c 65536 -ctk q8_0 -ctv q8_0 --moe-stream model --moe-stream-elastic 1
```

Qwen4 35B A3B, with images:

```bash
M=$HOME/models/qwen4
./llama-server -m $M/Qwen4-35B-A3B-UD-Q4_K_XL.tokenwing-00001-of-00002.gguf \
  -c 65536 -ctk q8_0 -ctv q8_0 --moe-stream model --moe-stream-elastic 1 \
  --moe-stream-vram-experts-file $M/Qwen4-35B-A3B-UD-Q4_K_XL.vram-experts.json \
  --mmproj $M/Qwen4-35B-A3B-mmproj-BF16.gguf --mmproj-on-demand
```

Qwen 3.8 Flash Next, with images:

```bash
M=$HOME/models/qwen38
./llama-server -m $M/Qwen3.8-Flash-Next-WV-v5-3.5bpw.tokenwing-00001-of-00002.gguf \
  -c 65536 -ctk q8_0 -ctv q8_0 --moe-stream model --moe-stream-elastic 1 \
  --moe-stream-correction $M/Qwen3.8-Flash-Next-WV-v5-3.5bpw.correction \
  --moe-stream-vram-experts-file $M/Qwen3.8-Flash-Next-WV-v5-3.5bpw.vram-experts.json \
  --mmproj $M/Qwen3.8-Flash-Next-mmproj-BF16.gguf --mmproj-on-demand
```

The server answers on `http://127.0.0.1:8080`: a chat page in the browser, and an OpenAI-compatible API. It listens on this PC only.

### For your PC

| Your PC | What to change |
|---|---|
| One graphics card | Nothing. The engine decides how much of the model the card holds |
| Several graphics cards | Nothing. The autotuner names the card for the expert cache (`--moe-stream-vram-device`), the others hold whole layers |
| No graphics card | Add `--device none`, and leave out `--moe-stream-vram-experts-file` |
| Shared memory of 24 GB or more (like Strix Halo or DGX Spark) | Leave out `--moe-stream-elastic 1`. The autotuner adds `--moe-stream-uma 1` |

### Useful settings

| Flag | What it does |
|---|---|
| `-c N` | The context length, up to the model's longest. A longer context takes more memory |
| `--moe-stream-elastic 1` | Elastic RAM consumption: gives RAM back when other programs need it, and takes it again when it's free |
| `--moe-stream-ram-free SIZE` | How much RAM stays free for other programs, like `2GiB` |
| `--moe-stream-vram-free SIZE` | How much graphics memory stays free, like `512MiB` |
| `--kv-store-dir DIR --kv-card-share N` | Qwen4: keeps the KV cache in `DIR` on the SSD, and only `N` percent (10 to 100) of it on the graphics card. That makes very long contexts possible. Replies get slower as `N` falls |
| `--cache-disk DIR` | Saves chats to `DIR`, so an old chat continues without the model reading all of it again |
| `--api-key KEY` | Asks every app for this key |
| `--moe-stream-timing 1` | Shows where each token's time goes: SSD, CPU, GPU and the hand-off between them |

Every flag is in [Settings](settings.md).

## 5. What you see while it loads

The server loads the weights that every token uses, then fills the RAM with experts, and only then does the model count as loaded (`--moe-stream-idle-load 2`). So the load takes longer than plain llama.cpp's, and the first request does not start cold. The progress lines are on the server's output:

```
llama_moe_stream: loading: experts into RAM 0 % (0 of N, 0.0 of X GB, 0.0 s)
llama_moe_stream: loading: experts into RAM 10 % (...)
...
llama_moe_stream: loading: experts into RAM 100 % (...)
llama_moe_stream: loading: experts into RAM done: ... experts read into the RAM pools of ... streamed layers, ... of ... slots filled; ...
```

A line comes at 0 %, at every 10 % and at 100 %. The `done` line says what was read. If every expert fits in RAM it says so, and after the load the SSD is read no more. If not, it says the RAM holds the most-used experts of each layer, and the rest are read from the SSD while the model runs. The server's health check (`GET /health`) passes only after the `done` line.

The engine prints its plan at the start: the RAM slots per layer, and the VRAM it keeps. Every line that starts with `llama_moe_stream:` comes from the engine. When it has to use a slower path for lack of RAM or VRAM, it prints one line saying what it did.

## 6. Check that it works

Send a request, or open `http://127.0.0.1:8080` in a browser:

```bash
curl http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "Why is the sky blue?"}]}'
```

A sensible answer means the model runs. Garbage or no output is an error.

To test a build on your machine, run `tokenwing-tools/testing/check.py` with any small model that has routed experts and fits in your RAM:

```bash
python3 tokenwing-tools/testing/check.py --model SMALL.gguf --build build
```

[Testing](testing.md) lists the steps it runs and what each proves.

### Read the speed lines

After each request the server prints its timings, and one line from the engine:

```
prompt eval time = ... ms / N tokens (... ms per token, ... tokens per second)
       eval time = ... ms / N tokens (... ms per token, ... tokens per second)
      total time = ... ms / N tokens
    picked words = ... on the GPU (backend sampling), ... on the CPU
      moe stream: L layers x S slots, this request P prompt + D decode tokens, hit rate H%, M misses/decode token, X MiB/decode token read, stall Y ms/decode token, Z ms/prompt token
```

| Value | Means |
|---|---|
| `prompt eval time` | How fast the prompt was processed, in tokens per second. For a long prompt its time is your time to first token (TTFT). |
| `eval time` | How fast the reply was written, in tokens per second. |
| `picked words` | Where the reply's tokens were picked: on the GPU with `--backend-sampling`, or on the CPU. |
| `L layers x S slots` | The streamed layers, and the expert slots each holds in RAM. |
| `hit rate` | The share of expert lookups that found the expert in RAM. |
| `misses/decode token`, `MiB/decode token read` | The experts and bytes read from the SSD for each reply token. |
| `stall` | The time the engine waited for the SSD, per reply token and per prompt token. The prediction's job is to keep it low. |

`GET /moe-stream/stats` returns the same figures live, per layer too, and the final response of a request carries them in `timings.moe_stream`. With `--moe-stream-timing 1` they also say where each reply token's time went: waiting for the SSD, the CPU, the GPU, and the hand-off between them. It is off by default.

What to expect:

- Reply speed falls as a chat fills a long context.
- After a very long prompt (16k tokens and more), the first reply tokens are slower while the RAM cache moves from the prompt's experts to the reply's.
- Speed depends on the machine: with more RAM, the RAM holds more experts.
- `--moe-stream model` enables the fast defaults automatically; if speed is lower than expected, check `llama_moe_stream:` startup lines for VRAM/RAM fallbacks, and on a laptop ensure AC power and full GPU power limits.

## 7. When something fails

Open an issue at [github.com/runmyai/tokenwing/issues](https://github.com/runmyai/tokenwing/issues) and send:

- the server's whole output, from the start to the error,
- the command you ran,
- your GPU, your RAM and your SSD, and the output of `./llama-server --version`.

Before that, look at what the output says:

- A line starting with `llama_moe_stream:` says what the engine chose or why it fell back to a slower path.
- A model file that is refused with one line is not a TokenWing file. Use the file from the table in [Get a model](#2-get-a-model).
- If the GPU runs out of memory at start, use a shorter context (`-c`), or keep more graphics memory free with `--moe-stream-vram-free`.
- If the server stops with no error message, the system probably ran out of memory. Close other programs, or raise `--moe-stream-ram-free` so more RAM stays free, and start again.

[Hardware](hardware.md) says what each part of your PC does for the speed, and [Inside TokenWing](how-it-works.md) covers the whole pipeline.
