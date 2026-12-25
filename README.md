<p align="center">
  <img src="docs/images/tokenwing.png" alt="TokenWing" width="720">
</p>

<p align="center"><b>An inference engine that runs AI models larger than your memory.</b></p>

<p align="center">
  <a href="https://runmyai.org">Website</a> ·
  <a href="https://runmyai.org/download#engine">Download</a> ·
  <a href="https://github.com/runmyai/tokenwing">⭐ Star us on GitHub</a> ·
  <a href="https://github.com/sponsors/HarinManiK">❤️ Sponsor</a>
</p>

<p align="center">
  <a href="https://github.com/runmyai">GitHub</a> ·
  <a href="https://runmyai.org/discord">Discord</a> ·
  <a href="https://www.youtube.com/@RunMyAI">YouTube</a> ·
  <a href="https://x.com/runmyai7">X</a> ·
  <a href="https://www.linkedin.com/company/run-my-ai">LinkedIn</a> ·
  <a href="https://huggingface.co/runmyai">Hugging Face</a>
</p>

<p align="center"><b>Download:</b> the build for your GPU from the <a href="https://github.com/runmyai/tokenwing/releases/latest">latest release</a>, or get <a href="https://runmyai.org/download">Run My AI</a>, which sets it up for you.</p>

TokenWing is the engine inside [Run My AI](https://github.com/runmyai/run-my-ai). It reads the experts of Mixture-of-Experts models from your SSD ahead of time, just before they're needed. So models far larger than your memory run at a usable speed. It is built on [llama.cpp](https://github.com/ggml-org/llama.cpp).

## Why we built it

Local AI has no usage limits, it's completely free and fully private, and it works offline. But to run really good AI models, you need lots of RAM and VRAM. That's why we built TokenWing: it keeps a large part of the model on your SSD instead, without a huge speed hit.

## How it works

You download a 50 GB game, yet while you play it consumes maybe 8 GB of RAM and 4 GB of VRAM, and it still runs fine. That works because the engine never holds the whole world in memory: it streams in what's about to appear just before you reach it, and evicts what you've left behind.

A Mixture-of-Experts model is built in a way that fits this perfectly. Inside, it's split into many small experts, and each token needs only a few of them, so most of the model sits unused at any moment. So why can't an AI model stream itself from the disk, the way a game streams its world?

Because a model isn't predictable. Which experts the next token needs is decided at the last moment, deep inside the model, right before they're used.

Well, not anymore. TokenWing works out which experts are coming two layers early, and loads them while the current layer computes. If a guess misses, the model waits for that one read. No expert is ever skipped.

Your SSD's read speed isn't the deciding factor for your speed; your memory's size just stops being the limit. TokenWing mainly hides the latency of streaming from the SSD. It doesn't increase your memory bandwidth: your CPU and GPU still read every expert from RAM or VRAM.

### This isn't magic

With TokenWing you could technically run even a trillion-parameter model, if the math checks out with:

- the active parameters per token;
- how fast your SSD reads;
- how much of the model your memory can already hold;
- how many layers ahead the prefetcher looks, and how accurate it is.

[Inside TokenWing](https://runmyai.org/developers) explains the whole pipeline.

## Models

| Model | By | Size | Context | Input | File |
|---|---|---|---|---|---|
| [Qwen4 35B A3B](https://huggingface.co/runmyai/Qwen4-35B-A3B-TokenWing) | Alibaba | 35B total, 3B active | 1M | Text and images | UD-Q4_K_XL by Unsloth, about 37 GB with its n-gram table |
| [Qwen 3.8 Flash Next](https://huggingface.co/runmyai/Qwen3.8-Flash-Next-TokenWing) | Alibaba | 180B total, 6B active | 262k | Text and images | 3.5 bpw by Grawnch, about 84 GB with its n-gram table |
| [Ling 3.0 Flash](https://huggingface.co/runmyai/Ling-3.0-Flash-TokenWing) | Ant Group | 124B total, 5.1B active | 262k | Text | MXFP4, about 70 GB |
| [Flint 40B](https://huggingface.co/runmyai/Flint-40B-TokenWing) | Recursive | 40B total, about 2.5B active | 262k | Text | UD-Q4_K_XL by Unsloth, about 25 GB |

## What you need

These are the minimum requirements we suggest for usable speeds. With less, it still runs, only slower. With more, any model gets faster.

| Model size | RAM | Graphics card |
|---|---|---|
| 35-40B | 16 GB | Not needed |
| 120B-class | 24 GB | 6 to 8 GB |

- **SSD:** NVMe, on PCIe 3.0 or above.
- **Graphics card:** NVIDIA or AMD, one or several, or none.
- **System:** Windows or Linux, on x64 or ARM. macOS on Apple Silicon is not supported yet. It is on the roadmap.

## Get started

1. Download the build for your machine from [Releases](https://github.com/runmyai/tokenwing/releases) and unpack it.
2. Download a model from the list above, with all of its files, into one folder.
3. Run `autotuner --file <model>`. It prints one JSON line. Start `llama-server -m <model> -c 32768` followed by the flags in its `"recommended_args"`, then open http://localhost:8080 for the chat page, or use the API.

`llama-server` serves an OpenAI-compatible API, so any tool that can use one works with it:

```bash
curl http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "Why is the sky blue?"}]}'
```

The full commands for each model are in [Getting started](docs/getting-started.md).

## Features

| What you get | Flag |
|---|---|
| Experts streamed from the SSD into a RAM cache, with the next layers' experts predicted and read ahead | `--moe-stream model` |
| An autotuner that measures your PC and prints the flags for it | `autotuner --file MODEL` |
| Elastic RAM consumption: uses free RAM for the experts, and gives it back when other programs need it | `--moe-stream-elastic 1` |
| The hottest experts kept in VRAM, following what the text uses | `--moe-stream-vram-free`, `--moe-stream-vram-follow` |
| Whole MoE layers kept on the GPU | `--moe-stream-gpu-layers` |
| The KV cache on the SSD, for models with sparse attention: very long contexts, and more VRAM for the experts | `--kv-store-dir`, `--kv-card-share` |
| Long prompts run layer by layer, so each expert is read about once per prompt | on with `--moe-stream model` |
| Several GPUs in one PC | `--moe-stream-vram-device`, `--moe-stream-gpu-layers-device` |
| Images, with the vision encoder in memory only while it's needed | `--mmproj`, `--mmproj-on-demand` |
| Chat states saved on disk, so an old chat continues without reading all of it again | `--cache-disk` |
| An OpenAI-compatible server with a built-in web chat page | `llama-server` |

Every size is computed at startup from what the machine has free. For lack of RAM or VRAM, TokenWing falls back to a slower path and prints one line saying what it did. It stops hard only for wrong data, such as a model file that fails its checksums.

The full list, with what each flag measured, is in [Settings](docs/settings.md).

## Where we're going

We want TokenWing to run powerful AI models on almost any consumer hardware, at usable to high speeds.

TokenWing is already really good at streaming a model from the SSD. But when the experts are in VRAM and RAM, it isn't as good as we want it to be yet. That's what we're working on first, with a big overhaul of the engine: how it reads prompts, how it writes replies, and how it switches between the two. We're also reworking the flags, the autotuner, elastic memory consumption, and the KV cache on the SSD.

| Stage | What it is | Who works on it |
|---|---|---|
| **1. The base** | One CPU and one GPU, decode, prefill, the switch between them, memory sorted by speed, model profiles | We build this ourselves, in public |
| **2. The backend** | Optimizations and flags for CUDA, ROCm (HIP) and Vulkan | You can, once the base is there |
| **3. More hardware** | CPU only, several GPUs, unified memory, Intel GPUs, several SSDs at once, Apple Silicon, and optimizations for one GPU generation, CPU or system | You can, once the base is there |
| **4. Drafting** | MTP, n-grams and DFlash, tuned for each model | Later |
| **5. More models** | Reusing what the engine already has, with a profile for each model | Later |

- **Anytime after stage 1:** real-time adjusting, elastic memory consumption, page-locked RAM.
- **Across all stages:** the autotuner, the flags, and the KV cache on the SSD.

This is the direction we're building in, and details can still change as we learn. The whole plan and the checklist are on [Build it with us](https://runmyai.org/roadmap#next).

## FAQ

**Does it change the model's answers?**<br>
No. We run the model the way it should be run. No expert skipping, and no other shortcuts that lower the quality. Our bar for quality is high: our speed doesn't come from shrinking models all the way down to 2-bit.

**Will it wear out my SSD?**<br>
No. SSDs wear from writing, negligibly from reading. TokenWing only reads experts from your SSD, and barely writes anything to it.

**Can I use it with other harnesses or my own apps?**<br>
Yes. `llama-server` serves an OpenAI-compatible API, so any harness or app that works with one can use it.

**Can I add my own model?**<br>
Yes, with an experts file and code for its architecture. See [Adding a model](docs/adding-a-model.md).

**Is there an app?**<br>
Yes, [Run My AI](https://github.com/runmyai/run-my-ai). It has everything in it: TokenWing, a model store, the autotuner and a harness.

**Does it send anything from my PC?**<br>
We never see your chats or what you use your AI for. When you run the engine on its own, it shares anonymous performance data, usage data and crash reports. It tells you at the first start, before anything is sent, and `--no-stats` turns it off. It also sends that it was used today, so we know how many people use it. `DO_NOT_TRACK=1` turns everything off. Started by the Run My AI app, it sends nothing itself. The full list is on [What's shared](https://runmyai.org/data).

**Where can I get help or give feedback?**<br>
Join our [Discord](https://runmyai.org/discord) or [write to us](https://runmyai.org/community).

## Build it yourself

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON
cmake --build build -j
```

That is the NVIDIA build. [Building](docs/building.md) covers the others.

## Docs

[Getting started](docs/getting-started.md) · [How it works](docs/how-it-works.md) · [Architecture](docs/architecture.md) · [Design decisions](docs/design-decisions.md) · [Settings](docs/settings.md) · [Hardware](docs/hardware.md) · [Building](docs/building.md) · [Testing](docs/testing.md) · [Adding a model](docs/adding-a-model.md) · [Credits](CREDITS.md)

## Contributing

We're building stage 1 ourselves. You're welcome to help with the backend and hardware-specific optimizations and flags, or with an idea of your own: send a PR. Good work that fits our direction gets accepted, and we continue building on it. See [Contributing](CONTRIBUTING.md), the [Code of Conduct](CODE_OF_CONDUCT.md) and [Security](SECURITY.md).

## Thanks

TokenWing is built on [llama.cpp](https://github.com/ggml-org/llama.cpp), with CPU kernels from [ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp) (both MIT). [ktransformers](https://github.com/kvcache-ai/ktransformers) and other projects do some things brilliantly, and we learned from them. Thanks to everyone behind them. They're all listed in [the credits](https://runmyai.org/developers#credits).

## License

[MIT](LICENSE), and what you send is shared under the same license. The TokenWing and Run My AI names and logos are not included, so a fork needs its own name.
