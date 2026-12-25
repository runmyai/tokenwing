<p align="center">
  <img src="docs/images/tokenwing.png" alt="TokenWing" width="720">
</p>

<p align="center"><b>The model you want. On the machine you have. Fast, private, no limits.</b></p>

<p align="center">
  <a href="https://github.com/runmyai/tokenwing/releases">Download</a> ·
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

<p align="center"><b>Download:</b> the build for your GPU from the <a href="https://github.com/runmyai/tokenwing/releases/latest">latest release</a>, or get <a href="https://runmyai.org/download.html">Run My AI</a>, which sets it up for you.</p>

TokenWing is the engine inside [Run My AI](https://github.com/runmyai/run-my-ai). It streams the routed experts of MoE models from NVMe, so models far larger than your memory run at a usable speed. It is built on [llama.cpp](https://github.com/ggml-org/llama.cpp).

## How it works

You download a 50 GB game, yet while you play it uses maybe 8 GB of RAM and 4 GB of VRAM. And the game still runs fine. The engine never holds the whole world in memory: it streams in what's about to appear and evicts what you've left behind. This works because games are predictable: the engine knows what's around the next corner just before you get there.

A Mixture-of-Experts model is built in a way that fits this: it's split into many small experts, and each token uses only a few of them, so most of the model sits unused at any moment. The difference is that a model decides which experts it needs at the last moment, right before it uses them. Through predictive prefetching, TokenWing streams the experts into memory just before they're needed.

### This isn't magic

With TokenWing you could technically run even a trillion-parameter model, if the math checks out with:

- the active parameters per token;
- how fast your SSD reads;
- how much of the model your memory can already hold;
- how many layers ahead the prefetcher looks, and how accurate it is.

Your memory's size stops being the limit, but you still need enough memory bandwidth: your CPU and GPU read every expert from RAM or VRAM.

[Inside TokenWing](docs/how-it-works.md) covers the whole pipeline.

<p align="center"><img src="https://raw.githubusercontent.com/runmyai/run-my-ai/main/docs/images/demo-ling.gif" alt="Ling 3.0 Flash running on a laptop with TokenWing" width="960" height="600"></p>

<p align="center"><b>Ling 3.0 Flash on a laptop</b><br>A 124B model in MXFP4, a 70 GB file, on a laptop with a 12 GB graphics card and 32 GB of RAM.<br>~50 tokens per second decode, ~1,000 tokens per second prefill.</p>

## How to use it

1. **Download TokenWing** for your PC from [Releases](https://github.com/runmyai/tokenwing/releases/latest) and unpack it.
2. **Download a model** from the list below, with all of its files, into one folder on your SSD.
3. **Run the autotuner, then start the server.** The autotuner measures your PC and prints the flags for it, as `recommended_args`. Put them at the end of the second command:

```bash
./autotuner --file MODEL.gguf
./llama-server -m MODEL.gguf -c 65536 --moe-stream model
```

Open http://localhost:8080 to chat, or use it with any app that works with an OpenAI-compatible API. The full commands for each model and PC are in [Getting started](docs/getting-started.md).

Don't want to use the command line? [Run My AI](https://runmyai.org/download) does all of this for you.

## Supported models

| Model | By | Size | Context | Input | File |
|---|---|---|---|---|---|
| [Qwen4 35B A3B](https://huggingface.co/runmyai/Qwen4-35B-A3B-TokenWing) | Alibaba | 35B total, 3B active | 1M | Text and images | UD-Q4_K_XL by Unsloth, about 37 GB with its n-gram table |
| [Qwen 3.8 Flash Next](https://huggingface.co/runmyai/Qwen3.8-Flash-Next-TokenWing) | Alibaba | 125B + 51B n-gram, 6B active | 262k | Text and images | 3.5 bpw by Grawnch, about 84 GB with its n-gram table |
| [Ling 3.0 Flash](https://huggingface.co/runmyai/Ling-3.0-Flash-TokenWing) | Ant Group | 124B total, 5.1B active | 262k | Text | MXFP4, about 70 GB |
| [Flint 40B](https://huggingface.co/runmyai/Flint-40B-TokenWing) | Recursive | 40B total, about 2.5B active | 262k | Text | UD-Q4_K_XL by Unsloth, about 25 GB |

## Where we're going

We want TokenWing to run powerful AI models on almost any consumer hardware, at usable to high speeds. It's already really good at streaming the routed experts from the SSD to memory. But when the experts are in VRAM and RAM, it isn't as good as we want it to be yet, so that's what we're working on first, with a big overhaul of the engine. [See the plan →](https://runmyai.org/roadmap#next)

## Contributing

We want TokenWing to run powerful AI models on almost any consumer hardware, even when they're much bigger than its memory.

Pick something from the [checklists](https://runmyai.org/roadmap#next) or build your own idea, and send a PR to [TokenWing](.github/CONTRIBUTING.md#how-a-change-gets-in) or [Run My AI](https://github.com/runmyai/run-my-ai/blob/main/.github/CONTRIBUTING.md#how-a-change-gets-in) on GitHub. The checklists show what we'd love to have next, and with your help, we'll get there sooner. If there's something you think Run My AI should have, you're welcome to build it. Good work that fits our direction gets accepted, and we continue building on it.

We're doing the generic work, stage 1, ourselves. You're welcome to help with stage 2, optimizations for a backend like CUDA, ROCm or Vulkan, and stage 3, optimizations for specific hardware, like one GPU generation.

## Learn more

| | |
|---|---|
| [How it works](docs/how-it-works.md) | Why we built it, and the whole pipeline |
| [Getting started](docs/getting-started.md) | The commands for each model and PC, and the autotuner |
| [Settings](docs/settings.md) | Every feature and its flag |
| [Hardware](docs/hardware.md) | Graphics cards, processors and systems |
| [Building](docs/building.md) | Build it yourself |
| [Architecture](docs/architecture.md) | How the code is put together. Also: [design decisions](docs/design-decisions.md), [testing](docs/testing.md) |
| [FAQ](https://runmyai.org/faq) | Memory, SSDs, quality and other common questions |
| [What people say](https://runmyai.org/what-people-say) | Tests, articles and projects by others |
| [What's shared](https://runmyai.org/data) | What TokenWing sends, and how to turn it off |
| [Terms of use](https://runmyai.org/terms) | What we do, what's up to you, and what we're not responsible for |
| [Security](.github/SECURITY.md) | Report a security problem |

## Thanks

To [llama.cpp](https://github.com/ggml-org/llama.cpp), [ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp) and all the [projects that inspired us](docs/how-it-works.md#thanks-to-these-projects).

## License

[MIT](LICENSE). The TokenWing and Run My AI names and logos are not included, so a fork needs its own name.
