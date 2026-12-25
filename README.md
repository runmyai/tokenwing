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

<p align="center">
  <a href="https://github.com/runmyai/tokenwing/releases/latest"><img src="https://img.shields.io/github/v/release/runmyai/tokenwing?label=version" alt="Latest version"></a>
  <a href="LICENSE"><img src="https://img.shields.io/github/license/runmyai/tokenwing" alt="MIT license"></a>
  <a href="https://github.com/runmyai/tokenwing"><img src="https://img.shields.io/github/stars/runmyai/tokenwing?style=flat" alt="Stars on GitHub"></a>
  <a href="https://runmyai.org/discord"><img src="https://img.shields.io/badge/Discord-join-5865F2" alt="Join our Discord"></a>
</p>

<p align="center"><b>Download:</b> the build for your GPU from the <a href="https://github.com/runmyai/tokenwing/releases/latest">latest release</a>, or get <a href="https://runmyai.org/download">Run My AI</a>, which sets it up for you.</p>

TokenWing is the engine inside [Run My AI](https://github.com/runmyai/run-my-ai), built on [llama.cpp](https://github.com/ggml-org/llama.cpp). It works out which parts of a model come next and loads them from your SSD into memory ahead of time. So models far larger than your memory run at a usable speed.

<p align="center"><img src="https://raw.githubusercontent.com/runmyai/run-my-ai/main/docs/images/demo-ling.gif" alt="Ling 3.0 Flash running on a laptop with TokenWing" width="960" height="600"></p>

<p align="center"><b>Ling 3.0 Flash on a laptop</b><br>A 124B model in MXFP4, a 70 GB file, on a laptop with a 12 GB graphics card and 32 GB of RAM.<br>~50 tokens per second decode, ~1,000 tokens per second prefill.</p>

## How it works

You download a 50 GB game, yet while you play it uses maybe 8 GB of RAM and 4 GB of VRAM. And the game still runs fine. The engine never holds the whole world in memory: it streams in what's about to appear and evicts what you've left behind. Games are predictable: the engine knows what's around the next corner just before you get there.

A Mixture-of-Experts model is built in a way that fits this: it's split into many small experts, and each token uses only a few of them, so most of the model sits unused at any moment. The difference is that a model isn't predictable. It decides which experts it needs at the last moment, right before it uses them. TokenWing works that out two layers early, and reads them from the SSD into memory while the current layer computes.

[See the whole pipeline →](docs/how-it-works.md)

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
| [Qwen 3.8 Flash Next](https://huggingface.co/runmyai/Qwen3.8-Flash-Next-TokenWing) | Alibaba | 180B total, 6B active | 262k | Text and images | 3.5 bpw by Grawnch, about 84 GB with its n-gram table |
| [Ling 3.0 Flash](https://huggingface.co/runmyai/Ling-3.0-Flash-TokenWing) | Ant Group | 124B total, 5.1B active | 262k | Text | MXFP4, about 70 GB |
| [Flint 40B](https://huggingface.co/runmyai/Flint-40B-TokenWing) | Recursive | 40B total, about 2.5B active | 262k | Text | UD-Q4_K_XL by Unsloth, about 25 GB |

## Where we're going

We want TokenWing to run powerful AI models on almost any consumer hardware, at usable to high speeds. It's already really good at streaming a model from the SSD. But when the experts are in VRAM and RAM, it isn't as good as we want it to be yet, so that's what we're working on first, with a big overhaul of the engine. [See the plan →](https://runmyai.org/roadmap#next)

## Contributing

Pick something from the [checklist](https://runmyai.org/roadmap#next) or build your own idea, and send a PR. Good work that fits our direction gets accepted, and we continue building on it. [How to contribute →](CONTRIBUTING.md)

## Learn more

| | |
|---|---|
| [How it works](docs/how-it-works.md) | Why we built it, the whole pipeline, and what isn't solved yet |
| [Getting started](docs/getting-started.md) | The commands for each model and PC, and the autotuner |
| [Settings](docs/settings.md) | Every feature and its flag |
| [Hardware](docs/hardware.md) | Graphics cards, processors and systems |
| [Building](docs/building.md) | Build it yourself |
| [Architecture](docs/architecture.md) | How the code is put together. Also: [design decisions](docs/design-decisions.md), [adding a model](docs/adding-a-model.md), [testing](docs/testing.md) |
| [FAQ](https://runmyai.org/faq) | Memory, SSDs, quality and other common questions |
| [What's shared](https://runmyai.org/data) | What TokenWing sends, and how to turn it off |
| [Security](SECURITY.md) | Report a security problem |

## Thanks

To [llama.cpp](https://github.com/ggml-org/llama.cpp), [ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp) and all the [projects that inspired us](docs/how-it-works.md#thanks-to-these-projects).

## License

[MIT](LICENSE). The TokenWing and Run My AI names and logos are not included, so a fork needs its own name.
