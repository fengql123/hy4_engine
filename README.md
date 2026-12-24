# hy4_engine

A Metal inference engine for [Hy4-flash at 1.9 bits](https://huggingface.co/fql/Hy4-flash-1.9bit-Metal).
It runs the 512-expert mixture-of-experts model on a Mac with 48 GB of memory. The weights occupy 40.0 GB (39,978,897,467 bytes). Experts that do
not fit beside the conversation cache are read from the SSD while the model runs.

The engine is built on [Splash](https://github.com/incoai/splash). The kernels, the expert store, the drafting and the
conversation cache are written for this one weight format, so no other model loads.

## Requirements

- Apple silicon with 48 GB of memory. Developed and measured on an M4 Pro (20 GPU cores).
- macOS 26.4 or later and the Command Line Tools (`xcode-select --install`)
- Python 3.11 or later
- 170 GB of free space on the internal SSD for 40.0 GB of weights and 126.7 GB of the model's own n-gram tables

## Install

```sh
git clone https://github.com/fengql123/hy4_engine.git
cd hy4_engine
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

hf download fql/Hy4-flash-1.9bit-Metal --local-dir ../Hy4-flash-1.9bit
make -j4
python -m install ../Hy4-flash-1.9bit
```

`python -m install` checks the SHA-256 of every weight file and writes the location to `build/hy4.json`. Run it again after
moving the weights or deleting `build/`.

Update the engine if you installed commit `ec34ff9` or an earlier one: with prompts longer than 2,048 tokens, those versions
attend to some wrong parts of the prompt.

## Run

```sh
python -m server.server --verify-rows all --port 8000
```

`--verify-rows all` turns on speculative decoding with the model's own drafter. The first start takes longer, because the
engine times its kernels on your GPU and keeps the fastest choice for each number of rows.

```sh
curl -N http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"hy4-flash-packed","messages":[{"role":"user","content":"Hello"}],"stream":true,"max_tokens":64}'
```

The server speaks the OpenAI completions, chat completions and responses APIs and the Anthropic messages API. Input is text
only. `/ready`, `/status` and `/metrics` report its state.

Run `python -m server.server --help` for the complete list of options.

| Option | Effect |
|---|---|
| `--max-context 128K` | context limit for each request |
| `--max-concurrent-requests 8` | how many requests run together, at most 8 |
| `--persistent-cache` | keep the prompt cache on the SSD across restarts |
| `--expert-cache-bias 0.2` | prefer experts already in memory when the router is nearly undecided. Faster, but changes the output. Off by default. |

## Speed

The benchmark uses an M4 Pro with 48 GB of memory, a 36 GB engine budget and weights on the internal SSD.
It sends HTTP requests at temperature zero, with thinking off and speculative decoding on. Short prompts use the 16
SPEED-Bench coding questions.

| Metric | Hy4-flash |
|---|---:|
| Decode · short prompt | 60.4 tok/s (4.04x) |
| Decode · 8K prompt | 61.8 tok/s (4.03x) |
| Decode · 32K prompt | 59.4 tok/s (4.25x) |
| Prefill · short prompt | 224.7 tok/s (8.44x) |
| Prefill · 8K prompt | 259.8 tok/s (1.70x) |
| Prefill · 32K prompt | 255.2 tok/s (1.64x) |
| Cached time to first token · 32K replay | 2.5 ms (518x) |
| Aggregate decode · 4 concurrent short prompts | 82.2 tok/s (6.36x) |
| Aggregate decode · 8 concurrent short prompts | 92.5 tok/s (7.29x) |

Ratios compare with Sushi 1.11.2 using its own 2-bit weights on the same Mac, with the same prompts and memory budget.
Sushi serves one request at a time in the last two rows, because batching made it slower.

Decode uses the median time per token after the first. Prefill divides the median uncached token count by the
median time to the first token. Cached latency is the median time to the first token when the same prompt is sent again.
The engine keeps the state at the end of a prompt, so it only has to pick the token.
Aggregate decode counts tokens from all requests over the elapsed time.

One [AgentX](https://github.com/SemiAnalysisAI/agentx-harness) session with three subagents (35 requests, 35,287 output tokens)
runs in 36 minutes. Ratios compare with Sushi 1.9.3 on the same Mac:

| Metric | Hy4-flash |
|---|---:|
| Average time to first token | 62.5 s (2.43x) |
| Average throughput | 37.3 tok/s (3.08x) |

## How it works

- **Weights.** One multiplication yields four weights for QUAD, two for PAIR and one for QTIP (SPEC1).
  Each unpacked block goes straight into the matrix product. [Weights](docs/weights.md) explains the codes.
  [FORMAT.md](https://huggingface.co/fql/Hy4-flash-1.9bit-Metal/blob/main/FORMAT.md) describes the files byte by byte.
- **Expert store.** Experts of all sizes share one cache. The next layer's router predicts which experts to read ahead.
  When reading a prompt, the GPU can run experts already in memory while the SSD supplies the missing ones.
- **Drafting.** The model's DFly2 drafter proposes up to five tokens. A cost model fitted to the running machine decides how many
  each request verifies.
- **Conversation cache.** Recent tokens are kept at 8 bits and older ones at 4 bits. Shared prompt prefixes are stored once
  and can move to the SSD.

[docs/mechanisms.md](docs/mechanisms.md) lists the parts and where each comes from. [docs/switches.md](docs/switches.md)
lists the environment switches.

## Layout

| Path | Contents |
|---|---|
| `runtime/` | the native engine (C++, Objective-C++, Metal) |
| `runtime/metal/kernels/w`, `runtime/metal/kernels/hy4` | the kernels for this format and this model |
| `server/` | the HTTP server (Python) |
| `install/` | verifies the weights |
| `dev/tests/` | `make test-engine-cpu` and `python -m unittest discover -s dev/tests/server -t .` |

The server tests also need the OpenAI Python client. Install it with `pip install openai`.

## License and credits

Apache License 2.0, see [LICENSE](LICENSE). The model weights have their own license.

- [Splash](https://github.com/incoai/splash) (Apache 2.0): the base of this engine. [ATTRIBUTION.md](ATTRIBUTION.md) lists
  every file taken from it.
- [Sushi](https://github.com/beamivalice/sushi) (MIT): parts of the Metal kernels and some of the code constants.
- [MLX](https://github.com/ml-explore/mlx) (MIT): the arithmetic order of several products, through Sushi.
- [Hy4-flash](https://huggingface.co/tencent/Hy4-flash) by Tencent: the model.

Full texts are in [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES).
