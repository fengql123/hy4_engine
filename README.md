# hy4_engine

A Metal inference engine for one model file: [Hy4-flash at 1.9 bits](https://huggingface.co/fql/Hy4-flash-1.9bit-Metal).
It runs the 512-expert mixture-of-experts model on a Mac with 48 GB of memory. The weights are 39.7 GB; the experts that do
not fit beside the conversation cache are read from the SSD while the model runs.

The engine is built on [Splash](https://github.com/incoai/splash). The kernels, the expert store, the drafting and the
conversation cache are written for this one weight format, so no other model loads.

## Requirements

- Apple silicon with 48 GB of memory. Developed and measured on an M4 Pro (20 GPU cores).
- macOS 26.4 or later and the Command Line Tools (`xcode-select --install`)
- Python 3.11 or later
- 170 GB of free space on the internal SSD: 39.7 GB of weights and 126.7 GB of the model's own n-gram tables

## Install

```sh
git clone https://github.com/fengql123/hy4_engine.git
cd hy4_engine
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

hf download fql/Hy4-flash-1.9bit-Metal --revision f30c69f0ecdef8f0e17d9d5587f19ed4f53cf2ea --local-dir ../Hy4-flash-1.9bit
make -j4
python -m install ../Hy4-flash-1.9bit
```

Keep the `--revision`: this engine reads the first version of the weights. Since 24 December 2026 the newest version on
Hugging Face has another format, which it does not read yet.

`python -m install` checks the SHA-256 of every weight file and writes the location to `build/f4s.json`. Run it again after
moving the weights or deleting `build/`.

## Run

```sh
python -m server.server --verify-rows all --port 8000
```

`--verify-rows all` turns on speculative decoding with the model's own drafter. The first start takes longer, because the
engine times its kernels on your GPU and keeps the fastest choice for each number of rows.

```sh
curl -N http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"f4s","messages":[{"role":"user","content":"Hello"}],"stream":true,"max_tokens":64}'
```

The server speaks the OpenAI completions, chat completions and responses APIs and the Anthropic messages API. Input is text
only. `/ready`, `/status` and `/metrics` report its state.

Useful options (`python -m server.server --help` lists all of them):

| Option | Effect |
|---|---|
| `--max-context 128K` | context limit for each request |
| `--max-concurrent-requests 8` | how many requests run together, at most 8 |
| `--persistent-cache` | keep the prompt cache on the SSD across restarts |
| `--expert-cache-bias 0.2` | prefer experts already in memory when the router is nearly undecided. Faster, but changes the output. Off by default. |

## Speed

Measured on an M4 Pro with 48 GB, with the engine limited to 36 GB, weights on the internal SSD and speculative decoding on.
One run each:

| Tokens in context, per request | 1 request | 4 requests | 8 requests |
|---|---|---|---|
| 65,536 | 36.2 tok/s | 62.2 tok/s | 63.5 tok/s |

The figures for several requests are totals over all of them.

## How it works

- **Weights.** One multiplication yields four weights, and each unpacked block goes straight into the matrix product.
  [FORMAT.md](https://huggingface.co/fql/Hy4-flash-1.9bit-Metal/blob/f30c69f0ecdef8f0e17d9d5587f19ed4f53cf2ea/FORMAT.md) describes the files byte by byte.
- **Expert store.** Experts of all sizes share one cache. While a layer runs, the next layer's router predicts which experts
  to read ahead.
- **Drafting.** The model's drafter proposes up to five tokens. A cost model fitted to the running machine decides how many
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

## License and credits

Apache License 2.0, see [LICENSE](LICENSE). The model weights have their own license.

- [Splash](https://github.com/incoai/splash) (Apache 2.0): the base of this engine. [ATTRIBUTION.md](ATTRIBUTION.md) lists
  every file taken from it.
- [Sushi](https://github.com/beamivalice/sushi) (MIT): parts of the Metal kernels and some of the code constants.
- [MLX](https://github.com/ml-explore/mlx) (MIT): the arithmetic order of several products, through Sushi.
- [Hy4-flash](https://huggingface.co/tencent/Hy4-flash) by Tencent: the model.

Full texts are in [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES).
