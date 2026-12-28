# hy4_engine

A Metal inference engine for [Hy4-flash at 1.9 bits](https://huggingface.co/fql/Hy4-flash-1.9bit-Metal).
It runs the 512-expert mixture-of-experts model on a Mac with 48 GB of memory. The weights occupy 40.0 GB (39,978,897,467 bytes). Experts that do
not fit beside the conversation cache are read from the SSD while the model runs.

The engine is built on [Splash](https://github.com/incoai/splash). The kernels, the expert store, the drafting and the
conversation cache are written for this one weight format, so no other model loads.

## Requirements

- Apple silicon with 48 GB of memory. Developed and measured on an M4 Pro (20 GPU cores). With less memory, more experts
  come from the SSD and the engine is slower, see [Speed](#speed).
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
moving the weights or deleting `build/`. After an update of the engine, run `make -j4` again.

Update the engine if you installed commit `ec34ff9` or an earlier one: with prompts longer than 2,048 tokens, those versions
attend to some wrong parts of the prompt.

## Run

```sh
python -m server.server --verify-rows all --port 8000
```

`--verify-rows all` turns on speculative decoding with the model's own drafter. The first start takes longer, because the
engine times its kernels on your GPU and keeps the fastest choice for each number of rows. The programs for the Neural Engine
load in the background, so the first prompts can be slower.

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
| `--max-context 128K` | context limit for each request, 64K tokens by default. Memory for one conversation of this length is set aside at the start. When not all experts fit, a larger value leaves less for them. |
| `--max-memory 28G` | memory limit for the engine, in place of the automatic one |
| `--max-concurrent-requests 8` | how many requests run together, at most 8 |
| `--persistent-cache` | keep the prompt cache on the SSD across restarts |
| `--expert-cache-bias 0` | turn off the preference for experts already in memory when the router is nearly undecided. The preference is on at 0.2 by default. Where not all experts fit in memory it is faster but changes the output; where they all fit it does nothing. |

### Memory on a 48 GB Mac

Without `--max-memory` the engine stays 1 GiB below the memory that macOS lets the GPU use. On a 48 GB Mac it takes 39.1 GB
and keeps 32.9 GB of the 35.2 GB of experts in memory, 94%. To keep all of them there, raise the limit, which lasts until
the next restart of the Mac, and give the engine 43 GiB:

```sh
sudo sysctl iogpu.wired_limit_mb=45056 vm.global_user_wire_limit=47244640256 vm.user_wire_limit=47244640256
python -m server.server --verify-rows all --port 8000 --max-memory 43G
```

macOS and all other programs then share the remaining 5.4 GB.

## Speed

We compare with [Sushi](https://github.com/beamivalice/sushi) 1.11.2 and its own 2-bit weights (48.3 GB) on an M4 Pro with
48 GB of memory. Both engines get the same prompts and the same total memory. The number in parentheses is how many times
as fast as Sushi this engine is.

| | 48 GB | 36 GB | 24 GB |
|---|---:|---:|---:|
| **Prefill** | | | |
| 512 tokens | 794 tok/s (7.7x) | 347 tok/s (8.5x) | 119 tok/s (4.3x) |
| 2K tokens | 1,342 tok/s (8.6x) | 881 tok/s (8.6x) | 396 tok/s (4.8x) |
| 8K tokens | 1,233 tok/s (6.5x) | 1,204 tok/s (8.1x) | 1,134 tok/s (8.9x) |
| 32K tokens | 1,184 tok/s (6.3x) | – | – |
| **Time to first token, same prompt again** | | | |
| 8K tokens | 0.18 s (2.7x) | 0.28 s (2.4x) | 1.17 s (3.6x) |
| 32K tokens | 0.10 s (4.7x) | – | – |
| **Decode, one request** | | | |
| Short prompt | 64.1 tok/s (1.8x) | 61.8 tok/s (1.9x) | 50.1 tok/s (2.1x) |
| 8K context | 63.0 tok/s (1.8x) | 62.3 tok/s (2.1x) | 46.2 tok/s (1.9x) |
| 32K context | 66.4 tok/s (1.8x) | – | – |
| **Decode, 4 requests together** | | | |
| 2K context | 89.5 tok/s (2.0x) | 84.3 tok/s (2.4x) | 50.7 tok/s (2.8x) |
| 8K context | 90.3 tok/s (2.1x) | 84.1 tok/s (2.4x) | 53.2 tok/s (3.0x) |
| 32K context | 87.6 tok/s (2.1x) | – | – |
| **Decode, 8 requests together** | | | |
| 2K context | 109.8 tok/s (2.3x) | 104.3 tok/s (3.2x) | 58.8 tok/s (3.3x) |
| 8K context | 107.5 tok/s (2.4x) | 101.8 tok/s (3.2x) | 59.1 tok/s (3.3x) |
| 32K context | 106.4 tok/s (2.4x) | – | – |

- **Memory.** With 48 GB, each engine gets 43 GiB, which needs the raised limit from above. 36 and 24 GB are simulated on the
  same Mac with 31 and 19 GiB for each engine. A real Mac of that size needs a raised limit for this too.
- **Routing.** Both engines run with `--expert-cache-bias 0.2`, which changes the output while experts are missing from
  memory. With 48 GB, this engine has them all in memory.
- **Runs.** Every value comes from one run, at temperature zero, with thinking off, speculative decoding on and the programs
  of the Neural Engine loaded. A dash means not measured.
- **Prefill** is the number of prompt tokens divided by the time to the first token.
- **Decode, one request,** is the average speed of the replies after their first token. The short prompts are the 16
  SPEED-Bench coding questions.
- **Requests together** continue different coding conversations from the prompt cache, with 512 tokens each. The speed is all
  written tokens divided by the time until the last one. With 8 requests, Sushi runs at most five at once with 36 GB and two
  with 24 GB, and the others wait.

We also replayed a recorded coding session with three subagents, using [AgentX](https://github.com/SemiAnalysisAI/agentx-harness).
It has 35 requests with up to 169,024 prompt tokens each, and 35,287 tokens are written. The harness fills the prompts with
made-up text of the recorded length and keeps the pauses. Thinking is on, and each engine gets 43 GiB and takes up to
4 requests at a time.

| | Hy4-flash |
|---|---:|
| Average time to first token | 16.2 s (10.5x) |
| Average decode speed of a reply | 39.5 tok/s (2.1x) |
| Time to complete the session | 19.4 min (3.8x) |

By default, Sushi takes one request at a time. It is faster that way in this session: 110.2 s, 22.6 tok/s and 59.5 min.

## How it works

- **Weights.** One multiplication yields four weights for QUAD, two for PAIR and one for QTIP (SPEC1).
  Each unpacked block goes straight into the matrix product. [Weights](docs/weights.md) explains the codes.
  [FORMAT.md](https://huggingface.co/fql/Hy4-flash-1.9bit-Metal/blob/main/FORMAT.md) describes the files byte by byte.
- **Prompts.** The GPU, the Neural Engine and the CPU's matrix units (SME2, from the M4 on) multiply at the same time.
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
| `runtime/ane`, `runtime/cpu` | the parts for the Neural Engine and the CPU's matrix units |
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
- [Magnitude](https://github.com/magnitudedev/magnitude) (Apache 2.0): the idea of putting two inputs into one operand.
- [SealKV](https://arxiv.org/abs/2612.02036): the method behind the 4-bit conversation cache.
- [Hy4-flash](https://huggingface.co/tencent/Hy4-flash) by Tencent: the model.

Full texts are in [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES).
