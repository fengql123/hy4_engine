# Environment switches

We recommend the defaults. Set any overrides before starting the server. The benchmark and logging controls include
`HY4_BENCH_*`, `HY4_PASS_STATS` and `HY4_LEDGER`. The remote cache has its own [settings in RemoteTier.cpp](../runtime/remote/RemoteTier.cpp).

## Routing

| Switch | Values | Default | Effect |
|---|---|---|---|
| `HY4_EXPERT_BIAS` | `0` to `2` | `0.2` | Same as `--expert-cache-bias`. Lossy while experts are missing from memory, without effect once all are there. An expert that was read ahead in time counts as in memory. |

## Memory and SSD

| Switch | Values | Default | Effect |
|---|---|---|---|
| `HY4_KV_OLD` | `pack4`, `int8` | `pack4` | How tokens are kept once they left every sliding window: 4-bit codes, or the 8-bit page as it is. |
| `HY4_EXPERT_CACHE` | `cost`, `arc`, `splash` | `cost` | Which experts leave the cache. `cost`: those that cost the fewest bytes to read again, by size times expected picks, less for a layer that comes later. `arc`: Splash's adaptive replacement (ARC), in our cache that all expert sizes share. `splash`: Splash's own layout, one pool of slots for each expert size, each with its own ARC. For comparisons. |
| `HY4_EXPERT_USAGE` | path, or empty for none | `server/expert_usage.txt` | How often each expert was picked on sample text: a line for each layer, a count for each expert. The idle fill then starts with the most used experts for each byte instead of the first by number, and the counts are the cache policy's first estimate of how often an expert will be picked. A file that is missing or does not fit the model stops the start. |

## Prompts

| Switch | Values | Default | Effect |
|---|---|---|---|
| `HY4_NEURAL` | `0`, `wait` | on | `0`: prompts do not use the Neural Engine. `wait`: the start waits until its programs are loaded. By default they load in the background, and prompts run without them until then. |
| `HY4_UNITS` | `0` | on | `0`: prompts do not use the CPU's matrix units. |

What the GPU, the Neural Engine and the CPU each take of a prompt depends on which experts are in memory, and they round differently. For prompts of 64 tokens or more that repeat bit for bit, set both to `0`.

## Drafting

For measurements only.

| Switch | Values | Default | Effect |
|---|---|---|---|
| `HY4_DRAFT_TOKENS` | `0` to `5` | none | Draft this many tokens in every pass and verify them all, instead of choosing the number by measured cost. Needs the draft model (`--verify-rows all`). Passes of more than 32 rows, such as 5 tokens for 6 requests, run without the bias and without reading ahead. |
| `HY4_DRAFT_HEAD` | `two-stage`, `full` | `two-stage` | `full`: the draft model scores the whole vocabulary at every step, not only the 64 groups of tokens that its first step ranks best. |

## Kernels

| Switch | Values | Default | Effect |
|---|---|---|---|
| `HY4_KERNEL_SELECT` | `measured`, `compiled` | `measured` | Time the alternative kernels on this GPU, or use the compiled-in choice. |
| `HY4_KERNEL_TABLE` | path | per-build cache | Read and save the device calibration at this path. Only a matching device, OS, executable, manifest and row configuration can reuse it. |
| `HY4_KERNEL_RECALIBRATE` | `0`, `1` | `0` | Measure again at startup even if the cache matches. |

The [manifest of the weights](weights.md) fixes the codebooks. Kernel selection changes the product implementation. Different kernels can round a sum differently. For reproducible token comparisons in `backend-benchmark`, use the same kernel choices, set `HY4_EXPERT_BIAS=0` (what the bias changes depends on which experts are in memory) and set `HY4_DRAFT_TOKENS` to the same number of drafted tokens a pass, `0` to `5`, on both runs. It is capped at what each request has left. The server’s adaptive chooser learns from timing and may verify a different number of rows on a repeat run.

## HTTP and harness settings

| Environment variable | Purpose |
|---|---|
| `HY4_API_KEY` | Require the configured bearer or API key on protected routes. |
| `HY4_APP_PID` | Stop when the parent application exits on macOS. |
| `HY4_CRASH_TRACE` | Opt in to native crash trace recording. |
| `HY4_REASONING_EFFORT` | Set the reasoning effort for all requests. |
| `HY4_DEFAULT_REASONING_EFFORT` | Supply an effort when a request omits it. |
| `HY4_THINKING_TOKEN_BUDGET` | Cap thinking tokens. |
| `HY4_THINKING_END_TEXT` | Supply the closing text for capped thinking. |
| `HY4_CC_HINTS` | Send branch and session hints to a local socket. |
| `HY4_CC_AUX_FG_TOKENS` | Set the foreground token limit for auxiliary requests. |
| `HY4_CC_RESUME_PREFETCH` | Allow resume hints to trigger prefetch. |
