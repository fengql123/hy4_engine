# Environment switches

We recommend the defaults. Set any overrides before starting the server. The benchmark and logging controls include
`HY4_BENCH_*`, `HY4_PASS_STATS` and `HY4_LEDGER`. The remote cache has its own [settings in RemoteTier.cpp](../runtime/remote/RemoteTier.cpp).

## Routing

| Switch | Values | Default | Effect |
|---|---|---|---|
| `HY4_EXPERT_BIAS` | `0` to `2` | off | Same as `--expert-cache-bias`. Lossy. |

## Memory and SSD

| Switch | Values | Default | Effect |
|---|---|---|---|
| `HY4_KV_OLD` | `pack4`, `int8` | `pack4` | How tokens are kept once they left every sliding window: 4-bit codes, or the 8-bit page as it is. |
| `HY4_START_SHED` | `0`, `1` | `0` | `1`: a waiting request may take expert cache memory without waiting for a pending cache write. |

## Kernels

| Switch | Values | Default | Effect |
|---|---|---|---|
| `HY4_KERNEL_SELECT` | `measured`, `compiled` | `measured` | Time the alternative kernels on this GPU, or use the compiled-in choice. |
| `HY4_KERNEL_TABLE` | path | per-build cache | Read and save the device calibration at this path. Only a matching device, OS, executable, manifest and row configuration can reuse it. |
| `HY4_KERNEL_RECALIBRATE` | `0`, `1` | `0` | Measure again at startup even if the cache matches. |

The [manifest of the weights](weights.md) fixes the codebooks. Kernel selection changes the product implementation. Different kernels can round a sum differently. For reproducible token comparisons in `backend-benchmark`, use the same kernel choices and set `HY4_PASS_FORCE_ROWS` to the same positive row count on both runs. The benchmark caps this at the available rows for each request. The server’s adaptive chooser learns from timing and may verify a different number of rows on a repeat run.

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
