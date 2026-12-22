# Environment switches

The defaults are the recommended settings. The switches exist for comparisons and debugging. Set them before starting the
server. The source describes many more switches, next to the code that reads them.

## Drafting

| Switch | Values | Default | Effect |
|---|---|---|---|
| `HY4_PASS_CHOOSER` | `adaptive`, `split`, `model`, `splash`, `argmax` | `adaptive` | How each pass picks the tokens to verify. The others are earlier rules kept for comparison. |
| `HY4_DRAFT_INDEX_SHARE` | `0`, `1` | `1` | `1`: the drafter attends to the keys the target's indexer selected, as it was trained. `0`: it attends to the whole history. Up to 2,048 tokens both are the same. |
| `HY4_DRAFT_BATCH` | `0`, `1` | `1` | One drafter pass for all requests that draft. |
| `HY4_EXPERT_BIAS` | `0` to `2` | off | Same as `--expert-cache-bias`. Lossy. |

## Memory and SSD

| Switch | Values | Default | Effect |
|---|---|---|---|
| `HY4_KV_OLD` | `pack4`, `int8` | `pack4` | How tokens are kept once they left every sliding window: 4-bit codes, or the 8-bit page as it is. |
| `HY4_FORECAST` | `on`, `off`, `auto` | `on` | Read ahead what the next layer's router predicts. |
| `HY4_START_SHED` | `0`, `1` | `0` | `1`: a waiting request may take expert cache memory without waiting for a pending cache write. |

## Kernels

| Switch | Values | Default | Effect |
|---|---|---|---|
| `HY4_KERNEL_SELECT` | `measured`, `compiled` | `measured` | Time the alternative kernels on this GPU, or use the compiled-in choice. |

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
