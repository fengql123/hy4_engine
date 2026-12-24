# Mechanisms in the Hy4 engine

See [the weight layout](weights.md) for the formats, sizes and decoding rules. The origin column separates what comes from Splash from what was added here. See [the source inventory](../ATTRIBUTION.md) for per-file attribution.

| Mechanism | Origin | Operation in this build |
|---|---|---|
| HTTP and request lifetime | Splash | The server bounds request bodies and preparation, queues generations, streams results and cancels requests on disconnect. A native process restart can recover service. |
| Device and budget selection | Splash | Device capabilities and the memory governor determine operating limits. The engine supports up to eight concurrent requests. |
| Scheduler | Splash | The native loop admits prompt chunks and decode lanes, giving short foreground requests a share of execution. |
| KV pages and SSD slots | Splash | Prefixes share pages by ancestry and token identity. Checkpoints and pages can leave memory and return from disk. Persistence uses a namespace tied to the manifest and cache layout. |
| Remote prefix cache | Ours | Behind the SSD, the remote tier ranks sessions and compares fetch time with prompt recomputation. Demand fetches take precedence over speculative transfers. The sidecar batches staged uploads and returns downloaded objects over a Unix socket. |
| Harness hints | Ours | Session and subagent headers identify branches. Hooks signal when a session is away or may resume. A returning branch can trigger a fetch before a tool finishes. Expert history aliases stay separate from prompt identity. |
| Load rounds and the next router | Splash | A layer pins its required experts and loads each missing record once. The next router predicts reads while the current layer waits. During prompt processing the GPU can run resident experts while missing records load into their slots. |
| Expert reads | Ours | SSD reads go straight into cache slots. The store ranks predictions by their routing weights. For prompts it waits for a second pick before reading a predicted expert. In a reply an eighth of the readers read ahead, so that the others stay free for what the running layer misses. A prediction that no reader has taken when its layer comes gives its slot back. A wide prompt can read all missing experts for a layer. |
| Expert cache and eviction | Ours | Records of different sizes share storage. The cache tracks how often the router picks each expert. Pinned records stay in memory. While idle, the store fills empty slots without evicting other experts. |
| Adaptive draft chooser | Ours | The default for one request and several. It learns how often each request accepts the drafter's tokens at each depth, and what a pass costs for a number of requests, rows and drafts. Each pass it picks the drafts with the most expected tokens per millisecond. It holds no price measured on a particular device. |
| Kernel selection | Ours | When no matching table is available, startup calibration times trunk, router, latent projection and expert kernels at selected row counts on the current GPU. It keeps the compiled choice when timing differences fall within the measured spread. Intermediate row counts use the choice for the nearest smaller measured count if it applies. |
| Window attention in prompts | Ours | In blocks of 64 rows, the sliding-window layers expand each token's keys and values once and attend those directly. That takes fewer multiply-adds than attending the compressed form and expanding every result. Replies and shorter pieces attend the compressed form. |
| 4-bit conversation cache | Ours | New tokens use 8-bit pages. By default, once tokens leave every sliding window, the layers that still need them store them at 4 bits. [HY4_KV_OLD](switches.md#memory-and-ssd) can keep those pages at 8 bits. |
| Hy4 data and inference | Ours | The manifest reader maps packed records. The Hy4 target, kernels and native drafter use the installed files. |

## Remote operation

Set `HY4_REMOTE_SOCKET` and `HY4_REMOTE_STAGING` for the sidecar in `tools/remote_tier` and enable the persistent cache. The sidecar and engine must agree on the directory and socket. Set `HY4_CC_HINTS` for a local session hint listener. Leave the socket unset for local-only storage.
