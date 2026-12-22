# Mechanisms in the F4s engine

F4s is the internal name of the published weight file. The origin column separates what comes from Splash from what was added here. See [the source inventory](../ATTRIBUTION.md) for per-file attribution.

| Mechanism | Origin | Operation in this build |
|---|---|---|
| HTTP and request lifetime | Splash | The server bounds request bodies and preparation, queues generations, streams results and cancels requests on disconnect. A native process restart can recover service. |
| Device and budget selection | Splash | Device capabilities and the memory governor determine operating limits. Our calibration and selection rows choose the F4s kernels. |
| Scheduler | Splash | The native loop admits prompt chunks and decode lanes, giving short foreground requests a share of execution. |
| KV pages and SSD slots | Splash | Prefixes share pages by ancestry and token identity. Checkpoints and pages can leave memory and return from disk. Persistence uses a namespace tied to the manifest and cache layout. |
| Remote prefix cache | Ours | Behind the SSD, the remote tier ranks sessions and compares fetch time with prompt recomputation. Demand fetches take precedence over speculative transfers. The sidecar batches staged uploads and returns downloaded objects over a Unix socket. |
| Harness hints | Ours | Session and subagent headers identify branches. Hooks signal when a session is away or may resume. A returning branch can trigger a fetch before a tool finishes. Expert history aliases stay separate from prompt identity. |
| Load rounds and the next router | Splash | A layer pins its required experts and loads each missing record once. The next router predicts reads while the current layer waits. Our store implements these operations for F4s. |
| Read stream and staging | Ours | The read stream queues guessed records across layers. Demand can take over a read. Completed guesses can remain in staging until needed or displaced. |
| Expert cache and eviction | Ours | Different record lengths share storage. The cache tracks recent reuse, ranks eviction candidates by the cost of losing their bytes and protects pinned records. |
| Draft decisions | Splash | The runtime carries the lookup, step cost and verification budget code. These components price candidate verification work. |
| Adaptive draft chooser | Ours | The default for one request and several. It learns two things while it runs: how often each request accepts the drafter's tokens at each depth, and what a pass costs for a number of requests, rows and drafts. Each pass it picks the drafts with the most expected tokens per millisecond. It holds no price measured on a particular device. |
| Kernel selection | Ours | At the first start the engine times its alternative kernels on the running GPU for each number of rows and saves the fastest choices. |
| 4-bit conversation cache | Ours | Tokens that left every sliding window are packed to 4 bits in the layers that still read them. Newer tokens stay at 8 bits. |
| F4s data and inference | Ours | The manifest reader maps packed records. The Hy4 target, kernels and native drafter use the installed files. |

## Remote operation

Set `HY4_REMOTE_SOCKET` and `HY4_REMOTE_STAGING` for the sidecar in `tools/remote_tier` and enable the persistent cache. The sidecar and engine must agree on the directory and socket. Set `HY4_CC_HINTS` for a local session hint listener. Leave the socket unset for local-only storage.
