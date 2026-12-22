// Derived from Splash (Apache-2.0): runtime/metal/abi/ExecutionGeometry.h at upstream commit d40c250f. Modified for the Hy4 F4s engine.
#pragma once

// C/Metal ABI constants shared by host and shader compilation. Compile-time
// static assertions, beside the model's ExecutionLimits (model/Model.hpp)
// and the operators sized by these, check the contracts between them.
#define SPLASH_DRAFT_QUERY_ROWS 8u
#define SPLASH_DRAFT_PROPOSAL_TOKENS 7u
#define SPLASH_TARGET_VERIFY_ROWS 16u
#define SPLASH_MAXIMUM_CONTEXT_TOKENS 1048576u
// The KV slots past the context a decode cycle writes: a lane's block at the
// context's last position stores its rows from there, 15 past it.
#define SPLASH_SPECULATIVE_SCRATCH_TOKENS                                  \
  (SPLASH_TARGET_VERIFY_ROWS - 1u)
#define SPLASH_MAXIMUM_PHYSICAL_KV_TOKENS                                  \
  (SPLASH_MAXIMUM_CONTEXT_TOKENS + SPLASH_SPECULATIVE_SCRATCH_TOKENS)
// the most request lanes is a build option (make HY4_LANES=16; the backend passes the host's value to the
// Metal compiler as HY4_LANES). 8 by default; 8 to 16. Above 8 the lane-batched kernels reach their lanes' buffers
// through an address table only (HY4_LANE_TABLE, hy4/Target.cpp): one bound buffer a lane holds 8.
#ifndef HY4_LANES
#define HY4_LANES 8
#endif
#define SPLASH_MAXIMUM_BATCH_WIDTH ((HY4_LANES) + 0u)
#if HY4_LANES < 8 || HY4_LANES > 16
#error "HY4_LANES must be 8 to 16"
#endif
// The lanes a runtime runs unless its start asks for others: Splash 1.7.0's
// four, whose memory and context a default start keeps. More
// lanes cost each a lane state, its arenas' share and, past four, context
// where memory is short; a start says what they cost (RuntimeResources).
#define SPLASH_DEFAULT_LANES 4u
#define SPLASH_PREFILL_TOKEN_BUDGET 2048u
#define SPLASH_DRAFT_SLIDING_WINDOW 2048u
#define SPLASH_TARGET_KV_BLOCK_TOKENS 32u
// Attention runs a sequence's rows in tiles of this many, each over at most
// SPLASH_ATTENTION_MAXIMUM_SPLITS history splits (ops::PagedAttention).
#define SPLASH_ATTENTION_TILE_ROWS 8u
#define SPLASH_ATTENTION_MAXIMUM_SPLITS 128u
// Draft attention deals the live ring tiles of one (lane, KV head)
// round-robin to this many groups, the last of which also attends the eight
// current rows. Fixed rather than derived from the GPU so the combine order,
// and with it the rounding, is the same on every machine and lane count.
#define SPLASH_DRAFT_ATTENTION_SPLITS 4u
#define SPLASH_TARGET_SAMPLING_SHARDS 16u
// Threads of each group that selects a sampled row over the whole
// vocabulary (decode_sample_vocabulary*); a bracket of at most this many
// tokens is ordered in threadgroup memory, one token per thread.
#define SPLASH_TARGET_VOCABULARY_THREADS 1024u
// Groups that share such a row's draw, each over its own slice of the
// vocabulary, so the eight rows of a lane spread over the GPU's cores.
#define SPLASH_TARGET_VOCABULARY_GROUPS 8u
// The ranges of the vocabulary such a row's draw sums: one per simdgroup of
// the row's groups.
#define SPLASH_TARGET_VOCABULARY_RANGES                                    \
  (SPLASH_TARGET_VOCABULARY_GROUPS * (SPLASH_TARGET_VOCABULARY_THREADS / 32u))
#define SPLASH_DRAFT_SAMPLING_SHARDS 8u
// Candidates the draft selector keeps per proposal position; acceptance and
// the sampled draw read them.
#define SPLASH_DRAFT_CANDIDATES 16u
// The rank of the draft selector's codebooks.
#define SPLASH_DRAFT_SELECTOR_RANK 256u
// The epsilon of every RMS norm the kernels compute, which a target's and a
// draft's configurations must state. Unsuffixed, so the host compares a
// configuration's double with it exactly and the kernels take it as a float.
#define SPLASH_RMS_EPSILON 1e-6
// Plain norms of at most SPLASH_STAGED_NORM_ROWS rows of at most
// SPLASH_STAGED_NORM_WIDTH columns run norm_rms_staged, whose 1024-thread
// groups hold a row in threadgroup memory: the region where it beats norm_rms
// (shared/normalization.metal), which covers every decode norm of a 2048-wide
// model and its short prefill chunks.
#define SPLASH_STAGED_NORM_WIDTH 2048u
#define SPLASH_STAGED_NORM_ROWS 64u
#define SPLASH_STAGED_NORM_THREADS 1024u
