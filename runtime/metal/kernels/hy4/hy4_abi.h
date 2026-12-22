#pragma once

// Hy4-flash's own kernels (kernels/hy4/hy4_core.metal), which build into build/hy4.metallib, a library the
// engine opens only for the Hy4 family (MetalBackend: pipelines named hy4_*). The parameter structs here are
// shared by the host code (model/Hy4FlashTarget.cpp) and the kernels.
//
// Weight layouts (one tensor of [outputs][inputs], row-major as its checkpoint stores it):
//   Q8O   the package's uniform 8-bit codec: codes u8 [outputs][inputs], then one fp32 scale per output row
//         (the stored f16 widened): W[o][i] = scale[o] * (2 code - 255), exact.
//   FP8B  e4m3 [outputs][inputs], then fp32 block scales [ceil(outputs/128)][ceil(inputs/128)] (the stored
//         bf16 widened): W[o][i] = e4m3 * scale[o / 128][i / 128], exact.
//   BF16  bf16 [outputs][inputs] as stored; products in fp32.
// Every projection's inputs are a multiple of 128.
#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif
#include "metal/abi/ExecutionGeometry.h"

#define HY4_STREAMS 4u
#define HY4_HIDDEN 3072u
#define HY4_LATENT 512u
#define HY4_ROPE_DIMS 64u
#define HY4_NOPE_DIMS 192u
#define HY4_VALUE_DIMS 256u
#define HY4_QUERY_HEAD 256u     // 192 nope + 64 rope
#define HY4_KV_B_ROWS 448u      // per head: 192 key rows, then 256 value rows of kv_b_proj
// Hard bounds the attention kernels check their inputs against, so bad parameters end quickly: rows a command
// holds, lanes, a row's history (the model's native context and some).
#define HY4_MAX_COMMAND_ROWS 4096u
#define HY4_MAX_LANES SPLASH_MAXIMUM_BATCH_WIDTH  // the build's lane width
#define HY4_MAX_HISTORY 1048576u
#define HY4_Q_LATENT 576u      // a (row, head)'s absorbed query: latent 512 then its roped 64, fp32
#define HY4_KV_SLOT 288u        // a token's latent 512 + rope key 64 split over a K and a V slot of 288
#define HY4_EXPERTS 512u
#define HY4_TOP_K 16u
#define HY4_TOKEN_HISTORY_HEADS 16u
#define HY4_TOKEN_HISTORY_DIM 96u

#define HY4_WEIGHT_Q8O 0u
#define HY4_WEIGHT_FP8B 1u
#define HY4_WEIGHT_BF16 2u

// y[t][y_column + o] = sum_i W[o][i] x[t][i] for t < rows, o < outputs; rows x_stride and y_stride apart.
// With accumulate, the product is added to y's value. With bias (a bf16 [outputs] after the weights' buffer,
// bound separately), the bias is added.
struct Hy4LinearParams {
  uint32_t rows;
  uint32_t outputs;
  uint32_t inputs;
  uint32_t x_stride;
  uint32_t y_stride;
  uint32_t y_column;
  uint32_t scale_offset;  // bytes from the weights' start to their scales (Q8O, FP8B)
  uint32_t has_bias;
};

// y[t][c] = x[t][c] * rsqrt(mean(x[t][0..width)^2) + eps) * (weight ? weight[c] : 1), fp32 math.
struct Hy4NormParams {
  uint32_t rows;
  uint32_t width;
  uint32_t x_stride;
  uint32_t y_stride;
  float eps;
  uint32_t has_weight;
  uint32_t groups;        // groups of `width` per row, each normed on its own (TokenHistory's per-head norms)
  uint32_t weight_stride; // values between consecutive groups' weights (0: one weight for every group)
};

struct Hy4ResidualParams {
  float eps;
  uint32_t add_shared;
};

struct Hy4KeyParams {
  uint32_t heads;
  float eps;
};

// Hyper-connection pre-mix of rows of HY4_STREAMS streams (bf16 [rows][4][3072]):
//   mixes = fn @ flat * rsqrt(mean(flat^2) + norm_eps), pre = sigmoid(mixes[:4] * scale[0] + base[:4]) + hc_eps,
//   post = post_magnitude * sigmoid(mixes[4:] * scale[1] + base[4:]) + hc_eps (with mixes == 8),
//   x = sum_i pre_i h_i (bf16).
struct Hy4HyperParams {
  uint32_t rows;
  uint32_t mixes;         // 8: a sublayer's pre and post; 4: the head's collapse
  float norm_eps;
  float hc_eps;
  float post_magnitude;
  uint32_t pad0, pad1, pad2;
};

// h[t][i][c] = bf16(post[t][i] * f[t][c] + h[t][i][c]).
struct Hy4HyperPostParams {
  uint32_t rows;
  uint32_t pad0, pad1, pad2;
};

// Interleaved RoPE (pairs (2p, 2p+1)) on dims [offset, offset + 64) of each of `heads` heads of each row:
// angle = position * theta^(-2p/64), position = positions[t].
// The change of basis of a packing layer's K/V rows, queries and outputs (kv_pack.metal): `vectors` a row at strides of
// elements, the latent part and, with rope, the rope part.
struct Hy4BasisParams {
  uint32_t vectors;
  uint32_t latent_stride;
  uint32_t rope_stride;
  uint32_t rope;
  uint32_t inverse;
  uint32_t pad0, pad1, pad2;
};
// Coding Full pages' K/V into packed Slim pages: moves = pairs of page entries (from, to); the layers no window bounds
// are the first `regions` regions of an extent, region_bytes each in a Full one.
struct Hy4PackParams {
  uint32_t extent_pages;
  uint32_t region_bytes;
  uint32_t regions;
  uint32_t pad0;
};

// Unpacking a prompt chunk's packed pages into a scratch of INT8 pages, one layer at a time (hy4_kv_unpack): the last
// `capacity` of `pages` pages of a request get a scratch page at `address` (extents of one layer of a Full extent), the
// others keep their entries.
struct Hy4UnpackParams {
  uint64_t address;
  uint32_t extent_pages;
  uint32_t layer_offset;
  uint32_t pages;
  uint32_t capacity;
};
// Gathering the packed groups of HY4_INDEX_GROUP tokens a decode pass (or a draft block) reads, one layer at a time:
// hy4_kv_need lists each lane's distinct groups and where each row finds them, hy4_kv_gather decodes a listed group
// once. A lane has `capacity` groups of the scratch; a group past it stays with its page.
#define HY4_GATHER_ROWS 64u
#define HY4_GATHER_HISTORY 262144u
#define HY4_GATHER_TOKENS 65536u  // of the scratch: 576 bytes of int8 K/V a token, then two float scales a token
struct Hy4KvGatherParams {
  uint32_t rows;
  uint32_t lanes;
  uint32_t top;           // as Hy4AttendParams::top
  uint32_t extent_pages;
  uint32_t layer_offset;
  uint32_t capacity;
  uint32_t pad0, pad1;
};

struct Hy4RopeParams {
  uint32_t rows;
  uint32_t heads;
  uint32_t row_stride;
  uint32_t head_stride;
  uint32_t offset;
  float theta;
  uint32_t pad0, pad1;
};

// A row of a step, as its attention sees it (host-written; model/Hy4FlashTarget.cpp): its RoPE position, the
// KV slot it stores at, the keys it sees: slots [lo, history) (lo = position - window + 1 with a window, else 0)
// and, of its decode block from slot block_slot, the rows of `ancestors` (bit j: block row j; 0 for a prompt
// row, whose history ends past itself). A decode block's row j stores at block_slot + j, at position
// block_slot + its depth (abi/VerifyTree.h); a prompt row stores at its position.
struct Hy4RowInfo {
  uint32_t position;
  uint32_t slot;
  uint32_t history;
  uint32_t block_slot;
  uint32_t ancestors;
  uint32_t lane;          // the row's sequence (lane) of the step: lane-batched kernels pick its tables by it (HY4_LANE_BATCH)
  uint32_t pad1, pad2;
};

// A sequence's rows (lane `lane` of the lane rows, abi/VerifyTree.h SplashLaneRows) of latent (normed, bf16
// [rows][latent_stride], first 512) and roped key (bf16 [rows][rope_stride], 64 values) into their KV pages
// at their slots (Hy4RowInfo), through the sequence's page table (abi/KvExtent.h).
// The commit of each lane's accepted path's KV after a verify step (hy4_kv_path_commit): every layer's
// placement (SplashKvLayer offset; all with extent_pages), the layers, and each lane's committed tokens.
#define HY4_MAX_KV_LAYERS 48
struct Hy4KvPathCommitParams {
  uint32_t extent_pages;
  uint32_t layers;
  uint32_t committed_tokens[8];
  uint32_t layer_offsets[HY4_MAX_KV_LAYERS];
};

// Lane-batched (hy4_kv_int8_lanes, HY4_LANE_BATCH): one dispatch for every lane of a decode step; `rows` packed rows,
// each through the page table of its Hy4RowInfo lane (8 bound, Splash's lane bindings); `lane` unused.
struct Hy4KvWriteParams {
  uint32_t lane;
  uint32_t latent_stride;
  uint32_t rope_stride;
  uint32_t extent_pages;
  uint32_t layer_offset;
  uint32_t pad0;
  uint32_t rows;          // lane-batched kernels: the step's packed rows (0 otherwise)
  uint32_t pad2;
};

// The absorbed queries: q_lat[t][h][j] = sum_{d<192} W_UK[h][d][j] q[t][h * 256 + d] (W_UK = kv_b rows
// h * 448 + d, Q8O), fp32 [rows][heads][512].
struct Hy4AbsorbParams {
  uint32_t rows;
  uint32_t heads;
  uint32_t q_stride;
  uint32_t scale_offset;
};

// Latent attention of a sequence's rows (lane `lane` of the lane rows), head h: the keys of its Hy4RowInfo
// through the sequence's page table; score = (q_lat . c_s + q_rot . kr_s) * scale; softmax with the head's sink
// logit; o_lat[t][h] = sum_s p_s c_s (fp32 [rows][heads][512]).
// With top (a DSA layer past HY4_INDEX_GROUP x top keys), a row whose group (position / HY4_INDEX_GROUP)
// is past top attends the tokens of its selected groups (selected[row][HY4_INDEX_LIST]: top groups, then its
// own, hy4_index_select) that its history holds, and its block's ancestors; every other row attends as without.
struct Hy4AttendParams {
  uint32_t lane;
  uint32_t heads;
  uint32_t q_stride;      // the roped queries' row stride (q_rot of head h at h * 256 + 192)
  uint32_t window;        // keys a row sees including itself, 0: every earlier key
  uint32_t extent_pages;
  uint32_t layer_offset;
  float scale;
  uint32_t top;           // 0: no selection
  uint32_t splits;        // hy4_mla_attend_tc: key splits a row (0 or 1: none)
  uint32_t draft_begin;   // first retained committed key, zero for every target pass
  uint32_t rows;          // lane-batched kernels (*_lanes, HY4_LANE_BATCH): the step's packed rows, each row's lane from
                          // its Hy4RowInfo and its page table of the 8 bound; `lane` unused (0 otherwise)
  uint32_t pad2;
};

// A decode step's attention splits combined (hy4_mla_merge): rows, heads, splits a row.
struct Hy4MergeParams {
  uint32_t rows;
  uint32_t heads;
  uint32_t splits;
  uint32_t pad0;
};

// The heads' outputs: o[t][h * 256 + v] = (sum_j W_UV[h][v][j] o_lat[t][h][j]) * sigmoid(gate[t][h * 256 + v])
// (W_UV = kv_b rows h * 448 + 192 + v, Q8O), bf16.
struct Hy4ExpandParams {
  uint32_t rows;
  uint32_t heads;
  uint32_t gate_stride;
  uint32_t scale_offset;
};

// Router: s = sigmoid(logits), top_k of s + bias, w = s / sum(s over the top) * scale.
struct Hy4RouteParams {
  uint32_t rows;
  uint32_t experts;
  uint32_t top_k;
  float scale;
};

// Lossy (decode widths only, HY4_EXPERT_BIAS > 0): as Hy4RouteParams, but the top_k is taken of
// s + bias - penalty * [expert not resident in the expert store]; w uses the unbiased s. The exact top_k
// (no penalty) is written as well, for the changed-pick counters.
struct Hy4RouteBiasParams {
  uint32_t rows;
  uint32_t experts;
  uint32_t top_k;
  float scale;
  float penalty;
};

// act[t][c] = silu(g) * u with g = x[t][c], u = x[t][width + c] (clamped to max `clamp` and +-clamp when
// clamp > 0), bf16.
struct Hy4SwigluParams {
  uint32_t rows;
  uint32_t width;
  uint32_t x_stride;
  float clamp;
};

// y[t][c] = a[t][c] + b[t][c], bf16 (fp32 math); width multiple of 4.
// The expert store's slot copies (model/ExpertStore.cpp, StreamedBlocks::slotCopy): per job three ulongs in
// `sources`, its staged bytes' offset in the staging, its slot's address and its bytes (whole 16-byte words).
struct Hy4SlotCopyParams {
  uint32_t jobs_bound;
  uint32_t pad0, pad1, pad2;
};

struct Hy4AddParams {
  uint32_t rows;
  uint32_t width;
  uint32_t pad0, pad1;
};

// TokenHistory update of the 4 streams of each row (bf16 [rows][4][3072]) from its keys k_i (normed, bf16
// [rows][4][3072]), its queries q_i (normed streams, same) and its value v (bf16 [rows][3072], normed and
// gamma-scaled): g = k_i . q_i / sqrt(3072); gate = sigmoid(sign(g) sqrt(max(|g|, 1e-6)));
// h_i += gate v + per_hc_scale_i v; rows whose mask is 0 are left as they are.
struct Hy4TokenHistoryParams {
  uint32_t rows;
  uint32_t pad0, pad1, pad2;
};

// Copies rows: y[t][c] = x[t][c] (bf16) for every one of `copies` destinations (the embedding into the 4
// streams).
struct Hy4BroadcastParams {
  uint32_t rows;
  uint32_t width;
  uint32_t copies;
  uint32_t pad0;
};

// The embedding: y[t][c] = scale[token] * (2 code[token][c] - 255) into each of `copies` rows of width
// values (a row's streams).
struct Hy4EmbedParams {
  uint32_t rows;
  uint32_t width;
  uint32_t vocabulary;
  uint32_t scale_offset;
  uint32_t copies;
  uint32_t pad0, pad1, pad2;
};

// Grouped rows: y[r][c] = x[source[r]][c], width values a row.
struct Hy4GatherParams {
  uint32_t rows;
  uint32_t width;
  uint32_t pad0, pad1;
};

// A prompt command's expert batch's combine (hy4_combine_batch): rows, routes a row, width, the batch.
struct Hy4CombineBatchParams {
  uint32_t rows;
  uint32_t top_k;
  uint32_t width;
  uint32_t batch;
};

// ------------------------------------------------------------------------------------------- compressed indexer
// A DSA layer's compressed indexer (HF HYV4FlashCompressedIndexer, kernels/hy4/hy4_index.metal). A token's key is
// token_key_norm(token_key_projection(h)) (bf16 [HY4_INDEX_DIM]); a group of HY4_INDEX_GROUP tokens (slots
// 4g..4g+3) pools its tokens' keys in fp32 (values W_v k, gates W_g k + ape[slot], softmax over the slots), then
// key_norm, rounded to bf16 and rotated at its first token's position on its trailing 64 dims: its key in the
// KV pages' index plane (kv::Layout::indexedLayers), which the group's last token writes. A row at position p
// (group p / 4) past HY4_INDEX_TOP groups scores the complete groups before its own, sum over the 16 heads of
// w_h relu(q_h . k_g) (q the roped query_projection of the attention's normed q_a rows, w the head weights
// times heads^-0.5 dim^-0.5), and attends the top HY4_INDEX_TOP and its own group.
#define HY4_INDEX_DIM 128u
#define HY4_INDEX_GROUP 4u
#define HY4_INDEX_HEADS 16u
#define HY4_INDEX_TOP 511u
#define HY4_INDEX_LIST 512u     // a row's selected groups: the top ones ascending, then its own
#define HY4_INDEX_TILE_GROUPS 16u // groups per matrix score tile in prefill
#define HY4_INDEX_SCORE_ROWS 8u // the rows a score scratch holds
// The pooling weights of every DSA layer, one block each (fp32): W_v [128][128], W_g [128][128], ape [4][128],
// key_norm [128].
#define HY4_INDEX_POOL_FLOATS (2u * HY4_INDEX_DIM * HY4_INDEX_DIM + HY4_INDEX_GROUP * HY4_INDEX_DIM + HY4_INDEX_DIM)

// The groups a prompt sequence's rows complete in a tile: `groups` groups from first_group, its tokens from
// first_position on its rows' keys (key_row + position - first_position of the chunk's keys), the earlier ones its
// pending keys'.
struct Hy4IndexPoolParams {
  uint32_t first_group;
  uint32_t groups;
  uint32_t first_position;
  uint32_t key_row;
  uint32_t index_offset;  // the layer's index in each index entry's plane, bytes
  float eps;
  uint32_t pad0, pad1;
};

// A prompt sequence's pending keys after its rows: positions [last group's first, end) from its rows' keys (at
// or past first_position) or its pending keys before them.
struct Hy4IndexPendingParams {
  uint32_t first_position;
  uint32_t end;
  uint32_t key_row;
  uint32_t pad0;
};

// Scores of a batch of a lane's rows (lanes[lane], from its row row0): HY4_INDEX_SCORE_ROWS rows, scores
// score_stride apart; a row's group's complete groups its history holds (history / 4) from the index, others 0.
// Each score is an order key (31 bits).
struct Hy4IndexScoreParams {
  uint32_t lane;
  uint32_t row0;
  uint32_t score_stride;
  uint32_t index_offset;
  uint32_t top;
  float scale;
  uint32_t pad0, pad1;
};

// Lane-batched indexer (HY4_LANE_BATCH, hy4_index_pool_lanes / hy4_index_pending_lanes): `items` (lane, ...) uint4
// entries a dispatch, the layer's index offset, eps, and the bf16 values between a lane's pending-key copies.
struct Hy4LaneIndexParams {
  uint32_t items;
  uint32_t index_offset;
  float eps;
  uint32_t out_stride;
};

// The selection of the same batch's rows into selected[row][HY4_INDEX_LIST] (row of the tile).
struct Hy4IndexSelectParams {
  uint32_t lane;
  uint32_t row0;
  uint32_t score_stride;
  uint32_t top;
};

// A decode lane's commit after its verify (hy4_index_commit): its accepted path's rows (paths[lane], a bit per
// row of its block) in order of depth, at its history plus their depth, into its pending keys and, a row that
// ends a group, the group's key into the index; keys of DSA layer l of row r at (l * key_rows + r).
struct Hy4IndexCommitParams {
  uint32_t lane;
  uint32_t key_rows;
  uint32_t index_layer_bytes;
  float eps;
};

