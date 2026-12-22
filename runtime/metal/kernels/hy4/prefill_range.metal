// Parts adapted from Sushi (https://github.com/beamivalice/sushi), MIT License: see THIRD_PARTY_NOTICES.
// Non-NAX Sushi prefill, from hy4_attn.zig simd_range_source. Read
// paired bfloat values directly from the target KV page and write
// [row,head,latent]. Each group computes one row and sixteen heads.
#include <metal_stdlib>
#include "hy4_abi.h"
#include "metal/abi/KvExtent.h"
#include "metal/abi/VerifyTree.h"
#include "metal/kernels/common/kv_extent.h"
#include "metal/kernels/common/lane_bindings.h"
using namespace metal;

// The test backend also compiles the old word-at-a-time kernel and the
// forward row schedule as two independent timing and correctness controls.
#ifndef HY4_RANGE_CONTROL
#define HY4_RANGE_PAGES 1
#define HY4_RANGE_REVERSE 1
#endif

#include <metal_simdgroup_matrix>
inline short2 hy4_simd_coord(ushort lane) {
  const short qid = short(lane / 4u);
  const short fm = (qid & 4) + ((short(lane) / 2) % 4);
  const short fn = (qid & 2) * 2 + (short(lane) % 2) * 2;
  return short2(fn, fm);
}
inline float2 hy4_bf16_u1_f2(uint w) {
  return float2(as_type<float>((w & 0xffffu) << 16u), as_type<float>(w & 0xffff0000u));
}
inline void hy4_simd_mma(thread float2 &d, float2 a, float2 b) {
  metal::simdgroup_float8x8 D, A, B, C;
  A.thread_elements()[0] = a.x;
  A.thread_elements()[1] = a.y;
  B.thread_elements()[0] = b.x;
  B.thread_elements()[1] = b.y;
  C.thread_elements()[0] = d.x;
  C.thread_elements()[1] = d.y;
  simdgroup_multiply_accumulate(D, A, B, C);
  d.x = D.thread_elements()[0];
  d.y = D.thread_elements()[1];
}

using Pages=SplashKvAddressing<1,HY4_KV_SLOT,bfloat>;
inline uint rangeWord(thread const Pages &pages,device const SplashKvPage *table,int t,uint c) {
  if (t<0) return 0;
  auto page=pages.page(table[t/SplashKvPageTokens]);
  uint offset=(t%SplashKvPageTokens)*HY4_KV_SLOT;
  auto ptr=c<HY4_KV_SLOT?page.keys+offset+c:page.values+offset+c-HY4_KV_SLOT;
  return *reinterpret_cast<device const uint *>(ptr);
}

template <bool Q8>
kernel void p1_range_t(device const float *ql [[buffer(0)]],device const Hy4RowInfo *rows [[buffer(1)]],
                     device const SplashKvPage *table [[buffer(2)]],device const float *sink [[buffer(3)]],
                     device float *out [[buffer(4)]],device const SplashLaneRows *lanes [[buffer(5)]],
                     constant Hy4AttendParams &p [[buffer(6)]],uint2 g [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
                     uint tid [[thread_index_in_threadgroup]]) {
constexpr int HB=16,KT=16,L=HY4_LATENT,R=HY4_Q_LATENT-HY4_LATENT,NSG=L/32;
static_assert(NSG==16 && R<=NSG*8,"F4s MLA geometry");
const auto mine=lanes[p.lane];
if (g.y>=mine.rows) return;
#ifdef HY4_RANGE_REVERSE
const int l=mine.first+mine.rows-1-g.y,h0=g.x*HB,H=p.heads;
#else
const int l=mine.first+g.y,h0=g.x*HB,H=p.heads;
#endif
const int window=p.window,row0=0,pos=rows[l].position;
const float scale2=p.scale*1.4426950408889634f;
const device float *qp=ql+HY4_LATENT;
const uint ql_strides[]={HY4_Q_LATENT,HY4_Q_LATENT*p.heads,1};
const uint qp_strides[]={HY4_Q_LATENT,HY4_Q_LATENT*p.heads,1};
const Pages pages(SplashKvLayer{p.extent_pages,p.layer_offset},0);
const SplashKvAddressing<1,HY4_KV_SLOT,int8_t> pages8(SplashKvLayer{p.extent_pages,p.layer_offset},0);
constexpr int RT = HB / 8, KC = KT / 8, DT = 4;
constexpr int KT_PAD = KT + 1, PF_STR = KT + 2;
const bool work = int(sg) < NSG;
const int d0 = int(sg) * 32;
const short2 rc = hy4_simd_coord(lane);
const int fn = int(rc.x), fm = int(rc.y);
threadgroup float sp[NSG * HB * KT_PAD];
threadgroup float pf[HB * PF_STR];
threadgroup float cr[HB], rl[HB];
const int hh = int(tid) >> 4, sub = int(tid) & 15;
const bool soft = int(tid) < HB * KT;
float m = soft ? float(sink[metal::min(h0 + hh, H - 1)]) * 1.4426950408889634f : 0.0f, lsum = 1.0f;
float2 qf[RT][DT];
float2 qr[RT];
const bool has_rope = work && (int(sg) * 8 < R);
{
  const size_t qs0 = size_t(ql_strides[0]), qs1 = size_t(ql_strides[1]), qs2 = size_t(ql_strides[2]);
  const size_t ps0 = size_t(qp_strides[0]), ps1 = size_t(qp_strides[1]), ps2 = size_t(qp_strides[2]);
  #pragma clang loop unroll(full)
  for (int r = 0; r < RT; ++r) {
    const int head0 = h0 + r * 8 + fn, head1 = head0 + 1;
    const size_t qrow0 = size_t(head0 < H ? head0 : 0) * qs0 + size_t(row0 + l) * qs1;
    const size_t qrow1 = size_t(head1 < H ? head1 : 0) * qs0 + size_t(row0 + l) * qs1;
    #pragma clang loop unroll(full)
    for (int d = 0; d < DT; ++d) {
      const int ch = d0 + d * 8 + fm;
      float v0 = 0.0f, v1 = 0.0f;
      if (work) {
        if (head0 < H) v0 = ql[qrow0 + size_t(ch) * qs2];
        if (head1 < H) v1 = ql[qrow1 + size_t(ch) * qs2];
      }
      qf[r][d] = float2(v0, v1);
    }
    float rv0 = 0.0f, rv1 = 0.0f;
    const int rch = int(sg) * 8 + fm;
    if (has_rope && rch < R) {
      const size_t prow0 = size_t(head0 < H ? head0 : 0) * ps0 + size_t(row0 + l) * ps1 + size_t(rch) * ps2;
      const size_t prow1 = size_t(head1 < H ? head1 : 0) * ps0 + size_t(row0 + l) * ps1 + size_t(rch) * ps2;
      if (head0 < H) rv0 = qp[prow0];
      if (head1 < H) rv1 = qp[prow1];
    }
    qr[r] = float2(rv0, rv1);
  }
}
float2 o[RT][DT];
#pragma clang loop unroll(full)
for (int r = 0; r < RT; ++r)
  #pragma clang loop unroll(full)
  for (int d = 0; d < DT; ++d) o[r][d] = float2(0.0f);
const int c0 = window > 0 ? metal::max(0, pos - window + 1) : 0;

const int c1=pos;
const int total = c1 >= c0 ? c1 - c0 + 1 : 0;
#define SSRC(t) ((t) < total ? c0 + (t) : -1)
#define STSRC(jj) SSRC(t0 + (jj))
#define SPRELUDE
#define SPREFETCH
int bb = 0;
SPRELUDE
for (int t0 = 0; t0 < total; t0 += KT, bb ^= 1) {
  uint kf[KC][DT];
  float2 kq[KC][DT];  // INT8 pages: the dequantised pairs (codes times their tensor's scale)
  float2 rq[KC];
  if (work) {
#ifdef HY4_RANGE_PAGES
    // A simdgroup owns 32 consecutive latent columns, wholly in one
    // plane. Resolve the page just once for a 16-key aligned tile.
    static_assert(HY4_KV_SLOT%32==0 && SplashKvPageTokens%KT==0,"KV planes");
    const uint first=c0+t0;
    const uint slot=first%SplashKvPageTokens;
    const auto page=pages.page(table[first/SplashKvPageTokens]);
    const auto page8=pages8.page(table[first/SplashKvPageTokens]);
    uint roped[KC];
    #pragma clang loop unroll(full)
    for (int c=0;c<KC;++c) {
      const uint delta=8*c+fm;
      if (int(delta)+t0<total) {
        const uint row=((slot+delta)%SplashKvPageTokens)*HY4_KV_SLOT;
        if constexpr (Q8) {
          const auto plane=slot+delta<SplashKvPageTokens?page8:
                          pages8.page(table[(first+delta)/SplashKvPageTokens]);
          const uint tok=(slot+delta)%SplashKvPageTokens;
          const float vs=plane.value_scales[tok];
          const float cs=plane.key_scales[tok];
          const auto ptr=(d0<HY4_KV_SLOT?plane.keys:plane.values)+row+(d0%HY4_KV_SLOT)+fn;
          #pragma clang loop unroll(full)
          for (int d=0;d<DT;++d)
            kq[c][d]=float2(*reinterpret_cast<device const char2 *>(ptr+d*8))*cs;
          if (has_rope) {
            const uint off=row+L-HY4_KV_SLOT+sg*8+fn;
            rq[c]=float2(*reinterpret_cast<device const char2 *>(plane.values+off))*vs;
          }
        } else {
        const auto plane=slot+delta<SplashKvPageTokens?page:
                        pages.page(table[(first+delta)/SplashKvPageTokens]);
        const auto ptr=(d0<HY4_KV_SLOT?plane.keys:plane.values)+row+(d0%HY4_KV_SLOT)+fn;
        #pragma clang loop unroll(full)
        for (int d=0;d<DT;++d)
          kf[c][d]=*reinterpret_cast<device const uint *>(ptr+d*8);
        if (has_rope) {
          const uint off=row+L-HY4_KV_SLOT+sg*8+fn;
          roped[c]=*reinterpret_cast<device const uint *>(plane.values+off);
        }
        }
      } else {
        #pragma clang loop unroll(full)
        for (int d=0;d<DT;++d) { kf[c][d]=0; kq[c][d]=0; }
        roped[c]=0; rq[c]=0;
      }
    }
    const uint rw0=has_rope?roped[0]:0, rw1=has_rope?roped[1]:0;
#else
    const int src0 = STSRC(fm);
    const int src1 = STSRC(8 + fm);

    #pragma clang loop unroll(full)
    for (int d=0;d<DT;++d) {
      kf[0][d]=rangeWord(pages,table,src0,d0+fn+8*d);
      kf[1][d]=rangeWord(pages,table,src1,d0+fn+8*d);
    }
    uint rw0=0, rw1=0;
    if (has_rope) {
      const int rcol=int(sg)*8+fn;
      rw0=rangeWord(pages,table,src0,L+rcol);
      rw1=rangeWord(pages,table,src1,L+rcol);
    }
#endif
    float2 s[KC][RT];
    #pragma clang loop unroll(full)
    for (int c = 0; c < KC; ++c)
      #pragma clang loop unroll(full)
      for (int r = 0; r < RT; ++r) s[c][r] = float2(0.0f);
    #pragma clang loop unroll(full)
    for (int d = 0; d < DT; ++d) {
      const float2 kv0 = Q8 ? kq[0][d] : hy4_bf16_u1_f2(kf[0][d]);
      const float2 kv1 = Q8 ? kq[1][d] : hy4_bf16_u1_f2(kf[1][d]);
      hy4_simd_mma(s[0][0], kv0, qf[0][d]);
      hy4_simd_mma(s[0][1], kv0, qf[1][d]);
      hy4_simd_mma(s[1][0], kv1, qf[0][d]);
      hy4_simd_mma(s[1][1], kv1, qf[1][d]);
    }
    if (has_rope) {
      const float2 kv0 = Q8 ? rq[0] : hy4_bf16_u1_f2(rw0);
      const float2 kv1 = Q8 ? rq[1] : hy4_bf16_u1_f2(rw1);
      hy4_simd_mma(s[0][0], kv0, qr[0]);
      hy4_simd_mma(s[0][1], kv0, qr[1]);
      hy4_simd_mma(s[1][0], kv1, qr[0]);
      hy4_simd_mma(s[1][1], kv1, qr[1]);
    }
    #pragma clang loop unroll(full)
    for (int c = 0; c < KC; ++c)
      #pragma clang loop unroll(full)
      for (int r = 0; r < RT; ++r) {
        sp[(int(sg) * HB + r * 8 + fn) * KT_PAD + c * 8 + fm] = s[c][r].x;
        sp[(int(sg) * HB + r * 8 + fn + 1) * KT_PAD + c * 8 + fm] = s[c][r].y;
      }
  }
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  if (soft) {
    float v = -INFINITY;
    if (STSRC(sub) != -1) {
      const threadgroup float* spp = sp + hh * KT_PAD + sub;
      constexpr int SP_STEP = HB * KT_PAD;
      float a;
      if (NSG == 16) {
        const float s0 = (spp[0 * SP_STEP] + spp[1 * SP_STEP]) + (spp[2 * SP_STEP] + spp[3 * SP_STEP]);
        const float s1 = (spp[4 * SP_STEP] + spp[5 * SP_STEP]) + (spp[6 * SP_STEP] + spp[7 * SP_STEP]);
        const float s2 = (spp[8 * SP_STEP] + spp[9 * SP_STEP]) + (spp[10 * SP_STEP] + spp[11 * SP_STEP]);
        const float s3 = (spp[12 * SP_STEP] + spp[13 * SP_STEP]) + (spp[14 * SP_STEP] + spp[15 * SP_STEP]);
        a = (s0 + s1) + (s2 + s3);
      } else {
        a = 0.0f;
        #pragma clang loop unroll(full)
        for (int g = 0; g < NSG; ++g) a += spp[g * SP_STEP];
      }
      v = a * scale2;
    }
    SPREFETCH
    float tmax = v;
    #pragma clang loop unroll(full)
    for (int off = 8; off > 0; off >>= 1) tmax = metal::max(tmax, metal::simd_shuffle_xor(tmax, ushort(off)));
    const float mn = metal::max(m, tmax);
    const float corr = (m > -INFINITY) ? metal::exp2(m - mn) : 0.0f;
    const float p = (v > -INFINITY) ? metal::exp2(v - mn) : 0.0f;
    pf[hh * PF_STR + sub] = p;
    float psum = p;
    #pragma clang loop unroll(full)
    for (int off = 8; off > 0; off >>= 1) psum += metal::simd_shuffle_xor(psum, ushort(off));
    lsum = lsum * corr + psum;
    m = mn;
    if (sub == 0) cr[hh] = corr;
  }
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  if (work) {
    #pragma clang loop unroll(full)
    for (int r = 0; r < RT; ++r) {
      const float c_r = cr[r * 8 + fm];
      #pragma clang loop unroll(full)
      for (int d = 0; d < DT; ++d) o[r][d] *= c_r;
    }
    #pragma clang loop unroll(full)
    for (int c = 0; c < KC; ++c) {
      const int pi0 = fm * PF_STR + c * 8 + fn;
      const int pi1 = (8 + fm) * PF_STR + c * 8 + fn;
      const float2 a0 = float2(pf[pi0], pf[pi0 + 1]);
      const float2 a1 = float2(pf[pi1], pf[pi1 + 1]);
      #pragma clang loop unroll(full)
      for (int d = 0; d < DT; ++d) {
        const float2 kv = Q8 ? kq[c][d] : hy4_bf16_u1_f2(kf[c][d]);
        hy4_simd_mma(o[0][d], a0, kv);
        hy4_simd_mma(o[1][d], a1, kv);
      }
    }
  }
}
if (soft && sub == 0) rl[hh] = (lsum > 0.0f) ? (1.0f / lsum) : 0.0f;
threadgroup_barrier(metal::mem_flags::mem_threadgroup);
if (work) {
  #pragma clang loop unroll(full)
  for (int r = 0; r < RT; ++r) {
    const int head = h0 + r * 8 + fm;
    if (head < H) {
      const float inv = rl[r * 8 + fm];
      device float* dst = out + (size_t(l) * size_t(H) + size_t(head)) * size_t(L) + size_t(d0 + fn);
      #pragma clang loop unroll(full)
      for (int d = 0; d < DT; ++d) {
        dst[d * 8] = o[r][d].x * inv;
        dst[d * 8 + 1] = o[r][d].y * inv;
      }
    }
  }
}
#undef SSRC
#undef STSRC
#undef SPRELUDE
#undef SPREFETCH
}

template [[host_name("p1_range")]] kernel void p1_range_t<false>(device const float *,device const Hy4RowInfo *,
    device const SplashKvPage *,device const float *,device float *,device const SplashLaneRows *,
    constant Hy4AttendParams &,uint2,uint,uint,uint);
template [[host_name("p1_range_q8")]] kernel void p1_range_t<true>(device const float *,device const Hy4RowInfo *,
    device const SplashKvPage *,device const float *,device float *,device const SplashLaneRows *,
    constant Hy4AttendParams &,uint2,uint,uint,uint);
