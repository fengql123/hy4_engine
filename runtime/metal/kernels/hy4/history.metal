// The last step of the token history in a prompt pass, from what the processor's matrix units have prepared (cpu/MatrixUnits.hpp, History): the keys'
// and the value's norms, the streams' scores with their keys, and the gated value added to the streams. As in p1_advance, two rows a group, and the
// streams are read and written once.
#include "activation.h"
#include "hy4_abi.h"

kernel void p1_history(device half *h [[buffer(0)]], device const char *keys [[buffer(1)]], device const half *steps [[buffer(2)]],
                       device const half *values [[buffer(3)]], device const float *weights [[buffer(4)]],   // of the keys' norms times the queries'
                       device const float *scales [[buffer(5)]], device const uint *mask [[buffer(6)]], device const float *gamma [[buffer(7)]],
                       constant Hy4HistoryParams &p [[buffer(8)]], uint g [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint R=2, S=HY4_STREAMS, D=HY4_HIDDEN, nt=1024, groups=nt/32, columns=D/nt, sums=3*S+1;
    threadgroup float partial[R*sums*groups];
    threadgroup float gate[R][S], size[R];
    float z[R][S][columns], value[R][columns];
    bool on[R];
    #pragma clang loop unroll(full)
    for (uint r=0;r<R;++r) {
        const uint row=g*R+r;
        on[r]=row<p.rows && mask[row];
        float a[sums]={};   // of each stream: key times query, key squared, query squared; the value squared
        if (on[r]) {
            #pragma clang loop unroll(full)
            for (uint i=0;i<columns;++i) {
                const uint c=t+i*nt;
                #pragma clang loop unroll(full)
                for (uint s=0;s<S;++s) {
                    const ulong at=ulong(row*S+s)*D+c;
                    const float q=h[at], k=float(keys[at])*float(steps[(s*(D/64)+c/64)*p.capacity+row]);
                    z[r][s][i]=q;
                    a[3*s]=fma(weights[s*D+c]*k,q,a[3*s]); a[3*s+1]=fma(k,k,a[3*s+1]); a[3*s+2]=fma(q,q,a[3*s+2]);
                }
                const float v=values[ulong(row)*D+c];
                value[r][i]=v;
                a[3*S]=fma(v,v,a[3*S]);
            }
        }
        #pragma clang loop unroll(full)
        for (uint k=0;k<sums;++k) {
            const float sum=simd_sum(a[k]);
            if (!lane) partial[(r*sums+k)*groups+sg]=sum;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t<R*(S+1)) {
        const uint r=t/(S+1), s=t%(S+1);
        float a[3]={};
        for (uint k=0;k<(s<S ? 3 : 1);++k) for (uint i=0;i<groups;++i) a[k]+=partial[(r*sums+3*s+k)*groups+i];
        if (s<S) {
            const float score=a[0]*precise::rsqrt(a[1]/float(D)+p.eps)*precise::rsqrt(a[2]/float(D)+p.eps)*precise::rsqrt(float(D));
            gate[r][s]=hy4Sigmoid(sign(score)*precise::sqrt(max(abs(score),1.e-6f)));
        } else size[r]=precise::rsqrt(a[0]/float(D)+p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (uint r=0;r<R;++r) if (on[r])
        #pragma clang loop unroll(full)
        for (uint i=0;i<columns;++i) {
            const uint c=t+i*nt;
            const float v=value[r][i]*size[r]*gamma[c];
            #pragma clang loop unroll(full)
            for (uint s=0;s<S;++s) h[ulong((g*R+r)*S+s)*D+c]=half(fma(gate[r][s]+scales[s*D+c],v,z[r][s][i]));
        }
}
