#pragma once
#include <metal_stdlib>
using namespace metal;
using Hy4Act = float;
using Hy4Act4 = float4;

// The reference computes the smaller sigmoid branch before subtracting it
// for positive inputs, avoiding exp overflow on large negative logits.
inline float hy4Sigmoid(float x) {
    float y=1.0f/(1.0f+precise::exp(abs(x)));
    return x<0.0f?y:1.0f-y;
}
