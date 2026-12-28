#pragma once
#include <metal_stdlib>
using namespace metal;
// A routed expert in its layer's descriptor table (format/ExpertRecords.cpp), 32 bytes: K hidden outputs, their matrices' items from item0 on.
struct ED { uint reserved; uint K; uint sc; uint item0; uint reserved1; uint r0; uint r1; uint r2; };
// Its scales: of the inputs [width], the gate's and the up's outputs [K] each, the down product's inputs [K] and outputs [width].
static inline const device half* scales_of(const device ulong* addresses, ED d, uint expert) {
  // r0 is the record's original offset in words. The address table names
  // cache slots directly, even when they lie in separate allocations.
  return (const device half*)addresses[expert] + (d.sc - 2u * d.r0);
}
