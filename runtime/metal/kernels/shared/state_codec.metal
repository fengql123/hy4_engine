// Derived from Splash (Apache-2.0): runtime/metal/kernels/shared/state_codec.metal at upstream commit d40c250f. Modified for the Hy4 F4s engine.
#include "metal/abi/StateCodec.h"
using namespace metal;

// A cached state that keeps the running format (ops::StateCodec::addCopy):
// each layer's state bytes as they are, 16 a thread.
kernel void state_copy(device const uchar *from [[buffer(0)]], device uchar *to [[buffer(1)]],
                       constant StateCodecParams &p [[buffer(2)]], uint2 position [[thread_position_in_grid]]) {
  if (position.x >= p.threads_per_layer)
    return;
  const ulong offset = ulong(position.x) * 16;
  *reinterpret_cast<device uint4 *>(to + ulong(position.y) * p.codes_layer_bytes + offset) =
      *reinterpret_cast<device const uint4 *>(from + ulong(position.y) * p.state_layer_bytes + offset);
}
