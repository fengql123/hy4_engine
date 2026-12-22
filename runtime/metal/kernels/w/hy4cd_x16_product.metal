// hy4cd: MSL 4.0
// Integer tensor product for the selectable X16 experiment only.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

kernel void x16_product(device int8_t *a [[buffer(0)]], device int8_t *b [[buffer(1)]],
                        constant int4& p [[buffer(2)]], device float *out [[buffer(3)]],
                        uint2 tg [[threadgroup_position_in_grid]]) {
  const int rows=p.x, n=p.y, k=p.z;
  auto x=tensor<device int8_t,dextents<int32_t,2>,tensor_inline>(a,dextents<int32_t,2>(k,rows),array<int32_t,2>{1,k});
  auto w=tensor<device int8_t,dextents<int32_t,2>,tensor_inline>(b,dextents<int32_t,2>(k,n),array<int32_t,2>{1,k});
  constexpr auto desc=matmul2d_descriptor(64,64,static_cast<int>(dynamic_extent),false,true,false,matmul2d_descriptor::mode::multiply);
  matmul2d<desc,execution_simdgroups<4>> op;
  auto ax=x.template slice<dynamic_extent,64>(0,int(tg.y)*64);
  auto aw=w.template slice<dynamic_extent,64>(0,int(tg.x)*64);
  auto c=op.template get_destination_cooperative_tensor<decltype(ax),decltype(aw),int32_t>();
  op.run(ax,aw,c);
  for(uint16_t i=0;i<c.get_capacity();++i) if(c.is_valid_element(i)) {
    auto rc=c.get_multidimensional_index(i);
    out[(size_t(tg.y)*64+rc[1])*n+tg.x*64+rc[0]]=float(c[i]);
  }
}
