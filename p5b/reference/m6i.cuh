#pragma once
#include <cuda_runtime.h>

// Integer implementation for m6i.dat. Requires CUDA signed high products,
// arithmetic right shifts, and the usual two's-complement CUDA integers.
namespace m6opt {
using U64=unsigned long long;
using S64=long long;
struct alignas(16) IntRow {
    S64 c0,c1,c2;
    int c3;
    unsigned shift;
    int4 hi;
};
static_assert(sizeof(IntRow)==48 && sizeof(int)==4, "M6-I table layout");

namespace detail {
__device__ __forceinline__ U64 address(U64 word,unsigned &index){
    U64 odd=(word<<1)|1ULL;
    unsigned e=__clzll(odd);
    U64 norm=odd<<e;
    index=((e<<6)|(unsigned(norm>>57)&63u))&4095u;
    return norm<<7;
}
// The checked table has z>=1. Convert z*2^-59 to binary64. Normalize, round to nearest even,
// let a carry propagate to the exponent, then apply the independent sign.
__device__ __forceinline__ double encode(S64 z,U64 word){
    U64 a=U64(z);
    unsigned n=__clzll(a);
    U64 sig=a<<(n&63u);
    unsigned inc=((unsigned(sig)&2047u)+1023u+unsigned((sig>>11)&1u))>>11;
    U64 bits=(sig>>11)+inc+(U64(1026u-n)<<52);
    return __longlong_as_double(bits|(word&0x8000000000000000ULL));
}
}

// One full-width uniform word. No rejection, no floating-point arithmetic.
__device__ __forceinline__ double m6i(U64 word,const IntRow* __restrict__ table){
    unsigned idx;
    U64 r=detail::address(word,idx);
    const IntRow c=table[idx];
    S64 t=S64(r^0x8000000000000000ULL);
    int x=int(t>>32);
    int4 a=c.hi;
    // Orders 7..4 at scale 2^(s+5), then orders 3 and 2 at scale 2^s.
    int g=a.x+__mulhi(x,a.y+__mulhi(x,a.z+__mulhi(x,a.w)));
    int k=c.c3+(__mulhi(x,g)>>5);
    // The validated table guarantees a positive c2 stage before the shift.
    S64 d=(c.c2+__mulhi(x,k))<<c.shift;
    S64 slope=c.c1+__mul64hi(t,d);
    S64 z=c.c0+__mul64hi(t,slope);
    return detail::encode(z,word);
}
__device__ __forceinline__ double2 m6i_pair(uint4 r,const IntRow* table){
    return make_double2(m6i((U64(r.x)<<32)|r.y,table),m6i((U64(r.z)<<32)|r.w,table));
}
} // m6opt
