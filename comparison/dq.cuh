#pragma once
#ifndef __CUDACC_RTC__
#include <cuda_runtime.h>
#include <cstdint>
#endif
// One signed 64-bit draw (passed as unsigned bits). M bits locate the
// subinterval. Each table entry has four low-order FP64 coefficients.
// Mixed mode uses FP32 only for the polynomial multiplying t^4.
namespace dq {
template<bool Mixed> struct alignas(16) Entry {
    double2 a,b;
    double2 c,d;
};
template<> struct alignas(16) Entry<true> {
    double2 a,b;
    float4 hi;
};
template<int M,bool Mixed>
__device__ __forceinline__ double sample(unsigned long long word, const Entry<Mixed>* __restrict__ table) {
    const unsigned long long odd=(word<<1)|1ULL;
    const int e=__clzll(odd);
    const unsigned long long norm=odd<<e;
    const unsigned bin=unsigned(norm>>(63-M))&((1u<<M)-1);
    const Entry<Mixed> c=table[(e<<M)|bin];
    const unsigned long long local=(norm<<(1+M))>>12;
    const double t=__longlong_as_double(0x3ff0000000000000ULL|local)-1.5;
    double h;
    if constexpr(Mixed){
        float f=float(t);
        h=fmaf(f,fmaf(f,fmaf(f,c.hi.w,c.hi.z),c.hi.y),c.hi.x);
    }else{
        h=fma(t,fma(t,fma(t,c.d.y,c.d.x),c.c.y),c.c.x);
    }
    double y=fma(t,fma(t,fma(t,fma(t,h,c.b.y),c.b.x),c.a.y),c.a.x);
    return __longlong_as_double((__double_as_longlong(y)&0x7fffffffffffffffULL)|(word&0x8000000000000000ULL));
}
}
namespace dq {
template<int M>
__device__ __forceinline__ float sample32(unsigned word,const float4* __restrict__ table){
    unsigned odd=(word<<1)|1u;
    unsigned e=__clz(odd), norm=odd<<e;
    unsigned bin=(norm>>(31-M))&((1u<<M)-1);
    float4 c=table[(e<<M)|bin];
    float t=__uint_as_float(0x3f800000u|((norm<<(M+1))>>9))-1.5f;
    float y=fmaf(t,fmaf(t,fmaf(t,c.w,c.z),c.y),c.x);
    return __uint_as_float((__float_as_uint(y)&0x7fffffffu)|(word&0x80000000u));
}
}
