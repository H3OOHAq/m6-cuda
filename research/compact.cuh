#pragma once
#include "dq.cuh"
namespace dq {
// G6: only the first 4 coefficients stored. Inverse-normal derivative
// polynomials reconstruct the high-order correction in FP32 for each sample.
struct alignas(16) Compact { double2 a,b; };
__device__ __forceinline__ double g6(unsigned long long word,const Compact* __restrict__ table){
    const unsigned long long odd=(word<<1)|1ULL;
    int e=__clzll(odd);
    unsigned long long norm=odd<<e;
    unsigned bin=unsigned(norm>>57)&63u;
    Compact c=table[(e<<6)|bin];
    double t=__longlong_as_double(0x3ff0000000000000ULL|((norm<<7)>>12))-1.5;
    float z=float(c.a.x),d=float(c.a.y),s=z*z, u=float(t)*d;
    float p4=z*fmaf(s,6.f/24,7.f/24);
    float p5=fmaf(s,fmaf(s,24.f/120,46.f/120),7.f/120);
    float p6=z*fmaf(s,fmaf(s,120.f/720,326.f/720),127.f/720);
    float p7=fmaf(s,fmaf(s,fmaf(s,720.f/5040,2556.f/5040),1740.f/5040),127.f/5040);
    float dd=d*d;
    float h=(dd*dd)*fmaf(u,fmaf(u,fmaf(u,p7,p6),p5),p4);
    double y=fma(t,fma(t,fma(t,fma(t,double(h),c.b.y),c.b.x),c.a.y),c.a.x);
    return __longlong_as_double((__double_as_longlong(y)&0x7fffffffffffffffULL)|(word&0x8000000000000000ULL));
}
}
