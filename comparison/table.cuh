#pragma once
// Our equal-resolution CUDA adaptation of the exponent-bit addressing and
// piecewise interpolation ideas. It is not any paper's original benchmark.
template<bool MixedMode> __device__ __forceinline__ double lookup_fp(W w,const void* ptr){
    double u=__ull2double_rn((w<<1)|1ULL)*0x1p-65;
    W bits=__double_as_longlong(u);
    unsigned e=1021-unsigned(bits>>52);
    unsigned b=unsigned(bits>>46)&63;
    unsigned idx=((e<<6)|b)&4095;
    auto row=((const dq::Entry<MixedMode>*)ptr)[idx];
    double t=__longlong_as_double(0x3ff0000000000000ULL|((bits<<6)&0x000fffffffffffffULL))-1.5;
    double v;
    if constexpr(MixedMode){
        float x=float(t);float4 c=row.hi;
        v=fmaf(x,fmaf(x,fmaf(x,c.w,c.z),c.y),c.x);
    }else{
        v=fma(t,fma(t,fma(t,row.d.y,row.d.x),row.c.y),row.c.x);
    }
    double y=fma(t,fma(t,fma(t,fma(t,v,row.b.y),row.b.x),row.a.y),row.a.x);
    if(u==.5)y=0;
    return __longlong_as_double((__double_as_longlong(y)&0x7fffffffffffffffULL)|(w&0x8000000000000000ULL));
}
