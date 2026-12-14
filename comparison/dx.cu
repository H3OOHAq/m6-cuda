#include <curanddx.hpp>
#include "shared.cuh"
#include "approx.cuh"
using RNG=decltype(curanddx::Generator<curanddx::philox4_32>()+curanddx::PhiloxRounds<10>()+curanddx::SM<890>()+curanddx::Thread());
template<Alg K> __device__ __forceinline__ double quant(W w,const Mixed* ptr){
    if constexpr(K==LUU5){
        double u=__ull2double_rn((w<<1)|1ULL)*0x1p-65;
        double a=b5(u);
        return __longlong_as_double((__double_as_longlong(a)&0x7fffffffffffffffULL)|(w&0x8000000000000000ULL));
    } else return dq::sample<6,true>(w,ptr);
}
// Convert one 32-bit draw to a sign plus half-grid midpoint on the M6 grid.
// Midpoint differs by 2^(-65) before local-coordinate truncation.
__device__ __forceinline__ W lift(unsigned x){return (W(x)<<32)|0x80000000ULL;}
template<Alg K, Test M> __global__ void kernel(unsigned seed,const Mixed* ptr,int reps,Result* h,double2* buf){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    RNG r(seed,i,0);
    curanddx::normal<double,curanddx::icdf> icdf(0.,1.);
    curanddx::normal<double,curanddx::box_muller> bm(0.,1.);
    double a=M==SDE?-1.:0.,b=a;
    int f=0,g=0;
    #pragma unroll 1
    for(int j=0;j<reps;j+=2){
        double4 z;
        if constexpr(K==ICDF)z=icdf.generate4(r);
        else if constexpr(K==BM)z=bm.generate4(r);
        else if constexpr(K==M6_32){
            auto c=r.generate4();
            z={quant<K>(lift(c.x),ptr),quant<K>(lift(c.y),ptr),quant<K>(lift(c.z),ptr),quant<K>(lift(c.w),ptr)};
        }else{
            auto c=r.generate4(), d=r.generate4();
            z={quant<K>(W(c.x)<<32|c.y,ptr),quant<K>(W(c.z)<<32|c.w,ptr),quant<K>(W(d.x)<<32|d.y,ptr),quant<K>(W(d.z)<<32|d.w,ptr)};
        }
        #pragma unroll
        for(int k=0;k<2;k++){
            double x=k?z.z:z.x,y=k?z.w:z.y;
            if constexpr(M==ACC){a+=x;b+=y;}
            if constexpr(M==STORE)buf[(j+k)*N+i]=make_double2(x,y);
            if constexpr(M==SDE){
                a=fma(a*fma(-a,a,1.),.002,fma(.02,x,a));
                b=fma(b*fma(-b,b,1.),.002,fma(.02,y,b));
                if(!f&&a>=1.)f=j+k+1;
                if(!g&&b>=1.)g=j+k+1;
            }
        }
    }
    if constexpr(M!=STORE)h[i]={a,b,f,g};
}
