#pragma once
#include "m6p5b.cuh"
#include "reference/table.cuh"
#include "../research/common.h"
#include <random>
using U64=m6p5b::U64;
constexpr int B=192, T=256, N=B*T;
enum Task{SUM,STORE,SDE};
struct End{double a,b;int f,g;};
struct Args {
    const m6opt::IntRow *table;
    double2 *buf;
    End *out;
    unsigned seed;
    int n;
};

// With finite states, the signed high word suffices for the +1 threshold.
__device__ __forceinline__ bool hit(double x){
#ifdef FAST_HIT
    return __double2hiint(x)>=0x3ff00000;
#else
    return x>=1.;
#endif
}
template<Task M>struct Paths{
    double a=M==SDE?-1.:0.,b=a;int f=0,g=0;
    __device__ __forceinline__ void use(int i,int j,double x,double y,double2* buf){
        if constexpr(M==STORE)buf[j*N+i]=make_double2(x,y);
        if constexpr(M==SUM){
#ifdef STRICT
            a=__dadd_rn(a,x);b=__dadd_rn(b,y);
#else
            a+=x;b+=y;
#endif
        }
        if constexpr(M==SDE){
            a=fma(a*fma(-a,a,1.),.002,fma(.02,x,a));
            b=fma(b*fma(-b,b,1.),.002,fma(.02,y,b));
            if(!f&&hit(a))f=j+1;
            if(!g&&hit(b))g=j+1;
        }
    }
};

template<Task M> __global__ void m6(Args p){
    int i=blockIdx.x*T+threadIdx.x;
    Xoshiro128PP r;r.init(i,p.seed);
    Paths<M> s;
    #pragma unroll 2
    for(int j=0;j<p.n;j++){
        double a=m6opt::m6i(r.next_u64(),p.table),b=m6opt::m6i(r.next_u64(),p.table);
        s.use(i,j,a,b,p.buf);
    }
    if constexpr(M!=STORE)p.out[i]={s.a,s.b,s.f,s.g};
}

// Algebraically combine two successive Xoshiro128++ updates.
__device__ __forceinline__ U64 next2(Xoshiro128PP& r){
    unsigned a=r.s0,b=r.s1,c=r.s2,d=r.s3;
    unsigned u=Xoshiro128PP::rotl(a+d,7)+a;
    unsigned e=a^c,g=b^d,h=a^g,f=Xoshiro128PP::rotl(g,11);
    unsigned v=Xoshiro128PP::rotl(h+f,7)+h;
    unsigned l=b^e^f;
    r.s0=h^l;r.s1=b^(b<<9)^h;r.s2=e^h^(e<<9);r.s3=Xoshiro128PP::rotl(l,11);
    return U64(v)<<32|u;
}
template<Task M> __global__ void p5b(Args p,const m6p5b::Row* tab){
    int i=blockIdx.x*T+threadIdx.x;
    Xoshiro128PP r;r.init(i,p.seed);
    Paths<M> s;
    #pragma unroll 2
    for(int j=0;j<p.n;j++){
        U64 u=next2(r),v=next2(r);
        double x=m6p5b::normal<M==SDE>(u,tab);
        double y=m6p5b::normal<M==SDE>(v,tab);
        s.use(i,j,x,y,p.buf);
    }
    if constexpr(M!=STORE)p.out[i]={s.a,s.b,s.f,s.g};
}
template<class V> V* alloc(size_t n){
    V* p;CUDA_CHECK(cudaMalloc(&p,n*sizeof(V)));return p;
}
