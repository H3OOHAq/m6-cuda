#include "dq.cuh"
#include "common.h"
#include <curand_kernel.h>
#include <random>
using Ph=curandStatePhilox4_32_10_t;
constexpr int B=192,T=256,N=B*T;
__global__ void init32(Ph*p,unsigned seed){int i=blockIdx.x*blockDim.x+threadIdx.x;curand_init(seed,i,0,p+i);}
template<int K> __global__ void generate(const float4* q,Ph*p,unsigned seed,float2*out){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    float a=0,b=0;Xoshiro128PP rng;Ph ph;
    if constexpr(K>=3)ph=p[i];else rng.init(i,seed);
    #pragma unroll 2
    for(int j=0;j<50000;j++){
        if constexpr(K==3){
            float4 z=curand_normal4(&ph);a+=z.x+z.z;b+=z.y+z.w;
        }else if constexpr(K==4){
            uint4 z=curand4(&ph);a+=dq::sample32<5>(z.x,q)+dq::sample32<5>(z.z,q);b+=dq::sample32<5>(z.y,q)+dq::sample32<5>(z.w,q);
        }else{
            #pragma unroll
            for(int h=0;h<2;h++){
                unsigned x=rng.next_u32(),y=rng.next_u32();
                if constexpr(K==0){
                    float u=fmaxf(__uint_as_float(0x3f800000u|(x&0x7fffff))-1.f,1e-7f);
                    float v=__uint_as_float(0x3f800000u|(y&0x7fffff))-1.f;
                    float r=sqrtf(-1.3862943611198906f*log2f(u)),sn,cs;
                    sincosf(6.28318530718f*v,&sn,&cs);
                    a+=r*sn;b+=r*cs;
                }else if constexpr(K==1){
                    a+=dq::sample32<4>(x,q);b+=dq::sample32<4>(y,q);
                }else{
                    a+=dq::sample32<5>(x,q);b+=dq::sample32<5>(y,q);
                }
            }
        }
    }
    if constexpr(K>=3)p[i]=ph;
    out[i]=make_float2(a,b);
}
float4* load32(int m){
    char name[16];sprintf(name,"f%d.dat",m);FILE*f=fopen(name,"rb");
    size_t n=32<<m;std::vector<float4>a(n);
    if(!f||fread(a.data(),sizeof(float4),n,f)!=n)exit(2);fclose(f);
    float4*p;CUDA_CHECK(cudaMalloc(&p,n*16));CUDA_CHECK(cudaMemcpy(p,a.data(),n*16,cudaMemcpyHostToDevice));return p;
}
int main(){
    Ph*p;float2* out;
    CUDA_CHECK(cudaMalloc(&p,N*sizeof(Ph)));CUDA_CHECK(cudaMalloc(&out,N*8));
    auto f4=load32(4),f5=load32(5);
    cudaEvent_t a,b;CUDA_CHECK(cudaEventCreate(&a));CUDA_CHECK(cudaEventCreate(&b));
    int ids[]={0,1,2,3,4};std::mt19937 r(9851);
    puts("round,id,name,ms,ns");
    const char* tags[]={"BM","F4","F5","curand","F5ph"};
    for(int t=-1;t<15;t++){
        std::shuffle(ids,ids+5,r);
        unsigned seed=20260704+1987*t;
        for(int k:ids){
            if(k>=3)init32<<<B,T>>>(p,seed);
            CUDA_CHECK(cudaDeviceSynchronize());CUDA_CHECK(cudaEventRecord(a));
            #define GO(n) case n:generate<n><<<B,T>>>(n==1?f4:f5,p,seed,out);break
            switch(k){GO(0);GO(1);GO(2);GO(3);GO(4);}
            CUDA_CHECK(cudaEventRecord(b));CUDA_CHECK(cudaEventSynchronize(b));float ms;
            CUDA_CHECK(cudaEventElapsedTime(&ms,a,b));
            printf("%d,%d,%s,%.7f,%.10f\n",t,k,tags[k],ms,ms*1e6/(N*200000.));fflush(stdout);
        }
    }
}
