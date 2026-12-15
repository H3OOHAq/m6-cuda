#include "m6p5b.cuh"
#include <curand_kernel.h>
#include <cmath>
#include <vector>
using PH=curandStatePhilox4_32_10_t;
__global__ void init(PH* states,unsigned long long seed){
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    curand_init(seed,i,0,states+i);
}
__global__ void fill(PH* states,const m6p5b::Row* table,double2* out,size_t pairs){
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    PH state=states[i];
    for(size_t j=i;j<pairs;j+=blockDim.x*gridDim.x)out[j]=m6p5b::pair(curand4(&state),table);
    states[i]=state;
}
static void check(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
int main(){
    try{
        m6p5b::Table table;
        constexpr int blocks=192,threads=256;
        constexpr size_t pairs=(1<<20)+123;
        PH* p;double2* d;
        check(cudaMalloc(&p,blocks*threads*sizeof(PH)));check(cudaMalloc(&d,pairs*sizeof(double2)));
        init<<<blocks,threads>>>(p,19971207);check(cudaGetLastError());
        std::vector<double2> h(pairs);
        for(int pass=0;pass<2;pass++){
            fill<<<blocks,threads>>>(p,table.get(),d,pairs);check(cudaGetLastError());
            check(cudaMemcpy(h.data(),d,pairs*sizeof(double2),cudaMemcpyDeviceToHost));
            double a=0,b=0;
            for(auto z:h){a+=z.x+z.y;b+=z.x*z.x+z.y*z.y;}
            a/=(2*pairs);b/=(2*pairs);
            printf("pass %d  n=%zu  mean=%+.7f  second moment=%.7f  first=(%.17g, %.17g)\n",pass,2*pairs,a,b,h[0].x,h[0].y);
            if(!std::isfinite(b)||fabs(a)>.01||fabs(b-1)>.01)return 2;
        }
        check(cudaFree(p));check(cudaFree(d));
    }catch(const std::exception& e){fprintf(stderr,"%s\n",e.what());return 1;}
}
