#include "m6.cuh"
#include <curand_kernel.h>
#include <cstdint>
using Philox=curandStatePhilox4_32_10_t;
struct Row{unsigned c[6];double ma;};
__global__ void tails(const dq::Row* ptr,Row *out){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    Philox r;curand_init(120321ULL,i,0,&r);
    Row row={};
    for(int j=0;j<32768;j++){
        double2 v=dq::m6_pair(curand4(&r),ptr);
        double x=fabs(v.x),y=fabs(v.y);
        row.ma=fmax(row.ma,fmax(x,y));
        #pragma unroll
        for(int k=0;k<6;++k)row.c[k]+=(x>=k+3)+(y>=k+3);
        if(!isfinite(x)||!isfinite(y)){row.ma=-1;break;}
    }
    out[i]=row;
}
int main(){
    dq::M6Table table;
    const int n=49152;
    Row* d;if(cudaMalloc(&d,n*sizeof(Row))!=cudaSuccess)return 1;
    tails<<<n/256,256>>>(table.get(),d);
    std::vector<Row> h(n);
    if(cudaMemcpy(h.data(),d,sizeof(Row)*n,cudaMemcpyDeviceToHost)!=cudaSuccess)return 2;
    double maxabs=0;
    uint64_t total[6]={};
    for(auto a:h){
        if(a.ma<0)return 3;
        maxabs=fmax(maxabs,a.ma);
        for(int k=0;k<6;k++) total[k]+=a.c[k];
    }
    printf("threshold,n,observed,expected,maxAbs\n");
    for(int k=0;k<6;k++)
        printf("%d,%llu,%llu,%.12g,%.15g\n",k+3,n*65536ULL,(unsigned long long)total[k],n*65536.*erfc((k+3)/sqrt(2.0)),maxabs);
    cudaFree(d);
}
