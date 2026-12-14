#pragma once
#include "dq.cuh"
#include <cstdio>
#include <vector>
#include <stdexcept>
#include <string>

namespace dq {
using Row = Entry<true>;
static_assert(sizeof(Row)==48, "M6 GPU layout must be 48 bytes per row");
// Lifetime belongs to the current CUDA device. Finish outstanding kernels
// before destruction. Create once and reuse across all launches.
class M6Table {
    Row* device_ = nullptr;
public:
    M6Table(const M6Table&)=delete;
    M6Table& operator=(const M6Table&)=delete;
    explicit M6Table(const char* file="q6.dat") {
        std::vector<Row> rows(4096);
        FILE* fp=std::fopen(file,"rb");
        if(!fp)throw std::runtime_error(std::string("Cannot open ")+file);
        for(auto& r:rows){
            double a[8];
            if(std::fread(a,sizeof(double),8,fp)!=8){std::fclose(fp);throw std::runtime_error("Incomplete q6.dat");}
            r.a={a[0],a[1]};r.b={a[2],a[3]};
            r.hi={float(a[4]),float(a[5]),float(a[6]),float(a[7])};
        }
        int c=std::fgetc(fp);std::fclose(fp);
        if(c!=EOF)throw std::runtime_error("Unexpected bytes in q6.dat");
        const size_t bytes=rows.size()*sizeof(Row);
        auto err=cudaMalloc(&device_,bytes);
        if(err!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(err));
        err=cudaMemcpy(device_,rows.data(),bytes,cudaMemcpyHostToDevice);
        if(err!=cudaSuccess){cudaFree(device_);throw std::runtime_error(cudaGetErrorString(err));}
    }
    ~M6Table(){if(device_)cudaFree(device_);}
    const Row* get()const{return device_;}
};
// Input must be a full-width uniform 64-bit word. Do not pass an IEEE double.
__device__ __forceinline__ double m6(unsigned long long bits,const Row* table){
    return sample<6,true>(bits,table);
}
// One curand4() result yields two FP64 normals. Same word order as lab.cu.
__device__ __forceinline__ double2 m6_pair(uint4 r,const Row* table){
    return make_double2(m6(((unsigned long long)r.x<<32)|r.y,table),
                        m6(((unsigned long long)r.z<<32)|r.w,table));
}
}
