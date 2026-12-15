#pragma once
#include "m6i.cuh"
#include <stdexcept>
#include <cstdio>
#include <vector>

namespace m6opt {
// Load once on the current device. Keep alive until all kernels finish.
class IntTable {
    IntRow* data_=nullptr;
public:
    IntTable(const IntTable&)=delete;
    IntTable& operator=(const IntTable&)=delete;
    explicit IntTable(const char* path="m6i.dat"){
        std::vector<IntRow> rows(4096);
        size_t n=rows.size()*sizeof(IntRow);
        FILE* f=std::fopen(path,"rb");
        if(!f)throw std::runtime_error("Cannot open M6-I coefficient file");
        bool ok=std::fread(rows.data(),1,n,f)==n && std::fgetc(f)==EOF && !std::ferror(f);
        std::fclose(f);
        const auto bytes=reinterpret_cast<const unsigned char*>(rows.data());
        U64 h=14695981039346656037ULL;
        for(size_t j=0;j<n;j++)h=(h^bytes[j])*1099511628211ULL;
        if(!ok||h!=0x1f777ad9dbe6b49dULL)throw std::runtime_error("Wrong or incomplete M6-I table");
        auto err=cudaMalloc(&data_,n);
        if(err!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(err));
        err=cudaMemcpy(data_,rows.data(),n,cudaMemcpyHostToDevice);
        if(err!=cudaSuccess){cudaFree(data_);throw std::runtime_error(cudaGetErrorString(err));}
    }
    ~IntTable(){if(data_)cudaFree(data_);}
    const IntRow* get()const{return data_;}
};
}
