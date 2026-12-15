#pragma once
#include <cuda_runtime.h>
#include <stdexcept>
#include <cstdio>
#include <vector>

namespace m6p5b {
using U64 = unsigned long long;
using S64 = long long;
struct alignas(16) Row { longlong2 head; int4 tail; };
static_assert(sizeof(Row)==32 && sizeof(short)==2, "P5B table layout");

namespace detail {
// The checked table has z>=1. Convert z*2^-59 to binary64. Normalize, round to nearest even,
// let a carry propagate to the exponent, then apply the independent sign.
__device__ __forceinline__ double encode(S64 z,U64 word){
    U64 a=U64(z);
    unsigned n=__clzll(a);
    U64 sig=a<<(n&63u);
    unsigned inc=((unsigned(sig)&2047u)+1023u+unsigned((sig>>11)&1u))>>11;
    U64 bits=(sig>>11)+inc+(U64(1026u-n)<<52);
    return __longlong_as_double(bits|(word&0x8000000000000000ULL));
}
}

// One uniform 64-bit word per approximate normal. Both encodings round
// the same strictly positive Q59 magnitude to nearest, ties to even.
template<bool IntegerPack = false>
__device__ __forceinline__ double normal(U64 word, const Row* __restrict__ table) {
    const U64 odd = (word << 1) | 1ULL;
    const unsigned e = __clzll(odd);
    const U64 norm = odd << e;
    const unsigned idx = (e << 8) | (unsigned(norm >> 55) & 255u);
    const longlong2 h = __ldg(&table[idx].head);
    const int4 z = __ldg(&table[idx].tail);
    const S64 t = S64((norm << 9) ^ 0x8000000000000000ULL);
    const int x = int(t >> 32);
    // Degree two is split across z.x (Q49) and the signed low half of
    // z.w (Q57 residual). The signed high half of z.w holds degree five.
    const int residual = short(z.w);
    const int fifth = short(z.w >> 16);
    const int p = residual + __mulhi(x, z.y + __mulhi(x, z.z + __mulhi(x, fifth)));
    const S64 slope = h.y + ((S64(x) * z.x) >> 22) + 4LL * __mulhi(x, p);
    const S64 mag = h.x + __mul64hi(t, slope);
    if constexpr (IntegerPack) return detail::encode(mag, word);
    const U64 bits = U64(__double_as_longlong(__ull2double_rn(mag))) - (59ULL << 52);
    return __longlong_as_double(bits | (word & (1ULL << 63)));
}

__device__ __forceinline__ double2 pair(uint4 r, const Row* table) {
    return make_double2(normal((U64(r.x) << 32) | r.y, table),
                        normal((U64(r.z) << 32) | r.w, table));
}

// Load once on the current device. Keep alive until all kernels finish.
class Table {
    Row* data_=nullptr;
public:
    Table(const Table&)=delete;
    Table& operator=(const Table&)=delete;
    explicit Table(const char* path="m6p5b.dat"){
        std::vector<Row> rows(16384);
        size_t n=rows.size()*sizeof(Row);
        FILE* f=std::fopen(path,"rb");
        if(!f)throw std::runtime_error("Cannot open M6-P5B coefficient file");
        bool ok=std::fread(rows.data(),1,n,f)==n && std::fgetc(f)==EOF && !std::ferror(f);
        std::fclose(f);
        const auto bytes=reinterpret_cast<const unsigned char*>(rows.data());
        U64 h=14695981039346656037ULL;
        for(size_t j=0;j<n;j++)h=(h^bytes[j])*1099511628211ULL;
        if(!ok||h!=0xa10f28d369d12392ULL)throw std::runtime_error("Wrong or incomplete M6-P5B table");
        auto err=cudaMalloc(&data_,n);
        if(err!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(err));
        err=cudaMemcpy(data_,rows.data(),n,cudaMemcpyHostToDevice);
        if(err!=cudaSuccess){cudaFree(data_);throw std::runtime_error(cudaGetErrorString(err));}
    }
    ~Table(){if(data_)cudaFree(data_);}
    const Row* get()const{return data_;}
};
}
