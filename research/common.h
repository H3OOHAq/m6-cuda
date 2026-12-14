#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CUDA_CHECK(call) do {                                          \
    cudaError_t _e = (call);                                           \
    if (_e != cudaSuccess) {                                           \
        std::fprintf(stderr, "CUDA error %s:%d: %s\n",                 \
                     __FILE__, __LINE__, cudaGetErrorString(_e));      \
        std::exit(1);                                                  \
    }                                                                  \
} while (0)

// ---------------------------------------------------------------------------
//  Xoshiro128++ PRNG (2^128-1 period, lightweight, passes BigCrush)
// ---------------------------------------------------------------------------
struct Xoshiro128PP {
    unsigned s0, s1, s2, s3;
    __device__ __forceinline__ static unsigned rotl(unsigned x, int k) {
        return (x << k) | (x >> (32 - k));
    }
    __device__ __forceinline__ static unsigned long long sm64(unsigned long long x) {
        x += 0x9E3779B97F4A7C15ULL;
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
        return x ^ (x >> 31);
    }
    __device__ __forceinline__ void init(unsigned tid, unsigned stream) {
        unsigned long long h = sm64(((unsigned long long)tid << 32) | stream);
        s0 = (unsigned)(h & 0xFFFFFFFFULL); s1 = (unsigned)(h >> 32);
        h  = sm64(h);
        s2 = (unsigned)(h & 0xFFFFFFFFULL); s3 = (unsigned)(h >> 32);
        if ((s0 | s1 | s2 | s3) == 0u) s0 = 1u;
    }
    __device__ __forceinline__ unsigned next_u32() {
        unsigned res = rotl(s0 + s3, 7) + s0;
        unsigned t = s1 << 9;
        s2 ^= s0; s3 ^= s1; s1 ^= s2; s0 ^= s3;
        s2 ^= t;
        s3 = rotl(s3, 11);
        return res;
    }
    __device__ __forceinline__ unsigned long long next_u64() {
        unsigned lo = next_u32(), hi = next_u32();
        return ((unsigned long long)hi << 32) | lo;
    }
};
