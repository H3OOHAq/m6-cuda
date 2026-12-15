// Run from p5b/ via validate.py. Output stays in the caller's temporary folder.
#include "kernels.cuh"
#include <fstream>
#include <string>

__global__ void points(const U64* words, const m6p5b::Row* table, double2* out, int n) {
    int i = blockIdx.x * T + threadIdx.x;
    if (i < n) {
        U64 w = words[i];
        out[i] = make_double2(m6p5b::normal(w, table), m6p5b::normal<true>(w, table));
    }
}
__global__ void streamcheck(int* errors) {
    int i = blockIdx.x * T + threadIdx.x;
    Xoshiro128PP a;
    a.init(i, 314159);
    auto b = a;
    for (int j=0; j<2048; j++)
        if (a.next_u64() != next2(b)) atomicAdd(errors, 1);
}

template<class V> void write_device(const std::string& file, V* device, size_t n) {
    std::vector<V> host(n);
    CUDA_CHECK(cudaMemcpy(host.data(), device, n*sizeof(V), cudaMemcpyDeviceToHost));
    std::ofstream f(file, std::ios::binary);
    if (!f.write(reinterpret_cast<const char*>(host.data()), n*sizeof(V)))
        throw std::runtime_error(file);
}

int main(int argc, char** argv) {
    if (argc != 2) return 1;
    const std::string dir = std::string(argv[1]) + "/";
    m6p5b::Table z;
    m6opt::IntTable ref("reference/m6i.dat");
    Args p{ref.get(), nullptr, alloc<End>(N)};
#ifndef FAST_HIT
    std::ifstream f(dir+"words.bin", std::ios::binary | std::ios::ate);
    if (!f || f.tellg() <= 0 || f.tellg() > 8000000) return 2;
    const int n = int(f.tellg())/sizeof(U64);
    f.seekg(0);
    std::vector<U64> h(n);
    if (!f.read(reinterpret_cast<char*>(h.data()), n*sizeof(U64))) return 3;
    auto w = alloc<U64>(n);
    auto y = alloc<double2>(n);
    CUDA_CHECK(cudaMemcpy(w, h.data(), n*sizeof(U64), cudaMemcpyHostToDevice));
    points<<<(n+T-1)/T,T>>>(w, z.get(), y, n);
    write_device(dir+"points.bin", y, n);
    CUDA_CHECK(cudaFree(w));
    CUDA_CHECK(cudaFree(y));
    int* err = alloc<int>(1);
    int count = 0;
    CUDA_CHECK(cudaMemset(err, 0, sizeof(int)));
    streamcheck<<<B,T>>>(err);
    CUDA_CHECK(cudaMemcpy(&count, err, sizeof(int), cudaMemcpyDeviceToHost));
    printf("Paired Xoshiro mismatches %d / %d\n", count, N*2048);
    if (count) return 4;
    CUDA_CHECK(cudaFree(err));
    const std::string prefix = dir;
#else
    const std::string prefix = dir+"fast-";
#endif
    p.n = 50000;
    for (int batch=0; batch<3; ++batch) {
        p.seed = 314159 + 92371*batch;
        auto suffix = std::to_string(batch)+".bin";
        m6<SDE><<<B,T>>>(p);
        write_device(prefix+"M6I-"+suffix, p.out, N);
        p5b<SDE><<<B,T>>>(p,z.get());
        write_device(prefix+"P5B-"+suffix, p.out, N);
    }
    CUDA_CHECK(cudaFree(p.out));
}
