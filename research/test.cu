#define AUXILIARY
#include "lab.cu"
template<class R> R* upload(const char* name,size_t &n){
    FILE* f=fopen(name,"rb");if(!f){perror(name);exit(1);}
    fseek(f,0,SEEK_END);n=ftell(f)/sizeof(R);rewind(f);
    std::vector<R> v(n);if(fread(v.data(),sizeof(R),n,f)!=n)exit(2);fclose(f);
    auto w=alloc<R>(n);
    CUDA_CHECK(cudaMemcpy(w,v.data(),sizeof(R)*n,cudaMemcpyHostToDevice));return w;
}
template<class R> void save(const char* name,R* p,size_t n){
    std::vector<R> v(n);
    CUDA_CHECK(cudaMemcpy(v.data(),p,sizeof(R)*n,cudaMemcpyDeviceToHost));
    FILE*f=fopen(name,"wb");if(!f || fwrite(v.data(),sizeof(R),n,f)!=n)exit(2);
    fclose(f);
}
template<int M,bool Mix> __global__ void eval(const U* a, double2* b,int n,const dq::Entry<Mix>* q){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n)b[i]={dq::sample<M,Mix>(a[i],q),dq::sample<M,Mix>(a[i]|(1ULL<<63),q)};
}
template<int M> __global__ void evalf(unsigned* a,float2* b,int n,const float4* q){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n)b[i]={dq::sample32<M>(a[i],q),dq::sample32<M>(a[i]|(1u<<31),q)};
}
__global__ void evalg(const U* a,double2* b,int n,const dq::Compact* q){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n)b[i]={dq::g6(a[i],q),dq::g6(a[i]|(1ULL<<63),q)};
}
int main(){
    size_t n,l;auto r=upload<U>("in64.bin",n);auto z=alloc<double2>(n);
    auto a=upload<unsigned>("in32.bin",l);auto b=alloc<float2>(l);
    auto g6=loadG();
    evalg<<<(n+255)/256,256>>>(r,z,n,(dq::Compact*)g6);save("G6.bin",z,n);
    auto d4=load<4,0>();auto d5=load<5,0>();auto m5=load<5,1>();auto m6=load<6,1>();
    size_t count;auto f4=upload<float4>("f4.dat",count);auto f5=upload<float4>("f5.dat",count);
    eval<4><<<(n+255)/256,256>>>(r,z,n,(dq::Entry<false>*)d4); save("D4.bin",z,n);
    eval<5><<<(n+255)/256,256>>>(r,z,n,(dq::Entry<false>*)d5); save("D5.bin",z,n);
    eval<5><<<(n+255)/256,256>>>(r,z,n,(dq::Entry<true>*)m5); save("M5.bin",z,n);
    eval<6><<<(n+255)/256,256>>>(r,z,n,(dq::Entry<true>*)m6); save("M6.bin",z,n);
    evalf<4><<<(l+255)/256,256>>>(a,b,l,f4); save("F4.bin",b,l);
    evalf<5><<<(l+255)/256,256>>>(a,b,l,f5); save("F5.bin",b,l);
    constexpr int reps=128;
    auto buf=alloc<double2>(N*reps);
    auto ph=alloc<Ph>(N);
    for(int k:{5,7,10,11,12,13}){
        unsigned seed=19971207;
        auto j=jobs[k];if(j.ph)init<<<B,T>>>(ph,seed);
        j.run(STORE,ph,seed,k>=12?g6:(k==5||k==10?d5:m6),reps,nullptr,buf);
        char path[64];sprintf(path,"pairs%d.bin",k);save(path,buf,N*reps);
    }
}
