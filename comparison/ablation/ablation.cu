#include "common.h"
#include "dq.cuh"
#include <curand_kernel.h>
#include "approx.cuh"
#include <random>
#include <string>
using W=unsigned long long;
using State=curandStatePhilox4_32_10_t;
using Raw=dq::Entry<false>;
using Mixed=dq::Entry<true>;
constexpr int B=192,T=256,N=B*T;
#include "table.cuh"
enum Alg {M6,D6,H6,H6m,NUM};
enum Test {ACC,STORE,SDE};
const char* names[]={"M6","D6","H6","H6m"};
const char* modes[]={"sum","store","sde"};
template<Alg K> __device__ __forceinline__ double transform(W w,const void* ptr){
    if constexpr(K==M6)return dq::sample<6,true>(w,(const Mixed*)ptr);
    if constexpr(K==D6)return dq::sample<6,false>(w,(const Raw*)ptr);
    if constexpr(K==H6)return lookup_fp<false>(w,ptr);
    return lookup_fp<true>(w,ptr);
}
__global__ void init(State* p,unsigned seed){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    curand_init(seed,i,0,p+i);
}
struct Result{double x,y;int f,g;};
template<Alg K,bool PH, Test M> __global__ void kernel(State* p,unsigned seed,const void* ptr,int reps,Result* h,double2* buf){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    State ph;Xoshiro128PP r;
    if constexpr(PH)ph=p[i];else r.init(i,seed);
    double a=M==SDE?-1.:0.,b=a;
    int f=0,g=0;
    #pragma unroll 2
    for(int j=0;j<reps;j++){
        W u,v;
        if constexpr(PH){
            uint4 c=curand4(&ph);
            u=W(c.x)<<32|c.y;v=W(c.z)<<32|c.w;
        }else{u=r.next_u64();v=r.next_u64();}
        double x=transform<K>(u,ptr),y=transform<K>(v,ptr);
        if constexpr(M==ACC){a+=x;b+=y;}
        if constexpr(M==STORE)buf[j*N+i]=make_double2(x,y);
        if constexpr(M==SDE){
            a=fma(a*fma(-a,a,1.),.002,fma(.02,x,a));
            b=fma(b*fma(-b,b,1.),.002,fma(.02,y,b));
            if(!f&&a>=1.)f=j+1;
            if(!g&&b>=1.)g=j+1;
        }
    }
    if constexpr(PH)p[i]=ph;
    if constexpr(M!=STORE)h[i]={a,b,f,g};
}
template<Alg K> __global__ void points(const W* words,const void* ptr,double* out){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    out[i]=transform<K>(words[i],ptr);
}
template<class R> R* allocate(size_t n){R* a;CUDA_CHECK(cudaMalloc(&a,n*sizeof(R)));return a;}
template<class R> R* copy(const std::vector<R>& h){
    auto p=allocate<R>(h.size());
    CUDA_CHECK(cudaMemcpy(p,h.data(),h.size()*sizeof(R),cudaMemcpyHostToDevice));return p;
}
template<class R> std::vector<R> read(const char* file){
    auto f=fopen(file,"rb");if(!f){perror(file);exit(1);}
    fseek(f,0,SEEK_END);size_t n=ftell(f)/sizeof(R);rewind(f);
    std::vector<R> data(n);if(!n||fread(data.data(),sizeof(R),n,f)!=n)exit(2);
    fclose(f);return data;
}
template<Alg K,bool PH> void dispatch(Test m,State* p,unsigned seed,const void* ptr,int reps,Result* h,double2* buf){
    if(m==ACC)kernel<K,PH,ACC><<<B,T>>>(p,seed,ptr,reps,h,buf);
    if(m==STORE)kernel<K,PH,STORE><<<B,T>>>(p,seed,ptr,reps,h,buf);
    if(m==SDE)kernel<K,PH,SDE><<<B,T>>>(p,seed,ptr,reps,h,buf);
}
template<Alg K> void check(const W* words,const void* ptr,int n,double* out){
    points<K><<<n/T,T>>>(words,ptr,out);
}
#define ALL(F) F(M6),F(D6),F(H6),F(H6m)
#define XO(K) dispatch<K,false>
#define PHI(K) dispatch<K,true>
#define PTS(K) check<K>
using Runner=decltype(&dispatch<M6,true>);
Runner jobs[2][NUM]={{ALL(XO)},{ALL(PHI)}};
decltype(&check<M6>) evals[]={ALL(PTS)};
int main(int argc,char** argv){
    static_assert(sizeof(Raw)==64 && sizeof(Mixed)==48);
    auto full=read<Raw>("q6.dat"),small=read<Raw>("q5.dat");
    if(full.size()!=4096||small.size()!=2048)return 1;
    std::vector<Mixed> mix;
    for(auto& z:full)mix.push_back({z.a,z.b,make_float4(float(z.c.x),float(z.c.y),float(z.d.x),float(z.d.y))});
    auto direct=read<Raw>("h6.dat");
    if(direct.size()!=4096)return 1;
    std::vector<Mixed> m;
    for(auto& z:direct)m.push_back({z.a,z.b,make_float4(float(z.c.x),float(z.c.y),float(z.d.x),float(z.d.y))});
    const void* tables[NUM]={copy(mix),copy(full),copy(direct),copy(m)};
    if(argc==1){
        auto words=read<W>("checks.bin");if(words.size()%T)return 1;
        int n=int(words.size());auto in=copy(words);auto out=allocate<double>(n);std::vector<double> v(n);
        for(int k=0;k<NUM;k++){
            evals[k](in,tables[k],n,out);
            CUDA_CHECK(cudaMemcpy(v.data(),out,n*8ULL,cudaMemcpyDeviceToHost));
            auto f=fopen((std::string(names[k])+".bin").c_str(),"wb");
            if(!f||fwrite(v.data(),8,n,f)!=n)return 2;fclose(f);
        }
        return 0;
    }
    if(argc<6)return 1;
    int trials=atoi(argv[1]),mode=atoi(argv[2]),reps=atoi(argv[3]),ph=atoi(argv[4]);
    if(mode<0||mode>2||trials<1||reps<1||ph<0||ph>1||(mode==STORE&&reps>2048))return 1;
    std::vector<int> ids;
    for(int i=5;i<argc;i++){int k=atoi(argv[i]);if(k<0||k>=NUM)return 1;ids.push_back(k);}
    auto p=allocate<State>(N);auto h=allocate<Result>(N);
    auto buf=mode==STORE?allocate<double2>(size_t(reps)*N):nullptr;
    std::vector<Result> tmp(N);
    cudaEvent_t start,stop;CUDA_CHECK(cudaEventCreate(&start));CUDA_CHECK(cudaEventCreate(&stop));
    std::mt19937 sh(759566+ph*53+mode*37);
    printf("mode,ph,round,pos,method,seed,reps,count,ms,ns,check1,check2,miss\n");
    for(int t=-1;t<trials;t++){
        unsigned seed=4519351+t*731+ph*82311+mode*100003;
        int pos=0;
        std::shuffle(ids.begin(),ids.end(),sh);
        for(int k:ids){
            if(ph)init<<<B,T>>>(p,seed);
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaEventRecord(start));
            jobs[ph][k](Test(mode),p,seed,tables[k],reps,h,buf);
            CUDA_CHECK(cudaEventRecord(stop));CUDA_CHECK(cudaEventSynchronize(stop));
            float ms;CUDA_CHECK(cudaEventElapsedTime(&ms,start,stop));
            double a=0,b=0;int miss=0;
            if(mode==STORE){
                double2 val;
                CUDA_CHECK(cudaMemcpy(&val,buf+N*(reps-1)+734,sizeof(val),cudaMemcpyDeviceToHost));a=val.x;b=val.y;
            }else{
                CUDA_CHECK(cudaMemcpy(tmp.data(),h,sizeof(Result)*N,cudaMemcpyDeviceToHost));
                for(auto r:tmp){
                    if(mode==SDE){
                        a+=r.x*r.x+r.y*r.y;b+=pow(r.x,4)+pow(r.y,4);
                        miss+=!r.f;miss+=!r.g;
                    }else{a+=r.x;b+=r.y;}
                }
                a/=2*N;b/=2*N;
            }
            if(!std::isfinite(a+b))return 4;
            W n=2ULL*N*reps;
            printf("%s,%d,%d,%d,%s,%u,%d,%llu,%.8f,%.11f,%.16g,%.16g,%d\n",modes[mode],ph,t,pos++,names[k],seed,reps,n,ms,1.e6*ms/n,a,b,miss);
            fflush(stdout);
        }
    }
}
