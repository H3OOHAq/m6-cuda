#include "compact.cuh"
#include "common.h"
#include <curand_kernel.h>
#include <cstring>
#include <random>
#include <numeric>
using U=unsigned long long;
using Ph=curandStatePhilox4_32_10_t;
constexpr int B=192,T=256,N=B*T;
enum Kind {BM,BMPI,ZG8,INV,D4,D5,M5,M6,LIB,G6};
enum Mode {SUM,SDE,STORE};
template<Kind K> constexpr bool mixed=K==M5||K==M6;
template<Kind K> constexpr int depth=K==D4?4:K==M6?6:5;
__device__ __forceinline__ double unit(U a){
    return __longlong_as_double(0x3ff0000000000000ULL|(a&0xfffffffffffffULL))-1.;
}
__global__ void init(Ph* p,U seed){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    curand_init(seed,i,0,p+i);
}
template<Kind K,bool P> __device__ __forceinline__ bool draw(Xoshiro128PP& r,Ph& ph,const void* ptr,double& x,double& y){
    if constexpr(K==LIB){
        double2 a=curand_normal2_double(&ph);x=a.x;y=a.y;return true;
    }else{
        U a,b;
        if constexpr(P){
            uint4 w=curand4(&ph);
            a=U(w.x)<<32|w.y;b=U(w.z)<<32|w.w;
        }else{a=r.next_u64();b=r.next_u64();}
        if constexpr(K==BM||K==BMPI){
            double u=fmax(unit(a),1e-15),v=unit(b);
            double rad=sqrt(-2*log(u)),s,c;
            if constexpr(K==BM) sincos(6.28318530717958647692*v,&s,&c);
            else sincospi(2*v,&s,&c);
            x=rad*s;y=rad*c;
        }else if constexpr(K==ZG8){
            double u=__longlong_as_double(0x3ff0000000000000ULL|(a&0xfffffffffffffULL)),v=__longlong_as_double(0x3ff0000000000000ULL|(b&0xfffffffffffffULL));
            double sh=u+v>3.?2.:1.;
            const double bv=(v-sh)*0.7071067811865475244, aa=u-sh+bv, s=fma(aa,aa,bv*bv);
            if(s>=0.8535533905932737622||s<=0.)return false;
            double sc=sqrt(-2*(log(s)+0.15834718382037496)/s);
            double h=aa*sc, l=__longlong_as_double(__double_as_longlong(bv*sc)^((a<<1)&0x8000000000000000ULL));
            x=(a>>63)?h:l; y=(a>>63)?l:h;
        }else if constexpr(K==INV){
            x=normcdfinv(unit(a)+0x1p-53);y=normcdfinv(unit(b)+0x1p-53);
        }else if constexpr(K==G6){
            x=dq::g6(a,static_cast<const dq::Compact*>(ptr));
            y=dq::g6(b,static_cast<const dq::Compact*>(ptr));
        }else{
            const auto *table=static_cast<const dq::Entry<mixed<K>>*>(ptr);
            x=dq::sample<depth<K>,mixed<K>>(a,table);
            y=dq::sample<depth<K>,mixed<K>>(b,table);
        }
        return true;
    }
}
struct Obs{double x,y;int f,g;};
template<Kind K,bool P, Mode M> __global__ void bench(Ph* states,unsigned seed,const void* ptr,int reps,Obs* out,double2* buf){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    Xoshiro128PP rng;Ph ph;
    if constexpr(P) ph=states[i];else rng.init(i,seed);
    [[maybe_unused]] double a=M==SDE?-1.:0.,b=a;
    [[maybe_unused]] int f=0,g=0,ok=0;
    #pragma unroll 2
    for(int j=0;j<reps;++j){
        double x,y;
        bool valid=draw<K,P>(rng,ph,ptr,x,y);
        if constexpr(M==SUM){
            if(valid){a+=x;b+=y;ok++;}
        }else{
            if(!valid){--j;continue;}
            if constexpr(M==STORE)buf[j*N+i]=make_double2(x,y);
            else{
                a=fma(a*fma(-a,a,1.),.002,fma(.02,x,a));
                b=fma(b*fma(-b,b,1.),.002,fma(.02,y,b));
                if(!f&&a>=1)f=j+1;
                if(!g&&b>=1)g=j+1;
            }
        }
    }
    if constexpr(P)states[i]=ph;
    if constexpr(M!=STORE)out[i]={a,b,M==SUM?ok:f,g};
}
template<class A> A* alloc(size_t n){A* a;CUDA_CHECK(cudaMalloc(&a,n*sizeof(A)));return a;}
template<int M,bool Mixed> void* load(){
    size_t n=64<<M;
    char name[16];sprintf(name,"q%d.dat",M); FILE* f=fopen(name,"rb");
    if(!f){perror(name);exit(1);}
    using R=dq::Entry<Mixed>;
    std::vector<R> v(n);
    for(auto& c:v){
        double a[8]; if(fread(a,8,8,f)!=8)exit(2);
        c.a={a[0],a[1]};c.b={a[2],a[3]};
        if constexpr(Mixed)c.hi={float(a[4]),float(a[5]),float(a[6]),float(a[7])};
        else{c.c={a[4],a[5]};c.d={a[6],a[7]};}
    }
    fclose(f);auto p=alloc<R>(n);
    CUDA_CHECK(cudaMemcpy(p,v.data(),n*sizeof(R),cudaMemcpyHostToDevice));return p;
}
void* loadG(){
    FILE* f=fopen("q6.dat","rb");if(!f)exit(1);
    std::vector<dq::Compact> v(4096);
    for(auto& c:v){double a[8]; if(fread(a,8,8,f)!=8)exit(2);c.a={a[0],a[1]};c.b={a[2],a[3]};}
    fclose(f);auto p=alloc<dq::Compact>(4096);
    CUDA_CHECK(cudaMemcpy(p,v.data(),4096*sizeof(dq::Compact),cudaMemcpyHostToDevice));return p;
}
struct Job{
    const char* name; bool ph;Kind k;
    void(*run)(Mode,Ph*,unsigned,const void*,int,Obs*,double2*);
};
template<Kind K,bool P> void run(Mode m,Ph*p,unsigned seed,const void* q,int reps,Obs*o,double2*buf){
    if(m==SUM)bench<K,P,SUM><<<B,T>>>(p,seed,q,reps,o,buf);
    if(m==SDE)bench<K,P,SDE><<<B,T>>>(p,seed,q,reps,o,buf);
    if(m==STORE)bench<K,P,STORE><<<B,T>>>(p,seed,q,reps,o,buf);
}
#define JOB(K,P) {#K,P,K,run<K,P>}
Job jobs[]={JOB(BM,0),JOB(BMPI,0),JOB(ZG8,0),JOB(INV,0),JOB(D4,0),JOB(D5,0),JOB(M5,0),JOB(M6,0),JOB(LIB,1),JOB(ZG8,1),JOB(D5,1),JOB(M6,1),JOB(G6,0),JOB(G6,1)};
#ifndef AUXILIARY
int main(int argc,char** argv){
    if(argc<5)return 1;
    int trials=atoi(argv[1]);Mode m=Mode(atoi(argv[2]));int reps=atoi(argv[3]);
    std::vector<int> ids;
    for(int i=4;i<argc;i++)ids.push_back(atoi(argv[i]));
    for(int id:ids)if(id<0||id>=int(sizeof(jobs)/sizeof(Job)))return 1;
    if(m<0||m>2||trials<1||reps<1||(m==STORE && reps>4000))return 1;
    const void* Q[]={0,0,0,0,load<4,0>(),load<5,0>(),load<5,1>(),load<6,1>(),0,loadG()};
    auto p=alloc<Ph>(N);auto o=alloc<Obs>(N);
    double2* buf=m==STORE?alloc<double2>(size_t(N)*reps):nullptr;
    cudaEvent_t a,b;CUDA_CHECK(cudaEventCreate(&a));CUDA_CHECK(cudaEventCreate(&b));
    std::vector<Obs> h(N);
    std::mt19937 shuffle(210977);
    printf("round,pos,id,name,ph,mode,reps,ms,count,ns,x,y,miss,seed\n");
    for(int tr=-1;tr<trials;tr++){
        std::shuffle(ids.begin(),ids.end(),shuffle);
        unsigned seed=20260704+tr*1987;int pos=0;
        for(int id:ids){
            const auto j=jobs[id];
            if(j.ph)init<<<B,T>>>(p,seed);
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaEventRecord(a));
            j.run(m,p,seed,Q[j.k],reps,o,buf);
            CUDA_CHECK(cudaEventRecord(b));CUDA_CHECK(cudaEventSynchronize(b));
            float ms;CUDA_CHECK(cudaEventElapsedTime(&ms,a,b));
            U count=0;double x=0,y=0;int miss=0;
            if(m!=STORE){
                CUDA_CHECK(cudaMemcpy(h.data(),o,N*sizeof(Obs),cudaMemcpyDeviceToHost));
                for(auto v:h){
                    if(!std::isfinite(v.x)||!std::isfinite(v.y))return 3;
                    if(m==SUM){x+=v.x;y+=v.y;count+=2ULL*v.f;}
                    else{
                        double u=v.x*v.x,w=v.y*v.y;x+=u+w;y+=u*u+w*w;
                        miss+=!v.f;miss+=!v.g;
                    }
                }
            }
            if(m!=SUM)count=2ULL*N*reps;
            printf("%d,%d,%d,%s,%d,%d,%d,%.7f,%llu,%.10f,%.12g,%.12g,%d,%u\n",tr,pos++,id,j.name,j.ph,int(m),reps,ms,count,ms*1e6/count,x/(2*N),y/(2*N),miss,seed);
            fflush(stdout);
        }
    }
}

#endif
