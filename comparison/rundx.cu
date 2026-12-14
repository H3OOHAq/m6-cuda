#include "common.h"
#include <cuda.h>
#include <nvrtc.h>
#include "shared.cuh"
#include <random>
#include <string>
const char* names[]={"M6","icdf","boxmuller","M6_32","LuuB5"};
const char* modes[]={"sum","store","sde"};
CUfunction functions[NUM][3];
void prepare();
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
int main(int argc,char** argv){
    static_assert(sizeof(Raw)==64 && sizeof(Mixed)==48);
    auto full=read<Raw>("q6.dat");
    if(full.size()!=4096)return 1;
    std::vector<Mixed> mix;
    for(auto& z:full)mix.push_back({z.a,z.b,make_float4(float(z.c.x),float(z.c.y),float(z.d.x),float(z.d.y))});
    auto pointer=copy(mix);
    if(argc<6)return 1;
    int trials=atoi(argv[1]),mode=atoi(argv[2]),reps=atoi(argv[3]),ph=atoi(argv[4]);
    if(reps%2||ph!=1||mode<0||mode>2||trials<1||reps<1||ph<0||ph>1||(mode==STORE&&reps>2048))return 1;
    std::vector<int> ids;
    for(int i=5;i<argc;i++){int k=atoi(argv[i]);if(k<0||k>=NUM)return 1;ids.push_back(k);}
    auto h=allocate<Result>(N);
    auto buf=mode==STORE?allocate<double2>(size_t(reps)*N):nullptr;
    std::vector<Result> tmp(N);
    cudaEvent_t start,stop;CUDA_CHECK(cudaEventCreate(&start));CUDA_CHECK(cudaEventCreate(&stop));
    prepare();
    std::mt19937 sh(50838+ph*53+mode*37);
    printf("mode,ph,round,pos,method,seed,reps,count,ms,ns,check1,check2,miss\n");
    for(int t=-1;t<trials;t++){
        unsigned seed=892477+t*731+ph*82311+mode*100003;
        int pos=0;
        std::shuffle(ids.begin(),ids.end(),sh);
        for(int k:ids){
            
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaEventRecord(start));
            void* params[]={&seed,&pointer,&reps,&h,&buf};
            if(cuLaunchKernel(functions[k][mode],B,1,1,T,1,1,0,nullptr,params,nullptr)!=CUDA_SUCCESS)return 5;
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
#define RTC(f) do {auto rc=(f);if(rc!=NVRTC_SUCCESS){fprintf(stderr,"error: %s\n",nvrtcGetErrorString(rc));exit(7);}}while(0)
void prepare(){
    auto s=read<char>("dx.cu");s.push_back(0);
    nvrtcProgram pg;RTC(nvrtcCreateProgram(&pg,s.data(),"dx.cu",0,nullptr,nullptr));
    std::string expr[NUM][3];
    for(int i=0;i<NUM;i++)for(int j=0;j<3;j++){
        expr[i][j]="&kernel<(Alg)"+std::to_string(i)+",(Test)"+std::to_string(j)+">";
        RTC(nvrtcAddNameExpression(pg,expr[i][j].c_str()));
    }
    std::string path=std::string("-I")+getenv("CUDA_PATH")+"/include";
    std::string cccl=path+"/cccl"; const char* opts[]={"-std=c++17","-arch=sm_89","-I.","-Ivendor/include",path.c_str(),cccl.c_str(),"-default-device","-diag-suppress=1444"};
    auto res=nvrtcCompileProgram(pg,8,opts);
    size_t n=0;RTC(nvrtcGetProgramLogSize(pg,&n));
    std::vector<char> log(n);
    RTC(nvrtcGetProgramLog(pg,log.data()));
    if(n>1)fprintf(stderr,"%s\n",log.data());RTC(res);
    RTC(nvrtcGetCUBINSize(pg,&n));std::vector<char> cubin(n);
    RTC(nvrtcGetCUBIN(pg,cubin.data()));
    CUmodule mod;if(cuModuleLoadData(&mod,cubin.data())!=CUDA_SUCCESS)exit(8);
    for(int i=0;i<NUM;i++)for(int j=0;j<3;j++){
        const char* nm;RTC(nvrtcGetLoweredName(pg,expr[i][j].c_str(),&nm));
        if(cuModuleGetFunction(&functions[i][j],mod,nm)!=CUDA_SUCCESS)exit(9);
    }
    RTC(nvrtcDestroyProgram(&pg));
}


