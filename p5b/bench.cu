// Two-method version of the original multi-method study.
#include "kernels.cuh"
constexpr const char* names[]={"M6I","P5B"};
template<Task M> void run(int k, Args p, const m6p5b::Row* tab) {
    if(k==0) m6<M><<<B,T>>>(p);
    else p5b<M><<<B,T>>>(p,tab);
}
int main(int argc,char**argv){
    int rounds=argc>1?atoi(argv[1]):13;
    int batch=argc>2?atoi(argv[2]):71;
    int steps=argc>3?atoi(argv[3]):10000;
    if(rounds<1||rounds>200||batch<0||batch>1000||(steps!=10000&&steps!=50000))return 1;
    m6opt::IntTable tab("reference/m6i.dat");
    m6p5b::Table z;
    Args p{tab.get(),alloc<double2>(size_t(N)*1024),alloc<End>(N)};
    cudaEvent_t start,mid,stop;
    for(auto e:{&start,&mid,&stop})CUDA_CHECK(cudaEventCreate(e));
    std::mt19937 sh(1323571+batch);
    std::vector<int> ids;
    ids={0,1};
    puts("mode,round,method,seed,count,ms,pre_ms,core_ms,check,miss");
    for(Task m:{SUM,STORE,SDE}){
#if defined(STRICT)
        if(m!=SUM)continue;
#elif defined(FAST_HIT)
        if(m!=SDE)continue;
#else
        if(steps!=10000&&m!=SDE)continue;
#endif
        p.n=m==SUM?4096:m==STORE?1024:steps;
        for(int t=-1;t<rounds;t++){
            p.seed=9204325+9381*t+307*m+batch*739813;
            std::shuffle(ids.begin(),ids.end(),sh);
            for(int k:ids){
                CUDA_CHECK(cudaDeviceSynchronize());
                CUDA_CHECK(cudaEventRecord(start));
                CUDA_CHECK(cudaEventRecord(mid));
                if(m==SUM)run<SUM>(k,p,z.get());
                if(m==STORE)run<STORE>(k,p,z.get());
                if(m==SDE)run<SDE>(k,p,z.get());
                CUDA_CHECK(cudaEventRecord(stop));CUDA_CHECK(cudaEventSynchronize(stop));
                float total,pre,core;
                CUDA_CHECK(cudaEventElapsedTime(&total,start,stop));
                CUDA_CHECK(cudaEventElapsedTime(&pre,start,mid));
                CUDA_CHECK(cudaEventElapsedTime(&core,mid,stop));
                double check=0;int miss=0;
                if(m==STORE){
                    std::vector<double2> v(N);
                    CUDA_CHECK(cudaMemcpy(v.data(),p.buf+size_t(p.n-1)*N,N*sizeof(double2),cudaMemcpyDeviceToHost));
                    for(auto a:v)check+=a.x*a.x+a.y*a.y;
                    check/=2*N;
                }else{
                    std::vector<End> v(N);
                    CUDA_CHECK(cudaMemcpy(v.data(),p.out,N*sizeof(End),cudaMemcpyDeviceToHost));
                    for(auto a:v){check+=a.a*a.a+a.b*a.b;if(m==SDE)miss+=(!a.f)+(!a.g);}
                    check/=2*N*(m==SUM?p.n:1);
                }
                if(!std::isfinite(check))return 4;
                if(!(check>.6&&check<1.4))return 3;
                printf("%d,%d,%s,%u,%lld,%.9g,%.9g,%.9g,%.16g,%d\n",m,t,names[k],p.seed,2LL*N*p.n,total,pre,core,check,miss);
                fflush(stdout);
            }
        }
    }
    CUDA_CHECK(cudaFree(p.buf));CUDA_CHECK(cudaFree(p.out));
    for(auto e:{start,mid,stop}) CUDA_CHECK(cudaEventDestroy(e));
}
