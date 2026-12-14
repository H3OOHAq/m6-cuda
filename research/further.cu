#define AUXILIARY
#include "lab.cu"
#include "ziggurat_table.h"
struct Band{double w,next,lo,dy;};
__device__ __forceinline__ double zig(Xoshiro128PP& rng,const Band* tb){
    for(;;){
        U r=rng.next_u64();
        unsigned k=r>>56;
        double2 b=*reinterpret_cast<const double2*>(&tb[k].w);
        double x=unit(r)*b.x;
        U sign=(r<<8)&0x8000000000000000ULL;
        if(x>=b.y){
            if(k==0){
                double a,z;
                do{
                    a=-log(unit(rng.next_u64())+0x1p-53)/3.6541528853610092;
                    z=-log(unit(rng.next_u64())+0x1p-53);
                }while(2.*z<a*a);
                x=3.6541528853610092+a;
            }else if(fma(unit(rng.next_u64()),tb[k].dy,tb[k].lo)>=exp(-.5*x*x))continue;
        }
        return __longlong_as_double(__double_as_longlong(x)|sign);
    }
}
template<Mode m> __global__ void zkernel(const Band* tb,unsigned seed,int reps,Obs* out,double2* buf){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    Xoshiro128PP rng;rng.init(i,seed);
    double a=m==SDE?-1.:0.,b=a;
    int f=0,g=0;
    #pragma unroll 2
    for(int j=0;j<reps;j++){
        double x=zig(rng,tb),y=zig(rng,tb);
        if constexpr(m==STORE)buf[j*N+i]=make_double2(x,y);
        if constexpr(m==SUM){a+=x;b+=y;}
        if constexpr(m==SDE){
            a=fma(a*fma(-a,a,1.),.002,fma(.02,x,a));
            b=fma(b*fma(-b,b,1.),.002,fma(.02,y,b));
            if(!f&&a>=1)f=j+1;
            if(!g&&b>=1)g=j+1;
        }
    }
    if constexpr(m!=STORE)out[i]={a,b,m==SUM?reps:f,g};
}
template<bool P> __global__ void hit(Ph* state,int seed,const void* q,int2* times){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    Xoshiro128PP rng;Ph ph;if constexpr(P)ph=state[i];else rng.init(i,seed);
    int f=0,g=0;
    double a=-1.,b=-1.;
    for(int j=1;j<=500000 && !(f&&g);j++){
        double x,y;draw<M6,P>(rng,ph,q,x,y);
        a=fma(a*fma(-a,a,1.),.002,fma(.02,x,a));
        b=fma(b*fma(-b,b,1.),.002,fma(.02,y,b));
        if(!f&&a>=1)f=j;
        if(!g&&b>=1)g=j;
    }
    times[i]={f,g};
}
int main(){
    auto tb=alloc<Band>(256);Band h[256];
    for(int k=0;k<256;k++)h[k]={8388608.*ZIG_WN[k],k==255?0.:8388608.*ZIG_WN[k+1],ZIG_YN[k],ZIG_YN[k+1]-ZIG_YN[k]};
    CUDA_CHECK(cudaMemcpy(tb,h,sizeof(h),cudaMemcpyHostToDevice));
    auto o=alloc<Obs>(N);auto buf=alloc<double2>(N*1024);auto p=alloc<Ph>(N);
    auto q=load<6,true>();auto d5=load<5,false>();
    std::vector<Obs> ho(N);
    cudaEvent_t start,stop;CUDA_CHECK(cudaEventCreate(&start));CUDA_CHECK(cudaEventCreate(&stop));
    std::mt19937 sh(411);
    std::vector<int> ids={0,2,5,7,14};
    for(auto m:{SUM,STORE,SDE}){
        int reps=m==SUM?10000:m==STORE?1024:50000;
        FILE*fp=fopen(m==SUM?"zigsum.csv":m==STORE?"zigstore.csv":"zigsde.csv","w");if(!fp)return 1;
        fprintf(fp,"round,pos,id,name,ph,mode,reps,ms,count,ns,x,y,miss,seed\n");
        for(int t=-1;t<(m==SDE?11:15);t++){
            std::shuffle(ids.begin(),ids.end(),sh);int pos=0;
            for(int id:ids){
                int seed=7143351+t*119;
                CUDA_CHECK(cudaEventRecord(start));
                if(id==14){
                    if(m==STORE)zkernel<STORE><<<B,T>>>(tb,seed,reps,o,buf);
                    if(m==SUM)zkernel<SUM><<<B,T>>>(tb,seed,reps,o,buf);
                    if(m==SDE)zkernel<SDE><<<B,T>>>(tb,seed,reps,o,buf);
                }else jobs[id].run(m,p,seed,id==5?d5:q,reps,o,buf);
                CUDA_CHECK(cudaEventRecord(stop));CUDA_CHECK(cudaEventSynchronize(stop));
                float ms;CUDA_CHECK(cudaEventElapsedTime(&ms,start,stop));
                U count=0;double x=0,y=0;int miss=0;
                if(m!=STORE){
                    CUDA_CHECK(cudaMemcpy(ho.data(),o,N*sizeof(Obs),cudaMemcpyDeviceToHost));
                    for(auto v:ho){
                        if(!std::isfinite(v.x)||!std::isfinite(v.y))return 4;
                        if(m==SUM){x+=v.x;y+=v.y;count+=2ULL*v.f;}
                        else{double u=v.x*v.x,w=v.y*v.y;x+=u+w;y+=u*u+w*w;miss+=!v.f;miss+=!v.g;}
                    }
                }
                if(m!=SUM)count=2ULL*N*reps;
                fprintf(fp,"%d,%d,%d,%s,0,%d,%d,%.7f,%llu,%.10f,%.12g,%.12g,%d,%d\n",t,pos++,id,id==14?"ZIG":jobs[id].name,int(m),reps,ms,count,ms*1e6/count,x/(2*N),y/(2*N),miss,seed);fflush(fp);
            }
        }
        fclose(fp);
    }
    auto times=alloc<int2>(N);std::vector<int2> ht(N);
    for(int ph=0;ph<2;ph++){
        FILE*f=fopen(ph?"hitsPH.bin":"hitsXO.bin","wb");if(!f)return 3;
        for(int r=0;r<3;r++){
            unsigned seed=723662+7907*r;
            if(ph){init<<<B,T>>>(p,seed);hit<true><<<B,T>>>(p,seed,q,times);}
            else hit<false><<<B,T>>>(p,seed,q,times);
            CUDA_CHECK(cudaMemcpy(ht.data(),times,N*sizeof(int2),cudaMemcpyDeviceToHost));
            if(fwrite(ht.data(),sizeof(int2),N,f)!=N)return 4;
            fflush(f);
        }
        fclose(f);
    }
}
