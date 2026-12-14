#pragma once
#include "dq.cuh"
using W=unsigned long long;
using Raw=dq::Entry<false>;
using Mixed=dq::Entry<true>;
constexpr int B=192,T=256,N=B*T;
enum Alg {M6,ICDF,BM,M6_32,LUU5,NUM};
enum Test {ACC,STORE,SDE};
struct Result{double x,y;int f,g;};
