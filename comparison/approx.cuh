// Independent Horner evaluators, real approximation data rounded to binary64.
// CEN, EXP, MID, FAR, EDGE from Thomas Luu, thesis, Appendices B.3/B.5.
// https://discovery.ucl.ac.uk/id/eprint/1482128/1/Luu_thesis.pdf
// GG_A/B/C are the three Giles (2011) FP64 polynomial coefficient sequences.
// https://people.maths.ox.ac.uk/gilesm/codes/erfinv/
// Values cross-referenced via https://github.com/amd/openrng/blob/main/src/utils/erfinv.hpp
#pragma once
__device__ __forceinline__ double CEN_P(double x){
    return fma(x,fma(x,fma(x,fma(x,fma(x,fma(x,fma(x,fma(x,fma(x,fma(x,fma(x,7.27442282797733e-8,0.000042174387181388255),0.005203796654405169),0.22526456084447033),4.149323180339898),35.47676305041614),145.07337603813062),279.37531211744016),236.36549858670068),75.03054485443987),6.392072013153),0.016792588751507933);
}
__device__ __forceinline__ double CEN_Q(double x){
    return fma(x,fma(x,fma(x,fma(x,fma(x,fma(x,fma(x,fma(x,fma(x,fma(x,fma(x,6.752479549603658e-9,0.000004659454442912427),0.0006552007525558798),0.03211851764177402),0.6759067890818778),6.75231637016836),33.61825107009508),84.7300851352255),106.64259434339608),63.36259362037865),15.202298221242717),1.0);
}
__device__ __forceinline__ double EXP_P(double x){
    return fma(x,fma(x,fma(x,fma(x,fma(x,fma(x,fma(x,fma(x,fma(x,fma(x,1.349518868381678e-8,0.000008527466519771852),0.0007406377273502196),0.021104107270130852),0.2623738494513626),1.6364095256948392),5.518808617987601),10.401182972665476),10.861123930252504),5.835965523943367),1.2533141373155001);
}
__device__ __forceinline__ double EXP_Q(double x){
    return fma(x,fma(x,fma(x,fma(x,fma(x,fma(x,fma(x,fma(x,fma(x,fma(x,3.4753905843958487e-7,0.0000671384396640775),0.003234732137701731),0.06142247251750825),0.5598983561302253),2.7239332113261687),7.495380651029058),11.931790433377474),10.815670436916186),5.156426788932205),1.0);
}
__device__ __forceinline__ double MID_P(double x){
    return fma(x,fma(x,fma(x,fma(x,fma(x,fma(x,5.905547081121763e-8,0.000022422399191905524),0.0018233729636097718),0.04741412290058876),0.4414912980032718),1.4249837592014383),1.2504297467075323);
}
__device__ __forceinline__ double MID_Q(double x){
    return fma(x,fma(x,fma(x,fma(x,fma(x,fma(x,fma(x,7.820715032526778e-10,0.0000010382458034261212),0.00016911529561368537),0.0077345851423309886),0.1248230877587629),0.7546908613706285),1.6289531982320993),1.0);
}
__device__ __forceinline__ double FAR_P(double x){
    return fma(x,fma(x,fma(x,fma(x,fma(x,fma(x,5.610390426863731e-11,1.4211710748450482e-7),0.00004247705115079862),0.0033567234029041647),0.08468194876198917),0.6645701735755076),1.2180541428980731);
}
__device__ __forceinline__ double FAR_Q(double x){
    return fma(x,fma(x,fma(x,fma(x,fma(x,fma(x,2.9385366055928843e-9,0.0000021088677668001344),0.00031329395179411783),0.014147908411856182),0.21163134088065316),0.9697478641141375),1.0);
}
__device__ __forceinline__ double EDGE_P(double x){
    return fma(x,fma(x,fma(x,fma(x,fma(x,fma(x,fma(x,fma(x,fma(x,3.5203135161169024e-14,1.2901504676097414e-10),6.205583506207843e-8),0.000009158932787882145),0.0005374401369638209),0.013949120910569013),0.16549242452273177),0.8766747937038416),1.8846813610087014),1.2523612439830871);
}
__device__ __forceinline__ double EDGE_Q(double x){
    return fma(x,fma(x,fma(x,fma(x,fma(x,fma(x,fma(x,fma(x,fma(x,2.1927648894208604e-12,2.38894462713794e-9),6.09142515484072e-7),0.000056119575347809816),0.002210289965119636),0.03993946264733259),0.33620298562326884),1.2781911634978085),2.0007717140361585),1.0);
}
__device__ __forceinline__ double GG_A(double x){
    return fma(x,fma(x,fma(x,fma(x,fma(x,fma(x,fma(x,fma(x,fma(x,fma(x,fma(x,fma(x,fma(x,fma(x,fma(x,fma(x,fma(x,fma(x,fma(x,fma(x,fma(x,fma(x,-3.64441206401782e-21,-1.6850591381820166e-19),1.28584807152564e-18),1.1157877678025181e-17),-1.333171662854621e-16),2.0972767875968562e-17),6.637638134358324e-15),-4.054566272975207e-14),-8.151934197605472e-14),2.6335093153082323e-12),-1.2975133253453532e-11),-5.415412054294628e-11),1.0512122733215323e-9),-4.112633980346984e-9),-2.9070369957882005e-8),4.2347877827932404e-7),-0.0000013654692000834679),-0.000013882523362786469),0.00018673420803405714),-0.000740702534166267),-0.006033670871430149),0.24015818242558962),1.6536545626831027);
}
__device__ __forceinline__ double GG_B(double x){
    return fma(x,fma(x,fma(x,fma(x,fma(x,fma(x,fma(x,fma(x,fma(x,fma(x,fma(x,fma(x,fma(x,fma(x,fma(x,fma(x,fma(x,fma(x,2.2137376921775787e-9,9.075656193888539e-8),-2.7517406297064545e-7),1.8239629214389228e-8),0.0000015027403968909828),-0.000004013867526981546),0.0000029234449089955446),0.000012475304481671779),-0.000047318229009055734),0.00006828485145957318),0.000024031110387097894),-0.0003550375203628475),0.0009532893797373805),-0.0016882755560235047),0.002491442096107851),-0.003751208507569241),0.005370914553590064),1.0052589676941592),3.0838856104922208);
}
__device__ __forceinline__ double GG_C(double x){
    return fma(x,fma(x,fma(x,fma(x,fma(x,fma(x,fma(x,fma(x,fma(x,fma(x,fma(x,fma(x,fma(x,fma(x,fma(x,fma(x,-2.7109920616438573e-11,-2.555641816996525e-10),1.5076572693500548e-9),-3.789465440126737e-9),7.61570120807834e-9),-1.496002662714924e-8),2.914795345090108e-8),-6.771199775845234e-8),2.2900482228026655e-7),-9.9298272942317e-7),0.000004526062597223154),-0.00001968177810553167),0.00007599527703001776),-0.00021503011930044477),-0.00013871931833623122),1.0103004648645344),4.849906401408584);
}
__device__ __forceinline__ double direct(double u){return -normcdfinv(u);}
__device__ __forceinline__ double veryfar(double u){return 1.4142135623730951*erfcinv(u+u);}
__device__ __forceinline__ double giles(double u){
    // The equivalent expression for 1-x*x avoids losing the small probability.
    double w=-log((4*u)*(1-u));
    double p;
    if(w<6.25) p=GG_A(w-3.125);
    else if(w<16) p=GG_B(sqrt(w)-3.25);
    else if(w<36) p=GG_C(sqrt(w)-5.0);
    else return veryfar(u);
    return (p*(1-2*u))*1.4142135623730951;
}
__device__ __forceinline__ double b3(double u){
    double v=-log(u+u);
    if(v<8) return (EXP_P(v)*v)/EXP_Q(v);
    if(v<22) return (MID_P(v)*v)/MID_Q(v);
    if(v<44) return (FAR_P(v)*v)/FAR_Q(v);
    return veryfar(u);
}
// Call with a complete warp, including padding in pointwise tests.
__device__ __forceinline__ double b5(double u){
    double d=0.5-u;
    if(__all_sync(0xffffffffu,d<0.499483203996)){
        double v=0.5*rsqrt(fma(-u,u,u));
        return (CEN_P(v)*d)/CEN_Q(v);
    }
    double v=-log(u+u);
    if(!__all_sync(0xffffffffu,v<44))return veryfar(u);
    if(v<8) return (EXP_P(v)*v)/EXP_Q(v);
    return (EDGE_P(v)*v)/EDGE_Q(v);
}
