// Local maxima and finite-time Lyapunov exponents for the integer-order Ma-Chen equations.
// Build with c++ -std=c++17 -O3 -pthread peak_spectrum.cpp -o peak_spectrum
// Arguments: b c p_min p_max n_steps_p dt transient measurement trace_length output_stem
#include <array>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <string>
#include <thread>
#include <vector>
using Vec=std::array<double,13>; // state, tangent columns, integral of divergence
struct Row { double p,div; std::array<double,3> rate{}; std::vector<double> peaks; std::vector<std::array<double,4>> trace; };
struct Equations{
    double a,b,c;
    Vec f(const Vec& v)const{
        Vec g;
        double x=v[0], y=v[1], z=v[2], u=y-a;
        g[0]=u*x+z; g[1]=1-b*y-x*x; g[2]=-x-c*z;
        for(int j=3;j<12;j+=3){
            g[j]=u*v[j]+x*v[j+1]+v[j+2];
            g[j+1]=-2*x*v[j]-b*v[j+1];
            g[j+2]=-v[j]-c*v[j+2];
        }
        g[12]=u-b-c;
        return g;
    }
    static Vec shift(const Vec&v,const Vec&k,double h){
        Vec y;
        for(int j=0;j<13;j++)y[j]=v[j]+h*k[j];
        return y;
    }
    void step(Vec& v,double h)const{
        Vec k1=f(v), k2=f(shift(v,k1,h/2)), k3=f(shift(v,k2,h/2)), k4=f(shift(v,k3,h));
        for(int j=0;j<13;j++) v[j]+=h/6*(k1[j]+2*k2[j]+2*k3[j]+k4[j]);
    }
};
void advance(Row&r,double b,double c,double h,double burn,double window,double tail){
    Equations model{1/b-r.p,b,c};
    Vec v{.01,1/b,0.,1,0,0,0,1,0,0,0,1,0};
    int n0=lround(burn/h),n1=lround(window/h),stride=lround(.5/h),keep=lround(tail/h);
    double xl=v[0],xm=v[0];
    for(int i=1-n0;i<=n1;i++){
        model.step(v,h);
        if(i==0) v[12]=0;
        if(i>1 && xm>=xl && xm>v[0]){
            double d=xl-v[0];
            r.peaks.push_back(xm-d*d/(8*(xl-2*xm+v[0])));
        }
        xl=xm;xm=v[0];
        if(keep && i>=n1-keep)r.trace.push_back({{(n0+i)*h,v[0],v[1],v[2]}});
        if(i%stride==0){
            for(int j=3;j<12;j+=3){
                for(int k=3;k<j;k+=3){
                    double z=0;
                    for(int l=0;l<3;l++)z+=v[j+l]*v[k+l];
                    for(int l=0;l<3;l++)v[j+l]-=z*v[k+l];
                }
                double norm=sqrt(v[j]*v[j]+v[j+1]*v[j+1]+v[j+2]*v[j+2]);
                for(int l=0;l<3;l++)v[j+l]/=norm;
                if(i>0)r.rate[j/3-1]+=log(norm);
            }
        }
    }
    r.div=v[12]/window;
    for(double& s:r.rate)s/=window;
    std::sort(r.rate.begin(),r.rate.end(),std::greater<double>());
}
int main(int argc,char**argv){
    if(argc!=11) return 2;
    double b=atof(argv[1]),c=atof(argv[2]),p0=atof(argv[3]),p1=atof(argv[4]),dt=atof(argv[6]),
        burn=atof(argv[7]),window=atof(argv[8]),tail=atof(argv[9]);
    int n=atoi(argv[5]);
    std::vector<Row> output(n+1); std::atomic<int> current{0};
    std::vector<std::thread> threads;
    for(int k=0;k<std::min(9,n+1);k++) threads.emplace_back([&](){
        for(;;){
            int i=current++;
            if(i>n)break;
            Row &r=output[i];r.p=n?std::round((p0+(p1-p0)*i/n)*1.e10)/1.e10:p0;
            advance(r,b,c,dt,burn,window,tail);
        }
    });
    for(auto&t:threads)t.join();
    auto file=[&](std::string name){return fopen((std::string(argv[10])+name+".csv").c_str(),"w");};
    FILE *rate=file("_lyap"), *peak=file("_max"), *trace=tail?file("_trace"):nullptr;
    fprintf(rate,"p,L1,L2,L3,div\n");fprintf(peak,"p,xmax\n");
    if(trace)fprintf(trace,"p,t,x,y,z\n");
    for(auto&r:output){
        fprintf(rate,"%.12g,%.13g,%.13g,%.13g,%.13g\n",r.p,r.rate[0],r.rate[1],r.rate[2],r.div);
        for(double x:r.peaks)fprintf(peak,"%.12g,%.10g\n",r.p,x);
        for(auto&v:r.trace)fprintf(trace,"%.12g,%.9g,%.10g,%.10g,%.10g\n",r.p,v[0],v[1],v[2],v[3]);
    }
    fclose(rate);fclose(peak);if(trace)fclose(trace);
}
