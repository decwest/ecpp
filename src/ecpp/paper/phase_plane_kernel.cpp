// Test 3 of the ECPP paper: phase-plane sweep of initial conditions on an
// infinite straight path. Optional columns after the grid specification:
// eps_on eps_off rho gate_mode track speed_reg. Mode 1 adds the S1 heading
// gate. Tracking writes Lyapunov statistics to <name>_lyap.bin.
// Gains use V (constant nominal speed), including under speed regulation.
// With speed_reg the "saturation" columns count the steps with |V kappa| > clip,
// i.e. the steps at which the speed was lowered, and peak_raw stays V |kappa|.
// Compile with g++ -O3 -std=c++17 -fopenmp (intentionally no fast-math).
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

constexpr double PI = 3.14159265358979323846;
constexpr double V = 0.5;
constexpr double Y_TOL = 0.02, TH_TOL = PI / 180.0, HOLD = 5.0;
constexpr int NF = 14;
constexpr int NL = 8;
using Result = std::array<float, NF>;
using Lyap = std::array<float, NL>;

struct Config {
    std::string name;
    int method; // 0 PP, 1 DPP, 2 ungated ECPP, 3 ECPP
    double ld, wn, zeta, dt, horizon;
    double ymin, dy; int ny;
    double thmin, dth; int nth;
    double eon = 0.1, eoff = 0.5, rho = 0.01, clip = 1.5;
    int gate_mode = 0, track = 0;
    int speed_reg = 0;
};

inline double wrap(double t) {
    if (t >= PI) t -= 2 * PI;
    if (t < -PI) t += 2 * PI;
    return t;
}

// Descending sigmoid 1 / (1 + exp(slope (z - center))), overflow safe.
inline double sigmoid_gate(double z, double slope, double center) {
    const double a = slope * (z - center);
    if (a >= 0) {const double e = std::exp(-a); return e / (1 + e);}
    return 1 / (1 + std::exp(a));
}

inline double softplus(double x) {
    return std::max(x, 0.0) + std::log1p(std::exp(-std::abs(x)));
}

Result simulate(const Config& c, double y, double th, Lyap* lyap) {
    const int n = std::lround(c.horizon / c.dt);
    const double ld2 = c.ld*c.ld;
    const double ky = std::pow(c.wn/V, 2), kth = 2*c.zeta*c.wn/V;
    const double dky = ky - 2/ld2, dkth = kth - 2/c.ld;
    const double slope = 2*std::log((1-c.rho)/c.rho)/(c.eoff-c.eon);
    const double center = 0.5*(c.eon+c.eoff);
    const int n30 = std::lround(30/c.dt), n60 = std::lround(60/c.dt);
    int last_out = -1, sat = 0, tail_sat = 0, tail_n = 0;
    double max_y = std::abs(y), peak_raw = 0, net_angle = 0;
    double tail_min = y, tail_max = y;
    Result out{}; out[0] = out[1] = out[2] = -1;
    // Lyapunov function of Theorem 1:
    //   V = ln(1 + u) + dKy (Ld^2/2) I(u) + 1 - cos(e_theta),  u = (e_y/Ld)^2,
    // with I(u) = int_0^u sigma = u - [softplus(k(u - c)) - softplus(-k c)] / k
    // for the gated law, I(u) = u for the ungated law, and dKy = 0 for PP.
    const bool track = lyap != nullptr;
    const double cstar = 1 + std::log(2.0);
    const double dky_v = c.method == 0 ? 0.0 : dky;
    const double sp0 = softplus(-slope*center);
    auto lyapunov = [&](double yy, double tt) {
        const double u = yy*yy/ld2;
        const double integral = c.method == 3 ? u - (softplus(slope*(u-center)) - sp0)/slope : u;
        return std::log1p(u) + dky_v*0.5*ld2*integral + 1 - std::cos(tt);
    };
    int entry = -1, n_inc = 0, clipped_after = 0;
    double v_prev = 0, v_entry = 0, v_max_after = 0, max_dv = -1e300, v0 = 0;
    bool exited = false;
    // Analytically exact equilibria must not escape because sin(pi) rounds
    // to 1e-16. No other states or small perturbations are snapped to zero.
    const bool equilibrium = y == 0.0 && (th == 0.0 || th == -PI || th == PI);
    for (int i=0; i<=n; ++i) {
        if (std::abs(y)>Y_TOL || std::abs(th)>TH_TOL) last_out=i;
        auto settle = [&]() -> float {
            const double ts = (last_out+1)*c.dt;
            return i*c.dt-ts >= HOLD-1e-9 ? float(ts) : -1.f;
        };
        if (track) {
            const double v = lyapunov(y, th);
            if (i == 0) v0 = v;
            if (entry < 0 && v < cstar) {entry = i; v_entry = v; v_max_after = v;}
            else if (entry >= 0) {
                const double dv = v - v_prev;
                max_dv = std::max(max_dv, dv);
                if (dv > 0) ++n_inc;
                v_max_after = std::max(v_max_after, v);
                if (v >= cstar) exited = true;
            }
            v_prev = v;
        }
        if(i==n30) out[0]=settle();
        if(i==n60) out[1]=settle();
        if(i==n) {out[2]=settle(); break;}
        double s = std::sin(th);
        const double co = std::cos(th);
        if(equilibrium) s=0.0;
        double raw;
        if(c.method==1) raw=-V*(ky*y+kth*s);
        else {
            const double pp=-2*(y*co+c.ld*s)/(ld2+y*y);
            double sig=0;
            if(c.method==2) sig=1;
            if(c.method==3) {
                sig=sigmoid_gate(y*y/ld2, slope, center);
                if(c.gate_mode==1) {
                    // heading gate of ecpp.controllers.ecpp: relative error of sin
                    const double eps_psi = std::abs(th) <= 1e-12 ? 0.0
                        : std::abs(th - s) / std::max(std::abs(s), 1e-12);
                    sig*=sigmoid_gate(eps_psi, slope, center);
                }
            }
            raw=V*(pp-sig*(dky*y+dkth*s));
        }
        peak_raw=std::max(peak_raw, std::abs(raw));
        const bool clipped=std::abs(raw)>c.clip;
        sat+=clipped;
        if (track && entry >= 0) clipped_after += clipped;
        if(i*c.dt>=c.horizon-10-1e-9) {
            if(tail_n==0) tail_min=tail_max=y;
            tail_min=std::min(tail_min,y); tail_max=std::max(tail_max,y);
            tail_sat+=clipped; ++tail_n;
        }
        const double om=std::clamp(raw,-c.clip,c.clip);
        // speed regulation: the clipped omega with the speed lowered to realize kappa
        const double vk=(c.speed_reg && clipped) ? V*c.clip/std::abs(raw) : V;
        const double angle=om*c.dt;
        // Exact constant-twist unicycle update under sample-and-hold.
        // Midpoint/sinc avoids cancellation when omega approaches zero.
        const double h=0.5*angle;
        const double sinc=std::abs(h)<1e-5 ? 1-h*h/6+h*h*h*h/120 : std::sin(h)/h;
        if(!equilibrium) y+=vk*c.dt*std::sin(th+h)*sinc;
        th=wrap(th+angle); net_angle+=angle;
        max_y=std::max(max_y,std::abs(y));
    }
    out[3]=float(double(sat)/n); out[4]=float(max_y);
    out[5]=float(y); out[6]=float(th);
    out[7]=float(tail_min); out[8]=float(tail_max);
    out[9]=float(double(tail_sat)/std::max(1,tail_n));
    out[10]=float(net_angle/(2*PI)); out[11]=float(peak_raw);
    out[12]=equilibrium ? 1.f : 0.f;
    out[13]=float((last_out+1)*c.dt);
    if (track) {
        Lyap& l = *lyap;
        l[0] = float(v0);
        l[1] = entry >= 0 ? float(entry*c.dt) : -1.f;
        l[2] = entry >= 0 && max_dv > -1e299 ? float(max_dv) : 0.f;
        l[3] = entry >= 0 ? float(v_max_after - v_entry) : -1.f;
        l[4] = exited ? 1.f : 0.f;
        l[5] = float(clipped_after);
        l[6] = float(v_prev);
        l[7] = float(n_inc);
    }
    return out;
}

bool parse(const std::string& line, Config& c) {
    std::istringstream in(line);
    Config d; c = d;
    if(!(in>>c.name>>c.method>>c.ld>>c.wn>>c.zeta>>c.dt>>c.horizon
           >>c.ymin>>c.dy>>c.ny>>c.thmin>>c.dth>>c.nth)) return false;
    in >> std::ws;
    if(!in.eof() && !(in>>c.eon>>c.eoff>>c.rho>>c.gate_mode>>c.track>>c.speed_reg))
        return false;
    if(c.method < 0 || c.method > 3) return false;
    return true;
}

int main(int argc, char** argv) {
    if(argc!=3 && argc!=4) {
        std::cerr<<"usage: kernel config.tsv output_dir [points.tsv]\n"; return 2;
    }
    std::ifstream in(argv[1]); Config c;
    if(!in) return 3;
    std::vector<std::array<double,2>> points;
    if(argc==4) {
        std::ifstream p(argv[3]); double y,t;
        while(p>>y>>t) points.push_back({y,t*PI/180});
        if(points.empty()) return 4;
    }
    std::string line;
    while(std::getline(in, line)) {
        if(line.find_first_not_of(" \t\r") == std::string::npos) continue;
        if(!parse(line, c)) return 6;
        const bool track = c.track != 0 && (c.method == 0 || c.method == 2 || c.method == 3);
        const auto start=std::chrono::steady_clock::now();
        const long count=points.empty()?long(c.ny)*c.nth:points.size();
        std::vector<Result> results(count);
        std::vector<Lyap> lyaps(track ? count : 0);
        #pragma omp parallel for schedule(dynamic, 32)
        for(long j=0;j<count;++j) {
            const double y=points.empty()?c.ymin+(j/c.nth)*c.dy:points[j][0];
            const double th=points.empty()?(c.thmin+(j%c.nth)*c.dth)*PI/180:points[j][1];
            results[j]=simulate(c,y,th,track?&lyaps[j]:nullptr);
        }
        std::ofstream file(std::string(argv[2])+"/"+c.name+".bin",std::ios::binary);
        file.write(reinterpret_cast<const char*>(results.data()),count*sizeof(Result));
        if(!file) return 5;
        if(track) {
            std::ofstream lf(std::string(argv[2])+"/"+c.name+"_lyap.bin",std::ios::binary);
            lf.write(reinterpret_cast<const char*>(lyaps.data()),count*sizeof(Lyap));
            if(!lf) return 5;
        }
        long settled=0; for(auto& r:results) settled+=r[2]>=0;
        const double elapsed=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
        std::cout<<c.name<<" "<<settled<<"/"<<count<<" settled; "
                 <<std::fixed<<std::setprecision(2)<<elapsed<<" s\n"<<std::flush;
    }
}
