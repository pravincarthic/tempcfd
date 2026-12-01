// Core definitions shared by host and device code.
//
// One source, two builds: nvcc (CUDA, A100 sm_80) or a host C++ compiler.
//   HD   functions callable on host and device (pure math, physics)
//   DEV  block-cooperative routines (device only under CUDA)
//   SYNC block barrier (no-op on the host, where a "block" is one thread)
#pragma once
#include <cmath>
#include <cstddef>
#include <cstdint>

#ifdef __CUDACC__
#define HD __host__ __device__
#define DEV __device__
#define SYNC() __syncthreads()
#else
#define HD
#define DEV
#define SYNC()
#endif

namespace pse {

// ------------------------------------------------------------------ complex
// Complex numbers carry the complex-step derivative through every physics
// routine; all functions below are analytic.
struct cd {
    double r, i;
};
HD inline cd C(double r, double i = 0.0) { cd z; z.r = r; z.i = i; return z; }
HD inline cd operator+(cd a, cd b) { return C(a.r + b.r, a.i + b.i); }
HD inline cd operator-(cd a, cd b) { return C(a.r - b.r, a.i - b.i); }
HD inline cd operator-(cd a) { return C(-a.r, -a.i); }
HD inline cd operator*(cd a, cd b) { return C(a.r * b.r - a.i * b.i, a.r * b.i + a.i * b.r); }
HD inline cd operator*(double s, cd a) { return C(s * a.r, s * a.i); }
HD inline cd operator*(cd a, double s) { return C(s * a.r, s * a.i); }
HD inline cd operator+(cd a, double s) { return C(a.r + s, a.i); }
HD inline cd operator+(double s, cd a) { return C(a.r + s, a.i); }
HD inline cd operator-(cd a, double s) { return C(a.r - s, a.i); }
HD inline cd operator-(double s, cd a) { return C(s - a.r, -a.i); }
HD inline cd conjg(cd a) { return C(a.r, -a.i); }
HD inline double cabs2(cd a) { return a.r * a.r + a.i * a.i; }
HD inline double cabsv(cd a) { return hypot(a.r, a.i); }
HD inline cd operator/(cd a, cd b) {
    if (fabs(b.r) >= fabs(b.i)) {
        double t = b.i / b.r, d = b.r + b.i * t;
        return C((a.r + a.i * t) / d, (a.i - a.r * t) / d);
    }
    double t = b.r / b.i, d = b.r * t + b.i;
    return C((a.r * t + a.i) / d, (a.i * t - a.r) / d);
}
HD inline cd operator/(cd a, double s) { return C(a.r / s, a.i / s); }
HD inline cd operator/(double s, cd b) { return C(s) / b; }
HD inline cd& operator+=(cd& a, cd b) { a.r += b.r; a.i += b.i; return a; }
HD inline cd& operator-=(cd& a, cd b) { a.r -= b.r; a.i -= b.i; return a; }
HD inline cd& operator*=(cd& a, cd b) { a = a * b; return a; }
HD inline cd& operator*=(cd& a, double s) { a.r *= s; a.i *= s; return a; }
HD inline cd& operator+=(cd& a, double s) { a.r += s; return a; }

HD inline cd cexp(cd z) { double e = exp(z.r); return C(e * cos(z.i), e * sin(z.i)); }
HD inline cd clog(cd z) { return C(log(cabsv(z)), atan2(z.i, z.r)); }
HD inline cd csqrt(cd z) {
    double m = cabsv(z);
    if (m == 0.0) return C(0.0);
    double sr = sqrt(0.5 * (m + fabs(z.r)));
    double si = 0.5 * z.i / sr;
    if (z.r >= 0.0) return C(sr, si);
    return C(fabs(si), z.i >= 0.0 ? sr : -sr);
}
HD inline cd cpow(cd z, double p) {
    if (p == 0.0) return C(1.0);
    if (p == 1.0) return z;
    if (p == 2.0) return z * z;
    if (p == 0.5) return csqrt(z);
    return cexp(p * clog(z));
}
HD inline cd sq(cd z) { return z * z; }

const double PI = 3.14159265358979323846;

// ----------------------------------------------------- cooperative blocks
#define NT_MAX 256
struct Blk {
    int tid, nt;
    double* sv;
    int* si;
    cd* sc;
};

DEV inline cd blk_sum(Blk& b, cd v) {
    b.sc[b.tid] = v;
    SYNC();
    for (int s = 1; s < b.nt; s <<= 1) {
        if ((b.tid % (2 * s)) == 0 && b.tid + s < b.nt) b.sc[b.tid] += b.sc[b.tid + s];
        SYNC();
    }
    cd r = b.sc[0];
    SYNC();
    return r;
}
DEV inline double blk_max(Blk& b, double v) {
    b.sv[b.tid] = v;
    SYNC();
    for (int s = 1; s < b.nt; s <<= 1) {
        if ((b.tid % (2 * s)) == 0 && b.tid + s < b.nt && b.sv[b.tid + s] > b.sv[b.tid])
            b.sv[b.tid] = b.sv[b.tid + s];
        SYNC();
    }
    double r = b.sv[0];
    SYNC();
    return r;
}
DEV inline int blk_argmax(Blk& b, double v, int idx) {
    b.sv[b.tid] = v;
    b.si[b.tid] = idx;
    SYNC();
    for (int s = 1; s < b.nt; s <<= 1) {
        if ((b.tid % (2 * s)) == 0 && b.tid + s < b.nt) {
            double w = b.sv[b.tid + s];
            int k = b.si[b.tid + s];
            if (w > b.sv[b.tid] || (w == b.sv[b.tid] && k < b.si[b.tid])) {
                b.sv[b.tid] = w;
                b.si[b.tid] = k;
            }
        }
        SYNC();
    }
    int r = b.si[0];
    SYNC();
    return r;
}

}  // namespace pse
