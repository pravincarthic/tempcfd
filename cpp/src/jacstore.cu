// Jacobians of every station: one CUDA kernel (thread per node x
// perturbation x station) or an OpenMP loop over the same tasks.
#include "pse/solver.hpp"
#include <cstring>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#endif

namespace pse {

struct JTask {
    int nx, ny, nv;
    double floor;
    const double *q, *qx, *qy, *qz;   // [nx][nv][ny]
    const MetricPt* met;              // [nx][ny]
    double* J;                        // [nx][17][ny][nv][nv]
};

HD inline void jtask(const Gas& g, const Model& md, const JTask& t, size_t id) {
    const int nv = t.nv, ny = t.ny, np = 4 * nv;
    int pt = (int)(id % np);
    int j = (int)((id / np) % ny);
    int i = (int)(id / ((size_t)np * ny));
    double a[NVM], b[NVM], c[NVM], d[NVM];
    size_t o = (size_t)i * nv * ny;
    double rho = 0;
    for (int s = 0; s < g.ns; ++s) rho += t.q[o + (size_t)s * ny + j];
    for (int k = 0; k < nv; ++k) {
        a[k] = t.q[o + (size_t)k * ny + j];
        if (k < g.ns && a[k] < t.floor * rho) a[k] = t.floor * rho;
        b[k] = t.qx[o + (size_t)k * ny + j];
        c[k] = t.qy[o + (size_t)k * ny + j];
        d[k] = t.qz[o + (size_t)k * ny + j];
    }
    jacobian_task(g, md, a, b, c, d, t.met[(size_t)i * ny + j], j, ny, pt,
                  t.J + (size_t)i * NKEYS * ny * nv * nv);
}

#ifdef __CUDACC__
__global__ void k_jac(const Gas* g, Model md, JTask t, size_t ntask) {
    size_t id = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (id < ntask) jtask(*g, md, t, id);
}
#endif

void compute_jacobian_store(const BaseFlow& bf, const Model& md, double floor, double* J,
                            int rank, int nranks) {
    const int nx = bf.nx, ny = bf.ny, nv = bf.nv;
    std::vector<MetricPt> met((size_t)nx * ny), m;
    Vec r;
    for (int i = 0; i < nx; ++i) {
        bf.geo.metric(i, bf.grid.y, m, r);
        std::copy(m.begin(), m.end(), met.begin() + (size_t)i * ny);
    }
    const size_t JS1 = (size_t)NKEYS * ny * nv * nv;
    std::vector<int> mine;
    for (int i = rank; i < nx; i += nranks) mine.push_back(i);
    if (mine.empty()) return;
    const int nm = (int)mine.size();
    // tasks over the stations of this rank (compacted)
    size_t ntask = (size_t)nm * ny * 4 * nv;
    std::vector<double> qs((size_t)nm * nv * ny), qxs(qs.size()), qys(qs.size()), qzs(qs.size());
    std::vector<MetricPt> ms((size_t)nm * ny);
    for (int k = 0; k < nm; ++k) {
        size_t o = (size_t)mine[k] * nv * ny, d = (size_t)k * nv * ny;
        std::copy(bf.q.begin() + o, bf.q.begin() + o + (size_t)nv * ny, qs.begin() + d);
        std::copy(bf.qx.begin() + o, bf.qx.begin() + o + (size_t)nv * ny, qxs.begin() + d);
        std::copy(bf.qy.begin() + o, bf.qy.begin() + o + (size_t)nv * ny, qys.begin() + d);
        std::copy(bf.qz.begin() + o, bf.qz.begin() + o + (size_t)nv * ny, qzs.begin() + d);
        std::copy(met.begin() + (size_t)mine[k] * ny, met.begin() + (size_t)(mine[k] + 1) * ny,
                  ms.begin() + (size_t)k * ny);
    }
    std::vector<double> Jl((size_t)nm * JS1, 0.0);
    const size_t JS = Jl.size();
#ifdef __CUDACC__
    size_t QS = sizeof(double) * nm * nv * ny;
    double *dq, *dqx, *dqy, *dqz, *dJ;
    MetricPt* dm;
    Gas* dg;
    cudaMalloc(&dq, QS); cudaMalloc(&dqx, QS); cudaMalloc(&dqy, QS); cudaMalloc(&dqz, QS);
    cudaMalloc(&dm, sizeof(MetricPt) * ms.size());
    cudaMalloc(&dJ, sizeof(double) * JS);
    cudaMalloc(&dg, sizeof(Gas));
    cudaMemcpy(dq, qs.data(), QS, cudaMemcpyHostToDevice);
    cudaMemcpy(dqx, qxs.data(), QS, cudaMemcpyHostToDevice);
    cudaMemcpy(dqy, qys.data(), QS, cudaMemcpyHostToDevice);
    cudaMemcpy(dqz, qzs.data(), QS, cudaMemcpyHostToDevice);
    cudaMemcpy(dm, ms.data(), sizeof(MetricPt) * ms.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dg, &bf.gas, sizeof(Gas), cudaMemcpyHostToDevice);
    cudaMemset(dJ, 0, sizeof(double) * JS);
    JTask t{nm, ny, nv, floor, dq, dqx, dqy, dqz, dm, dJ};
    int nt = 64;
    k_jac<<<(unsigned)((ntask + nt - 1) / nt), nt>>>(dg, md, t, ntask);
    cudaMemcpy(Jl.data(), dJ, sizeof(double) * JS, cudaMemcpyDeviceToHost);
    cudaFree(dq); cudaFree(dqx); cudaFree(dqy); cudaFree(dqz);
    cudaFree(dm); cudaFree(dJ); cudaFree(dg);
#else
    JTask t{nm, ny, nv, floor, qs.data(), qxs.data(), qys.data(), qzs.data(), ms.data(),
            Jl.data()};
    const Gas& g = bf.gas;
#pragma omp parallel for schedule(dynamic, 64)
    for (long long id = 0; id < (long long)ntask; ++id) jtask(g, md, t, (size_t)id);
#endif
    for (int k = 0; k < nm; ++k)
        std::copy(Jl.begin() + (size_t)k * JS1, Jl.begin() + (size_t)(k + 1) * JS1,
                  J + (size_t)mine[k] * JS1);
}

}  // namespace pse
