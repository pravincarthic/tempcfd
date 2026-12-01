// C interface of src/kernels.cu (device or host build of the same source).
#pragma once
extern "C" {
int pse_backend();
int pse_set_device(int local_rank);
void* pse_create(int Bmax, int ny, int nv, int m_nodes, int kryl_m);
void pse_destroy(void* h);
void pse_set_station(void* h, const double* J, const double* Jy, const double* Jx,
                     const double* d1, const double* d2, const double* Pn,
                     const double* Bw, const double* qref, const double* w,
                     const double* w2, int na, const int* active, const double* Tmap,
                     const double* col, int far_mode, const double* dpdq,
                     const double* rho, int kc, int ke, int iu, int iv, int iw,
                     int nonparallel, int mixed);
int pse_march(void* h, int B, const double* omega, const double* beta, const double* by,
              const double* bx, const double* s_stab, const double* alpha0,
              const double* ha, const double* past, const double* qstart, double cbl,
              double dx, double tol, int alpha_iter, double* alpha_out, double* q_out,
              double* diag_out, int* iters, int* flags);
int pse_solve(void* h, int B, const double* omega, const double* beta, const double* by,
              const double* bx, const double* s_stab, const double* alpha,
              const double* dadx, const int* m0, const int* neumann, const double* past,
              const double* forcing, double cbl, double* q_out, int* flags);
int pse_lst(void* h, int B, const double* omega, const double* beta, const double* by,
            const double* sigma, int k, int m, double c_lo, double c_hi, double ff_max,
            double pwall_min, double u_e, double newton_tol, int newton_it, double d_rel,
            double* alpha_out, double* q_out, double* diag_out);
int pse_lst_newton(void* h, int B, const double* omega, const double* beta,
                   const double* by, const double* alpha0, const double* qguess,
                   double u_e, double newton_tol, int newton_it, double d_rel,
                   double* alpha_out, double* q_out, double* diag_out);
int pse_farfield_rows(int m, const double* R0, const double* R1, const double* R2,
                      const double* col, double* C0);
int pse_eig_small(int n, const double* A, double* w, double* V);
}
