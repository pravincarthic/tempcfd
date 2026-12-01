"""ctypes front end of the C++/CUDA kernels in cpp/ (verification of the
C++ code against this Python reference; production runs use the
cpp/build/pse-nemo executables directly).

    cpp/build/libpse.so       g++ -fopenmp build   (make -C cpp)
    cpp/build/libpse_cuda.so  nvcc build for A100  (make -C cpp cuda)

One call per station marches a whole batch of modes (`NativeMarcher`), one
call finds the initial LST modes of a batch (`lst_batch`).  Python only
prepares per-station data; no Python runs inside the alpha iterations, the
Arnoldi process, the Newton polish or the far-field eigensolves.
"""
import ctypes as ct
import os
import subprocess
import numpy as np

from . import lst
from . import batched as bt
from .pse import PSEResult, bdf_coefficients
from . import jacobians as jac

_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.normpath(os.path.join(_HERE, os.pardir, "cpp"))
_BUILD = os.path.join(_SRC, "build")
_LIB = {}

_D = ct.POINTER(ct.c_double)
_I = ct.POINTER(ct.c_int)


def build_cpu(force=False):
    so = os.path.join(_BUILD, "libpse.so")
    cmd = ["make", "-s", "-C", _SRC, "build/libpse.so"]
    if force:
        cmd.insert(1, "-B")
    subprocess.check_call(cmd)
    return so


def load(kind=None):
    """kind: 'cpu' | 'cuda' (default: PSE_NATIVE env, else cuda if the
    library exists, else cpu)."""
    kind = kind or os.environ.get("PSE_NATIVE") or (
        "cuda" if os.path.exists(os.path.join(_BUILD, "libpse_cuda.so"))
        else "cpu")
    if kind in _LIB:
        return _LIB[kind]
    so = build_cpu() if kind == "cpu" else \
        os.path.join(_BUILD, "libpse_cuda.so")
    lib = ct.CDLL(so)
    lib.pse_create.restype = ct.c_void_p
    lib.pse_create.argtypes = [ct.c_int] * 5
    lib.pse_destroy.argtypes = [ct.c_void_p]
    lib.pse_set_station.argtypes = [ct.c_void_p] + [_D] * 10 + \
        [ct.c_int, _I, _D, _D, ct.c_int, _D, _D] + [ct.c_int] * 7
    lib.pse_march.argtypes = [ct.c_void_p, ct.c_int] + [_D] * 9 + \
        [ct.c_double] * 3 + [ct.c_int] + [_D] * 3 + [_I, _I]
    lib.pse_march.restype = ct.c_int
    lib.pse_lst.argtypes = [ct.c_void_p, ct.c_int] + [_D] * 4 + \
        [ct.c_int, ct.c_int] + [ct.c_double] * 6 + [ct.c_int, ct.c_double] + \
        [_D] * 3
    lib.pse_lst.restype = ct.c_int
    lib.pse_farfield_rows.argtypes = [ct.c_int] + [_D] * 5
    lib.pse_eig_small.argtypes = [ct.c_int] + [_D] * 3
    lib.pse_backend.restype = ct.c_int
    lib.pse_set_device.argtypes = [ct.c_int]
    lib.pse_set_device.restype = ct.c_int
    _LIB[kind] = lib
    return lib


def _p(a, t=_D):
    return a.ctypes.data_as(t)


def _c(a, dtype=np.float64):
    return np.ascontiguousarray(a, dtype=dtype)


# --------------------------------------------------------------- testing
def eig_small(A, kind="cpu"):
    lib = load(kind)
    n = A.shape[0]
    A = _c(A, complex)
    w = np.zeros(n, complex)
    V = np.zeros((n, n), complex)
    r = lib.pse_eig_small(n, _p(A), _p(w), _p(V))
    return w, V, r


def farfield_rows(R0, R1, R2, col, kind="cpu"):
    lib = load(kind)
    m = R0.shape[0]
    C0 = np.zeros((m, m), complex)
    fb = lib.pse_farfield_rows(m, _p(_c(R0, complex)), _p(_c(R1, complex)),
                               _p(_c(R2, complex)), _p(_c(col)), _p(C0))
    return C0, fb


# ------------------------------------------------------------ the solver
class NativeMarcher:
    """Drop-in for LockstepMarcher.march using the compiled kernels."""

    def __init__(self, solver, bmax=64, kind=None, krylov=60, local_rank=0):
        self.s = solver
        self.lib = load(kind)
        if self.lib.pse_backend() == 1:
            self.device = self.lib.pse_set_device(int(local_rank))
            if self.device < 0:
                raise RuntimeError("pse_native CUDA build but no CUDA device")
        bf = solver.bf
        self.ny, self.nv = bf.grid.ny, solver.model.nv
        self.band = bt.NodeBand(self.ny, self.nv)
        self.d1 = _c(self.band.offsets(bf.grid.D1))
        self.d2 = _c(self.band.offsets(bf.grid.D2))
        self.bmax = int(bmax)
        self.krylov = int(krylov)
        self.h = self.lib.pse_create(self.bmax, self.ny, self.nv, bt.M_NODES,
                                     self.krylov)
        if not self.h:
            raise MemoryError("pse_create failed")

    def __del__(self):
        if getattr(self, "h", None):
            self.lib.pse_destroy(self.h)
            self.h = None

    @property
    def backend(self):
        return "cuda" if self.lib.pse_backend() == 1 else "cpu"

    # -------------------------------------------------------- station data
    def set_station(self, i, nonparallel):
        s = self.s
        bf, g, opt = s.bf, s.bf.grid, s.opt
        ny, nv = self.ny, self.nv
        ops, q = s.cache.ops(i, nonparallel=nonparallel)
        bc = s.bcop(i, ops, q)
        ue, Te = bf.edge["u_e"][i], bf.edge["T_e"][i]
        stack = lambda d: _c(np.stack([d[k] for k in jac.KEYS]))  # noqa
        J, Jy, Jx = stack(ops.J), stack(ops.dJdy), stack(ops.dJdx)
        P = _c(bt.sparse_to_offsets(bc.P, ny, nv)[:, 4].real)
        Bsp = bc.B_wall if opt.far == "asymptotic" else bc.B
        Bw = _c(bt.sparse_to_offsets(Bsp, ny, nv).real)
        qref = _c(lst.reference_values(s.model, q, ue, Te))
        w2 = _c(1.0 / qref ** 2)
        act = np.array(bc.active, dtype=np.int32)
        Tm = _c(bc.Tmap)
        col = _c(bc.col)
        dpdq = _c(lst.pressure_gradient_matrix(s.model, q))
        rho = _c(q[:s.model.ns].sum(axis=0))
        d99 = bf.edge["delta99"][i]
        kc = int(np.searchsorted(g.y, 4.0 * d99))
        ke = int(np.searchsorted(g.y, 2.0 * d99))
        gm = s.model.gas
        self._keep = (J, Jy, Jx, P, Bw, qref, w2, act, Tm, col, dpdq, rho)
        self.lib.pse_set_station(
            self.h, _p(J), _p(Jy), _p(Jx), _p(self.d1), _p(self.d2), _p(P),
            _p(Bw), _p(qref), _p(_c(g.w)), _p(w2), len(act), _p(act, _I),
            _p(Tm), _p(col), 1 if opt.far == "asymptotic" else 0, _p(dpdq),
            _p(rho), kc, ke, gm.i_u, gm.i_v, gm.i_w, int(bool(nonparallel)),
            int(bool(opt.mixed_derivatives)))
        return q, ue, Te

    def _span(self, i, modes):
        sp = [self.s.spanwise(i, m[1], m[2]) for m in modes]
        return (_c(np.array([t[0] for t in sp])), _c(np.array([t[1] for t in sp])),
                _c(np.array([t[2] for t in sp])))

    # ----------------------------------------------------------- LST start
    def lst_batch(self, i0, modes, c_guess=0.92, growth_guess=0.02, k=25,
                  ff_max=1e-3, c_band=(0.6, 1.1), newton_it=30,
                  newton_tol=1e-9, d_rel=1e-6):
        """lst.find_second_mode for a batch.  Returns list of
        (alpha, vector, diag) or None."""
        bf = self.s.bf
        out = []
        for c0 in range(0, len(modes), self.bmax):
            chunk = modes[c0:c0 + self.bmax]
            B = len(chunk)
            q, ue, Te = self.set_station(i0, nonparallel=False)
            b, by, _ = self._span(i0, chunk)
            om = _c([2 * np.pi * m[0] for m in chunk])
            sig = (om / (c_guess * ue) * (1.0 - 1j * growth_guess)).astype(complex)
            a = np.zeros(B, complex)
            V = np.zeros((B, self.ny * self.nv), complex)
            dg = np.zeros((B, 8))
            r = self.lib.pse_lst(self.h, B, _p(om), _p(b), _p(by), _p(_c(sig, complex)),
                                 int(k), self.krylov, c_band[0], c_band[1],
                                 ff_max, 0.3, ue, newton_tol, int(newton_it),
                                 d_rel, _p(a), _p(V), _p(dg))
            if r != 0:
                raise RuntimeError("pse_lst failed (%d)" % r)
            for kk in range(B):
                if dg[kk, 0] < 0.5:
                    out.append(None)
                    continue
                d = dict(alpha=a[kk], converged=bool(dg[kk, 1] > 0.5),
                         res=dg[kk, 2], far_fraction=dg[kk, 3],
                         p_wall=dg[kk, 4], n_pmin=int(dg[kk, 5]),
                         c_phase=dg[kk, 6])
                out.append((a[kk], V[kk].copy(), d))
        return out

    # --------------------------------------------------------------- march
    def march(self, modes, i0=0, i1=None, c_guess=0.92, mode_check=True,
              start=None):
        s = self.s
        bf, g, opt = s.bf, s.bf.grid, s.opt
        n = self.ny * self.nv
        i1 = bf.nx - 1 if i1 is None else i1
        if len(modes) > self.bmax:
            out = []
            for c0 in range(0, len(modes), self.bmax):
                out += self.march(modes[c0:c0 + self.bmax], i0, i1, c_guess,
                                  mode_check)
            return out
        found = start if start is not None else self.lst_batch(i0, modes, c_guess)
        res, state = [], []
        ops, q = s.cache.ops(i0, nonparallel=False)
        ue, Te = bf.edge["u_e"][i0], bf.edge["T_e"][i0]
        w2 = s._w2(q, ue, Te)
        for (f, beta, n_az), fd in zip(modes, found):
            r = PSEResult()
            r.f_hz, r.beta, r.n_az = f, beta, n_az
            res.append(r)
            if fd is None:
                r.ok = False
                r.message = "no discrete mode found at the initial station"
                state.append(None)
                continue
            alpha, qh, dg = fd
            qh = qh / np.sqrt(np.abs(s._inner(qh, qh, w2)))
            amp = s.energy(qh, q)
            r.append(x=bf.x[i0], alpha=alpha, sigma=-alpha.imag, N=0.0,
                     N_alpha=0.0, amplitude=amp,
                     c_phase=2 * np.pi * f / alpha.real / ue)
            r.diag.append(dg)
            if opt.store_modes:
                r.modes.append(qh.copy())
            state.append(dict(alpha=alpha, hq=[qh], ha=[alpha], N=0.0, Na=0.0))
        alive = [k for k in range(len(modes)) if state[k] is not None]
        hist_x = [bf.x[i0]]
        for i in range(i0 + 1, i1 + 1):
            if not alive:
                break
            self._step(i, modes, alive, state, res, hist_x, mode_check)
            hist_x.append(bf.x[i])
            if len(hist_x) > 3:
                hist_x.pop(0)
            alive = [k for k in alive if res[k].ok]
        return [r.finalize() for r in res]

    def _step(self, i, modes, alive, state, res, hist_x, mode_check):
        s = self.s
        bf, g, opt = s.bf, s.bf.grid, s.opt
        n = self.ny * self.nv
        B = len(alive)
        dx = bf.x[i] - bf.x[i - 1]
        q, ue, Te = self.set_station(i, nonparallel=opt.nonparallel)
        sub = [modes[k] for k in alive]
        b, by, bx = self._span(i, sub)
        om = _c([2 * np.pi * m[0] for m in sub])
        order = min(opt.order, len(state[alive[0]]["hq"]))
        cb = bdf_coefficients(hist_x[-order:] + [bf.x[i]], order)
        a0 = _c([state[k]["alpha"] for k in alive], complex)
        ha = _c([state[k]["ha"][-1] for k in alive], complex)
        past = _c(sum(cb[m] * np.stack([state[k]["hq"][-order + m] for k in alive])
                      for m in range(order)), complex)
        qs = _c(np.stack([state[k]["hq"][-1] for k in alive]), complex)
        sst = np.zeros(B)
        if opt.stabilize > 0.0:
            sst = opt.stabilize * np.maximum(
                0.5 / np.maximum(np.abs(a0.real), 1e-12) - dx, 0.0)
        a = np.zeros(B, complex)
        qo = np.zeros((B, n), complex)
        dg = np.zeros((B, 4))
        its = np.zeros(B, np.int32)
        fl = np.zeros(B, np.int32)
        r = self.lib.pse_march(self.h, B, _p(om), _p(b), _p(by), _p(bx),
                               _p(_c(sst)), _p(a0), _p(ha), _p(past), _p(qs),
                               float(cb[-1]), float(dx), float(opt.alpha_tol),
                               int(opt.alpha_iter), _p(a), _p(qo), _p(dg),
                               _p(its, _I), _p(fl, _I))
        if r != 0:
            raise RuntimeError("pse_march failed (%d)" % r)
        for nn, k in enumerate(alive):
            st, rr = state[k], res[k]
            ak = complex(a[nn])
            qk = qo[nn].copy()
            if opt.stabilize <= 0.0 and dx < opt.min_step_factor / max(
                    abs(st["alpha"].real), 1e-12):
                rr.message = ("dx=%g < 1/|alpha_r| at x=%g: residual "
                              "ellipticity not suppressed (set "
                              "pse.stabilize)" % (dx, bf.x[i]))
            amp_new = dg[nn, 0] if opt.energy_norm != "umax" else s.energy(qk, q)
            sigma = -ak.imag + np.log(max(amp_new, 1e-300)
                                      / max(rr.amplitude[-1], 1e-300)) / dx
            st["N"] += sigma * dx
            st["Na"] += -0.5 * (ak.imag + st["alpha"].imag) * dx
            st["alpha"] = ak
            st["hq"].append(qk)
            st["ha"].append(ak)
            if len(st["hq"]) > 3:
                st["hq"].pop(0)
                st["ha"].pop(0)
            rr.append(x=bf.x[i], alpha=ak, sigma=sigma, N=st["N"],
                      N_alpha=st["Na"], amplitude=amp_new,
                      c_phase=om[nn] / ak.real / ue)
            d = dict(far_fraction=dg[nn, 1], p_wall=dg[nn, 2],
                     n_pmin=int(dg[nn, 3]))
            rr.diag.append(d)
            if opt.store_modes:
                rr.modes.append(qk)
            if mode_check and (d["far_fraction"] > 1e-2 or d["p_wall"] < 0.2):
                rr.ok = False
                rr.message = ("mode lost at x=%g (far_fraction=%.2e, "
                              "p_wall=%.2f)" % (bf.x[i], d["far_fraction"],
                                                d["p_wall"]))
