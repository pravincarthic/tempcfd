"""The C++/CUDA code (cpp/, CPU build) against the Python reference.

The production path is the cpp/build/pse-nemo executable; this file checks
its pieces through the C entry points of cpp/src/capi.cpp and the whole
executable against pse.driver."""
import ctypes as ct
import json
import os
import subprocess
import sys

import numpy as np
import pytest

from pse import jacobians as jac
from pse import native

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
D = ct.POINTER(ct.c_double)
I = ct.POINTER(ct.c_int)
F = np.array([155e3, 170e3])


@pytest.fixture(scope="module")
def lib():
    return ct.CDLL(native.build_cpu())


def _p(a, t=D):
    return a.ctypes.data_as(t)


def _sim_args(gas, edge):
    x = np.linspace(0.6, 0.9, 7)
    Y = np.zeros(gas.ns)
    Y[gas.names.index("N2")] = 0.767
    Y[gas.names.index("O2")] = 0.233
    return x, Y, edge["M_e"], edge["T_e"], edge["p_e"]


def test_jacobians(lib, bf_small, model):
    i = 3
    q, qx, qy, qz = bf_small.station(i)
    m = bf_small.metric(i)
    ny, nv = bf_small.ny, model.nv
    model.gas.anchor(q[:model.ns], q[model.gas.i_T], q[model.gas.i_Tv])
    ref = jac.flux_jacobians(model, q, qx, qy, qz, m)
    met = np.ascontiguousarray(np.vstack([np.broadcast_to(getattr(m, k), (ny,))
                                          for k in ("l", "kap", "a_s", "a_n", "dl_ds")]))
    J = np.zeros((len(jac.KEYS), ny, nv, nv))
    c = [np.ascontiguousarray(a, float) for a in (q, qx, qy, qz)]
    lib.pse_jacobians(0, 0, 0, 0, 1, 1, 1, ny, *[_p(a) for a in c], _p(met), _p(J))
    for k, key in enumerate(jac.KEYS):
        sc = max(np.abs(ref[key]).max(), 1e-300)
        assert np.abs(J[k] - ref[key]).max() < 1e-11 * sc, key


def test_similarity(lib, gas, edge, bf_small):
    x, Y, Me, Te, pe = _sim_args(gas, edge)
    q = np.zeros((7, gas.nv, 101))
    y = np.zeros(101)
    e = np.zeros((7, 4))
    lib.pse_similarity(0, 0, 7, _p(x), ct.c_double(Me), ct.c_double(Te), ct.c_double(pe),
                       _p(Y), ct.c_double(1000.0), 1, ct.c_double(np.radians(7.0)), 101,
                       _p(q), _p(y), _p(e))
    sc = np.abs(bf_small.q).max(axis=(0, 2))[None, :, None] + 1e-300
    assert np.abs((q - bf_small.q) / sc).max() < 1e-8
    assert np.allclose(e[:, 0], bf_small.edge["u_e"], rtol=1e-10)


@pytest.mark.parametrize("lst_only", [0, 1])
def test_march_and_lst(lib, gas, edge, bf_small, model, lst_only):
    from pse.pse import PSESolver, PSEOptions
    x, Y, Me, Te, pe = _sim_args(gas, edge)
    nst = 7
    a = np.zeros((2, nst, 2))
    N = np.zeros((2, nst))
    L = np.zeros(2, np.int32)
    lib.pse_cpp_march(0, 0, 7, _p(x), ct.c_double(Me), ct.c_double(Te), ct.c_double(pe),
                      _p(Y), ct.c_double(1000.0), ct.c_double(np.radians(7.0)), 101, 2,
                      _p(F), nst - 1, 12, lst_only, _p(a), _p(N), _p(L, I))
    s = PSESolver(bf_small, model, options=PSEOptions(alpha_iter=12))
    s.share_jacobians()
    for k, f in enumerate(F):
        r = s.lst_march(f) if lst_only else s.march(f)
        assert L[k] == len(r.x)
        ac = a[k, :L[k], 0] + 1j * a[k, :L[k], 1]
        assert np.abs(ac - r.alpha).max() < 1e-9 * abs(r.alpha[0])
        assert np.abs(N[k, :L[k]] - r.N).max() < 1e-7


def test_npse(lib, gas, edge, bf_small, model):
    from pse.npse import NPSESolver, NPSEOptions
    x, Y, Me, Te, pe = _sim_args(gas, edge)
    out = np.zeros((7, 3, 3))
    n = lib.pse_cpp_npse(7, _p(x), ct.c_double(Me), ct.c_double(Te), ct.c_double(pe), _p(Y),
                         ct.c_double(1000.0), ct.c_double(np.radians(7.0)), 101,
                         ct.c_double(165e3), ct.c_double(1e-3), 2, 3, _p(out))
    s = NPSESolver(bf_small, model, options=NPSEOptions(n_harmonics=2, order=2))
    r = s.march_nonlinear(165e3, amplitudes={(1, 0): 1e-3}, i1=3)
    assert n == 4
    for k, mn in enumerate([(1, 0), (2, 0), (0, 0)]):
        ac = out[:n, k, 0] + 1j * out[:n, k, 1]
        assert np.abs(ac - r["alpha"][mn]).max() < 1e-8 * abs(r["alpha"][(1, 0)][0])
        assert np.allclose(out[1:n, k, 2], r["u_max"][mn][1:], rtol=1e-6)


def test_delaunay_matches_qhull(lib):
    from scipy.spatial import Delaunay
    P = np.random.default_rng(0).random((3000, 2))
    x, y = (np.ascontiguousarray(P[:, k]) for k in (0, 1))
    T = np.zeros(6 * len(P), np.int32)
    nt = lib.pse_cpp_delaunay(len(P), _p(x), _p(y), _p(T, I))
    mine = set(tuple(sorted(t)) for t in T[:3 * nt].reshape(-1, 3))
    ref = set(tuple(sorted(t)) for t in Delaunay(P).simplices)
    assert mine == ref


def test_su2_baseflow(lib, tmp_path, bf_small, gas):
    """Jittered mesh points (no cocircular cells, so the Delaunay
    triangulation is unique and both codes interpolate on the same
    triangles); defaults: automatic y range, GCV wall smoothing."""
    sys.path.insert(0, HERE)
    from su2_fixture import build_case
    from pse.su2 import su2_baseflow, read_solution, write_csv
    mesh, sol = build_case(str(tmp_path), bf_small, ns_cells=40, nn_cells=70)
    f = read_solution(sol)
    rng = np.random.default_rng(5)
    n = len(f["x"])
    jit = (np.arange(n) % 71 > 0) & (np.arange(n) % 71 < 70)
    f["x"] = f["x"] + jit * 1e-7 * rng.standard_normal(n)
    f["y"] = f["y"] + jit * 1e-9 * rng.standard_normal(n)
    del f["PointID"]
    write_csv(sol, f, order=list(f))
    x = np.linspace(0.65, 0.85, 4)
    ref = su2_baseflow(gas, sol, x, mesh=mesh, ny=101, s0=0.6, smooth=1)
    q = np.zeros((4, gas.nv, 101))
    geo = np.zeros((4, 5))
    gr = np.zeros(2)
    rc = lib.pse_cpp_su2(sol.encode(), mesh.encode(), 4, _p(x), 101, ct.c_double(0.6),
                         ct.c_double(-1), ct.c_double(-1), 1, _p(q), _p(geo), _p(gr))
    assert rc == 0
    assert np.allclose(gr, [ref.grid.y_max, ref.grid.y_half], rtol=1e-6)
    g = ref.geometry
    assert np.abs(geo[:, :2] - np.column_stack([g.xw, g.yw])).max() < 1e-7
    sc = np.abs(ref.q).max(axis=(0, 2))[None, :, None] + 1e-300
    assert np.abs((q - ref.q) / sc).max() < 1e-5


def test_executable_matches_driver(tmp_path):
    exe = os.path.join(ROOT, "cpp", "build", "pse-nemo")
    subprocess.check_call(["make", "-s", "-C", os.path.join(ROOT, "cpp"), "build/pse-nemo"])
    cfg = {"baseflow": {"x_start": 0.6, "x_end": 0.9, "n_stations": 7, "ny": 101},
           "modes": {"f_min_hz": 150e3, "f_max_hz": 170e3, "n_frequencies": 2},
           "pse": {"alpha_iter": 12},
           "parallel": {"batch": 2, "lockstep": False, "native": False},
           "output": {"file": "pse_modes.npz", "save_baseflow": False}}
    path = str(tmp_path / "c.json")
    with open(path, "w") as f:
        json.dump(cfg, f)
    subprocess.check_call([exe, path, "-o", str(tmp_path / "cpp")], stdout=subprocess.DEVNULL)
    from pse import driver
    driver.main([path, "-o", str(tmp_path / "py")])
    a = np.load(str(tmp_path / "py" / "pse_modes.npz"))
    b = np.load(str(tmp_path / "cpp" / "pse_modes.npz"))
    assert sorted(a.files) == sorted(b.files)
    for k in a.files:
        if k == "meta" or k.endswith("seconds"):
            continue
        if a[k].dtype.kind in "fc" and a[k].size:
            assert np.allclose(a[k], b[k], rtol=1e-6, atol=1e-6), k
        else:
            assert np.array_equal(a[k], b[k]), k
