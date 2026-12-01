"""The compiled kernels (native/pse_native.cu, CPU build) against the
Python reference.  The CUDA build is the same source."""
import numpy as np
import pytest

from pse import bcs, lst, native
from pse.pse import PSESolver, PSEOptions

F = (155e3, 170e3)


@pytest.fixture(scope="module")
def solver(bf_small, model):
    s = PSESolver(bf_small, model, options=PSEOptions(alpha_iter=12))
    s.share_jacobians()
    return s


def test_small_eigensolver():
    rng = np.random.default_rng(1)
    for n in (6, 24, 60):
        A = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
        w, V, r = native.eig_small(A)
        assert r == 0
        ref = np.linalg.eigvals(A)
        assert max(min(abs(ref - x)) for x in w) < 1e-11 * np.abs(ref).max()
        assert np.abs(A @ V - V * w).max() < 1e-12 * np.abs(A).max()


def test_farfield_rows_match_python(solver):
    ops, q = solver.cache.ops(3)
    bc = solver.bcop(3, ops, q)
    for a in (355 - 7j, 300 - 5j):
        R = bc.reduce_far(*ops.farfield_coefficients(a, 0.0, 2 * np.pi * 165e3))
        C0r, _ = bcs.farfield_rows(*R, col=bc.col[bc.active])
        C0n, fb = native.farfield_rows(*R, bc.col[bc.active])
        assert fb == 0
        assert np.abs(C0n - C0r).max() < 1e-8 * np.abs(C0r).max()


def test_native_lst_start_matches_find_second_mode(solver):
    nm = native.NativeMarcher(solver, bmax=4, kind="cpu")
    got = nm.lst_batch(0, [(f, 0.0, None) for f in F])
    for f, g in zip(F, got):
        ref = solver.initial_mode(f)
        assert g is not None and g[2]["converged"]
        assert abs(g[0] - ref[0]) < 1e-8 * abs(ref[0])
        assert abs(g[2]["p_wall"] - 1.0) < 1e-12


def test_native_march_matches_reference(solver):
    modes = [(f, 0.0, None) for f in F]
    ref = [solver.march(f, i1=3) for f in F]
    nm = native.NativeMarcher(solver, bmax=4, kind="cpu")
    out = nm.march(modes, i1=3)
    for r, o in zip(ref, out):
        assert o.ok == r.ok and len(o.x) == len(r.x)
        assert np.allclose(o.alpha, r.alpha, rtol=1e-9)
        assert np.allclose(o.N, r.N, atol=1e-8)
