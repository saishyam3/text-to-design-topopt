import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

from step1_element import element_stiffness
from step2_mesh import element_dofs

E0, EMIN = 1.0, 1e-9


def cantilever_bcs(nelx, nely):
    """Clamped left edge, unit downward load at the middle of the right edge."""
    ndof = 2 * (nelx + 1) * (nely + 1)
    left = np.arange(nely + 1)
    fixed = np.concatenate([2 * left, 2 * left + 1])
    f = np.zeros(ndof)
    tip = nelx * (nely + 1) + nely // 2
    f[2 * tip + 1] = -1.0
    return fixed, f


def fe_compliance(nelx, nely, x, penal, fixed, f):
    """Solve K(x) u = f. Return compliance c and its gradient dc/dx."""
    ke = element_stiffness()
    edof = element_dofs(nelx, nely)
    ndof = 2 * (nelx + 1) * (nely + 1)

    # SIMP: each element gets its own Young's modulus
    e_el = EMIN + x**penal * (E0 - EMIN)

    # Assembly: same as step 3, but each KE is scaled by e_el
    rows = np.repeat(edof, 8, axis=1).ravel()   # a index
    cols = np.tile(edof, (1, 8)).ravel()        # b index
    vals = (e_el[:, None] * ke.ravel()[None, :]).ravel()
    K = coo_matrix((vals, (rows, cols)), shape=(ndof, ndof)).tocsc()

    free = np.setdiff1d(np.arange(ndof), fixed)
    u = np.zeros(ndof)
    u[free] = spsolve(K[free][:, free], f[free])

    # Element energy u_e^T KE u_e for every element at once
    ue = u[edof]                                  # (nel, 8)
    ce = np.einsum("ij,jk,ik->i", ue, ke, ue)
    c = float(np.sum(e_el * ce))                  # compliance = f^T u
    dc = -penal * x**(penal - 1) * (E0 - EMIN) * ce
    return c, dc


if __name__ == "__main__":
    nelx, nely, penal = 30, 10, 3.0
    fixed, f = cantilever_bcs(nelx, nely)
    rng = np.random.default_rng(0)
    x = rng.uniform(0.3, 0.9, nelx * nely)        # some non-uniform densities

    c, dc = fe_compliance(nelx, nely, x, penal, fixed, f)
    print(f"Compliance: {c:.4f}")

    # Check the gradient with finite differences for a few elements
    h = 1e-4
    for e in [0, 155, 299]:
        xp = x.copy(); xp[e] += h
        xm = x.copy(); xm[e] -= h
        c_plus, _ = fe_compliance(nelx, nely, xp, penal, fixed, f)
        c_minus, _ = fe_compliance(nelx, nely, xm, penal, fixed, f)
        fd = (c_plus - c_minus) / (2 * h)   # central difference
        print(f"element {e:3d}: analytic {dc[e]:+.5f}   finite diff {fd:+.5f}")