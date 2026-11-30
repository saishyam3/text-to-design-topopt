import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

from step1_element import element_stiffness
from step2_mesh import element_dofs


def assemble(nelx, nely, ke):
    """Global stiffness matrix: add each element's KE at its DOFs."""
    edof = element_dofs(nelx, nely)
    ndof = 2 * (nelx + 1) * (nely + 1)
    rows, cols, vals = [], [], []
    for e in range(nelx * nely):
        for a in range(8):
            for b in range(8):
                rows.append(edof[e, a])
                cols.append(edof[e, b])
                vals.append(ke[a, b])
    # coo_matrix sums duplicate entries -> that is the assembly
    return coo_matrix((vals, (rows, cols)), shape=(ndof, ndof)).tocsc()


if __name__ == "__main__":
    nelx, nely = 60, 20            # beam: length 60, height 20
    ke = element_stiffness()
    K = assemble(nelx, nely, ke)
    ndof = K.shape[0]

    # Supports: clamp the left edge (nodes 0..nely, both DOFs)
    left = np.arange(nely + 1)
    fixed = np.concatenate([2 * left, 2 * left + 1])
    free = np.setdiff1d(np.arange(ndof), fixed)

    # Load: F = -1 (down) at the middle of the right edge
    f = np.zeros(ndof)
    tip = nelx * (nely + 1) + nely // 2
    f[2 * tip + 1] = -1.0

    # Solve only for the free DOFs
    u = np.zeros(ndof)
    u[free] = spsolve(K[free][:, free], f[free])

    # Compare with beam theory (E = 1, nu = 0.3, thickness 1)
    L, h, E, nu = nelx, nely, 1.0, 0.3
    I = h**3 / 12
    G = E / (2 * (1 + nu))
    euler = L**3 / (3 * E * I)
    timo = euler + L / (5 / 6 * G * h)   # + shear deformation
    print(f"FE tip deflection:     {u[2 * tip + 1]:.2f}")
    print(f"Euler-Bernoulli:       {-euler:.2f}")
    print(f"Timoshenko (w/ shear): {-timo:.2f}")