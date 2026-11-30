import numpy as np


def element_dofs(nelx, nely):
    """Global DOF numbers of every element, in KE order (BL, BR, TR, TL)."""
    edof = np.zeros((nelx * nely, 8), dtype=int)
    for elx in range(nelx):
        for ely in range(nely):
            e = elx * nely + ely
            n1 = (nely + 1) * elx + ely        # top-left node
            n2 = (nely + 1) * (elx + 1) + ely  # top-right node
            bl, br, tr, tl = n1 + 1, n2 + 1, n2, n1
            edof[e] = [2 * bl, 2 * bl + 1, 2 * br, 2 * br + 1,
                       2 * tr, 2 * tr + 1, 2 * tl, 2 * tl + 1]
    return edof


if __name__ == "__main__":
    nelx, nely = 3, 2
    edof = element_dofs(nelx, nely)
    print("nodes:", (nelx + 1) * (nely + 1), "dofs:", 2 * (nelx + 1) * (nely + 1))
    for e, row in enumerate(edof):
        print(f"element {e}: nodes {row[0::2] // 2}  dofs {row}")