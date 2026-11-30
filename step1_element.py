import numpy as np

def element_stiffness(E=1.0, nu=0.3):
    # Plane stress material matrix
    D = E / (1 - nu**2) * np.array([[1, nu, 0],
                                    [nu, 1, 0],
                                    [0, 0, (1 - nu) / 2]])
        
    # Local node coordinates (counterclockwise from bottom-left)
    xi_n = np.array([-1, 1, 1, -1])
    eta_n = np.array([-1, -1, 1, 1])

    g = 1 / np.sqrt(3)  # 2x2 Gauss points, weights = 1
    KE = np.zeros((8, 8))
    for xi in (-g, g):
        for eta in (-g, g):
            # Shape function derivatives in local coordinates
            dN_dxi  = 0.25 * xi_n  * (1 + eta * eta_n)
            dN_deta = 0.25 * eta_n * (1 + xi * xi_n)
            # Map to x, y (unit square: dxi/dx = 2)
            dN_dx, dN_dy = dN_dxi / 0.5, dN_deta / 0.5
            detJ = 0.25

            # Strain-displacement matrix B (3 x 8)
            B = np.zeros((3, 8))
            B[0, 0::2] = dN_dx   # eps_x  = du/dx
            B[1, 1::2] = dN_dy   # eps_y  = dv/dy
            B[2, 0::2] = dN_dy   # gamma  = du/dy + dv/dx
            B[2, 1::2] = dN_dx

            KE += B.T @ D @ B * detJ
    return KE

if __name__ == "__main__":
    KE = element_stiffness()
    np.set_printoptions(precision=4, suppress=True)
    print(KE)
    print("Symmetric:", np.allclose(KE, KE.T))
    print("Eigenvalues:", np.linalg.eigvalsh(KE))