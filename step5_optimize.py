import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse import coo_matrix

from step4_simp import cantilever_bcs, fe_compliance


def density_filter(nelx, nely, rmin):
    """Weights H[e1, e2] = max(0, rmin - distance). Each density becomes a weighted
    average of its neighbours -> no checkerboards, minimum member size ~ 2*rmin."""
    r = int(np.ceil(rmin)) - 1
    rows, cols, vals = [], [], []
    for i in range(nelx):
        for j in range(nely):
            e1 = i * nely + j
            for k in range(max(i - r, 0), min(i + r + 1, nelx)):
                for m in range(max(j - r, 0), min(j + r + 1, nely)):
                    w = rmin - np.hypot(i - k, j - m)
                    if w > 0:
                        rows.append(e1)
                        cols.append(k * nely + m)
                        vals.append(w)
    nel = nelx * nely
    H = coo_matrix((vals, (rows, cols)), shape=(nel, nel)).tocsr()
    Hs = np.asarray(H.sum(axis=1)).ravel()
    return H, Hs


def oc_update(x, dc, dv, H, Hs, volfrac, move=0.2):
    """Optimality Criteria: x_new = x * sqrt(-dc / (lam * dv)).
    Find lam by bisection so that the volume constraint is met."""
    l1, l2 = 0.0, 1e9
    while (l2 - l1) / (l1 + l2) > 1e-3:
        lmid = 0.5 * (l1 + l2)
        x_new = x * np.sqrt(np.maximum(-dc, 1e-12) / dv / lmid)
        x_new = np.clip(x_new, np.maximum(0, x - move), np.minimum(1, x + move))
        x_phys = (H @ x_new) / Hs
        if x_phys.mean() > volfrac:
            l1 = lmid        # too much material -> raise the "price" lam
        else:
            l2 = lmid
    return x_new, x_phys


def optimize(nelx, nely, volfrac, fixed, f, penal=3.0, rmin=1.5, max_iter=200, tol=0.01):
    H, Hs = density_filter(nelx, nely, rmin)
    x = np.full(nelx * nely, volfrac)
    x_phys = x.copy()
    history = []
    for it in range(1, max_iter + 1):
        c, dc = fe_compliance(nelx, nely, x_phys, penal, fixed, f)
        dv = np.ones_like(x)
        dc = H @ (dc / Hs)          # filter sensitivities (chain rule)
        dv = H @ (dv / Hs)
        x_new, x_phys = oc_update(x, dc, dv, H, Hs, volfrac)
        change = np.max(np.abs(x_new - x))
        x = x_new
        history.append(c)
        if it == 1 or it % 10 == 0:
            print(f"it {it:3d}  compliance {c:9.3f}  volume {x_phys.mean():.3f}  change {change:.3f}")
        if change < tol:
            print(f"Converged after {it} iterations")
            break
    return x_phys.reshape(nelx, nely).T, history


if __name__ == "__main__":
    nelx, nely, volfrac = 80, 40, 0.4
    fixed, f = cantilever_bcs(nelx, nely)
    design, history = optimize(nelx, nely, volfrac, fixed, f)
    print(f"Final compliance: {history[-1]:.3f}")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.imshow(design, cmap="gray_r", vmin=0, vmax=1)
    ax1.set_title(f"Cantilever, {volfrac:.0%} material")
    ax1.axis("off")
    ax2.plot(history)
    ax2.set_yscale("log")
    ax2.set_xlabel("Iteration")
    ax2.set_ylabel("Compliance")
    fig.tight_layout()
    fig.savefig("step5_result.png", dpi=150)
    print("Saved step5_result.png")