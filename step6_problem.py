from dataclasses import dataclass, field

import matplotlib.pyplot as plt
import numpy as np

from step5_optimize import optimize

SUPPORTS = ["left_edge", "both_bottom_corners", "mbb_symmetry"]


@dataclass
class Load:
    x: float          # 0 = left edge, 1 = right edge
    y: float          # 0 = bottom,    1 = top
    fx: float = 0.0
    fy: float = -1.0  # -1 = unit load pointing down


@dataclass
class ProblemSpec:
    name: str
    nelx: int
    nely: int
    volfrac: float
    support: str
    loads: list = field(default_factory=list)
    rmin: float = 1.5

    @classmethod
    def from_dict(cls, d):
        spec = cls(name=d.get("name", "design"), nelx=int(d["nelx"]), nely=int(d["nely"]),
                   volfrac=float(d["volfrac"]), support=d["support"],
                                      loads=[Load(**{k: float(v) for k, v in ld.items() if k in ("x", "y", "fx", "fy")})
                          for ld in d["loads"]], rmin=float(d.get("rmin", 1.5)))
        spec.validate()
        return spec

    def validate(self):
        """Never trust the input blindly (later it will come from an LLM)."""
        errors = []
        if not 10 <= self.nelx <= 300:
            errors.append(f"nelx={self.nelx} must be 10-300")
        if not 10 <= self.nely <= 200:
            errors.append(f"nely={self.nely} must be 10-200")
        if not 0.05 <= self.volfrac <= 0.9:
            errors.append(f"volfrac={self.volfrac} must be 0.05-0.9")
        if self.support not in SUPPORTS:
            errors.append(f"support '{self.support}' must be one of {SUPPORTS}")
        if not 1 <= len(self.loads) <= 4:
            errors.append("need 1-4 loads")
        for ld in self.loads:
            if not (0 <= ld.x <= 1 and 0 <= ld.y <= 1):
                errors.append(f"load position ({ld.x}, {ld.y}) is outside the domain")
        if errors:
            raise ValueError("Invalid spec: " + "; ".join(errors))


def node_at(nelx, nely, x, y):
    """Node closest to the fractional position (x, y). Nodes are numbered from the top."""
    i = round(x * nelx)
    j = round((1 - y) * nely)
    return i * (nely + 1) + j


def boundary_conditions(spec):
    nelx, nely = spec.nelx, spec.nely
    ndof = 2 * (nelx + 1) * (nely + 1)
    left = np.arange(nely + 1)
    if spec.support == "left_edge":                 # cantilever
        fixed = np.concatenate([2 * left, 2 * left + 1])
    elif spec.support == "both_bottom_corners":     # bridge
        bl, br = node_at(nelx, nely, 0, 0), node_at(nelx, nely, 1, 0)
        fixed = np.array([2 * bl, 2 * bl + 1, 2 * br, 2 * br + 1])
    else:                                           # half MBB beam
        br = node_at(nelx, nely, 1, 0)
        fixed = np.concatenate([2 * left, [2 * br + 1]])

    f = np.zeros(ndof)
    for ld in spec.loads:
        n = node_at(nelx, nely, ld.x, ld.y)
        f[2 * n] += ld.fx
        f[2 * n + 1] += ld.fy
    free = np.setdiff1d(np.arange(ndof), fixed)
    if not np.any(f[free]):
        raise ValueError("All loads sit on supported nodes - move the load away from the supports")
    return fixed, f


if __name__ == "__main__":
    problems = [
        {"name": "cantilever", "nelx": 80, "nely": 40, "volfrac": 0.4, "support": "left_edge",
         "loads": [{"x": 1, "y": 0}]},
        {"name": "bridge", "nelx": 90, "nely": 30, "volfrac": 0.3, "support": "both_bottom_corners",
         "loads": [{"x": 0.5, "y": 1}]},
        {"name": "mbb_beam", "nelx": 120, "nely": 40, "volfrac": 0.5, "support": "mbb_symmetry",
         "loads": [{"x": 0, "y": 1}]},
    ]
    fig, axes = plt.subplots(len(problems), 1, figsize=(7, 9))
    for ax, d in zip(axes, problems):
        spec = ProblemSpec.from_dict(d)
        fixed, f = boundary_conditions(spec)
        print(f"--- {spec.name} ---")
        design, history = optimize(spec.nelx, spec.nely, spec.volfrac, fixed, f, rmin=spec.rmin)
        ax.imshow(design, cmap="gray_r", vmin=0, vmax=1)
        ax.set_title(f"{spec.name}: compliance {history[-1]:.1f}")
        ax.axis("off")
    fig.tight_layout()
    fig.savefig("step6_designs.png", dpi=150)
    print("Saved step6_designs.png")

    # Validation test: this must fail with a clear message
    try:
        ProblemSpec.from_dict({"nelx": 60, "nely": 30, "volfrac": 1.5, "support": "wall",
                               "loads": [{"x": 2, "y": 0.5}]})
    except ValueError as err:
        print("Rejected as expected:", err)