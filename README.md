# Text-to-Design: LLM-driven topology optimization

Describe a 2D structure in plain English. A local LLM turns the sentence into a structured problem,
and a finite element topology optimizer written from scratch in Python finds the stiffest shape
for the given amount of material.

```
python step7_text_to_design.py "an MBB beam, 3 by 1, half the material, thick members"
```

![MBB beam designed from a text prompt](docs/mbb_beam.png)

The LLM only **sets up** the problem. The physics is always solved by the FE optimizer,
and every LLM output is validated before it is used.

## How it works

```
"an MBB beam, 3 by 1, half the material, thick members"
        │
        ▼
 Local LLM (Ollama, qwen2.5-coder:7b)   ← few-shot prompt, JSON output
        │
        ▼
 Geometry computed in code              ← aspect ratio from the text, not from the LLM
        │
        ▼
 Validation (ProblemSpec)               ← invalid output is sent back to the LLM (up to 3 tries)
        │
        ▼
 Boundary conditions                    ← supports → fixed DOFs, loads → force vector
        │
        ▼
 SIMP topology optimizer                ← FE solve → sensitivities → density filter → OC update
        │
        ▼
 Optimized design (PNG)
```

The project is built in steps. Each file adds one piece and can be run on its own.

| File | What it does |
|---|---|
| `step1_element.py` | Stiffness matrix of one 4-node plane stress element (2×2 Gauss quadrature) |
| `step2_mesh.py` | Node and DOF numbering of a structured rectangular mesh |
| `step3_fe.py` | Sparse global assembly and solve of **K u = f**, validated against beam theory |
| `step4_simp.py` | SIMP material model, compliance and its gradient, checked with finite differences |
| `step5_optimize.py` | Density filter, Optimality Criteria update, optimization loop |
| `step6_problem.py` | Problem specification (supports, loads, material budget) with input validation |
| `step7_text_to_design.py` | Plain English → LLM → validated spec → optimized design |

## Method

- **Objective:** minimise compliance `c = fᵀu` (maximise stiffness) for a fixed material volume.
- **SIMP material model:** each element has a density `x` between 0 and 1, with
  `E(x) = Emin + x³ (E0 − Emin)`. The exponent 3 makes intermediate densities inefficient,
  so the design tends toward solid or empty.
- **Finite elements:** 2D plane stress, linear elastic, bilinear 4-node elements, sparse solve with SciPy.
- **Sensitivities:** `dc/dxₑ = −p xₑ^(p−1) (E0 − Emin) uₑᵀ KE uₑ`.
- **Density filter** (radius `rmin`): prevents checkerboard patterns and sets a minimum member size.
- **Optimality Criteria update** with a move limit of 0.2 and bisection on the Lagrange multiplier,
  so the volume constraint is met exactly.

Based on Andreassen et al. (2011), *Efficient topology optimization in MATLAB using 88 lines of code*.

## Verification

Each part was checked before the next one was built:

| Check | Result |
|---|---|
| Element stiffness matrix | Symmetric, exactly 3 zero eigenvalues (2 translations + 1 rotation) |
| Cantilever tip deflection (60×20 mesh, full material) | FE −117.85 vs. Timoshenko beam theory −117.36 (**0.4 % difference**) |
| Gradient of the compliance | Analytic and central finite-difference values agree to 5 digits |
| Volume constraint | Held at exactly the target (e.g. 0.400) in every iteration |
| MBB beam benchmark | Reproduces the classic layout from the 88-line paper |

Euler-Bernoulli theory gives −108.00 for the same beam. The 9 % gap is expected: the beam is short
and thick (L/h = 3), so shear deformation matters, which Timoshenko theory includes.

## Results

![Cantilever, bridge and MBB beam](docs/step6_designs.png)

| Problem | Material | Compliance |
|---|---|---|
| Cantilever, load at the bottom right | 40 % | 93.7 |
| Bridge, load at the top middle | 30 % | 18.6 |
| MBB beam | 50 % | 201.3 |
| MBB beam with thick members (`rmin = 2.5`) | 50 % | 214.4 |

Thicker members (larger filter radius) give a simpler, easier-to-manufacture design,
at the cost of about 6 % stiffness.

## What I learned from the LLM part

With the first prompt, the 7B local model returned a **valid but wrong** problem:
the load was placed at the bottom middle instead of the top left, and the aspect ratio was 3.75:1 instead of 3:1.
Validation cannot catch this, because the problem is physically possible. The optimizer
correctly solved the wrong problem:

| Before: rules only in the prompt | After: few-shot examples + geometry in code |
|---|---|
| ![Wrong load position](docs/mbb_wrong_load.png) | ![Correct MBB beam](docs/mbb_beam.png) |

The fixes, and the design principle behind them:
1. **Few-shot examples** in the prompt. Small models follow examples much better than rules.
2. **Anything with an exact rule is done in code**, not by the LLM. The aspect ratio is read from the text and computed directly.
3. **Validation with self-correction:** if the LLM output is invalid, the error message is sent back and the model gets up to 3 attempts.

The LLM translates language. Geometry, arithmetic and physics stay in deterministic, tested code.

## Quick start

```bash
python -m venv .venv
.venv\Scripts\activate              # Windows (Command Prompt)
pip install -r requirements.txt

python step3_fe.py                  # FE check against beam theory
python step5_optimize.py            # cantilever optimization
python step6_problem.py             # cantilever, bridge and MBB beam
```

Text to design, three options:

```bash
# 1. Offline keyword rules (no LLM needed)
python step7_text_to_design.py "cantilever beam, 2:1, load at the bottom right, 40% material"

# 2. Local LLM with Ollama (free, data stays on your machine)
ollama pull qwen2.5-coder:7b
set USE_OLLAMA=1
python step7_text_to_design.py "an MBB beam, 3 by 1, half the material, thick members"

# 3. Claude API
set ANTHROPIC_API_KEY=sk-ant-...
python step7_text_to_design.py "a 3:1 bridge with the load at the top middle, 30% material"
```

## Limitations and next steps

- 2D, linear elastic, small deformations, one load case, compliance objective only.
- Grey transition zones remain at member edges, especially with a large filter radius.
  Next: thresholding or a projection filter for a clean solid/void design ready for CAD export.
- The OC update can oscillate on thin members near the end. A convergence check on the compliance would stop earlier.
- Next: an ML surrogate (CNN in PyTorch) trained on generated designs to predict layouts in milliseconds,
  stress constraints, multiple load cases, and a web front end.

## References

- E. Andreassen, A. Clausen, M. Schevenels, B. S. Lazarov, O. Sigmund (2011). Efficient topology optimization in MATLAB using 88 lines of code. *Structural and Multidisciplinary Optimization* 43, 1–16.
- O. Sigmund (2001). A 99 line topology optimization code written in Matlab. *Structural and Multidisciplinary Optimization* 21, 120–127.
- M. P. Bendsøe, O. Sigmund (2003). *Topology Optimization: Theory, Methods and Applications*. Springer.

*Developed step by step with AI assistance (Claude) as a coding tutor and pair programmer.*
