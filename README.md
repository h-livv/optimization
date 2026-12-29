# Optimization

### From-scratch implementations of optimization algorithms, derived directly from their mathematical formulations and implemented using NumPy.

> **Status:** Complete. Covers the optimization algorithms from my Optimization course (Taha).

## Implemented

### Linear Programming

#### Simplex Method

`simplex()` implements the simplex method from scratch and exposes its trajectory
through the feasible region.

- `std_form` converts `≤`, `≥` and `=` constraints to standard form and returns
  a starting basis.
- The trajectory includes basis changes, pivot directions, reduced costs and
  objective values.
- Special cases include unboundedness, alternative optima and degeneracy; an
  iteration limit guards against cycling.

<img src="assets/simplex.gif" alt="Simplex method visualization" width="500">

#### Artificial Variable Techniques

For problems without an obvious starting basis (`≥` or `=` constraints),
`simplex/artificial.py` provides:

- **Big M:** penalizes each artificial variable by `M` in the objective and
  solves once.
- **Two-phase:** finds a starting basis in Phase I, then solves the original
  problem in Phase II.

Both techniques report infeasibility when artificial variables cannot be driven
to zero. The implementations are checked against the lecture's worked examples;
`simplex/special_cases.py` runs examples for the simplex special cases.

### Line Search

Derivative-free methods minimize a unimodal function on `[a, b]`, shrinking the
uncertainty interval until `Lₙ / L₀ ≤ α`.

- **Dichotomous:** two experiments `δ` apart around the midpoint, with `n`
  computed from `α`.
- **Fibonacci:** reuses one point each step, requiring only one new evaluation;
  `α = 1 / Fₙ`.
- **Golden section:** the limiting Fibonacci ratio (`0.618`), with no `n` or
  `δ` required.

`line-search/compare.py` compares evaluation counts and accuracy across all three.

### Transportation

For balanced problems (total supply equals total demand).

**Initial feasible solutions**, in `transportation/transport_bfs.py`:

- Northwest corner
- Least cost
- Vogel's approximation method (known issue: can fail to terminate on some
  inputs)

**Optimization**, in `transportation/modi.py`:

- **MODI (u-v method):** computes `uᵢ + vⱼ = cᵢⱼ` over the basic cells, brings in
  the empty cell with the largest positive `uᵢ + vⱼ − cᵢⱼ`, and shifts allocation
  around its closed loop until no such cell remains.
- **Degeneracy:** if the starting solution has fewer than `m + n − 1` positive
  allocations, adds zero-allocation cells to complete the basis without forming
  a loop.

### Assignment

`assignment/hungarian.py` solves square, minimum-cost assignment problems with
the **Hungarian method**:

- Reduces rows and columns, then assigns a maximum set of independent zeros,
  using augmenting paths where greedy choices fall short.
- If the assignment is incomplete, covers the zeros with lines and adjusts the
  matrix by the smallest uncovered entry.

## Notes

Each method starts from its mathematical formulation and
is worked through in code.
