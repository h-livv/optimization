# Optimization

### From-scratch implementations of optimization algorithms, derived directly from their mathematical formulations and implemented using NumPy.

> **Status:** In progress alongside my Operations Research course.

## Implemented

### Simplex Method

A from-scratch implementation of the simplex method for linear programming.

<img src="assets/simplex.gif" alt="Simplex method visualization" width="500">

The implementation exposes the simplex trajectory through the feasible region,
including basis changes, pivot directions, reduced costs, and objective values.

`std_form` turns constraints written with `≤`, `≥` and `=` into standard form,
adding slack, surplus and artificial columns and returning a starting basis.

### Artificial Variable Techniques

For problems without an obvious starting basis (`≥` or `=` constraints),
`simplex/artificial.py` builds on the same `simplex()`:

* **Big M:** penalizes each artificial variable by `M` in the objective and solves once.
* **Two-phase:** Phase I minimizes the sum of the artificial variables to find a
  starting basis; Phase II drops them and solves the original problem from there.

Both report infeasibility when an artificial variable cannot be driven to zero,
and are checked against the lecture's worked examples.

`simplex()` also detects the special cases: unbounded (no leaving variable),
alternative optima (zero reduced cost at the optimum) and degeneracy (a basic
variable at zero), with an iteration limit against cycling.
`simplex/special_cases.py` runs the lecture's examples for each.

### Line Search

Derivative-free searches for the minimum of a unimodal function on `[a, b]`.
Each one shrinks the interval of uncertainty until `Lₙ / L₀ ≤ α`.

* **Dichotomous:** two experiments `δ` apart around the midpoint; `n` computed from `α`.
* **Fibonacci:** points placed with ratios of Fibonacci numbers; one point is reused each step, so only one new evaluation is needed. `α = 1 / Fₙ`.
* **Golden section:** the limit of Fibonacci, with the constant ratio `0.618`; no `n` or `δ` needed.

`line-search/compare.py` runs all three on the same problems and compares
function evaluations and accuracy.

## Planned

Algorithms from my Operations Research course (Taha), implemented
independently first and then connected through their LP formulations:

* transportation: NW corner, least cost, VAM, MODI (u-v method)
* assignment: Hungarian method

## Notes

Each method starts from its mathematical formulation and
is worked through in code.
