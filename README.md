# Optimization

### From-scratch implementations of optimization algorithms, derived directly from their mathematical formulations and implemented using NumPy.

> **Status:** In progress alongside my Operations Research course.

## Implemented

### Simplex Method

A from-scratch implementation of the simplex method for linear programming.

<img src="assets/simplex.gif" alt="Simplex method visualization" width="500">

The implementation exposes the simplex trajectory through the feasible region,
including basis changes, pivot directions, reduced costs, and objective values.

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

* simplex extensions: Big-M, two-phase, special cases
* duality and the dual simplex method
* transportation: NW corner, least cost, VAM, MODI (u-v method)
* assignment: Hungarian method

## Notes

Each method starts from its mathematical formulation and
is worked through in code.
