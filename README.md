# Optimization

### From-scratch implementations of optimization algorithms, derived directly from their mathematical formulations and implemented using **NumPy**.

The goal is to understand the connection between

**mathematics → algorithm → implementation → behavior**

rather than treating optimization methods as black-box procedures.

> **Status:** In progress alongside my Operations Research course.

## Implemented

### Simplex Method

A from-scratch implementation of the simplex method for linear programming.

<img src="assets/simplex.gif" alt="Simplex method visualization" width="500">

The implementation exposes the simplex trajectory through the feasible region,
including basis changes, pivot directions, reduced costs, and objective values.

### Dichotomous Search

A derivative-free line search for a unimodal function on `[a, b]`.
Two experiments are placed `δ` apart around the midpoint of the interval of
uncertainty, and the side that cannot contain the minimum is discarded.
The number of experiments `n` is computed from the target ratio
`α = Lₙ / L₀`, so the search runs a fixed, known number of steps.

## Planned

Algorithms from my Operations Research course (Taha), implemented
independently first and then connected through their LP formulations:

* line search: Fibonacci, golden section
* simplex extensions: Big-M, two-phase, special cases
* duality and the dual simplex method
* transportation: NW corner, least cost, VAM, MODI (u-v method)
* assignment: Hungarian method

## Notes

Each method starts from its mathematical formulation and
is worked through in code.
