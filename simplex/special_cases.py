"""Lecture 5 (Special Cases in LPPs): each example run through Big M and Two-Phase."""
import numpy as np

import simplex as lp
from artificial import big_m, two_phase

# (name, expected, A, b, signs, c, process)
examples = [
    ("Degeneracy", "x = (0, 2), z = 18, degenerate",
     [[1, 4], [1, 2]], [8, 4], ["<=", "<="], [3, 9], "max"),
    ("Alternative optima", "z = 10 at (0, 2.5) and (3, 1)",
     [[1, 2], [1, 1]], [5, 4], ["<=", "<="], [2, 4], "max"),
    ("Alternative optima (ray)", "x = (30, 20), z = 40, alternative optima",
     [[1, -1], [2, -1]], [10, 40], ["<=", "<="], [2, -1], "max"),
    ("Unbounded", "unbounded",
     [[1, -1], [2, 0]], [10, 40], ["<=", "<="], [2, 1], "max"),
    ("Infeasible", "infeasible",
     [[2, 1], [3, 4]], [2, 12], ["<=", ">="], [3, 2], "max"),
]

summary = []
for name, expected, A, b, signs, c, process in examples:
    for method_name, method in [("Big M", big_m), ("Two-Phase", two_phase)]:
        print(f"\n{'=' * 60}\n{name}  [{method_name}]\n{'=' * 60}")
        A_ext, b_ext, basis, art = lp.std_form(A, b, signs)
        if method is big_m:
            x, z, status = big_m(A_ext, b_ext, c, basis, art, M=1e6, process=process)
        else:
            x, z, status = two_phase(A_ext, b_ext, c, basis, art, process=process)
        result = status if x is None else f"x = {np.round(x, 4)}, z = {round(z, 4)}, {status}"
        summary.append((f"{name} [{method_name}]", result, expected))

print(f"\n{'=' * 60}\nSUMMARY\n{'=' * 60}")
for name, result, expected in summary:
    print(f"{name:<38} {result:<48} (expected {expected})")
