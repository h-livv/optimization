import numpy as np
import simplex as lp

def _describe(final):
    """'optimal', plus any special-case flags from simplex's final record."""
    notes = [name for name, flag in [("alternative optima", final["alternative_optima"]),
                                     ("degenerate", final["degenerate"])] if flag]
    return "optimal" + (f" ({', '.join(notes)})" if notes else "")


def big_m(A, b, c, basis, artificial, M, process):
    n = len(c)                                          # number of original variables
    c_ext = np.zeros(A.shape[1])
    c_ext[:n] = c                                       # original objective
    c_ext[artificial] = -M if process == "max" else M   # penalty on each Rᵢ

    history = lp.simplex(A, b, c_ext, basis, process=process)

    final = history[-1]
    x = final["x"]                                      # full solution from simplex

    # An artificial variable still positive at the end: no feasible solution
    if np.any(x[artificial] > 1e-9):
        return None, None, "infeasible"
    if final["status"] != "optimal":
        return None, None, final["status"]

    return x[:n], float(np.dot(c, x[:n])), _describe(final)


def two_phase(A, b, c, basis, artificial, process):
    n = len(c)                                          # number of original variables

    # Phase I: minimize the sum of the artificial variables, same constraints
    c1 = np.zeros(A.shape[1])
    c1[artificial] = 1
    print("Phase I (minimize sum of artificials):")
    h1 = lp.simplex(A, b, c1, basis, process="min")     # always min, whatever the original

    # Optimal r > 0: the artificials cannot all be 0, so no feasible solution
    if h1[-1]["objective_value"] > 1e-9:
        return None, None, "infeasible"

    # Degenerate case: an artificial still basic (at 0) would need an extra pivot
    if any(j in artificial for j in h1[-1]["basic_index"]):
        raise ValueError("an artificial variable is still basic after Phase I")

    # Phase II: drop the artificial columns, start from Phase I's final basis
    keep = [j for j in range(A.shape[1]) if j not in artificial]
    A2 = A[:, keep]
    basis2 = [keep.index(j) for j in h1[-1]["basic_index"]]

    c2 = np.zeros(A2.shape[1])
    c2[:n] = c                                          # slacks and surpluses cost 0

    print("Phase II (original objective):")
    h2 = lp.simplex(A2, b, c2, basis2, process=process)

    final = h2[-1]
    if final["status"] != "optimal":
        return None, None, final["status"]

    x = final["x"]
    return x[:n], float(np.dot(c, x[:n])), _describe(final)

if __name__ == "__main__":
    # (name, expected, A, b, signs, c, process, method)
    examples = [
        # min z = 4x1 + 3x2;  2x1 + x2 >= 10,  x1 + x2 >= 6,  -3x1 + 2x2 <= 6
        ("Big M Example 1", "x = (4, 2), z = 22",
         [[2, 1], [1, 1], [-3, 2]], [10, 6, 6], [">=", ">=", "<="], [4, 3], "min", "big_m"),
        # max z = 2x1 + 3x2 - 5x3;  x1 + x2 + x3 = 7,  2x1 - 5x2 + x3 >= 10
        ("Big M Example 2", "x = (45/7, 4/7, 0), z = 102/7",
         [[1, 1, 1], [2, -5, 1]], [7, 10], ["=", ">="], [2, 3, -5], "max", "big_m"),
        # min z = 4x1 + 6x2 + 5x3;  2x1 + 4x2 + 3x3 >= 32,  x1 + 2x2 + 4x3 >= 28
        ("Two-Phase Example 1", "x = (0, 22/5, 24/5), z = 252/5",
         [[2, 4, 3], [1, 2, 4]], [32, 28], [">=", ">="], [4, 6, 5], "min", "two_phase"),
        # min z = 2x1 + 5x2 + 3x3;  x1 - 2x2 + x3 >= 20,  2x1 + 4x2 + x3 = 50
        ("Two-Phase Example 2", "x = (25, 0, 0), z = 50",
         [[1, -2, 1], [2, 4, 1]], [20, 50], [">=", "="], [2, 5, 3], "min", "two_phase"),
        # x1 >= 5 and x1 <= 3: no feasible point
        ("Infeasible (Big M)", "infeasible",
         [[1], [1]], [5, 3], [">=", "<="], [1], "max", "big_m"),
        ("Infeasible (Two-Phase)", "infeasible",
         [[1], [1]], [5, 3], [">=", "<="], [1], "max", "two_phase"),
    ]

    summary = []
    for name, expected, A, b, signs, c, process, method in examples:
        print(f"\n{'=' * 60}\n{name}  ({process})\nexpected: {expected}\n{'=' * 60}")
        A, b, basis, art = lp.std_form(A, b, signs)
        if method == "big_m":
            x, z, status = big_m(A, b, c, basis, art, M=1e6, process=process)
        else:
            x, z, status = two_phase(A, b, c, basis, art, process=process)

        result = status if x is None else f"x = {np.round(x, 4)}, z = {round(z, 4)}, {status}"
        print(f"Result: {result}")
        summary.append((name, result, expected))

    print(f"\n{'=' * 60}\nSUMMARY\n{'=' * 60}")
    for name, result, expected in summary:
        print(f"{name:<24} {result:<36} (expected {expected})")
