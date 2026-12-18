import numpy as np

def std_form(A, b, signs):
    A = np.array(A, dtype=float)
    b = np.array(b, dtype=float).copy()
    signs = list(signs)
    m, n = A.shape
    col = n
    basic_index = []
    artificial = []
    new_cols = []

    for i in range(m):
        if b[i] < 0:
            A[i, :] = -A[i, :]
            b[i] = -b[i]
            if signs[i] == "<=":
                signs[i] = ">="
            elif signs[i] == ">=":
                signs[i] = "<="

    for i, s in enumerate(signs):
        if s == "<=":
            s1 = np.zeros((m, 1))
            s1[i] = 1
            new_cols.append(s1)
            basic_index.append(col)
            col += 1

        elif s == ">=":
            s2 = np.zeros((m,1))
            s2[i] = -1
            new_cols.append(s2)
            col += 1

            r1 = np.zeros((m,1))
            r1[i] = 1
            new_cols.append(r1)
            basic_index.append(col)
            artificial.append(col)
            col +=1

        else:
            r2 = np.zeros((m,1))
            r2[i] = 1
            new_cols.append(r2)
            basic_index.append(col)
            artificial.append(col)
            col +=1

    A_ext = np.hstack([A] + new_cols)

    return A_ext, b, basic_index, artificial
            
def simplex(A, b, c, basic_index, process="max", variable_names=None, max_iter=100, tol=1e-9):
    A = np.asarray(A)
    b = np.asarray(b)
    c = np.asarray(c)
    basic_index = list(basic_index)

    if variable_names is None:
        variable_names = [f"x{i + 1}" for i in range(len(c))]
    elif len(variable_names) != len(c):
        raise ValueError("variable_names must have one name per variable")

    history = []

    n = 1
    status = "optimal"
    degenerate = False                                  # a basic variable at 0 at some iteration

    while True:
        B = A[:, basic_index]
        B_inv = np.linalg.inv(B)

        #print(f"\n========== ITERATION {n} ==========")
        #print(f"Basic variables:\n{B}")

        x_b = B_inv @ b
        #print(f"Basic variable values: {x_b}")

        # Full solution: basic variables take x_b, non-basic variables are 0
        x = np.zeros(len(c))
        x[basic_index] = x_b

        c_B = c[basic_index]

        # Non-basic variables
        non_basic_index = [i for i in range(len(c)) if i not in basic_index]

        N = A[:, non_basic_index]

        #print(f"Non-basic variables:\n{N}")

        c_N = c[non_basic_index]

        # Reduced costs
        reduced_costs = c_N - c_B.T @ B_inv @ N
        #print(f"Reduced costs: {reduced_costs}")

        objective_value = c_B.T @ x_b

        # Degeneracy: a basic variable at zero (follows a tie in the ratio test)
        if np.any(np.abs(x_b) < tol):
            degenerate = True

        # Stopping conditions
        if process == "max":
            if not np.any(reduced_costs > 0):
                #print("STATUS: OPTIMAL")
                break

        elif process == "min":
            if not np.any(reduced_costs < 0):
                #print("STATUS: OPTIMAL")
                break

        # Safety net against cycling (possible under degeneracy)
        if n > max_iter:
            status = "iteration_limit"
            break

        # Find the entering variable
        if process == "max":
            entering_position = np.argmax(reduced_costs)
        elif process == "min":
            entering_position = np.argmin(reduced_costs)

        movement_index = non_basic_index[entering_position]
        a1 = A[:, movement_index]

        #print(f"Entering variable:\n{a1}")

        # Ratio test
        d = B_inv @ a1

        valid_rows = d > 0

        # Unbounded: an entering variable but no leaving variable
        if not np.any(valid_rows):
            status = "unbounded"
            break

        ratios = x_b[valid_rows] / d[valid_rows]

        leaving_position = np.where(valid_rows)[0][np.argmin(ratios)]

        #print(f"Ratios: {ratios}")
        #print(f"Selected ratio: {ratios.min()}")

        leaving_variable_index = basic_index[leaving_position]

        #print(f"Leaving variable:\n{A[:, leaving_variable_index]}")

        history.append({
            "iteration": n,
            "basic_index": basic_index.copy(),
            "x_b": x_b.copy(),
            "x": x.copy(),
            "non_basic_index": non_basic_index.copy(),
            "reduced_costs": reduced_costs.copy(),
            "entering_variable_index": movement_index,
            "d": d.copy(),
            "valid_rows": valid_rows.copy(),
            "ratios": ratios.copy(),
            "selected_ratio": float(ratios.min()),
            "leaving_position": int(leaving_position),
            "leaving_variable_index": leaving_variable_index,
            "objective_value": float(objective_value),
        })

        # Update basis
        basic_index[leaving_position] = movement_index

        n += 1

    history.append({
        "iteration": n,
        "basic_index": basic_index.copy(),
        "x_b": x_b.copy(),
        "x": x.copy(),
        "non_basic_index": non_basic_index.copy(),
        "reduced_costs": reduced_costs.copy(),
        "entering_variable_index": None,
        "d": None,
        "valid_rows": None,
        "ratios": None,
        "selected_ratio": None,
        "leaving_position": None,
        "leaving_variable_index": None,
        "objective_value": float(objective_value),
        "status": status,
        # Alternative optima: a non-basic variable with zero reduced cost at the optimum
        "alternative_optima": status == "optimal" and bool(np.any(np.abs(reduced_costs) < tol)),
        "degenerate": degenerate,
    })

    #print(f"\nFinal basic variables:\n{A[:, basic_index]}")
    print(f"Status: {status}")
    print(f"Final solution: {x_b}")
    print(f"Optimal value: {c[basic_index].T @ x_b}")

    return history

'''
max z = 4x1 + 2x2 + x3

subject to
x1             <= 5
4x1 + x2       <= 25
8x1 + 4x2 + x3 <= 125
'''

#Do you want to maximize or minimize?
process = "max"

#Constraints: one row of A, one entry of b and one sign per constraint
A, b, basic_index, artificial = std_form(
    [[1, 0, 0],
     [4, 1, 0],
     [8, 4, 1]],
    [5, 25, 125],
    ["<=", "<=", "<="],
)

#Objective coefficients of x1, x2, x3; the added slack columns cost 0
c = np.zeros(A.shape[1])
c[:3] = [4, 2, 1]

variable_names = ["x1", "x2", "x3", "s1", "s2", "s3"]

if __name__ == "__main__":
    simplex(A, b, c, basic_index, process=process, variable_names=variable_names)
