import numpy as np
import transport_bfs as bfs

def find_uv(A, B):

    A = np.asarray(A.copy())
    B = np.asarray(B.copy())

    u = np.full(A.shape[0], np.nan)
    v = np.full(A.shape[1], np.nan)

    u[0] = 0.0

    while np.isnan(u).any() or np.isnan(v).any():
        for i in range(B.shape[0]):
            for j in range(B.shape[1]):
                if B[i, j] > 0:
                    if np.isnan(v[j]) and not np.isnan(u[i]):
                        v[j] = A[i, j] - u[i]
                    elif np.isnan(u[i]) and not np.isnan(v[j]):
                        u[i] = A[i, j] - v[j]

    return u, v


def complete_basis(A, is_basic):
    """Add zero-allocation cells, cheapest first, until there are m + n - 1 basic cells.

    Rows and columns are nodes and basic cells are edges. A cell is added only if
    it joins two separate components, so the basis never contains a closed loop.
    """
    m, n = A.shape
    is_basic = is_basic.copy()
    component = np.arange(m + n)  # rows are 0..m-1, columns are m..m+n-1

    def join(i, j):
        row_comp, col_comp = component[i], component[m + j]
        if row_comp == col_comp:
            return False
        component[component == col_comp] = row_comp
        return True

    for i, j in np.argwhere(is_basic):
        join(i, j)

    for cell in np.argsort(A, axis=None, kind="stable"):
        i, j = np.unravel_index(cell, A.shape)
        if not is_basic[i, j] and join(i, j):
            is_basic[i, j] = True

    return is_basic


def find_loop(is_basic, start_r, start_c):
    m, n = is_basic.shape
    occupied = [(r, c) for r in range(m) for c in range(n) if is_basic[r, c]]
    path = [(start_r, start_c)]

    def step(move_horizontal):
        curr_r, curr_c = path[-1]

        # Base case: 4+ corners and aligned vertically with the starting cell
        if len(path) >= 4 and not move_horizontal and curr_c == start_c:
            return True

        for next_r, next_c in occupied:
            if (next_r, next_c) in path:
                continue

            if (move_horizontal and next_r == curr_r) or (not move_horizontal and next_c == curr_c):
                path.append((next_r, next_c))
                if step(not move_horizontal):
                    return True
                path.pop()  # Backtrack if this branch hit a dead end

        return False

    if step(move_horizontal=True):
        return path
    return None



def modi(A, B):
    A = np.asarray(A, dtype=float).copy()
    B = np.asarray(B, dtype=float).copy()
    m, n = A.shape

    # Track which cells are in the basis (handles 0-allocations cleanly)
    is_basic = complete_basis(A, B > 0)

    while True:
        # 1. Compute u and v for the current basic cells
        u, v = find_uv(A, is_basic)

        # 2. Compute opportunity costs P[i, j] = u[i] + v[j] - c[i, j] for empty cells
        P = np.zeros_like(A)
        for i in range(m):
            for j in range(n):
                if not is_basic[i, j]:
                    P[i, j] = u[i] + v[j] - A[i, j]

        # 3. Optimality test: if no positive P[i, j] exists, we are done
        if not np.any(P > 1e-9):
            break

        # 4. Pick the empty cell with the largest positive P[i, j]
        enter_r, enter_c = np.unravel_index(np.argmax(P), P.shape)

        # 5. Find the closed loop and split into '+' and '-' cells
        loop = find_loop(is_basic, enter_r, enter_c)
        plus_cells = loop[0::2]
        minus_cells = loop[1::2]

        # 6. Find smallest allocation among '-' cells and update B
        theta = min(B[r, c] for r, c in minus_cells)
        for r, c in plus_cells:
            B[r, c] += theta
        for r, c in minus_cells:
            B[r, c] -= theta

        # 7. Update basis: entering cell joins; only ONE '-' cell that hit 0 leaves
        is_basic[enter_r, enter_c] = True
        for r, c in minus_cells:
            if np.isclose(B[r, c], 0):
                B[r, c] = 0.0
                is_basic[r, c] = False
                break  # Leave any tied 0-cell in is_basic to prevent degeneracy

    total_cost = np.sum(A * B)
    return B, total_cost
    

                

A = np.array([[1, 2, 3, 4 ],
             [7, 6, 2, 5], 
             [4, 3, 2, 7]])
supply = [30, 50, 35]
demand = [15, 30, 25, 45]

B = bfs.least_cost(A, supply, demand)
# print(B)

u, v = find_uv(A, B)
# print(u)
# print(v)

print(modi(A, B)[1])

