import numpy as np

def matrix_red(A):

    # From each entry of a row, we subtract the minimum value in that row:

    for row in range(A.shape[0]):
        A[row] -= np.min(A[row])

    # From each entry of a column, we subtract the minimum value in that column:

    for col in range(A.shape[1]):
        A[:, col] -= np.min(A[:, col])

    return A



def box_and_cross_zeros(matrix):
    n = len(matrix)
    grid = matrix.tolist()  # Convert NumPy array to pure Python list of lists
    boxed = {}

    changed = True
    while changed:
        changed = False
        for i in range(n):
            # 1. Check row i for a single zero
            if grid[i].count(0) == 1:
                c = grid[i].index(0)
                boxed[i] = c
                grid[i][c] = 'BOX'
                for r in range(n):
                    if grid[r][c] == 0:
                        grid[r][c] = 'X'
                changed = True

            # 2. Check column i for a single zero
            col_vals = [grid[r][i] for r in range(n)]
            if col_vals.count(0) == 1:
                r = col_vals.index(0)
                boxed[r] = i
                grid[r][i] = 'BOX'
                for c in range(n):
                    if grid[r][c] == 0:
                        grid[r][c] = 'X'
                changed = True

        # Tie-breaker: if no single-zero row/col exists, pick the first 0 found
        if not changed:
            for r in range(n):
                if 0 in grid[r]:
                    c = grid[r].index(0)
                    boxed[r] = c
                    grid[r][c] = 'BOX'
                    for idx in range(n):
                        if grid[r][idx] == 0:
                            grid[r][idx] = 'X'
                        if grid[idx][c] == 0:
                            grid[idx][c] = 'X'
                    changed = True
                    break

    return boxed


def maximize_boxes(matrix, boxed):
    """Extend the boxed zeros to a maximum set of independent zeros.

    Breaking ties greedily can box too few zeros. For each unassigned row, look
    for an augmenting path: take a zero whose column is free, or whose current
    row can move to another zero.
    """
    n = len(matrix)
    row_of = {c: r for r, c in boxed.items()}

    def assign(r, visited):
        for c in range(n):
            if matrix[r][c] == 0 and c not in visited:
                visited.add(c)
                if c not in row_of or assign(row_of[c], visited):
                    row_of[c] = r
                    return True
        return False

    for r in range(n):
        if r not in boxed:
            assign(r, set())

    return {r: c for c, r in row_of.items()}


def draw_lines_from_ticks(matrix, boxed):
    n = len(matrix)
    ticked_rows = {r for r in range(n) if r not in boxed}
    ticked_cols = set()

    added = True
    while added:
        added = False
        for i in range(n):
            if i in ticked_rows:
                for c in range(n):
                    if matrix[i][c] == 0 and c not in ticked_cols:
                        ticked_cols.add(c)
                        added = True
            if i in boxed and boxed[i] in ticked_cols and i not in ticked_rows:
                ticked_rows.add(i)
                added = True

    line_rows = [r for r in range(n) if r not in ticked_rows]
    line_cols = list(ticked_cols)
    return line_rows, line_cols



def hungarian(cost_matrix):
    A = cost_matrix.copy()  # Keep original matrix intact for cost calculation
    A = matrix_red(A)
    n = len(A)
    
    while True:
        boxed = maximize_boxes(A, box_and_cross_zeros(A))
        if len(boxed) == n:
            break
            
        line_rows, line_cols = draw_lines_from_ticks(A, boxed)
        
        min_uncovered = np.inf
        for r in range(n):
            if r not in line_rows:
                for c in range(n):
                    if c not in line_cols:
                        min_uncovered = min(min_uncovered, A[r][c])
                        
        for r in range(n):
            for c in range(n):
                if r not in line_rows and c not in line_cols:
                    A[r][c] -= min_uncovered
                elif r in line_rows and c in line_cols:
                    A[r][c] += min_uncovered

    total_cost = sum(cost_matrix[r][c] for r, c in boxed.items())
    return boxed, total_cost


A = np.array([
    [3, 8, 2, 10, 3],
    [8, 7, 2, 9, 7],
    [6, 4, 2, 7, 5],
    [8, 4, 2, 3, 5],
    [9, 10, 6, 9, 10]
])

print(hungarian(A))