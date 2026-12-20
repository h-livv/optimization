import numpy as np

def northwest_corner(supply, demand):

    if sum(supply) != sum(demand):
        raise ValueError("Supply and demand must be equal.")

    B = np.zeros((len(supply), len(demand)))
    supply = supply.copy()
    demand = demand.copy()
    i = 0
    j = 0

    #print("NORTHWEST CORNER METHOD")
    while any(value > 0 for value in supply) and any(value > 0 for value in demand):    
            if supply[i] >= 0 and demand[j] >= 0:
                B[i, j] = min(supply[i], demand[j])
                #print(f"B[{i}, {j}] = {B[i, j]}")
                supply[i] -= B[i, j]
                demand[j] -= B[i, j]
                #print(f"Supply[{i}] = {supply[i]}, Demand[{j}] = {demand[j]}")
                if supply[i] == 0:
                    i += 1
                    #print(f"Row {i} set to 0")
                elif demand[j] == 0:
                    j += 1
                    #print(f"Column {j} set to 0")

    return B


def least_cost(A, supply, demand):

    if sum(supply) != sum(demand):
        raise ValueError("Supply and demand must be equal.")

    B = np.zeros((len(supply), len(demand)))
    A = np.asarray(A.copy())
    supply = supply.copy()
    demand = demand.copy()

    #print("LEAST COST METHOD")

    while any(value > 0 for value in supply) and any(value > 0 for value in demand):
        i, j = np.unravel_index(np.argmin(A), A.shape)
        if supply[i] > 0 and demand[j] > 0:
            B[i, j] = min(supply[i], demand[j])
            #print(f"B[{i}, {j}] = {B[i, j]}")
            supply[i] -= B[i, j]
            demand[j] -= B[i, j]
            #print(f"Supply[{i}] = {supply[i]}, Demand[{j}] = {demand[j]}")
            if supply[i] == 0 and demand[j] == 0:
                A[i, :] = 10**5
                A[:, j] = 10**5
                #print(f"Row {i} and Column {j} set to 0")
            elif supply[i] == 0:
                A[i, :] = 10**5
                #print(f"Row {i} set to 0")
            elif demand[j] == 0:
                A[:, j] = 10**5
                #print(f"Column {j} set to 0")
            A[i, j] = 10**5
        else:
            A[i, j] = 10**5

    return B

def vogel(A, supply, demand):

    if sum(supply) != sum(demand):
        raise ValueError("Supply and demand must be equal.")

    B = np.zeros((len(supply), len(demand)))
    A = np.asarray(A.copy())
    supply = supply.copy()
    demand = demand.copy()
    
    #print("VOGEL'S METHOD")
    while any(value > 0 for value in supply) and any(value > 0 for value in demand):

        #print("===== ITERATION =====")

        row_smallest = np.partition(A, 2, axis=1)[:, :2]
        row_smallest_sorted = np.sort(row_smallest, axis=1)
        row_penalties = row_smallest_sorted[:, 1] - row_smallest_sorted[:, 0]

        col_smallest = np.partition(A, 2, axis=0)[:2, :]
        col_smallest_sorted = np.sort(col_smallest, axis=0)
        col_penalties = col_smallest_sorted[1, :] - col_smallest_sorted[0, :]

        if np.max(row_penalties) > np.max(col_penalties):
            i = np.argmax(row_penalties)
            #print(f"Row {i} has the highest penalty")
            j = np.argmin(A[i, :])
        else:
            j = np.argmax(col_penalties)
            #print(f"Column {j} has the highest penalty")
            i = np.argmin(A[:, j])

        #print(f"Selected cell: ({i}, {j})")

        if supply[i] > 0 and demand[j] > 0:

            B[i, j] = min(supply[i], demand[j])
            #print(f"B[{i}, {j}] = {B[i, j]}")
            supply[i] -= B[i, j]
            demand[j] -= B[i, j]
            #print(f"Supply[{i}] = {supply[i]}, Demand[{j}] = {demand[j]}")
            if supply[i] == 0 and demand[j] == 0:
                A[i, :] = 10**5
                A[:, j] = 10**5
                #print(f"Row {i} and Column {j} set to 0")
            elif supply[i] == 0:
                A[i, :] = 10**5
                #print(f"Row {i} set to 0")
            elif demand[j] == 0:
                A[:, j] = 10**5
                #print(f"Column {j} set to 0")
                A[i, j] = 10**5
            else:
                A[i, j] = 10**5

    return B

A = np.array([[10, 2, 20, 11],
             [12, 7, 9, 20], 
             [4, 14, 16, 18]])
supply = [15, 25, 10]
demand = [5, 15, 15, 15]

'''BFS_nw = northwest_corner(supply, demand)
nw_cost = np.sum(BFS_nw*A)
BFS_lc = least_cost(A, supply, demand)
lc_cost = np.sum(BFS_lc*A)
BFS_vogel = vogel(A, supply, demand)
vogel_cost = np.sum(BFS_vogel*A)


print("Northwest Corner Method:")
print(f"Result: {BFS_nw}")
print(f"Cost: {nw_cost}")
print()

print("Least Cost Method:")
print(f"Result: {BFS_lc}")
print(f"Cost: {lc_cost}")
print()

print("Vogel's Method:")
print(f"Result: {BFS_vogel}")
print(f"Cost: {vogel_cost}")'''