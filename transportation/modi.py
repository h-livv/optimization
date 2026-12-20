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

def modi(A, B, u, v):

    A = np.asarray(A.copy())
    B = np.asarray(B.copy())
    

    for i in range(len(u)):
        for j in range(len(v)):
            if B[i, j] == 0:
                A[i, j] = u[i] + v[j] - A[i, j]

    while np.any(A > 0):
        enter_var_index = np.argmax(arr = max(A))

        #To find leaving variable, to explore modeling of the loop as a bipartite graph: TODO
    
    pass

                

A = np.array([[1, 2, 3, 4 ],
             [7, 6, 2, 5], 
             [4, 3, 2, 7]])
supply = [30, 50, 35]
demand = [15, 30, 25, 45]

B = bfs.least_cost(A, supply, demand)
print(B)

u, v = find_uv(A, B)
print(u)
print(v)

#print(modi(A, B, find_uv(A, B)))

