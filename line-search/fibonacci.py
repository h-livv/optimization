def fibonacci(n):
    
    a_n2 = 1
    a_n1 = 1

    if n <= 1:
        return a_n1

    for i in range(n-1):

        a_n = a_n1 + a_n2

        a_n2 = a_n1
        a_n1 = a_n

    return a_n



