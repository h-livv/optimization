import numpy as np

def n_fibonacci(alpha):

    F, n = [1, 1], 1               # F0 = F1 = 1

    while F[n] < 1 / alpha:        # not good enough yet
        F.append(F[-1] + F[-2])    # next Fibonacci number
        n += 1

    return n                       # first n with F[n] >= 1/alpha


def fib_search(a, b, f, delta, n):
    """Minimize a unimodal f on [a, b] with Fibonacci numbers."""
    if not a < b:
        raise ValueError(f"need a < b, got a={a}, b={b}")
    if not 0 < delta < b - a:
        raise ValueError(f"need 0 < delta < b - a, got delta={delta}")

    F = [1, 1]
    while len(F) <= n:
        F.append(F[-1] + F[-2])


    x_l = a + (F[n-2]/F[n])*(b-a)
    x_r = a + (F[n-1]/F[n])*(b-a)

    f_l = f(x_l)
    f_r = f(x_r)

    for i in range(n-1):

        print(f"--- ITERATION {i} ---")
                
        print(f"x_l={x_l}")
        print(f"x_r={x_r}")

        print(f"f(x_l)={f_l}")
        print(f"f(x_r)={f_r}")

        if f_r > f_l:
            b = x_r
            x_r = x_l
            f_r = f_l
            if i < n - 2:
                if i == n - 3:
                    x_l = x_r - delta
                else:
                    x_l = a + (F[n-(i+3)]/F[n-(i+1)])*(b-a)
                f_l = f(x_l)

        elif f_l > f_r:
            a = x_l
            x_l = x_r
            f_l = f_r
            if i < n - 2:
                if i == n - 3:
                    x_r = x_l + delta
                else:
                    x_r = a + (F[n-(i+2)]/F[n-(i+1)])*(b-a)
                f_r = f(x_r)

        else:
            a, b = x_l, x_r

        print(f"a={a}")
        print(f"b={b}")
        
    return (a+b)/2, f((a+b)/2)

if __name__ == "__main__":
    # (f, a, b, alpha, delta, true minimizer)
    examples = [
        (lambda x: x**2 - 2*x, 0, 1.5, 0.25, 0.05, 1.0),  # Fibonacci notes example: expect n = 4, x* = 1.05
        (lambda x: x * (x - 1.5), 0, 1, 0.2, 0.001, 0.75),  # dichotomous notes example
        (lambda x: (x - 2)**2 + 1, 0, 5, 0.001, 0.001, 2.0),
        (lambda x: abs(x - 1.5), 0, 4, 0.001, 0.001, 1.5),
        (lambda x: x**2 - np.sin(4*x), 0, 2, 0.001, 0.0001, 0.348867),
    ]

    for f, a, b, alpha, delta, x_true in examples:
        n = n_fibonacci(alpha)

        calls = [0]
        def counted_f(x):
            calls[0] += 1
            return f(x)

        x, fx = fib_search(a, b, counted_f, delta, n)
        print(f"[{a}, {b}]  n = {n:2d}  calls = {calls}  x* = {x:.6f}  f(x*) = {fx:.6f}  (true x = {x_true})")