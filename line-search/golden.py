import numpy as np

const = 2/(1+np.sqrt(5))

def golden(a, b, f, alpha):
    """Minimize a unimodal f on [a, b] with the golden ratio."""
    if not a < b:
        raise ValueError(f"need a < b, got a={a}, b={b}")

    L0 = b-a

    x_l = a + (1-const)*(b-a)
    x_r = a + (const)*(b-a)

    f_l = f(x_l)
    f_r = f(x_r)

    while b-a > alpha*L0:
        if f_r > f_l:
            b = x_r
            x_r = x_l
            f_r = f_l
            if b-a > alpha*L0:          # only if another comparison will use it
                x_l = a + (1-const)*(b-a)
                f_l = f(x_l)

        elif f_l > f_r:
            a = x_l
            x_l = x_r
            f_l = f_r
            if b-a > alpha*L0:
                x_r = a + (const)*(b-a)
                f_r = f(x_r)

        else:
            a, b = x_l, x_r

    return (a+b)/2, f((a+b)/2)

if __name__ == "__main__":
    # (f, a, b, alpha, true minimizer)
    examples = [
        (lambda x: x**2 - 2*x, 0, 1.5, 0.25, 1.0),  # Fibonacci notes example: expect n = 4, x* = 1.05
        (lambda x: x * (x - 1.5), 0, 1, 0.2, 0.75),  # dichotomous notes example
        (lambda x: (x - 2)**2 + 1, 0, 5, 0.001, 2.0),
        (lambda x: abs(x - 1.5), 0, 4, 0.001, 1.5),
        (lambda x: x**2 - np.sin(4*x), 0, 2, 0.001, 0.348867),
    ]

    for f, a, b, alpha, x_true in examples:

        calls = [0]
        def counted_f(x):
            calls[0] += 1
            return f(x)

        x, fx = golden(a, b, counted_f, alpha)
        print(f"[{a}, {b}]  calls = {calls[0]}  x* = {x:.6f}  f(x*) = {fx:.6f}  (true x = {x_true})")