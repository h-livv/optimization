import numpy as np
import math


def n_dichotomous(alpha, delta, L0):
    """Smallest even n with L_n / L0 <= alpha."""
    r = delta / L0
    if not 0 < r < alpha:
        raise ValueError(f"need 0 < delta/L0 < alpha, got delta/L0={r}, alpha={alpha}")
    return 2 * math.ceil(math.log2((1 - r) / (alpha - r)))


def dichotomous(a, b, f, delta, n):
    """Minimize a unimodal f on [a, b] with n experiments (n/2 pairs)."""
    if not a < b:
        raise ValueError(f"need a < b, got a={a}, b={b}")
    if not 0 < delta < b - a:
        raise ValueError(f"need 0 < delta < b - a, got delta={delta}")

    for i in range(n // 2):
        L = b - a

        x_l = a + L/2 - delta/2
        x_r = a + L/2 + delta/2

        f_x_l = f(x_l)
        f_x_r = f(x_r)

        if f_x_r > f_x_l:
            b = x_r
        elif f_x_l > f_x_r:
            a = x_l
        else:
            a, b = x_l, x_r

    return (a+b)/2, f((a+b)/2)


if __name__ == "__main__":
    # (f, a, b, alpha, delta, true minimizer)
    examples = [
        (lambda x: x * (x - 1.5), 0, 1, 0.2, 0.001, 0.75),  # lecture notes example
        (lambda x: (x - 2)**2 + 1, 0, 5, 0.001, 0.001, 2.0),
        (lambda x: abs(x - 1.5), 0, 4, 0.001, 0.001, 1.5),
        (lambda x: x**2 - np.sin(4*x), 0, 2, 0.001, 0.0001, 0.348867),
    ]

    for f, a, b, alpha, delta, x_true in examples:
        n = n_dichotomous(alpha, delta, b - a)

        calls = [0]
        def counted_f(x):
            calls[0] += 1
            return f(x)

        x, fx = dichotomous(a, b, counted_f, delta, n)
        print(f"[{a}, {b}]  n = {n:2d}  calls = {calls[0]}  x* = {x:.6f}  f(x*) = {fx:.6f}  (true x = {x_true})")
