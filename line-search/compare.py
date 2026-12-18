"""Run dichotomous, Fibonacci and golden section search on the same problems
and compare function evaluations and accuracy."""
import numpy as np

from dichotomous import dichotomous, n_dichotomous
from fibonacci import fib_search, n_fibonacci
from golden import golden

# (name, f, a, b, alpha, delta, true minimizer)
examples = [
    ("x^2 - 2x (notes)",    lambda x: x**2 - 2*x,          0, 1.5, 0.25,  0.05,   1.0),
    ("x(x - 1.5) (notes)",  lambda x: x * (x - 1.5),       0, 1,   0.2,   0.001,  0.75),
    ("(x - 2)^2 + 1",       lambda x: (x - 2)**2 + 1,      0, 5,   0.001, 0.001,  2.0),
    ("|x - 1.5|",           lambda x: abs(x - 1.5),        0, 4,   0.001, 0.001,  1.5),
    ("x^2 - sin(4x)",       lambda x: x**2 - np.sin(4*x),  0, 2,   0.001, 0.0001, 0.348867),
]

methods = {
    "dichotomous": lambda f, a, b, alpha, delta: dichotomous(a, b, f, delta, n_dichotomous(alpha, delta, b - a)),
    "fibonacci":   lambda f, a, b, alpha, delta: fib_search(a, b, f, delta, n_fibonacci(alpha)),
    "golden":      lambda f, a, b, alpha, delta: golden(a, b, f, alpha),
}

for name, f, a, b, alpha, delta, x_true in examples:
    print(f"\n{name} on [{a}, {b}], alpha = {alpha}, true x = {x_true}")
    for method, search in methods.items():
        calls = [0]
        def counted_f(x):
            calls[0] += 1
            return f(x)

        x, fx = search(counted_f, a, b, alpha, delta)
        print(f"  {method:<12} calls = {calls[0]:3d}  x* = {x:.6f}  error = {abs(x - x_true):.2e}")
