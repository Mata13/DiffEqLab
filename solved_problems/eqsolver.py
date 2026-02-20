import numpy as np
import matplotlib.pyplot as plt


def rk4(f, x0, y0, xf, h):
    n = int(np.ceil((xf - x0) / h))
    x = np.zeros(n + 1)
    y = np.zeros(n + 1)

    x[0] = x0
    y[0] = y0

    for i in range(n):
        xi, yi = x[i], y[i]
        hi = min(h, xf - xi)

        k1 = f(xi, yi)
        k2 = f(xi + hi/2, yi + hi*k1/2)
        k3 = f(xi + hi/2, yi + hi*k2/2)
        k4 = f(xi + hi, yi + hi*k3)

        y[i+1] = yi + (hi/6)*(k1 + 2*k2 + 2*k3 + k4)
        x[i+1] = xi + hi

    return x, y

# Definición de la EDO


def f(x, y):
    return y**2


# Varias condiciones iniciales
ics = [-1.0, -0.5, 0.5, 1.0]

plt.figure(figsize=(7, 5))

for y0 in ics:
    x, y = rk4(f, x0=0, y0=y0, xf=1.5, h=0.01)
    plt.plot(x, y, label=f"y(0)={y0}")

plt.axhline(0, color="black", linestyle="--", linewidth=1)
plt.xlabel("x")
plt.ylabel("y(x)")
plt.legend()
plt.grid(True)
plt.show()
