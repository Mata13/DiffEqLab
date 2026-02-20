import numpy as np
import matplotlib.pyplot as plt


def rk4_safe(f, x0, y0, xf, h, limit=100):
    x_list, y_list = [x0], [y0]
    xi, yi = x0, y0

    n = int(np.ceil((xf - x0) / h))
    for _ in range(n):
        if abs(yi) > limit:
            break

        hi = min(h, xf - xi)
        k1 = f(xi, yi)
        k2 = f(xi + hi/2, yi + hi*k1/2)
        k3 = f(xi + hi/2, yi + hi*k2/2)
        k4 = f(xi + hi, yi + hi*k3)

        yi = yi + (hi/6)*(k1 + 2*k2 + 2*k3 + k4)
        xi = xi + hi

        x_list.append(xi)
        y_list.append(yi)

    return np.array(x_list), np.array(y_list)


def f(x, y):
    return y**2


ics = [-1.0, -0.5, 0.0, 0.5, 1.0]

fig, ax = plt.subplots(1, 2, figsize=(14, 5))

# (1) Soluciones y(x)
for y0 in ics:
    x, y = rk4_safe(f, x0=0, y0=y0, xf=1.5, h=0.001, limit=50)
    ax[0].plot(x, y, label=f"y(0)={y0}", linewidth=2)

ax[0].set_ylim(-2, 10)
ax[0].axhline(0, color="black", linestyle="--", alpha=0.5)
ax[0].set_title(r"Soluciones $y(x)$ para $\frac{dy}{dx}=y^2$")
ax[0].set_xlabel("x")
ax[0].set_ylabel("y(x)")
ax[0].grid(True, linestyle="--", alpha=0.4)
ax[0].legend(loc="upper left")

# (2) Retrato de fase: (y, y')
# Nota: aquí y' = f(x,y) = y^2 (parábola)
for y0 in ics:
    x, y = rk4_safe(f, x0=0, y0=y0, xf=1.5, h=0.001, limit=50)
    ydot = f(x, y)          # vectorizado: ydot_i = f(x_i, y_i)
    ax[1].plot(y, ydot, label=f"y(0)={y0}", linewidth=2)

ax[1].axvline(0, color="black", linestyle="--", alpha=0.5)
ax[1].set_title(r"Espacio fase: $(y, y')$ con $y' = y^2$")
ax[1].set_xlabel("y")
ax[1].set_ylabel("y' = dy/dx")
ax[1].grid(True, linestyle="--", alpha=0.4)

plt.tight_layout()
plt.show()
