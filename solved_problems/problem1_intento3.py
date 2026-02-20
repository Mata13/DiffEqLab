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

fig, ax = plt.subplots(1, 3, figsize=(18, 5))

# ========== (1) Campo de Direcciones con Colores ==========
x_field = np.linspace(0, 1.5, 25)
y_field = np.linspace(-2, 10, 25)
X, Y = np.meshgrid(x_field, y_field)

U = np.ones_like(X)
V = f(X, Y)

# Magnitud de la pendiente (para colorear)
M = np.sqrt(U**2 + V**2)

# Normalizar para visualización
N = np.sqrt(U**2 + V**2)
U_norm = U / N
V_norm = V / N

# Quiver con colores según magnitud
q = ax[0].quiver(X, Y, U_norm, V_norm, M,
                 cmap='coolwarm', alpha=0.7, width=0.003, scale=30)
fig.colorbar(q, ax=ax[0], label='Magnitud de la pendiente')

ax[0].set_title(r"Campo de Direcciones de $\frac{dy}{dx}=y^2$", fontsize=12)
ax[0].set_xlabel("x")
ax[0].set_ylabel("y")
ax[0].set_ylim(-2, 10)
ax[0].axhline(0, color="black", linestyle="--", alpha=0.7, linewidth=1.5)
ax[0].grid(True, linestyle="--", alpha=0.3)

# ========== (2) Soluciones sobre el campo ==========
x_field2 = np.linspace(0, 1.5, 15)
y_field2 = np.linspace(-2, 10, 15)
X2, Y2 = np.meshgrid(x_field2, y_field2)
U2 = np.ones_like(X2)
V2 = f(X2, Y2)
N2 = np.sqrt(U2**2 + V2**2)

ax[1].quiver(X2, Y2, U2/N2, V2/N2, alpha=0.3,
             color='gray', width=0.003, scale=30)

for y0 in ics:
    x, y = rk4_safe(f, x0=0, y0=y0, xf=1.5, h=0.001, limit=50)
    ax[1].plot(x, y, label=f"y(0)={y0}", linewidth=2.5)

ax[1].set_ylim(-2, 10)
ax[1].axhline(0, color="black", linestyle="--", alpha=0.7, linewidth=1.5)
ax[1].set_title(r"Soluciones Numéricas (RK4)")
ax[1].set_xlabel("x")
ax[1].set_ylabel("y(x)")
ax[1].grid(True, linestyle="--", alpha=0.3)
ax[1].legend(loc="upper left", fontsize=9)

# ========== (3) Retrato de fase ==========
for y0 in ics:
    x, y = rk4_safe(f, x0=0, y0=y0, xf=1.5, h=0.001, limit=50)
    ydot = f(x, y)
    ax[2].plot(y, ydot, label=f"y(0)={y0}", linewidth=2)

# Agregar la curva teórica y' = y^2
y_theory = np.linspace(-2, 10, 200)
ydot_theory = y_theory**2
ax[2].plot(y_theory, ydot_theory, 'k--', linewidth=2,
           alpha=0.5, label='Teórico: $y\'=y^2$')

ax[2].axvline(0, color="black", linestyle="--", alpha=0.5)
ax[2].axhline(0, color="black", linestyle="--", alpha=0.5)
ax[2].set_title(r"Espacio Fase: $(y, y')$")
ax[2].set_xlabel("y")
ax[2].set_ylabel("y' = dy/dx")
ax[2].set_xlim(-2, 10)
ax[2].set_ylim(-2, 50)
ax[2].grid(True, linestyle="--", alpha=0.4)
ax[2].legend(fontsize=9)

plt.tight_layout()
plt.show()
