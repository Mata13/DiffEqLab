import numpy as np
import matplotlib.pyplot as plt


def rk4_safe(f, x0, y0, xf, h, limit=1000):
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
    return np.sin(x)  # ← EDO: dy/dx = sin(x)


def analytical_solution(x, C):
    return -np.cos(x) + C  # ← Solución: y = -cos(x) + C


# ========== PARÁMETROS ==========
ics = [-3, -1, 0, 1, 3]
x0 = -2*np.pi  # ≈ -6.28
xf = 2*np.pi   # ≈ 6.28
h = 0.01

fig, ax = plt.subplots(1, 2, figsize=(14, 5))

# ========== (1) Campo de Direcciones ==========
x_field = np.linspace(x0, xf, 30)
y_field = np.linspace(-5, 5, 25)
X, Y = np.meshgrid(x_field, y_field)

U = np.ones_like(X)
V = f(X, Y)

M = np.sqrt(U**2 + V**2)
N = np.sqrt(U**2 + V**2)
U_norm = U / N
V_norm = V / N

q = ax[0].quiver(X, Y, U_norm, V_norm, M,
                 cmap='coolwarm', alpha=0.7, width=0.003, scale=30)
fig.colorbar(q, ax=ax[0], label='Magnitud de la pendiente')

ax[0].set_title(
    r"Campo de Direcciones de $\frac{dy}{dx}=\sin(x)$", fontsize=12)
ax[0].set_xlabel("x")
ax[0].set_ylabel("y")
ax[0].set_xlim(x0, xf)
ax[0].set_ylim(-5, 5)
ax[0].axhline(0, color="black", linestyle="--", alpha=0.7, linewidth=1.5)
ax[0].axvline(0, color="black", linestyle="--", alpha=0.7, linewidth=1.5)
ax[0].grid(True, linestyle="--", alpha=0.3)

# ========== (2) Soluciones Numéricas ==========
x_field2 = np.linspace(x0, xf, 20)
y_field2 = np.linspace(-5, 5, 15)
X2, Y2 = np.meshgrid(x_field2, y_field2)
U2 = np.ones_like(X2)
V2 = f(X2, Y2)
N2 = np.sqrt(U2**2 + V2**2)

ax[1].quiver(X2, Y2, U2/N2, V2/N2, alpha=0.3,
             color='gray', width=0.003, scale=30)

for y0 in ics:
    x, y = rk4_safe(f, x0=x0, y0=y0, xf=xf, h=h, limit=1000)
    ax[1].plot(x, y, label=f"y({x0:.1f})={y0}", linewidth=2.5)

    # Solución analítica
    C = y0 + np.cos(x0)  # ← y0 - (-cos(x0))
    x_analytical = np.linspace(x0, xf, 200)
    y_analytical = analytical_solution(x_analytical, C)
    ax[1].plot(x_analytical, y_analytical, '--', linewidth=1, alpha=0.5)

ax[1].set_xlim(x0, xf)
ax[1].set_ylim(-5, 5)
ax[1].axhline(0, color="black", linestyle="--", alpha=0.7, linewidth=1.5)
ax[1].axvline(0, color="black", linestyle="--", alpha=0.7, linewidth=1.5)
ax[1].set_title(r"Soluciones Numéricas (RK4) vs Analíticas")
ax[1].set_xlabel("x")
ax[1].set_ylabel("y(x)")
ax[1].grid(True, linestyle="--", alpha=0.3)
ax[1].legend(loc="upper left", fontsize=8)

plt.tight_layout()
plt.show()
