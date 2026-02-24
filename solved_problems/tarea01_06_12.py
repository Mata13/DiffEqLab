import numpy as np
import matplotlib.pyplot as plt

# ---------- RK4 safe (with NaN/inf and blow-up checks) ----------


def rk4_safe(f, x0, y0, xf, h, limit=1e6):
    x_list, y_list = [x0], [y0]
    xi, yi = x0, y0

    n = int(np.ceil((xf - x0) / h)) if xf >= x0 else int(np.ceil((x0 - xf) / h))
    step = h if xf >= x0 else -h

    for _ in range(n):
        if not np.isfinite(yi) or abs(yi) > limit:
            break

        hi = step
        if (step > 0 and xi + hi > xf) or (step < 0 and xi + hi < xf):
            hi = xf - xi
        if hi == 0:
            break

        k1 = f(xi, yi)
        if not np.isfinite(k1):
            break
        k2 = f(xi + hi/2, yi + hi*k1/2)
        if not np.isfinite(k2):
            break
        k3 = f(xi + hi/2, yi + hi*k2/2)
        if not np.isfinite(k3):
            break
        k4 = f(xi + hi, yi + hi*k3)
        if not np.isfinite(k4):
            break

        yi = yi + (hi/6)*(k1 + 2*k2 + 2*k3 + k4)
        xi = xi + hi
        x_list.append(xi)
        y_list.append(yi)

    return np.array(x_list), np.array(y_list)


# ---------- ODE: t x' + x = t^2  ->  x' = t - x/t  (t != 0) ----------
def f(t, x):
    if abs(t) < 1e-12:
        return np.nan
    return t - x/t


# ---------- Solución exacta: x(t) = t^2/3 + C/t ----------
def x_exact(t, C):
    return t**2/3 + C/t


# ---------- Parámetros ----------
eps_list = [0.5, 0.2, 0.1, 0.05, 0.02]   # valores de epsilon a probar
t_min = 1e-3
t_max = 2.0
h_back = 1e-4    # paso para integración hacia atrás (hacia 0)
h_fwd = 1e-3    # paso para integración hacia adelante
limit = 2e4     # límite de blow-up

# ---------- Figura ----------
fig, ax = plt.subplots(1, 2, figsize=(14, 5))

# ===== Panel 1: Campo de direcciones =====
T = np.linspace(0.05, t_max, 28)
X = np.linspace(-6, 6, 25)
TT, XX = np.meshgrid(T, X)
U = np.ones_like(TT)
V = np.vectorize(f)(TT, XX)
M = np.sqrt(U**2 + V**2)
q = ax[0].quiver(TT, XX, U/M, V/M,
                 np.clip(np.abs(V), 0, 10),
                 cmap='viridis', alpha=0.75, width=0.003, scale=35)
fig.colorbar(q, ax=ax[0], label="|x'| (clipped)")
ax[0].axvline(0, color='red', linestyle='--', linewidth=2, alpha=0.8)
ax[0].set_title("Campo de direcciones\n$tx' + x = t^2$  (singular en $t=0$)")
ax[0].set_xlabel('t')
ax[0].set_ylabel('x')
ax[0].set_xlim(0, t_max)
ax[0].set_ylim(-6, 6)
ax[0].grid(True, linestyle='--', alpha=0.25)

# ===== Panel 2: Trayectorias numéricas =====
for eps in eps_list:
    # Integración hacia atrás desde t=eps con x(eps)=1
    t_back, x_back = rk4_safe(
        f, x0=eps, y0=1.0, xf=t_min, h=h_back, limit=limit)

    # Constante exacta correspondiente: 1 = eps^2/3 + C/eps -> C = eps(1 - eps^2/3)
    C = eps*(1 - eps**2/3)
    t_ex = np.linspace(t_min, t_max, 1200)
    x_ex = x_exact(t_ex, C)

    ax[1].plot(t_back, x_back, linewidth=2.0, label=f"RK4 hacia 0: x({eps})=1")
    ax[1].plot(t_ex,   x_ex,   '--', alpha=0.6)

# Única solución continua en t=0: x = t^2/3 (C=0)
t0 = 0.05
t_fwd, x_fwd = rk4_safe(f, x0=t0, y0=t0**2/3, xf=t_max, h=h_fwd, limit=limit)
ax[1].plot(t_fwd, x_fwd, color='black', linewidth=2.5,
           label=r"Solución continua en 0: $x=t^2/3$  ($C=0$)")

ax[1].axvline(0, color='red', linestyle='--', linewidth=2, alpha=0.8)
ax[1].set_title("Imponiendo $x(\\varepsilon)=1$: explota al acercarse a $t\\to 0^+$\n"
                r"$\Rightarrow$ no puede existir $x(0)=1$")
ax[1].set_xlabel('t')
ax[1].set_ylabel('x(t)')
ax[1].set_xlim(0, t_max)
ax[1].set_ylim(-2, 20)
ax[1].grid(True, linestyle='--', alpha=0.25)
ax[1].legend(fontsize=8, loc='upper left')

plt.tight_layout()
plt.show()
