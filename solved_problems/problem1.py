import numpy as np
import matplotlib.pyplot as plt


def rk4_safe(f, x0, y0, xf, h, limit=100):
    """RK4 que se detiene si la solución crece demasiado."""
    x_list, y_list = [x0], [y0]
    xi, yi = x0, y0

    n = int(np.ceil((xf - x0) / h))
    for _ in range(n):
        if abs(yi) > limit:
            break  # Detener para no arruinar la escala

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


def f(x, y): return y**2


ics = [-1.0, -0.5, 0.0, 0.5, 1.0]  # Agregué y(0)=0 para ver el equilibrio
plt.figure(figsize=(10, 6))

for y0 in ics:
    # Usamos un h más pequeño para mayor suavidad
    x, y = rk4_safe(f, x0=0, y0=y0, xf=1.5, h=0.001, limit=50)
    plt.plot(x, y, label=f"y(0)={y0}", linewidth=2)

# --- TRUCOS DE VISUALIZACIÓN PROFESIONAL ---
plt.ylim(-5, 10)      # <--- ESTO ES LA CLAVE: Limita la vista, no el cálculo
plt.axhline(0, color="black", linestyle="--", alpha=0.5)  # Eje X (Equilibrio)
plt.title(r"Comportamiento de $\frac{dy}{dx} = y^2$", fontsize=14)
plt.xlabel("x (Variable independiente)")
plt.ylabel("y(x) (Solución)")
plt.grid(True, which='both', linestyle='--', alpha=0.5)
plt.legend(loc='upper left')

# Anotaciones para tu tarea
plt.annotate('Explosión en x=1.0', xy=(1.0, 8), xytext=(1.1, 9),
             arrowprops=dict(facecolor='black', shrink=0.05))

plt.show()
