import numpy as np
import math
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from scipy.stats import linregress

#  LORENZ-96 EQUATION COMPONENTS

class DerivEquation:
    def __init__(self, index, sys_size, forcing):
        self.index = index
        self.sys_size = sys_size
        self.forcing = forcing

    def solve(self, state_vec, t):
        i = self.index
        N = self.sys_size

        x_ip1 = state_vec[(i + 1) % N]
        x_im1 = state_vec[(i - 1) % N]
        x_im2 = state_vec[(i - 2) % N]

        return (x_ip1 - x_im2) * x_im1 - state_vec[i] + self.forcing(t)


        xm2 = x[(i - 2) % N]
        xm1 = x[(i - 1) % N]
        xp1 = x[(i + 1) % N]

        return xm1 * (xp1 - xm2) - x[i] + self.forcing(t)


class LorenzSystemEquations:
    def __init__(self, sys_size, forcing):
        self.sys_size = sys_size
        self.forcing = forcing
        self.eq_list = [DerivEquation(i, sys_size, forcing) for i in range(sys_size)]

    def get_size(self):
        return self.sys_size

    def get_eqs(self):
        return self.eq_list

    def random_initial(self, lower=1, upper=5):
        return np.random.uniform(lower, upper, self.sys_size)


#  FORCING FUNCTIONS

class ConstantForcing:
    def __init__(self, c):
        self.c = c
    def __call__(self, t):
        return self.c

class SinForcing:
    def __init__(self, a, b):
        self.a = a
        self.b = b
    def __call__(self, t):
        return self.a * math.sin(self.b * t)

class CosForcing:
    def __init__(self, a, b):
        self.a = a
        self.b = b
    def __call__(self, t):
        return self.a * math.cos(self.b * t)

class ConstantHeavySideForcing:
    def __init__(self, c, z):
        self.c = c
        self.z = z
    def __call__(self, t):
        return self.c if t >= self.z else 0

class SinHeavySideForcing:
    def __init__(self, a, b, z):
        self.a = a
        self.b = b
        self.z = z
    def __call__(self, t):
        return self.a * math.sin(self.b * t) if t >= self.z else 0

class CosHeavySideForcing:
    def __init__(self, a, b, z):
        self.a = a
        self.b = b
        self.z = z
    def __call__(self, t):
        return self.a * math.cos(self.b * t) if t >= self.z else 0


#  EULER SOLVER

def eulers_method_sys(system, dt, final_time, initial_state=None):
    num_steps = int(final_time / dt)
    N = system.get_size()
    t = 0.0

    all_vals = np.zeros((N, num_steps))

    if initial_state is None:
        current_state = system.random_initial()
    else:
        current_state = initial_state.copy()

    all_vals[:, 0] = current_state.copy()
    next_state = np.zeros(N)

    for step in range(num_steps - 1):
        for j in range(N):
            derivative = system.get_eqs()[j].solve(current_state, t)
            next_state[j] = current_state[j] + derivative * dt
        all_vals[:, step + 1] = next_state
        current_state = next_state.copy()
        t += dt

    return all_vals


#  RUNGE–KUTTA 4 (RK4) SOLVER

def rk4_system(system, dt, final_time, initial_state=None):
    num_steps = int(final_time / dt)
    N = system.get_size()
    t = 0.0

    all_vals = np.zeros((N, num_steps))

    if initial_state is None:
        current_state = system.random_initial()
    else:
        current_state = initial_state.copy()

    all_vals[:, 0] = current_state.copy()

    def compute_deriv(state, t):
        return np.array([eq.solve(state, t) for eq in system.get_eqs()])

    for step in range(1, num_steps):
        k1 = compute_deriv(current_state, t)
        k2 = compute_deriv(current_state + 0.5 * dt * k1, t + 0.5 * dt)
        k3 = compute_deriv(current_state + 0.5 * dt * k2, t + 0.5 * dt)
        k4 = compute_deriv(current_state + dt * k3, t + dt)

        current_state = current_state + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        all_vals[:, step] = current_state
        t += dt

    return all_vals


#  VISUALIZATION FUNCTIONS

def animate_circle(data_arr):
    N, num_steps = data_arr.shape

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.set_xlim(-1.53, 1.53)
    ax.set_ylim(-1.53, 1.53)
    ax.axis('off')

    angles = np.linspace(0, 2 * np.pi, N, endpoint=False)
    radius = 1.4
    positions = np.array([radius * np.cos(angles), radius * np.sin(angles)]).T

    scatter = ax.scatter(positions[:, 0], positions[:, 1], s=400, c=data_arr[:, 0], cmap='viridis')
    cbar = fig.colorbar(scatter, ax=ax)
    cbar.set_label('Value')

    def update(frame):
        scatter.set_array(data_arr[:, frame])
        scatter.set_clim(np.min(data_arr), np.max(data_arr))
        return [scatter]

    FuncAnimation(fig, update, frames=num_steps, interval=10, blit=True)
    plt.show()


def plot_time_series(data, dt, N, F, indices=[0, 10, 20, 30]):
    t = np.arange(data.shape[1]) * dt
    plt.figure(figsize=(10, 5))
    for i in indices:
        plt.plot(t, data[i], label=f"x_{i}")
    plt.xlabel("Time")
    plt.ylabel("State Value")
    plt.title(f"System of Size {N} with Forcing F={F}")
    plt.legend()
    plt.tight_layout()
    plt.show()


def perturbation_norm(data1, data2, dt, N, F):
    t = np.arange(data1.shape[1]) * dt
    diff = np.linalg.norm(data1 - data2, axis=0)
    plt.figure(figsize=(8, 5))
    plt.semilogy(t, diff)
    plt.xlabel("Time")
    plt.ylabel(r"$||x(t)-\tilde{x}(t)||_2$")
    plt.title(f"Perturbation Growth, N={N}, F={F}")
    plt.grid(True)
    plt.tight_layout()
    plt.show()


def hovmoller_plot(data, dt):
    t = np.arange(data.shape[1]) * dt
    x = np.arange(data.shape[0])
    plt.figure(figsize=(10, 5))
    plt.imshow(data, aspect='auto', cmap='viridis', extent=[t[0], t[-1], x[-1], x[0]])
    plt.colorbar(label="Value")
    plt.xlabel("Time")
    plt.ylabel("Index")
    plt.title("Hovmöller Plot of Lorenz-96 Dynamics")
    plt.tight_layout()
    plt.show()

#  ESTIMATE LYAPUNOV EXPONENT

def estimate_lyapunov(diff, dt, fit_start=0.0, fit_end=25.0):
    """
    diff: array of norms ||x - x_tilde||
    dt: timestep
    Fit exponential growth log(diff) ~ λ t on interval [fit_start, fit_end]
    """
    t = np.arange(len(diff)) * dt
    mask = (t >= fit_start) & (t <= fit_end) & (diff > 0)

    slope, intercept, r, p, stderr = linregress(t[mask], np.log(diff[mask]))
    return slope
