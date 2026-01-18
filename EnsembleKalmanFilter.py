import numpy as np
import functions.lorenz_new as o
import matplotlib.pyplot as plt

# RK4 step for Lorenz system
def rk4_step(model, state, t, dt):
    def f(x, t_local):
        return np.array([eq.solve(x, t_local) for eq in model.get_eqs()])

    k1 = f(state, t)
    k2 = f(state + 0.5*dt*k1, t + 0.5*dt)
    k3 = f(state + 0.5*dt*k2, t + 0.5*dt)
    k4 = f(state + dt*k3, t + dt)

    return state + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)


# Ensemble Kalman Filter
def ensemble_kalman(system_size, forcing, models_number, dt, final_time, initial_state, observation_vals):
    N = system_size
    M = models_number
    num_steps = int(final_time / dt)

    mean_array = np.zeros((N, num_steps))

    # --- 1. Initialize ensemble ---
    ensemble = np.zeros((N, M))
    for i in range(M):
        perturbation = np.random.uniform(-1, 1, N)
        ensemble[:, i] = initial_state + perturbation

    # Create model instances
    models = [o.LorenzSystemEquations(N, forcing) for _ in range(M)]

    # Full observation mapping (H = identity)
    def H(x):
        return x  # full observation

    # Time loop
    for step in range(num_steps-1):
        t_current = step * dt

        # --- 2. Forecast step ---
        for i in range(M):
            state = ensemble[:, i]
            ensemble[:, i] = rk4_step(models[i], state, t_current, dt)

        # --- 3. Forecast mean and perturbations ---
        Xf_mean = np.mean(ensemble, axis=1)             # shape (N,)
        mean_array[:, step] = Xf_mean
        delta_Xf = ensemble - Xf_mean[:, np.newaxis]   # shape (N, M)
        delta_Xf * 5

        # --- 4. Forecast observation ---
        Yf = np.array([H(ensemble[:, i]) for i in range(M)]).T  # shape (N, M)
        Yf_mean = np.mean(Yf, axis=1)                            # shape (N,)
        delta_Yf = Yf - Yf_mean[:, np.newaxis]                  # shape (N, M)

        # --- 5. Covariances ---
        Py = (delta_Yf @ delta_Yf.T) / (M - 1)                 # N x N
        Pxy = (delta_Xf @ delta_Yf.T) / (M - 1)               # N x N

        # --- 6. Kalman gain ---
        K = Pxy @ np.linalg.inv(Py)                             # N x N

        # --- 7. Innovation ---
        y_obs = get_observation(observation_vals, step)       # shape (N,)
        innovation = y_obs - Yf_mean                           # shape (N,)

        # --- 8. Update ensemble (analysis step) ---
        for i in range(M):
            ensemble[:, i] += K @ (y_obs - Yf[:, i])

    return mean_array


# Observation helper
def get_observation(all_vals, step):
    return all_vals[:, step]  # full observation


# Main
number_of_models = 10
N = 10
dt = 0.001
final_time = .05
F = o.ConstantForcing(8)

initial_state = np.random.uniform(1, 5, N)
system = o.LorenzSystemEquations(N, F)
observed_data = o.rk4_system(system, dt, final_time, initial_state)

prediction_mean_data = ensemble_kalman(N, F, number_of_models, dt, final_time, initial_state, observed_data)

# Compare perturbation growth
o.perturbation_norm(observed_data, prediction_mean_data, dt, N, F)
